#![cfg(feature = "realtime")]

//! Non-loopback (LAN interface) transport acceptance probe.
//!
//! Binds both the endpoint session and the WebRTC client to the machine's
//! non-loopback IPv4 address so ICE/DTLS/SCTP/DataChannel traffic cannot use
//! 127.0.0.1. This validates the cross-machine transport configuration
//! (`udp_addrs`, `allow_remote_candidates`, `transport_scope=remote_allowed`,
//! WARP SPED+SNAP) on a single host; a true two-host run requires a second
//! machine (run this probe with `MULTICU_TEST_LAN_IP` on both sides).
//!
//! Ignored by default because it requires a non-loopback network interface.

use multicu_computer_use::{
    backend::WindowId,
    control::ControlRegistry,
    realtime::{
        CommandChannelResponse, RealtimeEnvelope,
        session::{
            AudioCaptureSource, HandshakeMode, RealtimeSessionConfig, RealtimeSessionManager,
            SessionMediaOptions,
        },
    },
};
use rtc::peer_connection::configuration::media_engine::MediaEngine;
use serde_json::json;
use std::{
    net::UdpSocket,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{Notify, mpsc};
use webrtc::{
    data_channel::{DataChannel, DataChannelEvent, RTCDataChannelState},
    peer_connection::{
        PeerConnection, PeerConnectionBuilder, PeerConnectionEventHandler, RTCIceGatheringState,
    },
};

const LIMIT: Duration = Duration::from_secs(20);

struct Handler {
    gathered: Arc<Notify>,
    channels: mpsc::Sender<Arc<dyn DataChannel>>,
}
#[async_trait::async_trait]
impl PeerConnectionEventHandler for Handler {
    async fn on_ice_gathering_state_change(&self, state: RTCIceGatheringState) {
        if state == RTCIceGatheringState::Complete {
            self.gathered.notify_one();
        }
    }
    async fn on_data_channel(&self, channel: Arc<dyn DataChannel>) {
        let _ = self.channels.try_send(channel);
    }
}

fn lan_ip() -> String {
    if let Ok(value) = std::env::var("MULTICU_TEST_LAN_IP") {
        return value;
    }
    let socket = UdpSocket::bind("0.0.0.0:0").expect("bind probe socket");
    // UDP connect does not send packets; it only selects the routing interface.
    socket
        .connect("192.0.2.1:80")
        .expect("probe route to select LAN interface");
    let ip = socket.local_addr().unwrap().ip();
    assert!(
        !ip.is_loopback() && !ip.is_unspecified(),
        "no non-loopback IPv4 interface found (got {ip})"
    );
    ip.to_string()
}

#[tokio::test]
#[ignore = "requires a non-loopback LAN interface; validates non-loopback WebRTC transport on one host"]
async fn lan_interface_session_connects_and_round_trips_commands() {
    let lan = lan_ip();
    println!("LAN interface IP: {lan}");
    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("agent").unwrap();
    let commands = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&commands);
    let manager = RealtimeSessionManager::with_config(
        controls,
        Arc::new(move |command| {
            seen.lock().unwrap().push(command.command_id.clone());
            Ok(())
        }),
        None,
        RealtimeSessionConfig {
            max_sessions: 1,
            udp_addrs: vec![format!("{lan}:0")],
            allow_remote_candidates: true,
            handshake: HandshakeMode::Warp,
            ..Default::default()
        },
    )
    .unwrap();
    let offer = manager
        .create(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            SessionMediaOptions {
                window_id: WindowId::parse("lan-window".into()).unwrap(),
                audio_capture: AudioCaptureSource::Disabled,
                audio_playback: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(offer.transport_scope, "remote_allowed");
    let offer_sdp = offer.description["sdp"].as_str().expect("offer SDP");
    assert!(
        offer_sdp.contains(&format!(" {lan} ")),
        "offer has no host candidate for {lan}:\n{offer_sdp}"
    );
    assert!(!offer_sdp.contains(" 127.0.0.1 "), "{offer_sdp}");
    assert!(offer_sdp.contains("a=ice-options:sped"), "{offer_sdp}");
    assert!(offer_sdp.contains("a=sctp-init"), "{offer_sdp}");

    let gathered = Arc::new(Notify::new());
    let (channels_tx, mut channels_rx) = mpsc::channel(2);
    let mut engine = MediaEngine::default();
    engine.register_default_codecs().unwrap();
    let settings = webrtc::peer_connection::SettingEngineBuilder::new()
        .with_ice_sped(rtc::peer_connection::configuration::setting_engine::IceSpedMode::Negotiated)
        .with_sctp_snap(rtc::peer_connection::configuration::setting_engine::SctpSnapMode::Enabled)
        .build();
    let peer = PeerConnectionBuilder::new()
        .with_media_engine(engine)
        .with_setting_engine(settings)
        .with_handler(Arc::new(Handler {
            gathered: gathered.clone(),
            channels: channels_tx,
        }))
        .with_udp_addrs(vec![format!("{lan}:0")])
        .build()
        .await
        .unwrap();
    peer.set_remote_description(serde_json::from_value(offer.description.clone()).unwrap())
        .await
        .unwrap();
    let answer = peer.create_answer(None).await.unwrap();
    peer.set_local_description(answer).await.unwrap();
    tokio::time::timeout(LIMIT, gathered.notified())
        .await
        .expect("client ICE gathering");
    let answer_description = peer.local_description().await.unwrap();
    assert!(
        answer_description.sdp.contains(&format!(" {lan} ")),
        "answer has no host candidate for {lan}:\n{}",
        answer_description.sdp
    );
    let answer = serde_json::to_value(answer_description).unwrap();
    let status = manager
        .answer(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &offer.session_id,
            answer,
        )
        .await
        .unwrap();
    assert_eq!(status.phase, "connected", "status={status:?}");
    println!(
        "connected over LAN {lan}: handshake={} session={}",
        status.handshake, offer.session_id
    );

    let channel = tokio::time::timeout(LIMIT, channels_rx.recv())
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(LIMIT, async {
        while channel.ready_state().await.unwrap() != RTCDataChannelState::Open {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("DataChannel open over LAN");
    let envelope = RealtimeEnvelope {
        session_id: offer.session_id.clone(),
        lease_epoch: lease.lease_epoch,
        command_id: "lan-command-1".into(),
        observation_id: "observation-1".into(),
        payload: json!({"action": "fixture"}),
    };
    channel
        .send_text(&serde_json::to_string(&envelope).unwrap())
        .await
        .unwrap();
    tokio::time::timeout(LIMIT, async {
        let mut accepted = false;
        loop {
            if let Some(DataChannelEvent::OnMessage(message)) = channel.poll().await {
                match serde_json::from_slice::<CommandChannelResponse>(&message.data).unwrap() {
                    CommandChannelResponse::Accepted { command_id } => {
                        assert_eq!(command_id, "lan-command-1");
                        accepted = true;
                    }
                    CommandChannelResponse::Executed { command_id } => {
                        assert!(accepted);
                        assert_eq!(command_id, "lan-command-1");
                        break;
                    }
                    other => panic!("unexpected command response {other:?}"),
                }
            }
        }
    })
    .await
    .expect("DataChannel command round trip over LAN");
    assert_eq!(commands.lock().unwrap().as_slice(), ["lan-command-1"]);
    println!("DataChannel command round trip over LAN interface succeeded");

    manager
        .close(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &offer.session_id,
        )
        .await
        .unwrap();
}
