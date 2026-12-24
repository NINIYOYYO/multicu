#![cfg(feature = "realtime")]

use multicu_computer_use::{
    backend::WindowId,
    control::ControlRegistry,
    realtime::{
        CommandChannelResponse, RealtimeEnvelope,
        session::{
            AudioCaptureSource, RealtimeSessionConfig, RealtimeSessionManager, SessionError,
            SessionMediaOptions,
        },
    },
};
use rtc::peer_connection::configuration::media_engine::MediaEngine;
use serde_json::json;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::sync::{Notify, mpsc};
use webrtc::{
    data_channel::{DataChannel, DataChannelEvent, RTCDataChannelState},
    peer_connection::{
        PeerConnection, PeerConnectionBuilder, PeerConnectionEventHandler, RTCIceGatheringState,
    },
};

const LIMIT: Duration = Duration::from_secs(15);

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
fn options() -> SessionMediaOptions {
    SessionMediaOptions {
        window_id: WindowId::parse("owned-window".into()).unwrap(),
        audio_capture: AudioCaptureSource::Disabled,
        audio_playback: false,
    }
}

#[tokio::test]
async fn session_is_lease_bound_client_isolated_and_capacity_bounded() {
    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("agent").unwrap();
    let manager = RealtimeSessionManager::with_config(
        controls,
        Arc::new(|_| Ok(())),
        None,
        RealtimeSessionConfig {
            max_sessions: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        manager
            .create("owner", "wrong", lease.lease_epoch, options())
            .await,
        Err(SessionError::LeaseRejected)
    ));
    let offer = manager
        .create("owner", &lease.lease_id, lease.lease_epoch, options())
        .await
        .unwrap();
    assert_eq!(offer.transport_scope, "loopback_only");
    assert!(matches!(
        manager
            .create("owner", &lease.lease_id, lease.lease_epoch, options())
            .await,
        Err(SessionError::CapacityReached)
    ));
    assert!(matches!(
        manager.status(
            "intruder",
            &lease.lease_id,
            lease.lease_epoch,
            &offer.session_id
        ),
        Err(SessionError::SessionUnavailable)
    ));
    assert!(matches!(
        manager
            .close(
                "intruder",
                &lease.lease_id,
                lease.lease_epoch,
                &offer.session_id
            )
            .await,
        Err(SessionError::SessionUnavailable)
    ));
    assert!(matches!(manager.answer("owner", &lease.lease_id, lease.lease_epoch, &offer.session_id, json!({"type":"answer", "sdp":"a=candidate:1 1 udp 123 192.0.2.1 9999 typ host\r\n"})).await, Err(SessionError::InvalidArgument(_))));
    assert_eq!(
        manager
            .status(
                "owner",
                &lease.lease_id,
                lease.lease_epoch,
                &offer.session_id
            )
            .unwrap()
            .phase,
        "awaiting_answer"
    );
    let closed = manager
        .close(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &offer.session_id,
        )
        .await
        .unwrap();
    assert!(closed.admission_closed);
    assert!(!closed.cleanup_pending);
    assert!(matches!(
        manager.status(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &offer.session_id
        ),
        Err(SessionError::SessionUnavailable)
    ));
    let next = manager
        .create("owner", &lease.lease_id, lease.lease_epoch, options())
        .await
        .unwrap();
    manager.cancel_client("owner");
    assert!(matches!(
        manager.status(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &next.session_id
        ),
        Err(SessionError::SessionUnavailable)
    ));
    let recovered = tokio::time::timeout(LIMIT, async {
        loop {
            match manager
                .create("replacement", &lease.lease_id, lease.lease_epoch, options())
                .await
            {
                Ok(offer) => break offer,
                Err(SessionError::CapacityReached) => {
                    tokio::time::sleep(Duration::from_millis(10)).await
                }
                Err(error) => panic!("unexpected recovery failure: {error}"),
            }
        }
    })
    .await
    .unwrap();
    manager
        .close(
            "replacement",
            &lease.lease_id,
            lease.lease_epoch,
            &recovered.session_id,
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn negotiated_session_executes_real_datachannel_and_cleans_up() {
    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("agent").unwrap();
    let executions = Arc::new(AtomicUsize::new(0));
    let seen = executions.clone();
    let started = Arc::new(Notify::new());
    let entered = started.clone();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel();
    let resume_rx = Mutex::new(resume_rx);
    let manager = RealtimeSessionManager::with_config(
        controls,
        Arc::new(move |command| {
            assert_eq!(command.payload, json!({"action":"fixture"}));
            if seen.fetch_add(1, Ordering::SeqCst) == 1 {
                entered.notify_one();
                resume_rx.lock().unwrap().recv().unwrap();
            }
            Ok(())
        }),
        None,
        RealtimeSessionConfig {
            max_sessions: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let offer = manager
        .create("owner", &lease.lease_id, lease.lease_epoch, options())
        .await
        .unwrap();
    let gathered = Arc::new(Notify::new());
    let (channels_tx, mut channels_rx) = mpsc::channel(2);
    let mut engine = MediaEngine::default();
    engine.register_default_codecs().unwrap();
    let peer = PeerConnectionBuilder::new()
        .with_media_engine(engine)
        .with_handler(Arc::new(Handler {
            gathered: gathered.clone(),
            channels: channels_tx,
        }))
        .with_udp_addrs(vec!["127.0.0.1:0".to_owned()])
        .build()
        .await
        .unwrap();
    peer.set_remote_description(serde_json::from_value(offer.description).unwrap())
        .await
        .unwrap();
    let answer = peer.create_answer(None).await.unwrap();
    peer.set_local_description(answer).await.unwrap();
    tokio::time::timeout(LIMIT, gathered.notified())
        .await
        .unwrap();
    let answer = serde_json::to_value(peer.local_description().await.unwrap()).unwrap();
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
    assert_eq!(status.phase, "connected");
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
    .unwrap();
    let command = RealtimeEnvelope {
        session_id: offer.session_id.clone(),
        lease_epoch: lease.lease_epoch,
        command_id: "command-1".into(),
        observation_id: "observation-1".into(),
        payload: json!({"action":"fixture"}),
    };
    channel
        .send_text(&serde_json::to_string(&command).unwrap())
        .await
        .unwrap();
    tokio::time::timeout(LIMIT, async {
        let mut accepted = false;
        loop {
            if let Some(DataChannelEvent::OnMessage(message)) = channel.poll().await {
                match serde_json::from_slice::<CommandChannelResponse>(&message.data).unwrap() {
                    CommandChannelResponse::Accepted { command_id } => {
                        assert_eq!(command_id, "command-1");
                        accepted = true;
                    }
                    CommandChannelResponse::Executed { command_id } => {
                        assert!(accepted);
                        assert_eq!(command_id, "command-1");
                        break;
                    }
                    other => panic!("unexpected command response {other:?}"),
                }
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(executions.load(Ordering::SeqCst), 1);
    let mut blocking = command;
    blocking.command_id = "command-2".into();
    channel
        .send_text(&serde_json::to_string(&blocking).unwrap())
        .await
        .unwrap();
    tokio::time::timeout(LIMIT, started.notified())
        .await
        .unwrap();
    let closed = manager
        .close(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &offer.session_id,
        )
        .await
        .unwrap();
    assert!(closed.admission_closed);
    assert!(closed.cleanup_pending);
    assert!(matches!(
        manager
            .create("owner", &lease.lease_id, lease.lease_epoch, options())
            .await,
        Err(SessionError::CapacityReached)
    ));
    resume_tx.send(()).unwrap();
    let next = tokio::time::timeout(LIMIT, async {
        loop {
            match manager
                .create("owner", &lease.lease_id, lease.lease_epoch, options())
                .await
            {
                Ok(offer) => break offer,
                Err(SessionError::CapacityReached) => {
                    tokio::time::sleep(Duration::from_millis(10)).await
                }
                Err(error) => panic!("unexpected recovery failure: {error}"),
            }
        }
    })
    .await
    .unwrap();
    manager
        .close(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &next.session_id,
        )
        .await
        .unwrap();
    peer.close().await.unwrap();
}

#[tokio::test]
async fn remote_network_config_allows_non_loopback_candidates_and_advertises_scope() {
    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("agent").unwrap();
    // Default config stays loopback-only and rejects remote candidates.
    let local = RealtimeSessionManager::with_config(
        Arc::clone(&controls),
        Arc::new(|_| Ok(())),
        None,
        RealtimeSessionConfig {
            max_sessions: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let local_offer = local
        .create("owner", &lease.lease_id, lease.lease_epoch, options())
        .await
        .unwrap();
    assert_eq!(local_offer.transport_scope, "loopback_only");
    let remote_candidate =
        json!({"type":"answer", "sdp":"a=candidate:1 1 udp 123 192.0.2.1 9999 typ host\r\n"});
    assert!(matches!(
        local
            .answer(
                "owner",
                &lease.lease_id,
                lease.lease_epoch,
                &local_offer.session_id,
                remote_candidate.clone()
            )
            .await,
        Err(SessionError::InvalidArgument(_))
    ));
    // Remote opt-in advertises remote_allowed and accepts non-loopback candidates
    // (the bogus answer then fails in the WebRTC signaling stack, not at the
    // loopback candidate policy gate).
    let remote = RealtimeSessionManager::with_config(
        Arc::clone(&controls),
        Arc::new(|_| Ok(())),
        None,
        RealtimeSessionConfig {
            max_sessions: 1,
            udp_addrs: vec!["0.0.0.0:0".to_owned()],
            allow_remote_candidates: true,
            ..Default::default()
        },
    )
    .unwrap();
    let remote_offer = remote
        .create("owner", &lease.lease_id, lease.lease_epoch, options())
        .await
        .unwrap();
    assert_eq!(remote_offer.transport_scope, "remote_allowed");
    let error = remote
        .answer(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &remote_offer.session_id,
            remote_candidate,
        )
        .await
        .unwrap_err();
    assert!(
        !matches!(&error, SessionError::InvalidArgument(message) if message.contains("loopback")),
        "remote candidates must pass candidate policy, got {error:?}"
    );
}

#[tokio::test]
async fn warp_handshake_advertises_sped_in_the_offer() {
    use multicu_computer_use::realtime::session::HandshakeMode;

    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("agent").unwrap();

    let standard = RealtimeSessionManager::with_config(
        Arc::clone(&controls),
        Arc::new(|_| Ok(())),
        None,
        RealtimeSessionConfig::default(),
    )
    .unwrap();
    let standard_offer = standard
        .create("owner", &lease.lease_id, lease.lease_epoch, options())
        .await
        .unwrap();
    assert_eq!(standard_offer.handshake, "standard");
    let standard_sdp = standard_offer.description["sdp"].as_str().unwrap();
    assert!(!standard_sdp.contains("a=ice-options:sped"));
    assert!(!standard_sdp.contains("a=sctp-init"));
    standard
        .close(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &standard_offer.session_id,
        )
        .await
        .unwrap();

    let warp = RealtimeSessionManager::with_config(
        controls,
        Arc::new(|_| Ok(())),
        None,
        RealtimeSessionConfig {
            handshake: HandshakeMode::Warp,
            ..Default::default()
        },
    )
    .unwrap();
    let offer = warp
        .create("owner", &lease.lease_id, lease.lease_epoch, options())
        .await
        .unwrap();
    assert_eq!(offer.handshake, "warp");
    let sdp = offer.description["sdp"].as_str().unwrap();
    assert!(sdp.contains("a=ice-options:sped"), "{sdp}");
    assert!(sdp.contains("a=sctp-init"), "{sdp}");
    let status = warp
        .status(
            "owner",
            &lease.lease_id,
            lease.lease_epoch,
            &offer.session_id,
        )
        .unwrap();
    assert_eq!(status.handshake, "warp");
}

#[tokio::test]
async fn warp_offer_connects_with_a_standard_client_and_opens_the_datachannel() {
    use multicu_computer_use::realtime::session::HandshakeMode;

    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("agent").unwrap();
    let manager = RealtimeSessionManager::with_config(
        controls,
        Arc::new(|_| Ok(())),
        None,
        RealtimeSessionConfig {
            max_sessions: 1,
            handshake: HandshakeMode::Warp,
            ..Default::default()
        },
    )
    .unwrap();
    let offer = manager
        .create("owner", &lease.lease_id, lease.lease_epoch, options())
        .await
        .unwrap();
    let gathered = Arc::new(Notify::new());
    let (channels_tx, mut channels_rx) = mpsc::channel(2);
    let mut engine = MediaEngine::default();
    engine.register_default_codecs().unwrap();
    // Standard client: no SettingEngine overrides, so it does not advertise
    // SPED/SNAP. The endpoint must fall back to the standard handshake.
    let peer = PeerConnectionBuilder::new()
        .with_media_engine(engine)
        .with_handler(Arc::new(Handler {
            gathered: gathered.clone(),
            channels: channels_tx,
        }))
        .with_udp_addrs(vec!["127.0.0.1:0".to_owned()])
        .build()
        .await
        .unwrap();
    peer.set_remote_description(serde_json::from_value(offer.description).unwrap())
        .await
        .unwrap();
    let answer = peer.create_answer(None).await.unwrap();
    peer.set_local_description(answer).await.unwrap();
    tokio::time::timeout(LIMIT, gathered.notified())
        .await
        .unwrap();
    let answer = serde_json::to_value(peer.local_description().await.unwrap()).unwrap();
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
    assert_eq!(status.phase, "connected");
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
    .unwrap();
    let answer_sdp = peer.local_description().await.unwrap().sdp;
    assert!(!answer_sdp.contains("a=sctp-init"), "{answer_sdp}");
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

#[tokio::test]
async fn warp_offer_and_warp_client_negotiate_sped() {
    use multicu_computer_use::realtime::session::HandshakeMode;

    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("agent").unwrap();
    let manager = RealtimeSessionManager::with_config(
        controls,
        Arc::new(|_| Ok(())),
        None,
        RealtimeSessionConfig {
            max_sessions: 1,
            handshake: HandshakeMode::Warp,
            ..Default::default()
        },
    )
    .unwrap();
    let offer = manager
        .create("owner", &lease.lease_id, lease.lease_epoch, options())
        .await
        .unwrap();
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
        .with_udp_addrs(vec!["127.0.0.1:0".to_owned()])
        .build()
        .await
        .unwrap();
    peer.set_remote_description(serde_json::from_value(offer.description).unwrap())
        .await
        .unwrap();
    let answer = peer.create_answer(None).await.unwrap();
    peer.set_local_description(answer).await.unwrap();
    tokio::time::timeout(LIMIT, gathered.notified())
        .await
        .unwrap();
    let answer_description = peer.local_description().await.unwrap();
    assert!(
        answer_description.sdp.contains("a=ice-options:sped"),
        "{}",
        answer_description.sdp
    );
    assert!(
        answer_description.sdp.contains("a=sctp-init"),
        "{}",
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
    assert_eq!(status.phase, "connected");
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
    .unwrap();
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
