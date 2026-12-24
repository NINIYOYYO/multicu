#![cfg(feature = "realtime")]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use multicu_computer_use::{
    control::ControlRegistry,
    realtime::{
        AdmissionError, CommandChannelResponse, CommandQueue, RealtimeEnvelope,
        spawn_data_channel_command_session,
    },
};
use tokio::sync::{Notify, mpsc};
use webrtc::{
    data_channel::{DataChannel, DataChannelEvent, RTCDataChannelState},
    peer_connection::{
        PeerConnection, PeerConnectionBuilder, PeerConnectionEventHandler, RTCIceGatheringState,
        RTCPeerConnectionState,
    },
};

const LIMIT: Duration = Duration::from_secs(20);
const EVENT_CAPACITY: usize = 8;

struct Handler {
    gathered: Arc<Notify>,
    connected: Arc<Notify>,
    channels: mpsc::Sender<Arc<dyn DataChannel>>,
}

#[async_trait::async_trait]
impl PeerConnectionEventHandler for Handler {
    async fn on_ice_gathering_state_change(&self, state: RTCIceGatheringState) {
        if state == RTCIceGatheringState::Complete {
            self.gathered.notify_one();
        }
    }

    async fn on_connection_state_change(&self, state: RTCPeerConnectionState) {
        if state == RTCPeerConnectionState::Connected {
            self.connected.notify_one();
        }
    }

    async fn on_data_channel(&self, channel: Arc<dyn DataChannel>) {
        let _ = self.channels.try_send(channel);
    }
}

struct Peer {
    connection: Box<dyn PeerConnection>,
    gathered: Arc<Notify>,
    connected: Arc<Notify>,
}

async fn peer() -> (Peer, mpsc::Receiver<Arc<dyn DataChannel>>) {
    let gathered = Arc::new(Notify::new());
    let connected = Arc::new(Notify::new());
    let (channel_tx, channel_rx) = mpsc::channel(EVENT_CAPACITY);
    let handler = Arc::new(Handler {
        gathered: gathered.clone(),
        connected: connected.clone(),
        channels: channel_tx,
    });
    let connection = PeerConnectionBuilder::new()
        .with_handler(handler)
        .with_udp_addrs(vec!["127.0.0.1:0".to_owned()])
        .build()
        .await
        .expect("create loopback peer");
    (
        Peer {
            connection: Box::new(connection),
            gathered,
            connected,
        },
        channel_rx,
    )
}

async fn wait_for(notify: &Notify) {
    tokio::time::timeout(LIMIT, notify.notified())
        .await
        .expect("peer state transition timed out");
}

async fn connect(a: &Peer, b: &Peer) {
    let offer = a.connection.create_offer(None).await.unwrap();
    a.connection.set_local_description(offer).await.unwrap();
    wait_for(&a.gathered).await;
    b.connection
        .set_remote_description(a.connection.local_description().await.unwrap())
        .await
        .unwrap();
    let answer = b.connection.create_answer(None).await.unwrap();
    b.connection.set_local_description(answer).await.unwrap();
    wait_for(&b.gathered).await;
    a.connection
        .set_remote_description(b.connection.local_description().await.unwrap())
        .await
        .unwrap();
    wait_for(&a.connected).await;
    wait_for(&b.connected).await;
}

async fn next_response(responses: &mut mpsc::Receiver<Vec<u8>>) -> CommandChannelResponse {
    let wire = tokio::time::timeout(LIMIT, responses.recv())
        .await
        .expect("DataChannel response timed out")
        .expect("response reader closed");
    serde_json::from_slice(&wire).expect("valid response envelope")
}

fn command(epoch: u64, command_id: &str) -> RealtimeEnvelope<serde_json::Value> {
    RealtimeEnvelope {
        session_id: "session-e2e".into(),
        lease_epoch: epoch,
        observation_id: "observation-e2e".into(),
        command_id: command_id.into(),
        payload: serde_json::json!({"kind": "click", "x": 10, "y": 20}),
    }
}

#[tokio::test]
async fn loopback_ingress_is_bounded_epoch_fenced_and_bidirectional() {
    let (client, _client_channels) = peer().await;
    let (server, mut server_channels) = peer().await;
    let outgoing = client
        .connection
        .create_data_channel("computer-use", None)
        .await
        .unwrap();
    connect(&client, &server).await;
    let incoming = tokio::time::timeout(LIMIT, server_channels.recv())
        .await
        .unwrap()
        .expect("server received DataChannel");
    tokio::time::timeout(LIMIT, async {
        while outgoing.ready_state().await.unwrap() != RTCDataChannelState::Open {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("client DataChannel did not open");

    let (response_tx, mut response_rx) = mpsc::channel(EVENT_CAPACITY);
    let response_channel = outgoing.clone();
    let response_reader = tokio::spawn(async move {
        while let Some(event) = response_channel.poll().await {
            if let DataChannelEvent::OnMessage(message) = event
                && response_tx.try_send(message.data.to_vec()).is_err()
            {
                break;
            }
        }
    });

    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("agent-e2e").unwrap();
    let epoch = lease.lease_epoch;
    let (queue, receiver) = CommandQueue::bounded(controls, "session-e2e", 2, epoch);
    let queue = Arc::new(queue);
    let queue_for_close_check = Arc::clone(&queue);
    let executions = Arc::new(AtomicUsize::new(0));
    let callback_executions = executions.clone();
    let session = spawn_data_channel_command_session(incoming, queue, receiver, 256, move |_| {
        callback_executions.fetch_add(1, Ordering::SeqCst);
        Ok(())
    })
    .unwrap();

    outgoing.send_text("{").await.unwrap();
    assert_eq!(
        next_response(&mut response_rx).await,
        CommandChannelResponse::Rejected {
            command_id: None,
            reason: "malformed_envelope".into(),
        }
    );
    assert_eq!(executions.load(Ordering::SeqCst), 0);

    outgoing.send_text(&"x".repeat(257)).await.unwrap();
    assert_eq!(
        next_response(&mut response_rx).await,
        CommandChannelResponse::Rejected {
            command_id: None,
            reason: "message_too_large".into(),
        }
    );
    assert_eq!(executions.load(Ordering::SeqCst), 0);

    let stale = serde_json::to_string(&command(epoch - 1, "stale-command")).unwrap();
    outgoing.send_text(&stale).await.unwrap();
    assert_eq!(
        next_response(&mut response_rx).await,
        CommandChannelResponse::Rejected {
            command_id: Some("stale-command".into()),
            reason: "stale_lease_epoch".into(),
        }
    );
    assert_eq!(executions.load(Ordering::SeqCst), 0);

    let valid = serde_json::to_string(&command(epoch, "valid-command")).unwrap();
    outgoing.send_text(&valid).await.unwrap();
    assert_eq!(
        next_response(&mut response_rx).await,
        CommandChannelResponse::Accepted {
            command_id: "valid-command".into(),
        }
    );
    assert_eq!(
        next_response(&mut response_rx).await,
        CommandChannelResponse::Executed {
            command_id: "valid-command".into(),
        }
    );
    assert_eq!(executions.load(Ordering::SeqCst), 1);

    session.close().await;
    assert_eq!(
        queue_for_close_check.admit(command(epoch, "after-close")),
        Err(AdmissionError::QueueClosed)
    );
    outgoing.close().await.unwrap();
    response_reader.abort();
}
