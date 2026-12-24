#![cfg(feature = "realtime")]

use multicu_computer_use::realtime::{
    AdmissionError, CommandQueue, DispatchError, RealtimeEnvelope,
};

#[cfg(test)]
mod tests {
    use super::*;
    use multicu_computer_use::control::{ControlError, ControlRegistry};
    use std::sync::Arc;

    fn command(epoch: u64, id: &str) -> RealtimeEnvelope<&'static str> {
        RealtimeEnvelope {
            session_id: "session-a".into(),
            lease_epoch: epoch,
            observation_id: "observation-a".into(),
            command_id: id.into(),
            payload: "click",
        }
    }

    #[test]
    fn rejects_commands_from_an_old_lease_epoch() {
        let controls = Arc::new(ControlRegistry::default());
        let lease = controls.acquire("agent-a").unwrap();
        let (queue, receiver) = CommandQueue::bounded(controls, "session-a", 2, lease.lease_epoch);
        assert_eq!(
            queue.admit(command(lease.lease_epoch - 1, "stale")),
            Err(AdmissionError::StaleLeaseEpoch)
        );
        let mut foreign = command(lease.lease_epoch, "foreign");
        foreign.session_id = "session-b".into();
        assert_eq!(queue.admit(foreign), Err(AdmissionError::SessionMismatch));
        assert_eq!(receiver.try_execute_next(|_| ()), Err(DispatchError::Empty));
    }

    #[test]
    fn queue_limit_is_enforced_without_unbounded_buffering() {
        let controls = Arc::new(ControlRegistry::default());
        let lease = controls.acquire("agent-a").unwrap();
        let (queue, receiver) = CommandQueue::bounded(controls, "session-a", 1, lease.lease_epoch);
        queue.admit(command(lease.lease_epoch, "first")).unwrap();
        assert_eq!(
            queue.admit(command(lease.lease_epoch, "second")),
            Err(AdmissionError::QueueFull)
        );
        assert_eq!(
            receiver.try_execute_next(|command| command.command_id),
            Ok("first".into())
        );
    }

    #[test]
    fn shutdown_closes_session_command_admission() {
        let controls = Arc::new(ControlRegistry::default());
        let lease = controls.acquire("agent-a").unwrap();
        let (queue, receiver) = CommandQueue::bounded(controls, "session-a", 1, lease.lease_epoch);
        queue.shutdown();
        assert_eq!(
            queue.admit(command(lease.lease_epoch, "after-close")),
            Err(AdmissionError::QueueClosed)
        );
        assert_eq!(
            receiver.try_execute_next(|_| ()),
            Err(DispatchError::Closed)
        );
    }

    #[test]
    fn shutdown_fences_commands_that_were_already_queued() {
        let controls = Arc::new(ControlRegistry::default());
        let lease = controls.acquire("agent-a").unwrap();
        let (queue, receiver) = CommandQueue::bounded(controls, "session-a", 2, lease.lease_epoch);
        queue.admit(command(lease.lease_epoch, "queued")).unwrap();
        queue.shutdown();

        let mut submitted = false;
        assert_eq!(
            receiver.execute_next(|_| submitted = true),
            Err(DispatchError::Closed)
        );
        assert!(!submitted, "closed session must discard queued actions");
    }

    #[test]
    fn queued_command_is_rejected_at_commit_after_lease_replacement() {
        let controls = Arc::new(ControlRegistry::default());
        let lease = controls.acquire("agent-a").unwrap();
        let (queue, receiver) =
            CommandQueue::bounded(controls.clone(), "session-a", 2, lease.lease_epoch);
        queue
            .admit(command(lease.lease_epoch, "queued-before-release"))
            .unwrap();

        controls
            .release_with(&lease.lease_id, || Ok::<_, ControlError>(()))
            .unwrap();
        let replacement = controls.acquire("agent-b").unwrap();
        assert!(replacement.lease_epoch > lease.lease_epoch);

        assert_eq!(
            queue.admit(command(lease.lease_epoch, "after-release")),
            Err(AdmissionError::StaleLeaseEpoch)
        );

        let mut submitted = false;
        let mut rejection = None;
        assert_eq!(
            receiver.execute_next_with_rejection(
                |_| submitted = true,
                |command_id, error| rejection = Some((command_id, error)),
            ),
            Err(DispatchError::StaleLeaseEpoch)
        );
        assert_eq!(
            rejection,
            Some((
                "queued-before-release".into(),
                DispatchError::StaleLeaseEpoch
            ))
        );
        assert!(!submitted);
        let (replacement_queue, replacement_receiver) =
            CommandQueue::bounded(controls, "session-a", 1, replacement.lease_epoch);
        replacement_queue
            .admit(command(replacement.lease_epoch, "current"))
            .unwrap();
        assert_eq!(
            replacement_receiver.try_execute_next(|command| {
                submitted = true;
                command.command_id
            }),
            Ok("current".into())
        );
        assert!(submitted);
    }
}

#[cfg(test)]
mod loopback_tests {
    use super::RealtimeEnvelope;
    use std::{
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use rtc::{
        media::Sample,
        media_stream::MediaStreamTrack,
        peer_connection::configuration::media_engine::MediaEngine,
        rtp_transceiver::rtp_sender::{
            RTCRtpCodec, RTCRtpCodingParameters, RTCRtpEncodingParameters, RtpCodecKind,
        },
    };
    use tokio::sync::{Notify, mpsc};
    use webrtc::{
        data_channel::{DataChannel, DataChannelEvent},
        media_stream::{
            track_local::{TrackLocal, static_sample::TrackLocalStaticSample},
            track_remote::{TrackRemote, TrackRemoteEvent},
        },
        peer_connection::{
            PeerConnection, PeerConnectionBuilder, PeerConnectionEventHandler,
            RTCIceGatheringState, RTCPeerConnectionState,
        },
    };

    const LIMIT: Duration = Duration::from_secs(20);

    struct Handler {
        peer_label: &'static str,
        gathered: Arc<Notify>,
        connected: Arc<Notify>,
        tracks: mpsc::UnboundedSender<(&'static str, RtpCodecKind, usize)>,
        data_channels: mpsc::UnboundedSender<Arc<dyn DataChannel>>,
        data_messages: mpsc::UnboundedSender<Vec<u8>>,
        track_counts: Arc<[AtomicUsize; 2]>,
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
        async fn on_track(&self, track: Arc<dyn TrackRemote>) {
            let kind = track.kind().await;
            let index = if kind == RtpCodecKind::Audio { 0 } else { 1 };
            let counts = self.track_counts.clone();
            let tx = self.tracks.clone();
            let peer_label = self.peer_label;
            tokio::spawn(async move {
                while let Some(event) = track.poll().await {
                    if let TrackRemoteEvent::OnRtpPacket(_) = event {
                        let count = counts[index].fetch_add(1, Ordering::SeqCst) + 1;
                        let _ = tx.send((peer_label, kind, count));
                    }
                }
            });
        }
        async fn on_data_channel(&self, channel: Arc<dyn DataChannel>) {
            let _ = self.data_channels.send(channel.clone());
            let tx = self.data_messages.clone();
            tokio::spawn(async move {
                while let Some(event) = channel.poll().await {
                    if let DataChannelEvent::OnMessage(message) = event {
                        let _ = tx.send(message.data.to_vec());
                    }
                }
            });
        }
    }

    struct Peer {
        pc: Box<dyn PeerConnection>,
        gathered: Arc<Notify>,
        connected: Arc<Notify>,
        audio: Arc<TrackLocalStaticSample>,
        video: Arc<TrackLocalStaticSample>,
    }

    async fn peer(
        label: &'static str,
        events: &mut Events,
    ) -> Result<Peer, Box<dyn std::error::Error + Send + Sync>> {
        let mut engine = MediaEngine::default();
        engine.register_default_codecs()?;
        let gathered = Arc::new(Notify::new());
        let connected = Arc::new(Notify::new());
        let handler = Arc::new(Handler {
            peer_label: label,
            gathered: gathered.clone(),
            connected: connected.clone(),
            tracks: events.track_tx.clone(),
            data_channels: events.channel_tx.clone(),
            data_messages: events.message_tx.clone(),
            track_counts: Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]),
        });
        let pc = PeerConnectionBuilder::new()
            .with_media_engine(engine)
            .with_handler(handler.clone())
            .with_udp_addrs(vec!["127.0.0.1:0".to_owned()])
            .build()
            .await?;
        // Notify's permit is retained even before waiters subscribe.
        let audio = Arc::new(TrackLocalStaticSample::new(
            std::time::Instant::now(),
            MediaStreamTrack::new(
                format!("{label}-audio-stream"),
                format!("{label}-audio"),
                "audio".into(),
                RtpCodecKind::Audio,
                vec![RTCRtpEncodingParameters {
                    rtp_coding_parameters: RTCRtpCodingParameters {
                        ssrc: Some(if label == "a" { 1111 } else { 2111 }),
                        ..Default::default()
                    },
                    codec: RTCRtpCodec {
                        mime_type: "audio/opus".into(),
                        clock_rate: 48_000,
                        channels: 2,
                        ..Default::default()
                    },
                    ..Default::default()
                }],
            ),
        )?);
        let video = Arc::new(TrackLocalStaticSample::new(
            std::time::Instant::now(),
            MediaStreamTrack::new(
                format!("{label}-video-stream"),
                format!("{label}-video"),
                "video".into(),
                RtpCodecKind::Video,
                vec![RTCRtpEncodingParameters {
                    rtp_coding_parameters: RTCRtpCodingParameters {
                        ssrc: Some(if label == "a" { 1112 } else { 2112 }),
                        ..Default::default()
                    },
                    codec: RTCRtpCodec {
                        mime_type: "video/VP8".into(),
                        clock_rate: 90_000,
                        ..Default::default()
                    },
                    ..Default::default()
                }],
            ),
        )?);
        pc.add_track(audio.clone() as Arc<dyn TrackLocal>).await?;
        pc.add_track(video.clone() as Arc<dyn TrackLocal>).await?;
        Ok(Peer {
            pc: Box::new(pc),
            gathered,
            connected,
            audio,
            video,
        })
    }

    struct Events {
        track_tx: mpsc::UnboundedSender<(&'static str, RtpCodecKind, usize)>,
        track_rx: mpsc::UnboundedReceiver<(&'static str, RtpCodecKind, usize)>,
        channel_tx: mpsc::UnboundedSender<Arc<dyn DataChannel>>,
        channel_rx: mpsc::UnboundedReceiver<Arc<dyn DataChannel>>,
        message_tx: mpsc::UnboundedSender<Vec<u8>>,
        message_rx: mpsc::UnboundedReceiver<Vec<u8>>,
    }

    impl Events {
        fn new() -> Self {
            let (track_tx, track_rx) = mpsc::unbounded_channel();
            let (channel_tx, channel_rx) = mpsc::unbounded_channel();
            let (message_tx, message_rx) = mpsc::unbounded_channel();
            Self {
                track_tx,
                track_rx,
                channel_tx,
                channel_rx,
                message_tx,
                message_rx,
            }
        }
    }

    async fn wait_gathered(peer: &Peer) {
        tokio::time::timeout(LIMIT, peer.gathered.notified())
            .await
            .expect("ICE gathering timed out");
    }
    async fn wait_connected(peer: &Peer) {
        tokio::time::timeout(LIMIT, peer.connected.notified())
            .await
            .expect("ICE connect timed out");
    }

    #[tokio::test]
    async fn loopback_carries_bidirectional_audio_video_and_data_channel() {
        let mut a_events = Events::new();
        let mut b_events = Events::new();
        let a = peer("a", &mut a_events).await.unwrap();
        let b = peer("b", &mut b_events).await.unwrap();
        let dc =
            a.pc.create_data_channel("computer-use", None)
                .await
                .unwrap();
        let a_message_tx = a_events.message_tx.clone();
        let receive_dc = dc.clone();
        let a_message_task = tokio::spawn(async move {
            while let Some(event) = receive_dc.poll().await {
                if let DataChannelEvent::OnMessage(message) = event {
                    let _ = a_message_tx.send(message.data.to_vec());
                }
            }
        });
        let offer = a.pc.create_offer(None).await.unwrap();
        a.pc.set_local_description(offer).await.unwrap();
        wait_gathered(&a).await;
        b.pc.set_remote_description(a.pc.local_description().await.unwrap())
            .await
            .unwrap();
        let answer = b.pc.create_answer(None).await.unwrap();
        b.pc.set_local_description(answer).await.unwrap();
        wait_gathered(&b).await;
        a.pc.set_remote_description(b.pc.local_description().await.unwrap())
            .await
            .unwrap();
        wait_connected(&a).await;
        wait_connected(&b).await;

        let received_dc = tokio::time::timeout(LIMIT, b_events.channel_rx.recv())
            .await
            .unwrap()
            .unwrap();
        tokio::time::timeout(LIMIT, async {
            loop {
                if dc.ready_state().await.unwrap()
                    == webrtc::data_channel::RTCDataChannelState::Open
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let envelope = RealtimeEnvelope {
            session_id: "session-a".into(),
            lease_epoch: 3,
            observation_id: "observation-1".into(),
            command_id: "command-1".into(),
            payload: "click",
        };
        let wire = serde_json::to_string(&envelope).unwrap();
        dc.send_text(&wire).await.unwrap();
        let dc_message = tokio::time::timeout(LIMIT, b_events.message_rx.recv())
            .await
            .unwrap()
            .unwrap();
        let decoded: RealtimeEnvelope<&str> = serde_json::from_slice(&dc_message).unwrap();
        assert_eq!(decoded, envelope);
        received_dc.send_text("ack:command-1").await.unwrap();
        let ack = tokio::time::timeout(LIMIT, a_events.message_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ack, b"ack:command-1");

        // Small deterministic samples prove the transport path only; they are test payloads,
        // not a desktop capture pipeline or a complete media encoder.
        let opus = Sample {
            data: bytes::Bytes::from_static(&[0xf8, 0xff, 0xfe]),
            duration: Duration::from_millis(20),
            ..Sample::new(std::time::Instant::now())
        };
        let vp8 = Sample {
            data: bytes::Bytes::from_static(&[0x10, 0x00, 0x00]),
            duration: Duration::from_millis(33),
            ..Sample::new(std::time::Instant::now())
        };
        for peer in [&a, &b] {
            let audio_ssrc = peer
                .audio
                .track()
                .await
                .ssrcs()
                .next()
                .expect("audio sender must have a bound SSRC");
            let video_ssrc = peer
                .video
                .track()
                .await
                .ssrcs()
                .next()
                .expect("video sender must have a bound SSRC");
            peer.audio
                .write_sample(audio_ssrc, 111, &opus, &[])
                .await
                .unwrap();
            peer.video
                .write_sample(video_ssrc, 96, &vp8, &[])
                .await
                .unwrap();
        }
        let mut received = [0usize; 4];
        tokio::time::timeout(LIMIT, async {
            while received.contains(&0) {
                let (receiver, kind, count) = tokio::select! {
                    event = a_events.track_rx.recv() => event.expect("offerer track stream closed"),
                    event = b_events.track_rx.recv() => event.expect("answerer track stream closed"),
                };
                let _observed_packet_count = count;
                let index = match (receiver, kind) {
                    ("a", RtpCodecKind::Audio) => 0,
                    ("a", RtpCodecKind::Video) => 1,
                    ("b", RtpCodecKind::Audio) => 2,
                    ("b", RtpCodecKind::Video) => 3,
                    _ => continue,
                };
                received[index] += 1;
            }
        }).await.expect("audio/video RTP did not arrive");
        assert!(
            received.iter().all(|count| *count > 0),
            "audio and video RTP must arrive on both peers"
        );
        a.pc.close().await.unwrap();
        b.pc.close().await.unwrap();
        a_message_task.abort();
    }
}
