#![cfg(all(feature = "realtime", feature = "media-codecs"))]

use std::{sync::Arc, time::Duration};

use openh264::{
    decoder::Decoder as H264Decoder,
    encoder::Encoder as H264Encoder,
    formats::{RgbSliceU8, YUVBuffer, YUVSource},
};
use opura::{
    celt::{FrameSize, input::InputRate},
    decoder::OpusDecoder,
    encoder::{EncodeOptions, OpusEncoder},
    silk::{decoder::PcmChannels, resampler::OutputRate},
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
    media_stream::{
        track_local::{TrackLocal, static_sample::TrackLocalStaticSample},
        track_remote::{TrackRemote, TrackRemoteEvent},
    },
    peer_connection::{
        PeerConnection, PeerConnectionBuilder, PeerConnectionEventHandler, RTCIceGatheringState,
        RTCPeerConnectionState,
    },
};

const TIMEOUT: Duration = Duration::from_secs(20);

struct Handler {
    gathered: Arc<Notify>,
    connected: Arc<Notify>,
    packets: mpsc::Sender<RtpPacket>,
}

struct RtpPacket {
    kind: RtpCodecKind,
    timestamp: u32,
    sequence: u16,
    marker: bool,
    payload: Vec<u8>,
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
        let packets = self.packets.clone();
        let kind = track.kind().await;
        tokio::spawn(async move {
            while let Some(event) = track.poll().await {
                if let TrackRemoteEvent::OnRtpPacket(packet) = event
                    && packets
                        .send(RtpPacket {
                            kind,
                            timestamp: packet.header.timestamp,
                            sequence: packet.header.sequence_number,
                            marker: packet.header.marker,
                            payload: packet.payload.to_vec(),
                        })
                        .await
                        .is_err()
                {
                    break;
                }
            }
        });
    }
}

struct Peer {
    connection: Arc<dyn PeerConnection>,
    gathered: Arc<Notify>,
    connected: Arc<Notify>,
    track: Arc<TrackLocalStaticSample>,
    video_track: Arc<TrackLocalStaticSample>,
}

struct ConnectionCloseGuard(Option<Arc<dyn PeerConnection>>);

impl Drop for ConnectionCloseGuard {
    fn drop(&mut self) {
        if let Some(connection) = self.0.take()
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            runtime.spawn(async move {
                let _ = connection.close().await;
            });
        }
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        ConnectionCloseGuard(Some(Arc::clone(&self.connection)));
    }
}

async fn make_peer(
    label: &'static str,
    packets: mpsc::Sender<RtpPacket>,
) -> Result<Peer, Box<dyn std::error::Error + Send + Sync>> {
    let mut engine = MediaEngine::default();
    engine.register_default_codecs()?;
    let gathered = Arc::new(Notify::new());
    let connected = Arc::new(Notify::new());
    let handler = Arc::new(Handler {
        gathered: gathered.clone(),
        connected: connected.clone(),
        packets,
    });
    let connection: Arc<dyn PeerConnection> = Arc::new(
        PeerConnectionBuilder::new()
            .with_media_engine(engine)
            .with_handler(handler)
            .with_udp_addrs(vec!["127.0.0.1:0".to_owned()])
            .build()
            .await?,
    );
    let mut close_on_error = ConnectionCloseGuard(Some(Arc::clone(&connection)));
    let track = Arc::new(TrackLocalStaticSample::new(
        std::time::Instant::now(),
        MediaStreamTrack::new(
            format!("{label}-audio-stream"),
            format!("{label}-audio"),
            "audio".into(),
            RtpCodecKind::Audio,
            vec![RTCRtpEncodingParameters {
                rtp_coding_parameters: RTCRtpCodingParameters {
                    ssrc: Some(if label == "a" { 3101 } else { 3201 }),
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
    let video_track = Arc::new(TrackLocalStaticSample::new(
        std::time::Instant::now(),
        MediaStreamTrack::new(
            format!("{label}-video-stream"),
            format!("{label}-video"),
            "video".into(),
            RtpCodecKind::Video,
            vec![RTCRtpEncodingParameters {
                rtp_coding_parameters: RTCRtpCodingParameters {
                    ssrc: Some(if label == "a" { 3102 } else { 3202 }),
                    ..Default::default()
                },
                codec: RTCRtpCodec {
                    mime_type: "video/H264".into(),
                    clock_rate: 90_000,
                    ..Default::default()
                },
                ..Default::default()
            }],
        ),
    )?);
    connection
        .add_track(track.clone() as Arc<dyn TrackLocal>)
        .await?;
    connection
        .add_track(video_track.clone() as Arc<dyn TrackLocal>)
        .await?;
    let peer = Peer {
        connection,
        gathered,
        connected,
        track,
        video_track,
    };
    close_on_error.0.take();
    Ok(peer)
}

async fn connect(a: &Peer, b: &Peer) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let offer = a.connection.create_offer(None).await?;
    a.connection.set_local_description(offer).await?;
    tokio::time::timeout(TIMEOUT, a.gathered.notified()).await?;
    b.connection
        .set_remote_description(
            a.connection
                .local_description()
                .await
                .ok_or("offerer has no local description")?,
        )
        .await?;
    let answer = b.connection.create_answer(None).await?;
    b.connection.set_local_description(answer).await?;
    tokio::time::timeout(TIMEOUT, b.gathered.notified()).await?;
    a.connection
        .set_remote_description(
            b.connection
                .local_description()
                .await
                .ok_or("answerer has no local description")?,
        )
        .await?;
    tokio::time::timeout(TIMEOUT, a.connected.notified()).await?;
    tokio::time::timeout(TIMEOUT, b.connected.notified()).await?;
    Ok(())
}

fn encode_tone(frequency_hz: f32) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
    let mut encoder = OpusEncoder::new(InputRate::Khz48, 2)?;
    let pcm: Vec<i16> = (0..1920)
        .map(|sample| {
            let frame = sample / 2;
            let phase = std::f32::consts::TAU * frequency_hz * frame as f32 / 48_000.0;
            (phase.sin() * 12_000.0) as i16
        })
        .collect();
    Ok(encoder
        .encode(FrameSize::Ms20, &pcm, 320, EncodeOptions::default())?
        .as_bytes()
        .to_vec())
}

fn decode_pcm(packet: &[u8]) -> Result<Vec<i16>, Box<dyn std::error::Error + Send + Sync>> {
    assert!(!packet.is_empty());
    let mut decoder = OpusDecoder::new(OutputRate::Khz48, PcmChannels::Stereo)?;
    let mut pcm = vec![0i16; 48_000 * 2 / 10];
    let decoded = decoder.decode_into(packet, &mut pcm)?;
    assert!(
        decoded >= 960 * 2,
        "expected at least 20 ms stereo PCM, got {decoded} samples"
    );
    pcm.truncate(decoded);
    assert!(pcm.iter().any(|sample| sample.unsigned_abs() > 100));
    Ok(pcm)
}

fn estimate_tone_hz(pcm: &[i16]) -> f32 {
    let mono: Vec<i16> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|frame| ((i32::from(frame[0]) + i32::from(frame[1])) / 2) as i16)
        .collect();
    let crossings = mono
        .windows(2)
        .filter(|pair| pair[0] <= 0 && pair[1] > 0)
        .count();
    crossings as f32 * 50.0
}

fn encode_h264(variant: u8) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
    const WIDTH: usize = 320;
    const HEIGHT: usize = 240;
    let mut rgb = Vec::with_capacity(WIDTH * HEIGHT * 3);
    let mut noise = u32::from(variant).wrapping_add(1);
    for _ in 0..(WIDTH * HEIGHT) {
        noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let texture = (noise >> 24) as u8 / 3;
        if variant < 40 {
            rgb.extend_from_slice(&[190 + texture / 5, texture, texture]);
        } else {
            rgb.extend_from_slice(&[texture, 190 + texture / 5, texture]);
        }
    }
    let source = RgbSliceU8::new(&rgb, (WIDTH, HEIGHT));
    let yuv = YUVBuffer::from_rgb8_source(source);
    let mut encoder = H264Encoder::new()?;
    Ok(encoder.encode(&yuv)?.to_vec())
}

fn depacketize_h264(payloads: &[Vec<u8>]) -> Result<Vec<u8>, &'static str> {
    let mut annex_b = Vec::new();
    let mut fragment: Option<Vec<u8>> = None;
    for payload in payloads {
        let Some(&indicator) = payload.first() else {
            return Err("empty H264 RTP payload");
        };
        match indicator & 0x1f {
            1..=23 => {
                if fragment.is_some() {
                    return Err("single NAL during unfinished FU-A");
                }
                annex_b.extend_from_slice(&[0, 0, 0, 1]);
                annex_b.extend_from_slice(payload);
            }
            24 => {
                if fragment.is_some() {
                    return Err("STAP-A during unfinished FU-A");
                }
                let mut cursor = 1;
                while cursor < payload.len() {
                    if payload.len() - cursor < 2 {
                        return Err("truncated STAP-A length");
                    }
                    let length =
                        usize::from(u16::from_be_bytes([payload[cursor], payload[cursor + 1]]));
                    cursor += 2;
                    if length == 0 || length > payload.len() - cursor {
                        return Err("invalid STAP-A NAL length");
                    }
                    annex_b.extend_from_slice(&[0, 0, 0, 1]);
                    annex_b.extend_from_slice(&payload[cursor..cursor + length]);
                    cursor += length;
                }
            }
            28 => {
                if payload.len() < 3 {
                    return Err("truncated FU-A payload");
                }
                let fu_header = payload[1];
                let start = fu_header & 0x80 != 0;
                let end = fu_header & 0x40 != 0;
                let reserved = fu_header & 0x20 != 0;
                let nal_type = fu_header & 0x1f;
                if reserved || !(1..=23).contains(&nal_type) || (start && end) {
                    return Err("invalid FU-A header bits");
                }
                let nal_header = (indicator & 0xe0) | (fu_header & 0x1f);
                if start {
                    if fragment.is_some() {
                        return Err("nested FU-A start");
                    }
                    let mut nal = vec![0, 0, 0, 1, nal_header];
                    nal.extend_from_slice(&payload[2..]);
                    fragment = Some(nal);
                } else {
                    let nal = fragment.as_mut().ok_or("FU-A continuation without start")?;
                    if nal.get(4).copied() != Some(nal_header) {
                        return Err("FU-A NAL header changed mid-fragment");
                    }
                    nal.extend_from_slice(&payload[2..]);
                }
                if end {
                    annex_b.extend_from_slice(&fragment.take().ok_or("FU-A end without start")?);
                }
            }
            _ => return Err("unsupported H264 RTP packetization type"),
        }
    }
    if fragment.is_some() {
        return Err("unfinished FU-A at end of access unit");
    }
    if annex_b.is_empty() {
        return Err("H264 access unit contains no NAL units");
    }
    Ok(annex_b)
}

#[test]
fn h264_depacketizer_handles_single_aggregation_and_fragmentation() {
    assert_eq!(
        depacketize_h264(&[vec![0x65, 1, 2]]).unwrap(),
        [0, 0, 0, 1, 0x65, 1, 2]
    );
    assert_eq!(
        depacketize_h264(&[vec![0x78, 0, 2, 0x67, 9]]).unwrap(),
        [0, 0, 0, 1, 0x67, 9]
    );
    assert_eq!(
        depacketize_h264(&[vec![0x7c, 0x85, 1], vec![0x7c, 0x45, 2]]).unwrap(),
        [0, 0, 0, 1, 0x65, 1, 2]
    );
    assert!(depacketize_h264(&[vec![0x78, 0, 8, 1]]).is_err());
    assert!(depacketize_h264(&[vec![0x7c, 0x05, 1]]).is_err());
    assert!(depacketize_h264(&[vec![0x7c, 0x85, 1]]).is_err());
    assert!(depacketize_h264(&[vec![0x7c, 0xc5, 1]]).is_err());
    assert!(depacketize_h264(&[vec![0x7c, 0xa5, 1]]).is_err());
    assert!(depacketize_h264(&[vec![0x7c, 0x25, 1]]).is_err());
}

#[tokio::test]
async fn opus_frames_cross_bidirectional_webrtc_rtp_and_decode()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (a_packet_tx, mut a_packet_rx) = mpsc::channel(32);
    let (b_packet_tx, mut b_packet_rx) = mpsc::channel(32);
    let a = make_peer("a", a_packet_tx).await?;
    let b = make_peer("b", b_packet_tx).await?;
    let result: Result<(), Box<dyn std::error::Error + Send + Sync>> = async {
    connect(&a, &b).await?;

    for (peer, frequency, variant) in [(&a, 440.0, 10), (&b, 880.0, 60)] {
        let ssrc = peer.track.track().await.ssrcs().next().expect("bound SSRC");
        let packet = encode_tone(frequency)?;
        peer.track
            .write_sample(
                ssrc,
                111,
                &Sample {
                    data: bytes::Bytes::from(packet),
                    duration: Duration::from_millis(20),
                    ..Sample::new(std::time::Instant::now())
                },
                &[],
            )
            .await?;
        let video_ssrc = peer
            .video_track
            .track()
            .await
            .ssrcs()
            .next()
            .expect("bound video SSRC");
        peer.video_track
            .write_sample(
                video_ssrc,
                102,
                &Sample {
                    data: bytes::Bytes::from(encode_h264(variant)?),
                    duration: Duration::from_millis(33),
                    ..Sample::new(std::time::Instant::now())
                },
                &[],
            )
            .await?;
    }

    let mut a_audio = None;
    let mut b_audio = None;
    let mut a_video = Vec::new();
    let mut b_video = Vec::new();
    let (mut a_video_done, mut b_video_done) = (false, false);
    tokio::time::timeout(TIMEOUT, async {
        while a_audio.is_none() || b_audio.is_none() || !a_video_done || !b_video_done {
            tokio::select! {
                packet = a_packet_rx.recv() => {
                    let packet = packet.expect("A RTP receiver remains open");
                    if packet.kind == RtpCodecKind::Audio { a_audio.get_or_insert(packet.payload); }
                    else if !a_video_done { a_video.push(packet); a_video_done = a_video.last().is_some_and(|p| p.marker); }
                }
                packet = b_packet_rx.recv() => {
                    let packet = packet.expect("B RTP receiver remains open");
                    if packet.kind == RtpCodecKind::Audio { b_audio.get_or_insert(packet.payload); }
                    else if !b_video_done { b_video.push(packet); b_video_done = b_video.last().is_some_and(|p| p.marker); }
                }
            }
        }
    }).await.expect("both peers receive Opus and H264 RTP");
    let from_b = decode_pcm(a_audio.as_deref().expect("A receives B Opus"))?;
    let from_a = decode_pcm(b_audio.as_deref().expect("B receives A Opus"))?;
    let a_hz = estimate_tone_hz(&from_a);
    let b_hz = estimate_tone_hz(&from_b);
    assert!((a_hz - 440.0).abs() < 100.0, "A tone estimate {a_hz} Hz");
    assert!((b_hz - 880.0).abs() < 160.0, "B tone estimate {b_hz} Hz");
    let mut decoded_luma_means = Vec::new();
    for packets in [&a_video, &b_video] {
        assert!(!packets.is_empty());
        assert!(
            packets.last().is_some_and(|p| p.marker),
            "access unit ends with RTP marker"
        );
        let timestamp = packets[0].timestamp;
        assert!(
            packets.iter().all(|p| p.timestamp == timestamp),
            "one timestamp per access unit"
        );
        assert!(
            packets
                .windows(2)
                .all(|w| w[1].sequence == w[0].sequence.wrapping_add(1)),
            "contiguous RTP sequence numbers"
        );
        let payloads: Vec<_> = packets.iter().map(|p| p.payload.clone()).collect();
        let annex_b = depacketize_h264(&payloads).expect("valid H264 RTP access unit");
        let mut decoder = H264Decoder::new()?;
        let frame = decoder
            .decode(&annex_b)?
            .expect("H264 decoder outputs a frame");
        assert_eq!(frame.dimensions(), (320, 240));
        assert!(packets.len() > 1, "textured video frame is RTP fragmented");
        assert!(
            packets.iter().any(|packet| packet.payload.first().is_some_and(|b| b & 0x1f == 28)),
            "video stream exercises H.264 FU-A packets"
        );
        decoded_luma_means.push(
            frame.y().iter().map(|luma| u64::from(*luma)).sum::<u64>() as f64
                / frame.y().len() as f64,
        );
    }
    assert!(decoded_luma_means[0] > 110.0, "A receives B's green frame: {decoded_luma_means:?}");
    assert!(decoded_luma_means[1] < 110.0, "B receives A's red frame: {decoded_luma_means:?}");
    Ok(())
    }.await;
    let close_a = a.connection.close().await;
    let close_b = b.connection.close().await;
    result?;
    close_a?;
    close_b?;
    Ok(())
}

#[tokio::test]
async fn latest_frame_mailbox_sender_crosses_webrtc_and_decodes()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use multicu_computer_use::{
        backend::Frame,
        media::{LatestFrameMailbox, realtime_video::RealtimeVideoSender},
    };
    use tokio_util::sync::CancellationToken;

    let (a_packet_tx, _a_packet_rx) = mpsc::channel(32);
    let (b_packet_tx, mut b_packet_rx) = mpsc::channel(32);
    let a = make_peer("a", a_packet_tx).await?;
    let b = make_peer("b", b_packet_tx).await?;
    let result: Result<(), Box<dyn std::error::Error + Send + Sync>> = async {
        connect(&a, &b).await?;
        let mailbox = Arc::new(LatestFrameMailbox::new(320 * 240));
        let captured_at = std::time::Instant::now();
        let mut bgra = Vec::with_capacity(320 * 240 * 4);
        for _ in 0..(320 * 240) {
            bgra.extend_from_slice(&[20, 20, 200, 255]);
        }
        mailbox
            .publish(
                Frame {
                    width: 320,
                    height: 240,
                    bgra,
                },
                captured_at,
            )
            .map_err(|error| format!("publish test frame: {error:?}"))?;
        let ssrc = a
            .video_track
            .track()
            .await
            .ssrcs()
            .next()
            .expect("bound H264 track SSRC");
        let sender = RealtimeVideoSender::new(
            Arc::clone(&mailbox),
            Arc::clone(&a.video_track),
            ssrc,
            102,
            320 * 240,
            Duration::from_millis(33),
            Duration::from_secs(2),
        )?;
        let cancellation = CancellationToken::new();
        let sender_cancel = cancellation.clone();
        let mut sender_task = tokio::spawn(sender.run(sender_cancel));

        let mut packets = Vec::new();
        tokio::time::timeout(TIMEOUT, async {
            loop {
                let packet = tokio::select! {
                    joined = &mut sender_task => panic!("video sender stopped before RTP arrived: {joined:?}"),
                    packet = b_packet_rx.recv() => packet.expect("RTP packet receiver remains open"),
                };
                if packet.kind != RtpCodecKind::Video {
                    continue;
                }
                let marker = packet.marker;
                packets.push(packet);
                if marker {
                    break;
                }
            }
        })
        .await
        .expect("mailbox frame reaches the remote RTP receiver");

        assert!(packets.len() > 1, "textured frame is fragmented into RTP");
        assert!(
            packets
                .windows(2)
                .all(|pair| pair[1].sequence == pair[0].sequence.wrapping_add(1))
        );
        let timestamp = packets[0].timestamp;
        assert!(packets.iter().all(|packet| packet.timestamp == timestamp));
        assert!(packets.last().is_some_and(|packet| packet.marker));
        let payloads: Vec<_> = packets.into_iter().map(|packet| packet.payload).collect();
        let annex_b = depacketize_h264(&payloads).expect("valid sender H264 access unit");
        let mut decoder = H264Decoder::new()?;
        let decoded = decoder
            .decode(&annex_b)?
            .expect("remote decoder produces a frame");
        assert_eq!(decoded.dimensions(), (320, 240));
        let mean_luma = decoded
            .y()
            .iter()
            .map(|value| u64::from(*value))
            .sum::<u64>() as f64
            / decoded.y().len() as f64;
        assert!(
            mean_luma < 110.0,
            "red BGRA source decoded as luma {mean_luma}"
        );

        cancellation.cancel();
        tokio::time::timeout(TIMEOUT, sender_task)
            .await
            .expect("sender cancellation completes")??;
        Ok(())
    }
    .await;
    let close_a = a.connection.close().await;
    let close_b = b.connection.close().await;
    result?;
    close_a?;
    close_b?;
    Ok(())
}

#[tokio::test]
async fn pcm_queues_cross_bidirectional_production_audio_senders_and_decode()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use multicu_computer_use::media::{
        audio::{AudioQueue, PcmBlock},
        realtime_audio::{OpusPlaybackReceiver, RealtimeAudioSender},
    };
    use tokio_util::sync::CancellationToken;

    let (a_packet_tx, mut a_packets) = mpsc::channel(32);
    let (b_packet_tx, mut b_packets) = mpsc::channel(32);
    let a = make_peer("a", a_packet_tx).await?;
    let b = make_peer("b", b_packet_tx).await?;
    connect(&a, &b).await?;
    let a_input = Arc::new(AudioQueue::new(4)?);
    let b_input = Arc::new(AudioQueue::new(4)?);
    let a_output = Arc::new(AudioQueue::new(32)?);
    let b_output = Arc::new(AudioQueue::new(32)?);
    let mut a_receiver = OpusPlaybackReceiver::new(Arc::clone(&a_output))?;
    let mut b_receiver = OpusPlaybackReceiver::new(Arc::clone(&b_output))?;
    let cancel = CancellationToken::new();
    let a_sender = RealtimeAudioSender::new(
        Arc::clone(&a_input),
        Arc::clone(&a.track),
        3101,
        111,
        Duration::from_secs(2),
    )?;
    let b_sender = RealtimeAudioSender::new(
        Arc::clone(&b_input),
        Arc::clone(&b.track),
        3201,
        111,
        Duration::from_secs(2),
    )?;
    let a_task = tokio::spawn(a_sender.run(cancel.clone()));
    let b_task = tokio::spawn(b_sender.run(cancel.clone()));
    let result: Result<(), Box<dyn std::error::Error + Send + Sync>> = async {
        for period in 0..12 {
            for (queue, frequency) in [(&a_input, 440.0f64), (&b_input, 880.0)] {
                let samples = (0..960)
                    .map(|sample| {
                        let frame = period * 480 + sample / 2;
                        let phase = frame as f64 * std::f64::consts::TAU * frequency / 48_000.0;
                        (phase.sin() * 12_000.0) as i16
                    })
                    .collect();
                queue.push(PcmBlock::new(samples, std::time::Instant::now(), false)?)?;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let mut counts = [0, 0];
        let mut last_rtp: [Option<(u16, u32)>; 2] = [None, None];
        tokio::time::timeout(TIMEOUT, async {
            while counts.iter().any(|count| *count < 10) {
                let (direction, packet) = tokio::select! {
                    packet = a_packets.recv() => (0, packet.ok_or("audio RTP channel a closed")?),
                    packet = b_packets.recv() => (1, packet.ok_or("audio RTP channel b closed")?),
                };
                if packet.kind != RtpCodecKind::Audio {
                    continue;
                }
                if let Some((sequence, timestamp)) = last_rtp[direction] {
                    assert_eq!(packet.sequence, sequence.wrapping_add(1));
                    assert_eq!(packet.timestamp, timestamp.wrapping_add(480));
                }
                last_rtp[direction] = Some((packet.sequence, packet.timestamp));
                let receiver = if direction == 0 {
                    &mut a_receiver
                } else {
                    &mut b_receiver
                };
                assert!(receiver.push_rtp(
                    packet.sequence,
                    &packet.payload,
                    std::time::Instant::now()
                )?);
                counts[direction] += 1;
            }
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        })
        .await??;
        for (queue, expected_hz, other_hz) in
            [(&a_output, 880.0f64, 440.0f64), (&b_output, 440.0, 880.0)]
        {
            let mut pcm = Vec::new();
            while let Some(block) = queue.pop(Duration::ZERO) {
                assert_eq!(block.frames(), 480);
                pcm.extend_from_slice(block.samples());
            }
            assert!(pcm.len() >= 10 * 960);
            let power = |hz: f64| {
                let (mut real, mut imaginary) = (0.0, 0.0);
                for (frame, sample) in pcm.iter().step_by(2).enumerate() {
                    let angle = frame as f64 * std::f64::consts::TAU * hz / 48_000.0;
                    real += f64::from(*sample) * angle.cos();
                    imaginary += f64::from(*sample) * angle.sin();
                }
                real * real + imaginary * imaginary
            };
            assert!(
                power(expected_hz) > 20.0 * power(other_hz),
                "wrong audio direction or tone"
            );
        }
        Ok(())
    }
    .await;
    cancel.cancel();
    tokio::time::timeout(TIMEOUT, a_task).await???;
    tokio::time::timeout(TIMEOUT, b_task).await???;
    a.connection.close().await?;
    b.connection.close().await?;
    result
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "paced local WebRTC sender benchmark; run explicitly in release mode"]
async fn paced_opus_sender_benchmark_to_local_rtp_sink()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use multicu_computer_use::media::{
        audio::{AudioQueue, PcmBlock},
        realtime_audio::{RealtimeAudioSender, RealtimeAudioSenderMetrics},
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio_util::sync::CancellationToken;

    const WARMUP_FRAMES: u32 = 100;
    const FRAME_PERIOD: Duration = Duration::from_millis(10);
    const MAXIMUM_AGE: Duration = Duration::from_millis(50);

    let frames = std::env::var("PERF_SENDER_FRAMES")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(1_000);
    assert!(frames >= 1_000, "PERF_SENDER_FRAMES must be at least 1000");

    let (a_packet_tx, _a_packet_rx) = mpsc::channel(32);
    let (b_packet_tx, mut b_packet_rx) = mpsc::channel(64);
    let a = make_peer("a", a_packet_tx).await?;
    let b = make_peer("b", b_packet_tx).await?;
    connect(&a, &b).await?;

    let received_packets = Arc::new(AtomicUsize::new(0));
    let received_packets_task = Arc::clone(&received_packets);
    let sink_cancel = CancellationToken::new();
    let sink_cancel_task = sink_cancel.clone();
    let sink_task = tokio::spawn(async move {
        let mut sequence_timestamps = Vec::new();
        loop {
            tokio::select! {
                _ = sink_cancel_task.cancelled() => break,
                packet = b_packet_rx.recv() => {
                    let Some(packet) = packet else { break };
                    if packet.kind == RtpCodecKind::Audio {
                        sequence_timestamps.push((packet.sequence, packet.timestamp));
                        received_packets_task.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        sequence_timestamps
    });

    let queue = Arc::new(AudioQueue::new(8)?);
    let ssrc = a
        .track
        .track()
        .await
        .ssrcs()
        .next()
        .expect("bound Opus SSRC");
    let metrics = RealtimeAudioSenderMetrics::default();
    let sender = RealtimeAudioSender::new(
        Arc::clone(&queue),
        Arc::clone(&a.track),
        ssrc,
        111,
        MAXIMUM_AGE,
    )?
    .with_metrics(metrics.clone());
    let cancellation = CancellationToken::new();
    let sender_task = tokio::spawn(sender.run(cancellation.clone()));

    let samples: Vec<i16> = (0..960)
        .map(|index| {
            let frame = index / 2;
            ((frame as f32 * std::f32::consts::TAU * 440.0 / 48_000.0).sin() * 8_000.0) as i16
        })
        .collect();
    let first_deadline = tokio::time::Instant::now() + FRAME_PERIOD;
    for index in 0..WARMUP_FRAMES {
        let deadline = first_deadline + FRAME_PERIOD * index;
        tokio::time::sleep_until(deadline).await;
        queue.push(PcmBlock::new(
            samples.clone(),
            std::time::Instant::now(),
            false,
        )?)?;
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        while received_packets.load(Ordering::Relaxed) < WARMUP_FRAMES as usize {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("warmup audio reaches the local RTP sink");

    let baseline = metrics.snapshot();
    let baseline_writes = metrics.writes_count();
    let baseline_stale = metrics.drop_counts();
    let baseline_overflow = queue.dropped_blocks();
    let baseline_received = received_packets.load(Ordering::Relaxed);
    let mut producer_lateness_ns = Vec::with_capacity(frames as usize);
    let measurement_start = std::time::Instant::now();
    let measurement_first_deadline = tokio::time::Instant::now() + FRAME_PERIOD;
    for index in 0..frames {
        let deadline = measurement_first_deadline + FRAME_PERIOD * index;
        tokio::time::sleep_until(deadline).await;
        producer_lateness_ns.push(
            tokio::time::Instant::now()
                .saturating_duration_since(deadline)
                .as_nanos()
                .min(u64::MAX as u128) as u64,
        );
        queue.push(PcmBlock::new(
            samples.clone(),
            std::time::Instant::now(),
            false,
        )?)?;
    }
    let producer_finished = std::time::Instant::now();

    let measured_queue_drops = || queue.dropped_blocks() - baseline_overflow;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let written = metrics.writes_count().saturating_sub(baseline_writes);
            let (stale_blocks, stale_packets, _) = metrics.drop_counts();
            let stale = stale_blocks.saturating_sub(baseline_stale.0) as u64
                + stale_packets.saturating_sub(baseline_stale.1) as u64;
            if written as u64 + stale + measured_queue_drops() >= u64::from(frames) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("sender accounts for every produced frame");
    let measured = metrics.snapshot();
    let successful_writes = metrics.writes_count().saturating_sub(baseline_writes);
    let sample_start = measured.writes.len().saturating_sub(successful_writes);
    let writes = &measured.writes[sample_start..];
    let write_age_ns: Vec<_> = writes
        .iter()
        .map(|sample| sample.captured_to_write_age_ns)
        .collect();
    let write_duration_ns: Vec<_> = writes
        .iter()
        .map(|sample| sample.write_duration_ns)
        .collect();
    let queue_drops = measured_queue_drops();
    let stale_block_drops = measured
        .stale_block_drops
        .saturating_sub(baseline.stale_block_drops);
    let stale_packet_drops = measured
        .stale_packet_drops
        .saturating_sub(baseline.stale_packet_drops);
    let write_errors = measured.write_errors.saturating_sub(baseline.write_errors);

    tokio::time::timeout(Duration::from_secs(5), async {
        while received_packets.load(Ordering::Relaxed)
            < baseline_received.saturating_add(successful_writes)
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("all successful writes reach the local RTP sink");
    cancellation.cancel();
    tokio::time::timeout(Duration::from_secs(5), sender_task).await???;
    sink_cancel.cancel();
    let sequence_timestamps = sink_task.await?;

    let measured_packets = &sequence_timestamps[baseline_received..];
    let sequence_gaps = measured_packets
        .windows(2)
        .filter(|pair| pair[1].0 != pair[0].0.wrapping_add(1))
        .count();
    let timestamp_gaps = measured_packets
        .windows(2)
        .filter(|pair| pair[1].1 != pair[0].1.wrapping_add(480))
        .count();
    let elapsed = producer_finished.duration_since(measurement_start);
    let report = serde_json::json!({
        "schema_version": 1,
        "benchmark": "paced_realtime_audio_sender_local_rtp",
        "environment": {
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            "codec": "Opus / opura 0.2.14",
            "transport": "localhost WebRTC/UDP"
        },
        "config": {
            "warmup_frames": WARMUP_FRAMES,
            "measured_frames": frames,
            "frame_period_ms": FRAME_PERIOD.as_millis(),
            "queue_capacity": 8,
            "maximum_age_ms": MAXIMUM_AGE.as_millis(),
            "pcm": "48 kHz stereo, 10 ms"
        },
        "results": {
            "elapsed_ms": elapsed.as_secs_f64() * 1_000.0,
            "throughput_packets_per_second": successful_writes as f64 / elapsed.as_secs_f64(),
            "produced_frames": frames,
            "successful_writes": successful_writes,
            "sink_received_packets": measured_packets.len(),
            "queue_overflow_drops": queue_drops,
            "stale_block_drops": stale_block_drops,
            "stale_packet_drops": stale_packet_drops,
            "write_errors": write_errors,
            "rtp_sequence_gaps": sequence_gaps,
            "rtp_timestamp_gaps": timestamp_gaps,
            "captured_to_write_age": sender_distribution(&write_age_ns),
            "write_duration": sender_distribution(&write_duration_ns),
            "producer_deadline_lateness": sender_distribution(&producer_lateness_ns),
            "raw_samples_ns": {
                "captured_to_write_age": write_age_ns,
                "write_duration": write_duration_ns,
                "producer_deadline_lateness": producer_lateness_ns
            }
        }
    });
    let output_path = std::env::var_os("PERF_SENDER_OUTPUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "target/paced-audio-sender/latest.json".into());
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&output_path, serde_json::to_vec_pretty(&report)?)?;
    println!("paced sender benchmark report: {}", output_path.display());
    println!("{}", serde_json::to_string(&report)?);

    a.connection.close().await?;
    b.connection.close().await?;
    assert_eq!(write_errors, 0, "sender write errors");
    assert_eq!(sequence_gaps, 0, "local RTP sequence gaps");
    assert_eq!(timestamp_gaps, 0, "local RTP timestamp gaps");
    assert_eq!(
        successful_writes
            + queue_drops as usize
            + stale_block_drops as usize
            + stale_packet_drops as usize,
        frames as usize,
        "every produced frame is written or accounted as a drop"
    );
    assert_eq!(
        measured_packets.len(),
        successful_writes,
        "all writes arrive at the sink"
    );
    Ok(())
}

fn sender_distribution(values: &[u64]) -> serde_json::Value {
    if values.is_empty() {
        return serde_json::json!({"samples": 0});
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let percentile = |basis_points: usize| sorted[(sorted.len() - 1) * basis_points / 10_000];
    let mean = sorted.iter().map(|value| *value as f64).sum::<f64>() / sorted.len() as f64;
    let variance = sorted
        .iter()
        .map(|value| {
            let difference = *value as f64 - mean;
            difference * difference
        })
        .sum::<f64>()
        / sorted.len() as f64;
    serde_json::json!({
        "samples": sorted.len(),
        "min_ns": sorted[0],
        "max_ns": sorted[sorted.len() - 1],
        "p50_ns": percentile(5_000),
        "p95_ns": percentile(9_500),
        "p99_ns": percentile(9_900),
        "p99_9_ns": percentile(9_990),
        "p99_99_ns": percentile(9_999),
        "mean_ns": mean,
        "stdev_ns": variance.sqrt()
    })
}
