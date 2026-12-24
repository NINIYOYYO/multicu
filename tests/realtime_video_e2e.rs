#![cfg(all(feature = "realtime", feature = "media-codecs"))]

use multicu_computer_use::{
    backend::Frame,
    media::{
        LatestFrameMailbox,
        realtime_video::{RealtimeVideoError, RealtimeVideoSender, VideoSenderStatistics},
    },
};
use openh264::{decoder::Decoder, formats::YUVSource};
use rtc::{
    media_stream::MediaStreamTrack,
    peer_connection::configuration::media_engine::MediaEngine,
    rtp_transceiver::rtp_sender::{
        RTCRtpCodec, RTCRtpCodingParameters, RTCRtpEncodingParameters, RtpCodecKind,
    },
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;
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
type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
const TIMEOUT: Duration = Duration::from_secs(20);
struct Packet {
    timestamp: u32,
    sequence: u16,
    marker: bool,
    payload: Vec<u8>,
}
struct Handler {
    gathered: Arc<Notify>,
    connected: Arc<Notify>,
    packets: mpsc::Sender<Packet>,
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
        tokio::spawn(async move {
            while let Some(event) = track.poll().await {
                if let TrackRemoteEvent::OnRtpPacket(p) = event
                    && packets
                        .send(Packet {
                            timestamp: p.header.timestamp,
                            sequence: p.header.sequence_number,
                            marker: p.header.marker,
                            payload: p.payload.to_vec(),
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
}
impl Drop for Peer {
    fn drop(&mut self) {
        let peer = self.connection.clone();
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                let _ = peer.close().await;
            });
        }
    }
}
async fn peer(label: &str, ssrc: u32, packets: mpsc::Sender<Packet>) -> TestResult<Peer> {
    let mut engine = MediaEngine::default();
    engine.register_default_codecs()?;
    let gathered = Arc::new(Notify::new());
    let connected = Arc::new(Notify::new());
    let connection: Arc<dyn PeerConnection> = Arc::new(
        PeerConnectionBuilder::<String>::new()
            .with_media_engine(engine)
            .with_handler(Arc::new(Handler {
                gathered: gathered.clone(),
                connected: connected.clone(),
                packets,
            }))
            .with_udp_addrs(vec!["127.0.0.1:0".into()])
            .build()
            .await?,
    );
    let track = Arc::new(TrackLocalStaticSample::new(
        Instant::now(),
        MediaStreamTrack::new(
            format!("{label}-stream"),
            format!("{label}-video"),
            "video".into(),
            RtpCodecKind::Video,
            vec![RTCRtpEncodingParameters {
                rtp_coding_parameters: RTCRtpCodingParameters {
                    ssrc: Some(ssrc),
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
    let result = Peer {
        connection,
        gathered,
        connected,
        track,
    };
    result
        .connection
        .add_track(result.track.clone() as Arc<dyn TrackLocal>)
        .await?;
    Ok(result)
}
async fn connect(a: &Peer, b: &Peer) -> TestResult {
    let offer = a.connection.create_offer(None).await?;
    a.connection.set_local_description(offer).await?;
    tokio::time::timeout(TIMEOUT, a.gathered.notified()).await?;
    b.connection
        .set_remote_description(
            a.connection
                .local_description()
                .await
                .ok_or("missing offer")?,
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
                .ok_or("missing answer")?,
        )
        .await?;
    tokio::time::timeout(TIMEOUT, a.connected.notified()).await?;
    tokio::time::timeout(TIMEOUT, b.connected.notified()).await?;
    Ok(())
}
struct RunningSender {
    cancellation: CancellationToken,
    task: Option<tokio::task::JoinHandle<Result<(), RealtimeVideoError>>>,
    statistics: Arc<VideoSenderStatistics>,
}
impl RunningSender {
    fn start(mailbox: Arc<LatestFrameMailbox>, peer: &Peer, ssrc: u32) -> TestResult<Self> {
        let sender = RealtimeVideoSender::new(
            mailbox,
            peer.track.clone(),
            ssrc,
            102,
            4_000_000,
            Duration::from_millis(33),
            Duration::from_secs(2),
        )?;
        let statistics = sender.statistics();
        let cancellation = CancellationToken::new();
        let task = Some(tokio::spawn(sender.run(cancellation.clone())));
        Ok(Self {
            cancellation,
            task,
            statistics,
        })
    }
    async fn stop(mut self) -> TestResult {
        self.cancellation.cancel();
        if let Some(task) = self.task.take() {
            tokio::time::timeout(Duration::from_secs(2), task).await???;
        }
        Ok(())
    }
}
impl Drop for RunningSender {
    fn drop(&mut self) {
        self.cancellation.cancel();
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}
async fn next_luma(
    rx: &mut mpsc::Receiver<Packet>,
    decoder: &mut Decoder,
) -> TestResult<(f64, (usize, usize))> {
    let mut payloads = Vec::new();
    let mut timestamp = None;
    let mut previous: Option<u16> = None;
    loop {
        let packet = rx.recv().await.ok_or("RTP receiver closed")?;
        if let Some(value) = timestamp {
            if value != packet.timestamp {
                return Err("timestamp changed in an access unit".into());
            }
        } else {
            timestamp = Some(packet.timestamp);
        }
        if let Some(value) = previous
            && packet.sequence != value.wrapping_add(1)
        {
            return Err("RTP sequence gap".into());
        }
        previous = Some(packet.sequence);
        payloads.push(packet.payload);
        if packet.marker {
            let annex = depacketize_h264(&payloads)?;
            if let Some(frame) = decoder.decode(&annex)? {
                let mean = frame.y().iter().map(|x| u64::from(*x)).sum::<u64>() as f64
                    / frame.y().len() as f64;
                return Ok((mean, frame.dimensions()));
            }
            payloads.clear();
            timestamp = None;
            previous = None;
        }
    }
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

#[tokio::test]
async fn production_video_sender_overwrites_backlog_and_reports_local_stages() -> TestResult {
    let (atx, _arx) = mpsc::channel(256);
    let (btx, mut brx) = mpsc::channel(256);
    let a = peer("a", 4101, atx).await?;
    let b = peer("b", 4201, btx).await?;
    connect(&a, &b).await?;
    let mailbox = Arc::new(LatestFrameMailbox::new(320 * 240));
    for _ in 0..10 {
        mailbox
            .publish(
                Frame {
                    width: 320,
                    height: 240,
                    bgra: [20, 20, 220, 255].repeat(320 * 240),
                },
                Instant::now(),
            )
            .map_err(|e| format!("publish: {e:?}"))?;
    }
    let running = RunningSender::start(mailbox, &a, 4101)?;
    let result: TestResult = async {
        let mut decoder = Decoder::new()?;
        let (mean, size) =
            tokio::time::timeout(TIMEOUT, next_luma(&mut brx, &mut decoder)).await??;
        assert_eq!(size, (320, 240));
        assert!(mean < 110.0, "red frame, luma {mean}");
        tokio::time::timeout(Duration::from_secs(1), async {
            while running.statistics.snapshot().sent_frames == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        let stats = running.statistics.snapshot();
        assert_eq!(stats.sent_frames, 1);
        assert_eq!(stats.overwritten_frames, 9);
        assert_eq!(stats.recent_timings.len(), 1);
        assert_eq!(stats.recent_timings[0].sequence, 10);
        assert!(stats.recent_timings[0].encoded_bytes > 0);
        assert!(
            stats.recent_timings[0].capture_to_submit >= stats.recent_timings[0].encode_wall_time
        );
        Ok(())
    }
    .await;
    let stop = running.stop().await;
    let close_a = a.connection.close().await;
    let close_b = b.connection.close().await;
    result?;
    stop?;
    close_a?;
    close_b?;
    Ok(())
}

#[cfg(all(windows, feature = "wgc"))]
mod desktop {
    use super::*;
    use std::sync::{
        atomic::{AtomicU32, AtomicUsize, Ordering},
        mpsc as channel,
    };
    use windows::{
        Win32::{
            Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM},
            Graphics::Gdi::{
                BeginPaint, CreateSolidBrush, DeleteObject, EndPaint, FillRect, InvalidateRect,
                PAINTSTRUCT, UpdateWindow,
            },
            System::LibraryLoader::GetModuleHandleW,
            UI::WindowsAndMessaging::{
                CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, MSG, PM_REMOVE,
                PeekMessageW, RegisterClassW, SW_SHOWNOACTIVATE, ShowWindow, TranslateMessage,
                UnregisterClassW, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_PAINT, WNDCLASSW, WS_POPUP,
            },
        },
        core::{PCWSTR, w},
    };
    static COLOR: AtomicU32 = AtomicU32::new(0x000000e0);
    static CLICK_MESSAGES: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "system" fn procedure(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == WM_PAINT {
            let mut paint = PAINTSTRUCT::default();
            let dc = unsafe { BeginPaint(hwnd, &mut paint) };
            let brush = unsafe { CreateSolidBrush(COLORREF(COLOR.load(Ordering::Acquire))) };
            unsafe {
                let _ = FillRect(dc, &paint.rcPaint, brush);
                let _ = DeleteObject(brush.into());
                let _ = EndPaint(hwnd, &paint);
            }
            return LRESULT(0);
        }
        if message == WM_LBUTTONDOWN || message == WM_LBUTTONUP {
            CLICK_MESSAGES.fetch_add(1, Ordering::AcqRel);
            return LRESULT(0);
        }
        unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
    }
    struct Window {
        hwnd: HWND,
        instance: HINSTANCE,
        class: Vec<u16>,
    }
    impl Window {
        fn create() -> windows::core::Result<Self> {
            let instance = unsafe { GetModuleHandleW(None)? }.into();
            let class: Vec<u16> = format!("MultiCU-VideoFixture-{}", std::process::id())
                .encode_utf16()
                .chain(Some(0))
                .collect();
            if unsafe {
                RegisterClassW(&WNDCLASSW {
                    lpfnWndProc: Some(procedure),
                    hInstance: instance,
                    lpszClassName: PCWSTR(class.as_ptr()),
                    ..Default::default()
                })
            } == 0
            {
                return Err(windows::core::Error::from_thread());
            }
            let hwnd = match unsafe {
                CreateWindowExW(
                    Default::default(),
                    PCWSTR(class.as_ptr()),
                    w!("MultiCU private video fixture"),
                    WS_POPUP,
                    30,
                    30,
                    640,
                    360,
                    None,
                    None,
                    Some(instance),
                    None,
                )
            } {
                Ok(value) => value,
                Err(error) => {
                    unsafe {
                        let _ = UnregisterClassW(PCWSTR(class.as_ptr()), Some(instance));
                    }
                    return Err(error);
                }
            };
            unsafe {
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                let _ = UpdateWindow(hwnd);
            }
            Ok(Self {
                hwnd,
                instance,
                class,
            })
        }
        fn paint(&self, color: u32) {
            COLOR.store(color, Ordering::Release);
            unsafe {
                let _ = InvalidateRect(Some(self.hwnd), None, true);
                let _ = UpdateWindow(self.hwnd);
            }
        }
    }
    impl Drop for Window {
        fn drop(&mut self) {
            unsafe {
                let _ = DestroyWindow(self.hwnd);
                let _ = UnregisterClassW(PCWSTR(self.class.as_ptr()), Some(self.instance));
            }
        }
    }
    enum Command {
        Paint(u32, channel::Sender<()>),
        Stop,
    }
    struct Fixture {
        hwnd: isize,
        commands: channel::Sender<Command>,
        thread: Option<std::thread::JoinHandle<()>>,
    }
    impl Fixture {
        fn start() -> TestResult<Self> {
            let (ready_tx, ready_rx) = channel::sync_channel(1);
            let (commands, rx) = channel::channel();
            let thread = std::thread::spawn(move || {
                let window = match Window::create() {
                    Ok(window) => window,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.to_string()));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(window.hwnd.0 as isize));
                loop {
                    match rx.try_recv() {
                        Ok(Command::Paint(color, reply)) => {
                            window.paint(color);
                            let _ = reply.send(());
                        }
                        Ok(Command::Stop) | Err(channel::TryRecvError::Disconnected) => break,
                        Err(channel::TryRecvError::Empty) => {}
                    }
                    let mut msg = MSG::default();
                    while unsafe { PeekMessageW(&mut msg, Some(window.hwnd), 0, 0, PM_REMOVE) }
                        .as_bool()
                    {
                        unsafe {
                            let _ = TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            let hwnd = ready_rx
                .recv_timeout(Duration::from_secs(5))?
                .map_err(|e| format!("fixture: {e}"))?;
            Ok(Self {
                hwnd,
                commands,
                thread: Some(thread),
            })
        }
        fn paint(&self, color: u32) -> TestResult {
            let (tx, rx) = channel::channel();
            self.commands.send(Command::Paint(color, tx))?;
            rx.recv_timeout(Duration::from_secs(2))?;
            Ok(())
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = self.commands.send(Command::Stop);
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }
    fn percentile(samples: &[Duration], percent: usize) -> f64 {
        let mut samples = samples.to_vec();
        samples.sort();
        samples[(samples.len() * percent).div_ceil(100).saturating_sub(1)].as_secs_f64() * 1000.0
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "Requires an interactive Windows desktop; creates a private non-foreground fixture window"]
    async fn wgc_private_window_changes_cross_rtp_and_decode() -> TestResult {
        use multicu_computer_use::media::{realtime_video::DesktopH264Policy, wgc::WgcCapture};
        use std::sync::{Mutex, atomic::AtomicU64};

        const WARMUP_FRAMES: usize = 10;
        const LATENCY_SAMPLES: usize = 120;
        const THROUGHPUT_WINDOW: Duration = Duration::from_secs(10);
        const PRODUCER_INTERVAL: Duration = Duration::from_millis(16);

        let fixture = Fixture::start()?;
        let capture = WgcCapture::start(fixture.hwnd, 4_000_000)?;
        let (atx, _arx) = mpsc::channel(256);
        let (btx, mut brx) = mpsc::channel(256);
        let a = peer("desktop-a", 5101, atx).await?;
        let b = peer("desktop-b", 5201, btx).await?;
        connect(&a, &b).await?;
        let running = RunningSender::start(capture.mailbox(), &a, 5101)?;
        let result:TestResult=async {
            let mut decoder=Decoder::new()?;
            let mut latency_samples=Vec::with_capacity(LATENCY_SAMPLES);
            let mut dimensions=(0,0);
            for phase in 0..(WARMUP_FRAMES + LATENCY_SAMPLES) {
                let green=phase.is_multiple_of(2);
                let start=Instant::now();
                fixture.paint(if green{0x0000e000}else{0x000000e0})?;
                tokio::time::timeout(TIMEOUT,async {
                    loop {
                        let (mean,size)=next_luma(&mut brx,&mut decoder).await?;
                        if (green&&mean>110.0)||(!green&&mean<110.0) { dimensions=size; break; }
                    }
                    Ok::<_,Box<dyn std::error::Error+Send+Sync>>(())
                }).await??;
                if phase>=WARMUP_FRAMES { latency_samples.push(start.elapsed()); }
            }

            let decoded_frames=Arc::new(AtomicU64::new(0));
            let decoded_counter=decoded_frames.clone();
            let decode_error=Arc::new(Mutex::new(None::<String>));
            let decode_error_slot=decode_error.clone();
            let decode_task=tokio::spawn(async move {
                let mut decoder=Decoder::new()?;
                loop {
                    match next_luma(&mut brx,&mut decoder).await {
                        Ok(_) => { decoded_counter.fetch_add(1,std::sync::atomic::Ordering::Relaxed); },
                        Err(error) if error.to_string().contains("RTP receiver closed") => {
                            *decode_error_slot.lock().unwrap()=Some(error.to_string());
                            break;
                        },
                        Err(error) => {
                            // A fresh decoder attached mid-stream sees non-IDR
                            // pictures before the next IDR; OpenH264 reports
                            // dsNoParamSets for those. Keep consuming until an
                            // IDR carries SPS/PPS, but remember the last error.
                            *decode_error_slot.lock().unwrap()=Some(error.to_string());
                        },
                    }
                }
                Ok::<(),Box<dyn std::error::Error+Send+Sync>>(())
            });

            let before=running.statistics.snapshot();
            let start=Instant::now();
            let mut ticker=tokio::time::interval(PRODUCER_INTERVAL);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let mut paint_requests=0u64;
            let mut phase=0usize;
            while start.elapsed()<THROUGHPUT_WINDOW {
                ticker.tick().await;
                fixture.paint(if phase.is_multiple_of(2){0x0000e000}else{0x000000e0})?;
                phase+=1;
                paint_requests+=1;
            }
            let measured= start.elapsed();
            let after=running.statistics.snapshot();
            decode_task.abort();
            let decoded=decoded_frames.load(std::sync::atomic::Ordering::Relaxed);
            let samples:Vec<Duration>=after.recent_timings.iter().filter(|t|t.sequence>before.sent_frames).map(|t|t.encode_wall_time).collect();
            assert_eq!(latency_samples.len(),LATENCY_SAMPLES);
            assert!(after.sent_frames>before.sent_frames,"sender produced no frames during throughput window");
            assert!(decoded>0,"decoder produced no measured frames; error={:?}",decode_error.lock().unwrap());
            assert!(dimensions.0>0&&dimensions.1>0);
            println!("{}",serde_json::json!({
                "scope":"Windows private-window paint -> WGC -> OpenH264 software encode -> localhost RTP -> OpenH264 CPU decode",
                "platform":{"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"build":"release"},
                "codec":{"name":"OpenH264","mode":"software","profile":"Baseline","complexity":"Low","threads":DesktopH264Policy::default().encoder_threads,"bitrate_bps":DesktopH264Policy::default().bitrate_bps,"max_slice_len":DesktopH264Policy::default().max_slice_len},
                "dimensions":dimensions,
                "latency":{"warmup_frames":WARMUP_FRAMES,"samples":latency_samples.len(),"paint_to_decoded_ms":{"p50":percentile(&latency_samples,50),"p95":percentile(&latency_samples,95),"p99":percentile(&latency_samples,99)}},
                "throughput":{"window_seconds":measured.as_secs_f64(),"producer_target_fps":1.0/PRODUCER_INTERVAL.as_secs_f64(),"paint_requests":paint_requests,"paint_request_fps":paint_requests as f64/measured.as_secs_f64(),"sender_fps":(after.sent_frames-before.sent_frames) as f64/measured.as_secs_f64(),"decoded_fps":decoded as f64/measured.as_secs_f64(),"sender_frames":after.sent_frames-before.sent_frames,"decoded_frames":decoded,"overwritten_frames":after.overwritten_frames-before.overwritten_frames,"age_drops":after.age_drops-before.age_drops,"encoder_skips":after.encoder_skips-before.encoder_skips},
                "sender_encode_wall_ms":{"samples":samples.len(),"p50":percentile(&samples,50),"p95":percentile(&samples,95),"p99":percentile(&samples,99)},
                "scope_limits":["localhost only; excludes remote network and display presentation","does not measure GPU or hardware encoder","excludes model inference and action DataChannel"]
            }));
            Ok(())
        }.await;
        let stop = running.stop().await;
        let capture_stop = capture.stop();
        let close_a = a.connection.close().await;
        let close_b = b.connection.close().await;
        result?;
        stop?;
        capture_stop?;
        close_a?;
        close_b?;
        Ok(())
    }

    /// Clock-wall probe: an injected touch/click on the private fixture window
    /// must wake the video sender's pacing wait and produce an act-to-change
    /// sample. Uses the production session factory so the WGC mailbox, sender
    /// and action executor are wired exactly as in a real MCP session.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "Requires an interactive Windows desktop; measures inject->encode clock wall on a private fixture window"]
    async fn action_injection_wakes_video_sender_and_records_act_to_change() -> TestResult {
        use multicu_computer_use::{
            application::ComputerUseApplication,
            backend::ComputerBackend,
            control::ControlRegistry,
            realtime::session::{AudioCaptureSource, SessionMediaOptions},
            realtime::{CommandChannelResponse, RealtimeEnvelope, desktop},
            win32::WindowsBackend,
        };
        use serde_json::json;
        use std::time::{SystemTime, UNIX_EPOCH};
        use webrtc::{
            data_channel::{DataChannelEvent, RTCDataChannelState},
            peer_connection::PeerConnectionBuilder,
        };

        let fixture = Fixture::start()?;
        let backend: Arc<dyn ComputerBackend> = Arc::new(WindowsBackend::default());
        let window = backend
            .list_windows()?
            .into_iter()
            .find(|window| window.title == "MultiCU private video fixture")
            .ok_or("private fixture window was not registered")?;
        let controls = Arc::new(ControlRegistry::default());
        let lease = controls
            .acquire("act-to-change-clock-wall")
            .map_err(|error| format!("lease acquire: {error:?}"))?;
        let application = Arc::new(ComputerUseApplication::new(controls, backend));
        let manager = Arc::new(desktop::manager(application)?);
        let offer = manager
            .create(
                "act-to-change-clock-wall",
                &lease.lease_id,
                lease.lease_epoch,
                SessionMediaOptions {
                    window_id: window.window_id.clone(),
                    audio_capture: AudioCaptureSource::Disabled,
                    audio_playback: false,
                },
            )
            .await?;
        let gathered = Arc::new(Notify::new());
        let (channels_tx, mut channels_rx) = mpsc::channel(2);
        let mut engine = MediaEngine::default();
        engine.register_default_codecs()?;
        let peer = PeerConnectionBuilder::<String>::new()
            .with_media_engine(engine)
            .with_handler(Arc::new(ActionHandler {
                gathered: gathered.clone(),
                channels: channels_tx,
            }))
            .with_udp_addrs(vec!["127.0.0.1:0".into()])
            .build()
            .await?;
        peer.set_remote_description(serde_json::from_value(offer.description)?)
            .await?;
        let answer = peer.create_answer(None).await?;
        peer.set_local_description(answer).await?;
        tokio::time::timeout(TIMEOUT, gathered.notified()).await?;
        let answer = serde_json::to_value(peer.local_description().await.ok_or("missing answer")?)?;
        manager
            .answer(
                "act-to-change-clock-wall",
                &lease.lease_id,
                lease.lease_epoch,
                &offer.session_id,
                answer,
            )
            .await?;
        let channel = tokio::time::timeout(TIMEOUT, channels_rx.recv())
            .await?
            .ok_or("session DataChannel was not delivered")?;
        tokio::time::timeout(TIMEOUT, async {
            while channel.ready_state().await.unwrap() != RTCDataChannelState::Open {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await?;

        let wait_for_observation = |min_sequence: Option<u64>| {
            let manager = Arc::clone(&manager);
            let lease_id = lease.lease_id.clone();
            let session_id = offer.session_id.clone();
            async move {
                tokio::time::timeout(TIMEOUT, async {
                    loop {
                        if let Some(id) = manager
                            .status(
                                "act-to-change-clock-wall",
                                &lease_id,
                                lease.lease_epoch,
                                &session_id,
                            )?
                            .latest_observation_id
                            && min_sequence
                                .is_none_or(|min| id.parse::<u64>().is_ok_and(|id| id > min))
                        {
                            break Ok::<_, multicu_computer_use::realtime::session::SessionError>(
                                id,
                            );
                        }
                        tokio::time::sleep(Duration::from_millis(2)).await;
                    }
                })
                .await
                .map_err(|_| "observation timeout".to_string())?
                .map_err(|error| error.to_string())
            }
        };

        let previous_observation = wait_for_observation(None).await?.parse::<u64>()?;
        fixture.paint(0x0000e000)?;
        let observation_id = wait_for_observation(Some(previous_observation)).await?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
        let command = RealtimeEnvelope {
            session_id: offer.session_id.clone(),
            lease_epoch: lease.lease_epoch,
            command_id: "act-change-1".into(),
            observation_id,
            payload: json!({
                "deadline_unix_ms": now + 5000,
                "action": {"kind": "click", "x": 20, "y": 20}
            }),
        };
        channel.send_text(&serde_json::to_string(&command)?).await?;
        tokio::time::timeout(TIMEOUT, async {
            loop {
                if let Some(DataChannelEvent::OnMessage(message)) = channel.poll().await {
                    match serde_json::from_slice::<CommandChannelResponse>(&message.data)? {
                        CommandChannelResponse::Accepted { .. } => {}
                        CommandChannelResponse::Executed { command_id } => {
                            assert_eq!(command_id, "act-change-1");
                            break Ok::<_, Box<dyn std::error::Error + Send + Sync>>(());
                        }
                        other => break Err(format!("action was rejected: {other:?}").into()),
                    }
                }
            }
        })
        .await??;

        // Wait for the next captured frame (the action requested an immediate
        // frame). The status endpoint exposes the act-to-change sample once
        // the sender submitted that frame.
        tokio::time::timeout(TIMEOUT, async {
            loop {
                let status = manager
                    .status(
                        "act-to-change-clock-wall",
                        &lease.lease_id,
                        lease.lease_epoch,
                        &offer.session_id,
                    )
                    .map_err(|e| e.to_string())?;
                if status
                    .media
                    .video
                    .as_ref()
                    .is_some_and(|video| video.sent_frames > 0)
                {
                    break Ok::<_, Box<dyn std::error::Error + Send + Sync>>(());
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await??;
        let status = manager.status(
            "act-to-change-clock-wall",
            &lease.lease_id,
            lease.lease_epoch,
            &offer.session_id,
        )?;
        let video = status.media.video.expect("video status");
        println!(
            "{}",
            json!({
                "scope": "action injection -> next encoded WGC frame (submit) on private fixture window",
                "sent_frames": video.sent_frames,
                "overwritten_frames": video.overwritten_frames,
                "age_drops": video.age_drops,
                "encoder_skips": video.encoder_skips,
                "encode_wall_p50_ns": video.encode_wall_p50_ns,
                "capture_to_submit_p50_ns": video.capture_to_submit_p50_ns,
                "act_to_change_p50_ns": video.act_to_change_p50_ns,
                "act_to_change_p95_ns": video.act_to_change_p95_ns,
            })
        );

        let closed = manager
            .close(
                "act-to-change-clock-wall",
                &lease.lease_id,
                lease.lease_epoch,
                &offer.session_id,
            )
            .await?;
        assert!(closed.admission_closed);
        peer.close().await?;
        drop(fixture);
        Ok(())
    }

    struct ActionHandler {
        gathered: Arc<Notify>,
        channels: mpsc::Sender<Arc<dyn webrtc::data_channel::DataChannel>>,
    }

    #[async_trait::async_trait]
    impl PeerConnectionEventHandler for ActionHandler {
        async fn on_ice_gathering_state_change(&self, state: RTCIceGatheringState) {
            if state == RTCIceGatheringState::Complete {
                self.gathered.notify_one();
            }
        }

        async fn on_data_channel(&self, channel: Arc<dyn webrtc::data_channel::DataChannel>) {
            let _ = self.channels.try_send(channel);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "Requires an interactive Windows desktop; posts a click to a temporary fixture window"]
    async fn lease_bound_datachannel_click_reaches_real_win32_window() -> TestResult {
        use multicu_computer_use::{
            application::ComputerUseApplication,
            backend::ComputerBackend,
            control::ControlRegistry,
            realtime::session::{AudioCaptureSource, SessionMediaOptions},
            realtime::{CommandChannelResponse, RealtimeEnvelope, desktop},
            win32::WindowsBackend,
        };
        use serde_json::json;
        use std::time::{SystemTime, UNIX_EPOCH};
        use webrtc::{
            data_channel::{DataChannelEvent, RTCDataChannelState},
            peer_connection::PeerConnectionBuilder,
        };

        let fixture = Fixture::start()?;
        CLICK_MESSAGES.store(0, Ordering::Release);
        let backend: Arc<dyn ComputerBackend> = Arc::new(WindowsBackend::default());
        let window = backend
            .list_windows()?
            .into_iter()
            .find(|window| window.title == "MultiCU private video fixture")
            .ok_or("private fixture window was not registered")?;
        let controls = Arc::new(ControlRegistry::default());
        let lease = controls
            .acquire("realtime-win32-e2e")
            .map_err(|error| format!("lease acquire: {error:?}"))?;
        let application = Arc::new(ComputerUseApplication::new(controls, backend));
        let manager = Arc::new(desktop::manager(application)?);
        let offer = manager
            .create(
                "realtime-win32-e2e",
                &lease.lease_id,
                lease.lease_epoch,
                SessionMediaOptions {
                    window_id: window.window_id,
                    audio_capture: AudioCaptureSource::Disabled,
                    audio_playback: false,
                },
            )
            .await?;

        let gathered = Arc::new(Notify::new());
        let (channels_tx, mut channels_rx) = mpsc::channel(2);
        let mut engine = MediaEngine::default();
        engine.register_default_codecs()?;
        let peer = PeerConnectionBuilder::<String>::new()
            .with_media_engine(engine)
            .with_handler(Arc::new(ActionHandler {
                gathered: gathered.clone(),
                channels: channels_tx,
            }))
            .with_udp_addrs(vec!["127.0.0.1:0".into()])
            .build()
            .await?;
        peer.set_remote_description(serde_json::from_value(offer.description)?)
            .await?;
        let answer = peer.create_answer(None).await?;
        peer.set_local_description(answer).await?;
        tokio::time::timeout(TIMEOUT, gathered.notified()).await?;
        let answer = serde_json::to_value(peer.local_description().await.ok_or("missing answer")?)?;
        manager
            .answer(
                "realtime-win32-e2e",
                &lease.lease_id,
                lease.lease_epoch,
                &offer.session_id,
                answer,
            )
            .await?;
        let channel = tokio::time::timeout(TIMEOUT, channels_rx.recv())
            .await?
            .ok_or("session DataChannel was not delivered")?;
        tokio::time::timeout(TIMEOUT, async {
            while channel.ready_state().await.unwrap() != RTCDataChannelState::Open {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await?;

        let previous_observation = tokio::time::timeout(TIMEOUT, async {
            loop {
                if let Some(id) = manager
                    .status(
                        "realtime-win32-e2e",
                        &lease.lease_id,
                        lease.lease_epoch,
                        &offer.session_id,
                    )?
                    .latest_observation_id
                {
                    break Ok::<_, multicu_computer_use::realtime::session::SessionError>(id);
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await??;
        fixture.paint(0x0000e000)?;
        let observation_id = tokio::time::timeout(TIMEOUT, async {
            loop {
                if let Some(id) = manager
                    .status(
                        "realtime-win32-e2e",
                        &lease.lease_id,
                        lease.lease_epoch,
                        &offer.session_id,
                    )?
                    .latest_observation_id
                    && id != previous_observation
                {
                    break Ok::<_, multicu_computer_use::realtime::session::SessionError>(id);
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await??;
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64;
        let command = RealtimeEnvelope {
            session_id: offer.session_id.clone(),
            lease_epoch: lease.lease_epoch,
            command_id: "real-click-1".into(),
            observation_id,
            payload: json!({
                "deadline_unix_ms": now + 5000,
                "action": {"kind": "click", "x": 20, "y": 20}
            }),
        };
        channel.send_text(&serde_json::to_string(&command)?).await?;
        tokio::time::timeout(TIMEOUT, async {
            loop {
                if let Some(DataChannelEvent::OnMessage(message)) = channel.poll().await {
                    match serde_json::from_slice::<CommandChannelResponse>(&message.data)? {
                        CommandChannelResponse::Accepted { command_id } => {
                            assert_eq!(command_id, "real-click-1");
                        }
                        CommandChannelResponse::Executed { command_id } => {
                            assert_eq!(command_id, "real-click-1");
                            break Ok::<_, Box<dyn std::error::Error + Send + Sync>>(());
                        }
                        other => break Err(format!("action was rejected: {other:?}").into()),
                    }
                }
            }
        })
        .await??;
        tokio::time::timeout(TIMEOUT, async {
            while CLICK_MESSAGES.load(Ordering::Acquire) < 2 {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await?;

        let closed = manager
            .close(
                "realtime-win32-e2e",
                &lease.lease_id,
                lease.lease_epoch,
                &offer.session_id,
            )
            .await?;
        assert!(closed.admission_closed);
        peer.close().await?;
        assert_eq!(CLICK_MESSAGES.load(Ordering::Acquire), 2);
        drop(fixture);
        Ok(())
    }
}
