//! Wave 34 standalone microbenchmark (Item #6).
//!
//! Measures latency (p50/p95/p99 ns) and heap allocations/bytes per iteration
//! using `CountingAllocator` for:
//! 1. `rtc::rtp::codec::h264::H264Payloader` FU-A fragmentation (20 KiB IDR NAL, MTU 1200)
//! 2. `model_adapter::parse_action` on a JSON action object with prose prefix
//! 3. `serde_json::json!` DOM serialization vs borrowed `#[derive(Serialize)]` struct
//! 4. JSON `RealtimeEnvelope` serialize/deserialize vs fixed 32-byte LE binary header + payload

use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use bytes::Bytes;
use multicu_computer_use::realtime::{RealtimeEnvelope, model_adapter::parse_action};
use rtc::rtp::{codec::h264::H264Payloader, packetizer::Payloader};
use serde::Serialize;

const DEFAULT_ITERATIONS: usize = 10_000;
const WARMUP_ITERATIONS: usize = 256;
const MTU_BYTES: usize = 1_200;
const SYNTHETIC_IDR_BYTES: usize = 20 * 1024;
const BINARY_HEADER_BYTES: usize = 32;

struct CountingAllocator;
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

fn iterations() -> usize {
    std::env::var("PERF_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value >= 100)
        .unwrap_or(DEFAULT_ITERATIONS)
}

fn main() {
    let n = iterations();
    println!(
        "wave34_micro os={} arch={} profile={} iterations={n}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    );

    bench_h264_fua_payloader(n);
    bench_parse_action(n);
    bench_status_json_dom_vs_borrowed_struct(n);
    bench_envelope_json_vs_binary(n);
}

fn measure<F>(name: &str, iterations: usize, mut op: F)
where
    F: FnMut(),
{
    for _ in 0..WARMUP_ITERATIONS {
        op();
    }

    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        op();
        samples.push(start.elapsed());
    }
    samples.sort_unstable();

    let before_allocs = ALLOCATIONS.load(Ordering::Relaxed);
    let before_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed);
    for _ in 0..iterations {
        op();
    }
    let allocs = ALLOCATIONS.load(Ordering::Relaxed) - before_allocs;
    let bytes = ALLOCATED_BYTES.load(Ordering::Relaxed) - before_bytes;

    let total: Duration = samples.iter().copied().sum();
    let mean_ns = total.as_nanos() as f64 / iterations as f64;
    println!(
        "{name}: p50={}ns p95={}ns p99={}ns mean={:.1}ns allocs_per_op={:.3} bytes_per_op={:.1} n={iterations}",
        percentile(&samples, 50).as_nanos(),
        percentile(&samples, 95).as_nanos(),
        percentile(&samples, 99).as_nanos(),
        mean_ns,
        allocs as f64 / iterations as f64,
        bytes as f64 / iterations as f64,
    );
}

fn percentile(sorted: &[Duration], percent: usize) -> Duration {
    let index = ((sorted.len() - 1) * percent).div_ceil(100);
    sorted[index]
}

fn synthetic_h264_idr() -> Bytes {
    let mut data = Vec::with_capacity(SYNTHETIC_IDR_BYTES);
    data.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x65]);
    for i in 5..SYNTHETIC_IDR_BYTES {
        // Avoid accidental 0x00 0x00 0x01 Annex B start codes inside the NAL body.
        data.push(0x11u8.wrapping_add(((i * 37) % 200) as u8));
    }
    Bytes::from(data)
}

fn bench_h264_fua_payloader(iterations: usize) {
    let idr = synthetic_h264_idr();
    let mut payloader = H264Payloader::default();
    let sample_frags = payloader.payload(MTU_BYTES, &idr).unwrap();
    println!(
        "h264_fua_setup nal_bytes={} mtu={MTU_BYTES} fragments={}",
        idr.len(),
        sample_frags.len(),
    );

    measure("h264_fua_payload_20kb_mtu1200", iterations, || {
        let frags = payloader.payload(MTU_BYTES, black_box(&idr)).unwrap();
        black_box(frags);
    });
}

fn bench_parse_action(iterations: usize) {
    let reply = "Looking at the toolbar, I will click the Save button now. {\"action\":\"click\",\"x\":640,\"y\":360} Done.";
    assert!(parse_action(reply).is_ok());

    measure("model_adapter_parse_action_json_prose", iterations, || {
        let action = parse_action(black_box(reply)).unwrap();
        black_box(action);
    });
}

#[derive(Serialize)]
struct StatusMeta<'a> {
    session_id: &'a str,
    phase: &'a str,
    connection_state: &'a str,
    media_attached: bool,
    latest_observation_id: u64,
    expires_in_seconds: u64,
    width: u32,
    height: u32,
    source_width: u32,
    source_height: u32,
    sent_frames: u64,
    overwritten_frames: u64,
    age_drops: u64,
    mailbox_age_p50_ns: u64,
    mailbox_age_p95_ns: u64,
    encode_wall_p50_ns: u64,
    encode_wall_p95_ns: u64,
    handshake: &'a str,
}

fn bench_status_json_dom_vs_borrowed_struct(iterations: usize) {
    let session_id = "550e8400-e29b-41d4-a716-446655440000";
    let phase = "streaming";
    let connection_state = "connected";
    let media_attached = true;
    let latest_observation_id = 42_u64;
    let expires_in_seconds = 115_u64;
    let width = 1280_u32;
    let height = 720_u32;
    let source_width = 1920_u32;
    let source_height = 1080_u32;
    let sent_frames = 1_234_u64;
    let overwritten_frames = 56_u64;
    let age_drops = 3_u64;
    let mailbox_age_p50_ns = 1_200_000_u64;
    let mailbox_age_p95_ns = 4_800_000_u64;
    let encode_wall_p50_ns = 3_100_000_u64;
    let encode_wall_p95_ns = 6_400_000_u64;
    let handshake = "warp";

    let dom_bytes = serde_json::to_vec(&serde_json::json!({
        "session_id": session_id,
        "phase": phase,
        "connection_state": connection_state,
        "media_attached": media_attached,
        "latest_observation_id": latest_observation_id,
        "expires_in_seconds": expires_in_seconds,
        "width": width,
        "height": height,
        "source_width": source_width,
        "source_height": source_height,
        "sent_frames": sent_frames,
        "overwritten_frames": overwritten_frames,
        "age_drops": age_drops,
        "mailbox_age_p50_ns": mailbox_age_p50_ns,
        "mailbox_age_p95_ns": mailbox_age_p95_ns,
        "encode_wall_p50_ns": encode_wall_p50_ns,
        "encode_wall_p95_ns": encode_wall_p95_ns,
        "handshake": handshake,
    }))
    .unwrap();

    let borrowed = StatusMeta {
        session_id,
        phase,
        connection_state,
        media_attached,
        latest_observation_id,
        expires_in_seconds,
        width,
        height,
        source_width,
        source_height,
        sent_frames,
        overwritten_frames,
        age_drops,
        mailbox_age_p50_ns,
        mailbox_age_p95_ns,
        encode_wall_p50_ns,
        encode_wall_p95_ns,
        handshake,
    };
    let struct_bytes = serde_json::to_vec(&borrowed).unwrap();
    println!(
        "status_meta_bytes dom={} borrowed_struct={}",
        dom_bytes.len(),
        struct_bytes.len(),
    );

    measure("status_meta_serde_json_dom", iterations, || {
        let value = serde_json::json!({
            "session_id": black_box(session_id),
            "phase": phase,
            "connection_state": connection_state,
            "media_attached": media_attached,
            "latest_observation_id": latest_observation_id,
            "expires_in_seconds": expires_in_seconds,
            "width": width,
            "height": height,
            "source_width": source_width,
            "source_height": source_height,
            "sent_frames": sent_frames,
            "overwritten_frames": overwritten_frames,
            "age_drops": age_drops,
            "mailbox_age_p50_ns": mailbox_age_p50_ns,
            "mailbox_age_p95_ns": mailbox_age_p95_ns,
            "encode_wall_p50_ns": encode_wall_p50_ns,
            "encode_wall_p95_ns": encode_wall_p95_ns,
            "handshake": handshake,
        });
        let encoded = serde_json::to_vec(&value).unwrap();
        black_box(encoded);
    });

    measure("status_meta_borrowed_struct", iterations, || {
        let meta = StatusMeta {
            session_id: black_box(session_id),
            phase,
            connection_state,
            media_attached,
            latest_observation_id,
            expires_in_seconds,
            width,
            height,
            source_width,
            source_height,
            sent_frames,
            overwritten_frames,
            age_drops,
            mailbox_age_p50_ns,
            mailbox_age_p95_ns,
            encode_wall_p50_ns,
            encode_wall_p95_ns,
            handshake,
        };
        let encoded = serde_json::to_vec(&meta).unwrap();
        black_box(encoded);
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BinaryFrameHeader {
    session_hash: u64,
    lease_epoch: u64,
    observation_id: u64,
    command_id: u32,
    payload_len: u32,
}

impl BinaryFrameHeader {
    #[inline]
    fn encode(self, payload: &[u8], out: &mut [u8]) -> usize {
        out[0..8].copy_from_slice(&self.session_hash.to_le_bytes());
        out[8..16].copy_from_slice(&self.lease_epoch.to_le_bytes());
        out[16..24].copy_from_slice(&self.observation_id.to_le_bytes());
        out[24..28].copy_from_slice(&self.command_id.to_le_bytes());
        out[28..32].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        let end = BINARY_HEADER_BYTES + payload.len();
        out[BINARY_HEADER_BYTES..end].copy_from_slice(payload);
        end
    }

    #[inline]
    fn decode(buf: &[u8]) -> (Self, &[u8]) {
        let session_hash = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let lease_epoch = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let observation_id = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let command_id = u32::from_le_bytes(buf[24..28].try_into().unwrap());
        let payload_len = u32::from_le_bytes(buf[28..32].try_into().unwrap());
        let payload = &buf[BINARY_HEADER_BYTES..BINARY_HEADER_BYTES + payload_len as usize];
        (
            Self {
                session_hash,
                lease_epoch,
                observation_id,
                command_id,
                payload_len,
            },
            payload,
        )
    }
}

fn bench_envelope_json_vs_binary(iterations: usize) {
    let envelope = RealtimeEnvelope {
        session_id: "benchmark-session".to_owned(),
        lease_epoch: 7,
        observation_id: "observation-00000042".to_owned(),
        command_id: "command-00000099".to_owned(),
        payload: "pointer_move:640,360".to_owned(),
    };
    let json_wire = serde_json::to_vec(&envelope).unwrap();

    let header = BinaryFrameHeader {
        session_hash: 0x1234_5678_9abc_def0,
        lease_epoch: 7,
        observation_id: 42,
        command_id: 99,
        payload_len: envelope.payload.len() as u32,
    };
    let payload_bytes = envelope.payload.as_bytes();
    let mut bin_buf = [0u8; 256];
    let bin_len = header.encode(payload_bytes, &mut bin_buf);
    let (decoded_hdr, decoded_payload) = BinaryFrameHeader::decode(&bin_buf[..bin_len]);
    assert_eq!(decoded_hdr, header);
    assert_eq!(decoded_payload, payload_bytes);

    println!(
        "envelope_wire_bytes json={} binary_32b_header={bin_len}",
        json_wire.len(),
    );

    measure("envelope_json_roundtrip", iterations, || {
        let wire = serde_json::to_vec(black_box(&envelope)).unwrap();
        let decoded: RealtimeEnvelope<String> = serde_json::from_slice(&wire).unwrap();
        black_box(decoded);
    });

    measure("envelope_binary_32b_stack_roundtrip", iterations, || {
        let mut buf = [0u8; 256];
        let len = black_box(header).encode(black_box(payload_bytes), &mut buf);
        let decoded = BinaryFrameHeader::decode(&buf[..len]);
        black_box(decoded);
    });
}
