use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use multicu_computer_use::media::{
    audio::{AudioQueue, PcmBlock},
    realtime_audio::{OpusPcmEncoder, OpusPlaybackReceiver},
};

const DEFAULT_ITERATIONS: usize = 10_000;
const FRAME_SAMPLES: usize = 480 * 2;

fn iterations() -> usize {
    std::env::var("PERF_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value >= 100)
        .unwrap_or(DEFAULT_ITERATIONS)
}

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

fn main() {
    if std::env::var("PERF_DECODE_MODE").is_ok() {
        benchmark_decode_handoff();
        return;
    }
    if std::env::var("PERF_SENDER_MODE").is_ok() {
        benchmark_sender_handoff();
        return;
    }
    if std::env::var("PERF_MATRIX").is_ok() {
        benchmark_sender_matrix();
        return;
    }
    if std::env::var("PERF_ENCODE_ONLY").is_ok() {
        benchmark_encode();
        return;
    }
    benchmark_encode();
    let iterations = iterations();
    let block = PcmBlock::new(vec![0; FRAME_SAMPLES], Instant::now(), false).unwrap();
    let mut packet_encoder = OpusPcmEncoder::new().unwrap();
    let packet = packet_encoder.encode(&block).unwrap().pop().unwrap();
    let queue = std::sync::Arc::new(AudioQueue::new(1).unwrap());
    let mut decoder = OpusPlaybackReceiver::new(std::sync::Arc::clone(&queue)).unwrap();
    let mut samples = Vec::with_capacity(iterations);
    let mut sequence = 0_u16;
    for _ in 0..iterations {
        let start = Instant::now();
        black_box(
            decoder
                .push_rtp(sequence, black_box(&packet), Instant::now())
                .unwrap(),
        );
        let popped = queue.pop(Duration::ZERO).unwrap();
        black_box(&popped);
        queue.recycle_buffer(popped.into_samples());
        sequence = sequence.wrapping_add(1);
        samples.push(start.elapsed());
    }
    samples.sort_unstable();
    println!(
        "decode_queue_ns p50={} p95={} p99={} iterations={iterations}",
        percentile(&samples, 50).as_nanos(),
        percentile(&samples, 95).as_nanos(),
        percentile(&samples, 99).as_nanos(),
    );

    let before_allocations = ALLOCATIONS.load(Ordering::Relaxed);
    let before_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed);
    for _ in 0..iterations {
        black_box(decoder.push_rtp(sequence, &packet, Instant::now()).unwrap());
        let popped = queue.pop(Duration::ZERO).unwrap();
        black_box(&popped);
        queue.recycle_buffer(popped.into_samples());
        sequence = sequence.wrapping_add(1);
    }
    let allocation_count = ALLOCATIONS.load(Ordering::Relaxed) - before_allocations;
    let allocated_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed) - before_bytes;
    println!(
        "decode_allocations_per_packet={:.3} decode_allocated_bytes_per_packet={:.1} iterations={iterations}",
        allocation_count as f64 / iterations as f64,
        allocated_bytes as f64 / iterations as f64,
    );
    println!(
        "environment os={} arch={} profile=release codec=opura-0.2.14 input=48kHz-stereo frame_ms=10",
        std::env::consts::OS,
        std::env::consts::ARCH,
    );
    benchmark_sender_handoff();
}

/// Isolated Opus encode: `encode` allocates a fresh packet Vec per frame while
/// `encode_into` reuses caller-owned packet buffers across blocks.
fn benchmark_encode() {
    let iterations = iterations();
    let block = PcmBlock::new(vec![0; FRAME_SAMPLES], Instant::now(), false).unwrap();
    let mut encoder = OpusPcmEncoder::new().unwrap();
    for _ in 0..100 {
        black_box(encoder.encode(black_box(&block)).unwrap());
    }

    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        black_box(encoder.encode(black_box(&block)).unwrap());
        samples.push(start.elapsed());
    }
    samples.sort_unstable();
    println!(
        "encode_ns p50={} p95={} p99={} iterations={iterations}",
        percentile(&samples, 50).as_nanos(),
        percentile(&samples, 95).as_nanos(),
        percentile(&samples, 99).as_nanos(),
    );

    let before_allocations = ALLOCATIONS.load(Ordering::Relaxed);
    let before_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed);
    for _ in 0..iterations {
        black_box(encoder.encode(black_box(&block)).unwrap());
    }
    let allocation_count = ALLOCATIONS.load(Ordering::Relaxed) - before_allocations;
    let allocated_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed) - before_bytes;
    println!(
        "allocations_per_frame={:.3} allocated_bytes_per_frame={:.1} iterations={iterations}",
        allocation_count as f64 / iterations as f64,
        allocated_bytes as f64 / iterations as f64,
    );

    let mut encoder = OpusPcmEncoder::new().unwrap();
    let mut packets = Vec::with_capacity(2);
    for _ in 0..100 {
        encoder.encode_into(&block, &mut packets).unwrap();
        for packet in packets.drain(..) {
            black_box(packet);
        }
    }
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        encoder.encode_into(&block, &mut packets).unwrap();
        for packet in packets.drain(..) {
            black_box(packet);
        }
        samples.push(start.elapsed());
    }
    samples.sort_unstable();
    println!(
        "encode_reused_packets_ns p50={} p95={} p99={} iterations={iterations}",
        percentile(&samples, 50).as_nanos(),
        percentile(&samples, 95).as_nanos(),
        percentile(&samples, 99).as_nanos(),
    );

    let before_allocations = ALLOCATIONS.load(Ordering::Relaxed);
    let before_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed);
    for _ in 0..iterations {
        encoder.encode_into(&block, &mut packets).unwrap();
        for packet in packets.drain(..) {
            black_box(packet);
        }
    }
    let allocation_count = ALLOCATIONS.load(Ordering::Relaxed) - before_allocations;
    let allocated_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed) - before_bytes;
    println!(
        "reused_packets_allocations_per_frame={:.3} reused_packets_allocated_bytes_per_frame={:.1} iterations={iterations}",
        allocation_count as f64 / iterations as f64,
        allocated_bytes as f64 / iterations as f64,
    );
}

fn benchmark_decode_handoff() {
    let mode = std::env::var("PERF_DECODE_MODE").unwrap_or_else(|_| "both".to_owned());
    assert!(matches!(
        mode.as_str(),
        "both" | "direct" | "blocking" | "persistent"
    ));
    let iterations = iterations();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let block = PcmBlock::new(vec![0; FRAME_SAMPLES], Instant::now(), false).unwrap();
        let mut encoder = OpusPcmEncoder::new().unwrap();
        let packet = encoder.encode(&block).unwrap().pop().unwrap();
        let payloads = vec![packet; iterations + 100];
        let mut blocking_payloads = payloads.clone().into_iter();
        let mut persistent_payloads = payloads.clone().into_iter();
        let persistent_worker = if mode == "both" || mode == "persistent" {
            let queue = std::sync::Arc::new(AudioQueue::new(1).unwrap());
            let decoder = OpusPlaybackReceiver::new(std::sync::Arc::clone(&queue)).unwrap();
            let (sender, receiver) = std::sync::mpsc::sync_channel::<(
                u16,
                Vec<u8>,
                Instant,
                std::sync::mpsc::SyncSender<Result<(), String>>,
            )>(1);
            let worker = std::thread::spawn(move || {
                let mut decoder = decoder;
                while let Ok((sequence, payload, received_at, response)) = receiver.recv() {
                    let result = decoder
                        .push_rtp(sequence, &payload, received_at)
                        .map(|_| ())
                        .map_err(|error| error.to_string());
                    let _ = response.send(result);
                }
            });
            Some((sender, queue, worker))
        } else {
            None
        };
        let direct_queue = std::sync::Arc::new(AudioQueue::new(1).unwrap());
        let blocking_queue = std::sync::Arc::new(AudioQueue::new(1).unwrap());
        let mut direct_decoder =
            OpusPlaybackReceiver::new(std::sync::Arc::clone(&direct_queue)).unwrap();
        let mut blocking_decoder =
            OpusPlaybackReceiver::new(std::sync::Arc::clone(&blocking_queue)).unwrap();
        let mut direct_samples = Vec::with_capacity(iterations);
        let mut blocking_samples = Vec::with_capacity(iterations);
        let mut persistent_samples = Vec::with_capacity(iterations);

        for (iteration, payload) in payloads.iter().enumerate().take(iterations + 100) {
            if mode != "blocking" && mode != "persistent" {
                let sequence = iteration as u16;
                let received_at = Instant::now();
                let start = Instant::now();
                black_box(
                    direct_decoder
                        .push_rtp(sequence, payload, received_at)
                        .unwrap(),
                );
                black_box(direct_queue.pop(Duration::ZERO));
                if iteration >= 100 {
                    direct_samples.push(start.elapsed());
                }
            }

            if mode != "direct" && mode != "persistent" {
                let sequence = iteration as u16;
                let received_at = Instant::now();
                let payload = blocking_payloads.next().unwrap();
                let start = Instant::now();
                let (decoder, decoded) = tokio::task::spawn_blocking(move || {
                    let decoded = blocking_decoder.push_rtp(sequence, &payload, received_at);
                    (blocking_decoder, decoded)
                })
                .await
                .unwrap();
                blocking_decoder = decoder;
                black_box(decoded.unwrap());
                black_box(blocking_queue.pop(Duration::ZERO));
                if iteration >= 100 {
                    blocking_samples.push(start.elapsed());
                }
            }

            if let Some((sender, queue, _)) = persistent_worker.as_ref() {
                let sequence = iteration as u16;
                let received_at = Instant::now();
                let payload = persistent_payloads.next().unwrap();
                let (response, result) = std::sync::mpsc::sync_channel(1);
                let start = Instant::now();
                sender
                    .send((sequence, payload, received_at, response))
                    .unwrap();
                result.recv().unwrap().unwrap();
                black_box(queue.pop(Duration::ZERO));
                if iteration >= 100 {
                    persistent_samples.push(start.elapsed());
                }
            }
        }

        if let Some((sender, _, worker)) = persistent_worker {
            drop(sender);
            worker.join().unwrap();
        }

        if mode != "blocking" && mode != "persistent" {
            report("decode_push_and_queue_pop_direct", direct_samples);
        }
        if mode != "direct" && mode != "persistent" {
            report(
                "decode_push_and_queue_pop_one_blocking_task_per_packet",
                blocking_samples,
            );
        }
        if mode != "direct" && mode != "blocking" {
            report(
                "decode_push_and_queue_pop_persistent_worker",
                persistent_samples,
            );
        }
        println!(
            "decode_handoff_scope=local Opus decode plus AudioQueue push/pop; excludes WASAPI"
        );
    });
}

// ---------------------------------------------------------------------------
// 10 sizes x 4 cache states sender handoff matrix (PERF_MATRIX=1)
// ---------------------------------------------------------------------------

/// Valid PcmBlock sizes in stereo frames (1 frame = 2 interleaved i16 samples).
/// Every value is in 1..=4,800 frames, so PcmBlock::new accepts it and the
/// encoder emits 0..=10 packets per block. 4,800 frames is MAX_BLOCK_SAMPLES.
const MATRIX_SIZES_FRAMES: [usize; 10] = [1, 16, 60, 120, 240, 480, 960, 1_920, 3_600, 4_800];
const MATRIX_CACHE_STATES: [&str; 4] = ["hot", "warm", "cold", "thrashing"];

/// Sweep threads 4..=7 (0xF0) so the benchmark avoids the main thread (CPU 0)
/// and the typical OS interrupt load on CPUs 0..3.
const MATRIX_AFFINITY_MASK: usize = 0xF0;
const MATRIX_WARMUP_SAMPLES: usize = 64;

/// L2 is 1 MB/core and L3 is 32 MB shared on this Ryzen 7 7745HX. The cold
/// eviction buffer is 1.5x L3 (enough for exclusive L3 replacement) and the
/// thrashing buffer is 3x L3 streamed twice, so the per-sample priming cost
/// stays bounded while still forcing L3 and TLB pressure.
const MATRIX_COLD_EVICT_BYTES: usize = 48 * 1024 * 1024;
const MATRIX_THRASH_BYTES: usize = 96 * 1024 * 1024;

struct MatrixConfig {
    iterations: usize,
    runs: usize,
    warmup: usize,
    run_offset: usize,
}

impl MatrixConfig {
    fn from_env() -> Self {
        let env_usize = |key: &str, default: usize, minimum: usize| {
            std::env::var(key)
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|value| *value >= minimum)
                .unwrap_or(default)
        };
        Self {
            iterations: env_usize("PERF_MATRIX_ITERATIONS", 1_000, 100),
            runs: env_usize("PERF_MATRIX_RUNS", 3, 1),
            warmup: env_usize("PERF_MATRIX_WARMUP", MATRIX_WARMUP_SAMPLES, 0),
            run_offset: env_usize("PERF_MATRIX_RUN_OFFSET", 0, 0),
        }
    }
}

/// Pin the current (main) thread so the benchmark's runtime worker threads
/// inherit the CPU set at creation. Uses the Win32 thread-affinity API directly
/// because the `windows` crate in this project does not enable the Threading
/// feature.
fn pin_current_thread_to_mask(mask: usize) -> bool {
    #[cfg(all(windows, target_pointer_width = "64"))]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadAffinityMask(thread: *mut core::ffi::c_void, mask: usize) -> usize;
        }
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
    }
    #[cfg(not(all(windows, target_pointer_width = "64")))]
    {
        let _ = mask;
        false
    }
}

/// Read one byte per `stride` bytes and black_box it so the compiler cannot
/// elide the pass.
fn touch_lines(pointer: *const u8, bytes: usize, stride: usize) {
    let mut accumulator = 0_u8;
    let mut offset = 0;
    while offset < bytes {
        // SAFETY: `offset < bytes` for buffers allocated with at least `bytes`.
        accumulator ^= unsafe { *pointer.add(offset) };
        offset += stride;
    }
    black_box(accumulator);
}

struct CacheBuffers {
    cold: Vec<u8>,
    thrashing: Vec<u8>,
}

impl CacheBuffers {
    fn new() -> Self {
        let cold = (0..MATRIX_COLD_EVICT_BYTES)
            .map(|index| index as u8)
            .collect::<Vec<_>>();
        let thrashing = (0..MATRIX_THRASH_BYTES)
            .map(|index| (index & 0xFF) as u8)
            .collect::<Vec<_>>();
        Self { cold, thrashing }
    }
}

/// Cache-state priming executed on the benchmark's main thread immediately
/// before the timed handoff, so cache contents do not depend on the previous
/// sample's working set and the priming itself is excluded from the latency:
///
/// - hot: nothing; the block stays in L1/L2 from the previous iteration.
/// - warm: one read pass over the block's 64 B lines pulls it into L1/L2.
/// - cold: read stream over a 48 MB buffer (1.5x the 32 MB L3) evicts the block
///   and the encoder state from L3.
/// - thrashing: two linear passes over a 96 MB buffer (3x L3) plus a 4 KB
///   stride pass over it, forcing L3 replacement and TLB miss pressure.
///
/// The buffers are kept small enough to bound the per-sample priming cost while
/// still exceeding L3 on this Ryzen 7 7745HX (L3 32 MB, L2 1 MB/core).
fn prime_cache(state: &str, block: &PcmBlock, buffers: &CacheBuffers) {
    match state {
        "hot" => {}
        "warm" => touch_lines(
            block.samples().as_ptr().cast::<u8>(),
            block.samples().len() * 2,
            64,
        ),
        "cold" => touch_lines(buffers.cold.as_ptr(), buffers.cold.len(), 64),
        "thrashing" => {
            touch_lines(buffers.thrashing.as_ptr(), buffers.thrashing.len(), 64);
            touch_lines(buffers.thrashing.as_ptr(), buffers.thrashing.len(), 64);
            touch_lines(buffers.thrashing.as_ptr(), buffers.thrashing.len(), 4096);
        }
        _ => unreachable!("unknown cache state"),
    }
}

fn matrix_block(frames: usize, seed: u8) -> PcmBlock {
    let samples = (0..frames * 2)
        .map(|index| {
            let phase = (index as u32).wrapping_mul(37) ^ u32::from(seed).wrapping_mul(1_013);
            ((phase % 20_001) as i32 - 10_000) as i16
        })
        .collect();
    PcmBlock::new(samples, Instant::now(), false).unwrap()
}

/// One timed handoff, mirroring the default sender benchmark shapes: the
/// baseline uses two spawn_blocking tasks (pop, then encode) and the candidate
/// one spawn_blocking task (pop + encode). The timer surrounds the whole
/// handoff and excludes the upfront cache priming.
async fn matrix_handoff(
    queue: std::sync::Arc<AudioQueue>,
    encoder: OpusPcmEncoder,
    cancellation: tokio_util::sync::CancellationToken,
    one_task: bool,
    recycled_packets: bool,
) -> (
    OpusPcmEncoder,
    Result<Vec<Vec<u8>>, multicu_computer_use::media::audio::AudioError>,
    Duration,
) {
    let start = Instant::now();
    let (encoder, packets) = if one_task {
        tokio::task::spawn_blocking(move || {
            let mut encoder = encoder;
            let block = queue.pop(Duration::from_millis(20)).unwrap();
            if cancellation.is_cancelled() {
                return (encoder, Ok(Vec::new()));
            }
            let packets = if recycled_packets {
                let mut packets = Vec::with_capacity(2);
                match encoder.encode_into(&block, &mut packets) {
                    Ok(()) => Ok(packets),
                    Err(error) => Err(error),
                }
            } else {
                encoder.encode(&block)
            };
            (encoder, packets)
        })
        .await
        .unwrap()
    } else {
        let block = tokio::task::spawn_blocking(move || queue.pop(Duration::from_millis(20)))
            .await
            .unwrap()
            .unwrap();
        if cancellation.is_cancelled() {
            (encoder, Ok(Vec::new()))
        } else {
            tokio::task::spawn_blocking(move || {
                let mut encoder = encoder;
                let packets = if recycled_packets {
                    let mut packets = Vec::with_capacity(2);
                    match encoder.encode_into(&block, &mut packets) {
                        Ok(()) => Ok(packets),
                        Err(error) => Err(error),
                    }
                } else {
                    encoder.encode(&block)
                };
                (encoder, packets)
            })
            .await
            .unwrap()
        }
    };
    (encoder, packets, start.elapsed())
}

fn benchmark_sender_matrix() {
    let config = MatrixConfig::from_env();
    let pinned = pin_current_thread_to_mask(MATRIX_AFFINITY_MASK);
    let buffers = std::sync::Arc::new(CacheBuffers::new());
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    println!(
        "matrix_environment os={} arch={} pinned_thread_to_cores_4_7={} runtime_workers=2 iterations={} runs={} warmup={} cold_evict_bytes={} thrash_bytes={}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        pinned,
        config.iterations,
        config.runs,
        config.warmup,
        MATRIX_COLD_EVICT_BYTES,
        MATRIX_THRASH_BYTES,
    );
    for run_index in 0..config.runs {
        let variants: Vec<(&str, bool, bool)> = if std::env::var("PERF_MATRIX_RECYCLE").is_ok() {
            vec![("one", true, false), ("one_recycled", true, true)]
        } else {
            vec![("two", false, false), ("one", true, false)]
        };
        for size_frames in MATRIX_SIZES_FRAMES {
            for state in MATRIX_CACHE_STATES {
                for (variant, one_task, recycled_packets) in variants.iter().copied() {
                    for _ in 0..config.warmup {
                        let block = matrix_block(size_frames, 0);
                        let queue = std::sync::Arc::new(AudioQueue::new(1).unwrap());
                        queue.push(block).unwrap();
                        let encoder = OpusPcmEncoder::new().unwrap();
                        let cancellation = tokio_util::sync::CancellationToken::new();
                        let (_, packets, _) = runtime.block_on(matrix_handoff(
                            queue,
                            encoder,
                            cancellation,
                            one_task,
                            recycled_packets,
                        ));
                        black_box(packets.unwrap());
                    }
                    let mut samples = Vec::with_capacity(config.iterations);
                    let start_index = config.run_offset + run_index * config.iterations;
                    for iteration in 0..config.iterations {
                        let seed = (start_index + iteration) as u8;
                        let block = matrix_block(size_frames, seed);
                        // Prime the same sample buffer that the queued block will
                        // expose to the encoder, then move it into the queue.
                        prime_cache(state, &block, &buffers);
                        let queue = std::sync::Arc::new(AudioQueue::new(1).unwrap());
                        queue.push(block).unwrap();
                        let encoder = OpusPcmEncoder::new().unwrap();
                        let cancellation = tokio_util::sync::CancellationToken::new();
                        let (_, packets, elapsed) = runtime.block_on(matrix_handoff(
                            queue,
                            encoder,
                            cancellation,
                            one_task,
                            recycled_packets,
                        ));
                        black_box(packets.unwrap());
                        samples.push(elapsed);
                    }
                    let label = format!("matrix_{run_index}_{size_frames}_{state}_{variant}");
                    println!(
                        "matrix_row run={run_index} size_frames={size_frames} cache_state={state} variant={variant} samples={}",
                        samples.len()
                    );
                    report(&label, samples);
                }
            }
        }
    }
    println!(
        "matrix_scope=local AudioQueue pop + Opus encode handoff with per-sample cache-state priming; excludes RTP write and network"
    );
}

fn benchmark_sender_handoff() {
    let mode = std::env::var("PERF_SENDER_MODE").unwrap_or_else(|_| "both".to_owned());
    assert!(matches!(mode.as_str(), "both" | "two" | "one"));
    let iterations = iterations();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let block = PcmBlock::new(vec![0; FRAME_SAMPLES], Instant::now(), false).unwrap();
        let two_task_queue = std::sync::Arc::new(AudioQueue::new(1).unwrap());
        let one_task_queue = std::sync::Arc::new(AudioQueue::new(1).unwrap());
        let mut two_task_encoder = OpusPcmEncoder::new().unwrap();
        let mut one_task_encoder = OpusPcmEncoder::new().unwrap();
        let cancellation = tokio_util::sync::CancellationToken::new();
        let mut two_task_samples = Vec::with_capacity(iterations);
        let mut one_task_samples = Vec::with_capacity(iterations);

        for iteration in 0..iterations + 100 {
            if mode != "one" {
                two_task_queue.push(block.clone()).unwrap();
                let start = Instant::now();
                let (encoder, packets) = two_task_handoff(
                    std::sync::Arc::clone(&two_task_queue),
                    two_task_encoder,
                    cancellation.clone(),
                )
                .await;
                two_task_encoder = encoder;
                black_box(packets.unwrap());
                if iteration >= 100 {
                    two_task_samples.push(start.elapsed());
                }
            }

            if mode != "two" {
                one_task_queue.push(block.clone()).unwrap();
                let start = Instant::now();
                let (encoder, packets) = one_task_handoff(
                    std::sync::Arc::clone(&one_task_queue),
                    one_task_encoder,
                    cancellation.clone(),
                )
                .await;
                one_task_encoder = encoder;
                black_box(packets.unwrap());
                if iteration >= 100 {
                    one_task_samples.push(start.elapsed());
                }
            }
        }

        if mode != "one" {
            report(
                "sender_queue_pop_plus_encode_two_blocking_tasks",
                two_task_samples,
            );
        }
        if mode != "two" {
            report(
                "sender_queue_pop_plus_encode_one_blocking_task",
                one_task_samples,
            );
        }
        println!(
            "sender_handoff_scope=local queue plus Opus encode; excludes RTP write and network"
        );
    });
}

async fn two_task_handoff(
    queue: std::sync::Arc<AudioQueue>,
    encoder: OpusPcmEncoder,
    cancellation: tokio_util::sync::CancellationToken,
) -> (
    OpusPcmEncoder,
    Result<Vec<Vec<u8>>, multicu_computer_use::media::audio::AudioError>,
) {
    let block = tokio::task::spawn_blocking(move || queue.pop(Duration::from_millis(20)))
        .await
        .unwrap()
        .unwrap();
    if cancellation.is_cancelled() {
        return (encoder, Ok(Vec::new()));
    }
    tokio::task::spawn_blocking(move || {
        let mut encoder = encoder;
        let packets = encoder.encode(&block);
        (encoder, packets)
    })
    .await
    .unwrap()
}

async fn one_task_handoff(
    queue: std::sync::Arc<AudioQueue>,
    encoder: OpusPcmEncoder,
    cancellation: tokio_util::sync::CancellationToken,
) -> (
    OpusPcmEncoder,
    Result<Vec<Vec<u8>>, multicu_computer_use::media::audio::AudioError>,
) {
    tokio::task::spawn_blocking(move || {
        let block = queue.pop(Duration::from_millis(20)).unwrap();
        if cancellation.is_cancelled() {
            return (encoder, Ok(Vec::new()));
        }
        let mut encoder = encoder;
        let packets = encoder.encode(&block);
        (encoder, packets)
    })
    .await
    .unwrap()
}

fn report(name: &str, mut samples: Vec<Duration>) {
    let matrix_raw = std::env::var("PERF_MATRIX_RAW_JSON").is_ok();
    let matrix_samples = matrix_raw.then(|| {
        samples
            .iter()
            .map(|sample| sample.as_nanos().min(u64::MAX as u128) as u64)
            .collect::<Vec<_>>()
    });
    let raw_samples = std::env::var("PERF_RAW_SAMPLES").is_ok();
    let iteration_samples = raw_samples.then(|| samples.clone());
    samples.sort_unstable();
    let total: Duration = samples.iter().copied().sum();
    let mean_ns = total.as_nanos() as f64 / samples.len() as f64;
    let variance_ns = samples
        .iter()
        .map(|sample| {
            let difference = sample.as_nanos() as f64 - mean_ns;
            difference * difference
        })
        .sum::<f64>()
        / samples.len() as f64;
    println!(
        "{name}: p50={}ns p95={}ns p99={}ns p999={}ns p9999={}ns mean={:.1}ns stdev={:.1}ns samples={}",
        percentile(&samples, 5_000).as_nanos(),
        percentile(&samples, 9_500).as_nanos(),
        percentile(&samples, 9_900).as_nanos(),
        percentile(&samples, 9_990).as_nanos(),
        percentile(&samples, 9_999).as_nanos(),
        mean_ns,
        variance_ns.sqrt(),
        samples.len(),
    );
    if raw_samples {
        print!("{name}_raw_ns=[");
        for (index, sample) in iteration_samples.as_ref().unwrap().iter().enumerate() {
            if index != 0 {
                print!(",");
            }
            print!("{}", sample.as_nanos());
        }
        println!("]");
    }
    if let Some(samples) = matrix_samples {
        println!(
            "{name}_raw_json=[{}]",
            samples
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
    }
}

fn percentile(samples: &[Duration], percentile: usize) -> Duration {
    samples[(samples.len() - 1) * percentile / 10_000]
}
