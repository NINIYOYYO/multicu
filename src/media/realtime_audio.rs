//! Persistent Opus codecs connecting bounded PCM queues to negotiated RTP tracks.

use super::{
    audio::{AudioError, AudioQueue, CHANNELS, PcmBlock},
    observation::AudioObservationTap,
};
use bytes::Bytes;
use opura::{
    celt::{FrameSize, input::InputRate},
    decoder::OpusDecoder,
    encoder::{EncodeOptions, OpusEncoder},
    silk::{decoder::PcmChannels, resampler::OutputRate},
};
use rtc::media::Sample;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
    time::{Duration, Instant},
};
use tokio_util::sync::CancellationToken;
use webrtc::media_stream::track_local::{TrackLocal, static_sample::TrackLocalStaticSample};

const FRAME_SAMPLES: usize = 480 * CHANNELS;
const FRAME_DURATION: Duration = Duration::from_millis(10);
const MAX_PACKET_BYTES: usize = 1275;
/// Bounded queue depth between the dedicated audio encode thread and async RTP
/// writer so a brief network stall cannot accumulate unbounded latency.
const ENCODED_BATCH_QUEUE_DEPTH: usize = 4;
/// Idle wait on the dedicated audio encode thread; wakes immediately on push
/// or queue close while keeping cancellation latency bounded.
const AUDIO_POP_TIMEOUT: Duration = Duration::from_millis(100);
/// p50/p95 only need a recent window, and this bounds the drain-boundary
/// memmove that `record` pays once the buffer is full.
const MAX_RECORDED_WRITES: usize = 256;

struct EncodedAudioBatch {
    captured_at: Instant,
    packets: Vec<Vec<u8>>,
}

struct AudioSenderThreadGuard {
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl AudioSenderThreadGuard {
    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AudioSenderThreadGuard {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

pub struct OpusPcmEncoder {
    // Boxed so ownership handoffs through `spawn_blocking` move a pointer
    // instead of the 28 KB codec state on every PCM block.
    encoder: Box<OpusEncoder>,
    pending: Vec<i16>,
}
impl OpusPcmEncoder {
    pub fn new() -> Result<Self, AudioError> {
        Ok(Self {
            encoder: Box::new(
                OpusEncoder::new(InputRate::Khz48, CHANNELS)
                    .map_err(|error| AudioError::Codec(error.to_string()))?,
            ),
            pending: Vec::with_capacity(FRAME_SAMPLES),
        })
    }
    /// Clear buffered PCM and codec prediction state while retaining allocations.
    pub fn reset(&mut self) -> Result<(), AudioError> {
        self.pending.clear();
        self.encoder
            .reset()
            .map_err(|error| AudioError::Codec(error.to_string()))
    }
    /// Reassemble arbitrary device periods into 10 ms Opus frames.
    /// A discontinuity clears partial PCM and resets prediction state.
    /// Uses the transactional Opus path: every error preserves encoder state.
    pub fn encode(&mut self, block: &PcmBlock) -> Result<Vec<Vec<u8>>, AudioError> {
        let mut packets = Vec::new();
        self.encode_impl(block, &mut packets, false)?;
        Ok(packets)
    }
    /// Same as [`Self::encode`], appending packets to a caller-owned buffer so
    /// the sender can reuse its packet vector across PCM blocks. Uses the
    /// in-place Opus path: on a coding error the encoder state is left
    /// partially updated and the caller must discard/reset the encoder.
    pub fn encode_into(
        &mut self,
        block: &PcmBlock,
        packets: &mut Vec<Vec<u8>>,
    ) -> Result<(), AudioError> {
        self.encode_impl(block, packets, true)
    }
    fn encode_impl(
        &mut self,
        block: &PcmBlock,
        packets: &mut Vec<Vec<u8>>,
        in_place: bool,
    ) -> Result<(), AudioError> {
        if block.discontinuity {
            self.reset()?;
        }
        let samples = block.samples();
        if self.pending.is_empty() && samples.len().is_multiple_of(FRAME_SAMPLES) {
            return encode_frames_into(
                &mut self.encoder,
                samples.as_chunks::<FRAME_SAMPLES>().0,
                packets,
                in_place,
            );
        }
        self.pending.extend_from_slice(samples);
        let complete_samples = self.pending.len() / FRAME_SAMPLES * FRAME_SAMPLES;
        if complete_samples == 0 {
            return Ok(());
        }
        encode_frames_into(
            &mut self.encoder,
            self.pending[..complete_samples]
                .as_chunks::<FRAME_SAMPLES>()
                .0,
            packets,
            in_place,
        )?;
        self.pending.drain(..complete_samples);
        Ok(())
    }
}

/// Encode complete 10 ms frames, reusing the caller's packet buffers: each
/// existing packet vector is cleared and refilled instead of a fresh `Vec`
/// being allocated and the encoded slice copied into it.
fn encode_frames_into(
    encoder: &mut OpusEncoder,
    frames: &[[i16; FRAME_SAMPLES]],
    packets: &mut Vec<Vec<u8>>,
    in_place: bool,
) -> Result<(), AudioError> {
    for (index, frame) in frames.iter().enumerate() {
        let encode_packet = |encoder: &mut OpusEncoder, packet: &mut Vec<u8>| {
            let result = if in_place {
                encoder.encode_into_in_place(
                    FrameSize::Ms10,
                    frame,
                    160,
                    EncodeOptions::default(),
                    packet,
                )
            } else {
                encoder.encode_into(
                    FrameSize::Ms10,
                    frame,
                    160,
                    EncodeOptions::default(),
                    packet,
                )
            };
            result.map_err(|error| AudioError::Codec(error.to_string()))
        };
        if let Some(packet) = packets.get_mut(index) {
            encode_packet(encoder, packet)?;
        } else {
            // Growing the outer vector (and its buffer table) is amortized.
            let mut packet = Vec::with_capacity(160);
            encode_packet(encoder, &mut packet)?;
            packets.push(packet);
        }
    }
    // Callers normally drain `packets` after writing; trim any left over from
    // an earlier, longer block so the reused buffers stay valid next time.
    packets.truncate(frames.len());
    Ok(())
}

/// One decoder per remote SSRC. Late/duplicate RTP packets are discarded using
/// wrap-aware sequence arithmetic. Loss resets prediction and marks PCM discontinuity.
pub struct OpusPlaybackReceiver {
    // Boxed so per-packet `spawn_blocking` handoffs move a pointer instead of
    // the 34 KB decoder state.
    decoder: Box<OpusDecoder>,
    queue: Arc<AudioQueue>,
    last_sequence: Option<u16>,
}
impl OpusPlaybackReceiver {
    pub fn new(queue: Arc<AudioQueue>) -> Result<Self, AudioError> {
        Ok(Self {
            decoder: Box::new(Self::decoder()?),
            queue,
            last_sequence: None,
        })
    }
    /// True when `sequence` is a late or duplicate packet relative to the last
    /// accepted sequence (same wrap-aware predicate the decoder uses).
    pub fn is_late_sequence(&self, sequence: u16) -> bool {
        self.last_sequence.is_some_and(|previous| {
            let delta = sequence.wrapping_sub(previous);
            delta == 0 || delta >= 0x8000
        })
    }
    fn decoder() -> Result<OpusDecoder, AudioError> {
        OpusDecoder::new(OutputRate::Khz48, PcmChannels::Stereo)
            .map_err(|error| AudioError::Codec(error.to_string()))
    }
    pub fn push_rtp(
        &mut self,
        sequence: u16,
        payload: &[u8],
        received_at: Instant,
    ) -> Result<bool, AudioError> {
        self.push_rtp_block(sequence, payload, received_at, None)
            .map(|(pushed, _)| pushed)
    }
    /// Decode one RTP packet with a caller-owned recycled PCM buffer (the
    /// buffer returned by the previous call) and push the decoded block into
    /// the playback queue; the returned buffer comes from the queue's spare
    /// pool so the next call can reuse it instead of allocating. The queued
    /// playback blocks are never consumed here — only the playback worker pops
    /// them. Late/duplicate packets are not decoded: the caller's recycled
    /// buffer is returned unchanged so it can be passed on again.
    pub fn push_rtp_block_with_recycled(
        &mut self,
        sequence: u16,
        payload: &[u8],
        received_at: Instant,
        recycled: Option<Vec<i16>>,
    ) -> Result<(bool, Option<Vec<i16>>), AudioError> {
        self.push_rtp_block(sequence, payload, received_at, recycled)
    }
    fn push_rtp_block(
        &mut self,
        sequence: u16,
        payload: &[u8],
        received_at: Instant,
        recycled: Option<Vec<i16>>,
    ) -> Result<(bool, Option<Vec<i16>>), AudioError> {
        if payload.is_empty() || payload.len() > MAX_PACKET_BYTES {
            return Err(AudioError::InvalidPacket);
        }
        let packet = opura::Packet::parse(payload).map_err(|_| AudioError::InvalidPacket)?;
        if packet.duration_samples() > 4800 {
            return Err(AudioError::InvalidPacket);
        }
        let mut discontinuity = false;
        if let Some(previous) = self.last_sequence {
            let delta = sequence.wrapping_sub(previous);
            if delta == 0 || delta >= 0x8000 {
                return Ok((false, recycled));
            }
            if delta != 1 {
                self.decoder.reset();
                discontinuity = true;
            }
        }
        let expected = usize::from(packet.duration_samples()) * CHANNELS;
        // `decode_into` writes every sample in the returned prefix, and the
        // buffer is truncated to that prefix, so no zero-fill is needed.
        let mut pcm = match recycled {
            Some(buffer) => super::audio::resize_for_overwrite(buffer, expected),
            None => self.queue.acquire_buffer_for_overwrite(expected),
        };
        let count = self
            .decoder
            .decode_into_in_place(payload, &mut pcm)
            .map_err(|error| AudioError::Codec(error.to_string()))?;
        pcm.truncate(count);
        let block = PcmBlock::new(pcm, received_at, discontinuity)?;
        // One lock: push the block and take a recycled buffer for the next
        // decode fill, so a repeated decode never allocates while the queue
        // still owns all blocks waiting for playback.
        let next_recycled = self.queue.push_block_and_take_recycled(block)?;
        self.last_sequence = Some(sequence);
        Ok((true, next_recycled))
    }
}

#[derive(Clone, Debug, Default)]
pub struct RealtimeAudioSenderMetrics {
    inner: Arc<std::sync::Mutex<RealtimeAudioSenderMetricsSnapshot>>,
    writes_count: Arc<std::sync::atomic::AtomicUsize>,
    stale_block_drops: Arc<std::sync::atomic::AtomicUsize>,
    stale_packet_drops: Arc<std::sync::atomic::AtomicUsize>,
    write_errors: Arc<std::sync::atomic::AtomicUsize>,
}

#[derive(Clone, Debug, Default)]
pub struct RealtimeAudioSenderMetricsSnapshot {
    pub writes: Vec<RealtimeAudioWriteSample>,
    pub stale_block_drops: u64,
    pub stale_packet_drops: u64,
    pub write_errors: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RealtimeAudioWriteSample {
    pub captured_to_write_age_ns: u64,
    pub write_duration_ns: u64,
}

impl RealtimeAudioSenderMetrics {
    pub fn snapshot(&self) -> RealtimeAudioSenderMetricsSnapshot {
        let mut snapshot = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        snapshot.stale_block_drops = self
            .stale_block_drops
            .load(std::sync::atomic::Ordering::Acquire) as u64;
        snapshot.stale_packet_drops =
            self.stale_packet_drops
                .load(std::sync::atomic::Ordering::Acquire) as u64;
        snapshot.write_errors = self.write_errors.load(std::sync::atomic::Ordering::Acquire) as u64;
        snapshot
    }

    /// Number of successful RTP sample writes recorded so far.
    pub fn writes_count(&self) -> usize {
        self.writes_count.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Return stale block, stale packet, and write error counts without copying samples.
    pub fn drop_counts(&self) -> (usize, usize, usize) {
        (
            self.stale_block_drops
                .load(std::sync::atomic::Ordering::Acquire),
            self.stale_packet_drops
                .load(std::sync::atomic::Ordering::Acquire),
            self.write_errors.load(std::sync::atomic::Ordering::Acquire),
        )
    }

    #[cfg(test)]
    pub(crate) fn record_for_test(&self, age_ns: u64, duration_ns: u64) {
        self.record(RealtimeAudioWriteSample {
            captured_to_write_age_ns: age_ns,
            write_duration_ns: duration_ns,
        });
    }

    fn record(&self, sample: RealtimeAudioWriteSample) {
        let mut snapshot = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let excess = snapshot
            .writes
            .len()
            .saturating_sub(MAX_RECORDED_WRITES - 1);
        if excess > 0 {
            snapshot.writes.drain(..excess.max(MAX_RECORDED_WRITES / 2));
        }
        snapshot.writes.push(sample);
        self.writes_count
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    fn record_stale_block_drop(&self) {
        self.stale_block_drops
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    fn record_stale_packet_drop(&self) {
        self.stale_packet_drops
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    fn record_write_error(&self) {
        self.write_errors
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

pub struct RealtimeAudioSender {
    queue: Arc<AudioQueue>,
    track: Arc<TrackLocalStaticSample>,
    ssrc: u32,
    payload_type: u8,
    maximum_age: Duration,
    encoder: Option<OpusPcmEncoder>,
    metrics: Option<RealtimeAudioSenderMetrics>,
    audio_tap: Option<Arc<AudioObservationTap>>,
}
impl RealtimeAudioSender {
    pub fn new(
        queue: Arc<AudioQueue>,
        track: Arc<TrackLocalStaticSample>,
        ssrc: u32,
        payload_type: u8,
        maximum_age: Duration,
    ) -> Result<Self, AudioError> {
        if !(96..=127).contains(&payload_type) || maximum_age.is_zero() {
            return Err(AudioError::InvalidPacket);
        }
        Ok(Self {
            queue,
            track,
            ssrc,
            payload_type,
            maximum_age,
            encoder: Some(OpusPcmEncoder::new()?),
            metrics: None,
            audio_tap: None,
        })
    }

    /// Attach optional per-packet measurements. Leave unset on production paths
    /// that do not need timing samples.
    pub fn with_metrics(mut self, metrics: RealtimeAudioSenderMetrics) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Tap captured PCM into the model audio observation buffer.
    pub fn with_audio_tap(mut self, tap: Arc<AudioObservationTap>) -> Self {
        self.audio_tap = Some(tap);
        self
    }
    /// Blocking capture waits and Opus encoding run on a dedicated named OS
    /// thread (`multicu-audio-sender`) so OpenH264 bursts on Tokio's blocking
    /// pool cannot preempt 10 ms real-time audio. Queues remain bounded and
    /// cancellation stops and joins the worker cleanly.
    pub async fn run(mut self, cancellation: CancellationToken) -> Result<(), AudioError> {
        if !self
            .track
            .track()
            .await
            .ssrcs()
            .any(|ssrc| ssrc == self.ssrc)
        {
            return Err(AudioError::Device(format!(
                "audio track has no binding for SSRC {}",
                self.ssrc
            )));
        }
        let mut encoder = self.encoder.take().expect("owned audio encoder");
        let queue = Arc::clone(&self.queue);
        let maximum_age = self.maximum_age;
        let worker_cancellation = cancellation.clone();
        let metrics = self.metrics.clone();
        let audio_tap = self.audio_tap.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let reset_encoder = Arc::new(AtomicBool::new(false));
        let worker_reset = Arc::clone(&reset_encoder);
        let (encoded_tx, mut encoded_rx) = tokio::sync::mpsc::channel::<
            Result<EncodedAudioBatch, AudioError>,
        >(ENCODED_BATCH_QUEUE_DEPTH);
        let (recycle_tx, recycle_rx) =
            std_mpsc::sync_channel::<Vec<Vec<u8>>>(ENCODED_BATCH_QUEUE_DEPTH);
        let worker_recycle_tx = recycle_tx.clone();

        let handle = std::thread::Builder::new()
            .name("multicu-audio-sender".into())
            .spawn(move || {
                while !worker_stop.load(Ordering::Acquire) && !worker_cancellation.is_cancelled() {
                    if worker_reset.swap(false, Ordering::AcqRel)
                        && let Err(error) = encoder.reset()
                    {
                        let _ = encoded_tx.blocking_send(Err(error));
                        return;
                    }
                    let Some(block) = queue.pop(AUDIO_POP_TIMEOUT) else {
                        if queue.is_closed() {
                            return;
                        }
                        continue;
                    };
                    if worker_stop.load(Ordering::Acquire) || worker_cancellation.is_cancelled() {
                        queue.recycle_buffer(block.into_samples());
                        return;
                    }
                    if block.captured_at.elapsed() > maximum_age {
                        if let Some(metrics) = &metrics {
                            metrics.record_stale_block_drop();
                        }
                        queue.recycle_buffer(block.into_samples());
                        if let Err(error) = encoder.reset() {
                            let _ = encoded_tx.blocking_send(Err(error));
                            return;
                        }
                        continue;
                    }
                    let captured_at = block.captured_at;
                    let mut packets = recycle_rx
                        .try_recv()
                        .unwrap_or_else(|_| Vec::with_capacity(2));
                    let encode_result = encoder.encode_into(&block, &mut packets);
                    if encode_result.is_ok()
                        && let Some(tap) = &audio_tap
                    {
                        // Push to the observation tap only after Opus encoding
                        // so an `observe` WAV snapshot never stalls the 10 ms path.
                        tap.push_stereo(block.samples());
                    }
                    // Encoding no longer needs the PCM buffer; return it to the
                    // queue's bounded pool so the next WASAPI capture can reuse it.
                    queue.recycle_buffer(block.into_samples());
                    if let Err(error) = encode_result {
                        let _ = encoded_tx.blocking_send(Err(error));
                        return;
                    }
                    if packets.is_empty() {
                        let _ = worker_recycle_tx.try_send(packets);
                        continue;
                    }
                    if encoded_tx
                        .blocking_send(Ok(EncodedAudioBatch {
                            captured_at,
                            packets,
                        }))
                        .is_err()
                    {
                        return;
                    }
                }
            })
            .map_err(|error| AudioError::Worker(format!("spawn audio sender thread: {error}")))?;
        let mut guard = AudioSenderThreadGuard {
            stop,
            join: Some(handle),
        };

        let result = loop {
            let received = tokio::select! {
                _ = cancellation.cancelled() => break Ok(()),
                item = encoded_rx.recv() => item,
            };
            let Some(batch) = received else {
                break Ok(());
            };
            let EncodedAudioBatch {
                captured_at,
                mut packets,
            } = match batch {
                Ok(batch) => batch,
                Err(error) => break Err(error),
            };
            let mut write_error: Option<AudioError> = None;
            for packet in packets.drain(..) {
                // Encoding and previous writes may have consumed the freshness budget.
                if captured_at.elapsed() > self.maximum_age {
                    if let Some(metrics) = &self.metrics {
                        metrics.record_stale_packet_drop();
                    }
                    reset_encoder.store(true, Ordering::Release);
                    break;
                }
                let started_at = Instant::now();
                let write_started = self.metrics.as_ref().map(|_| Instant::now());
                let sample = Sample {
                    data: Bytes::from(packet),
                    duration: FRAME_DURATION,
                    ..Sample::new(started_at)
                };
                let captured_to_write_age_ns = self
                    .metrics
                    .as_ref()
                    .map(|_| captured_at.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                let result = tokio::select! {
                    _ = cancellation.cancelled() => break,
                    result = self.track.write_sample(self.ssrc, self.payload_type, &sample, &[]) => result,
                };
                if let Err(error) = result {
                    if let Some(metrics) = &self.metrics {
                        metrics.record_write_error();
                    }
                    write_error = Some(AudioError::Device(format!("audio RTP: {error}")));
                    break;
                }
                if let Some(metrics) = &self.metrics {
                    metrics.record(RealtimeAudioWriteSample {
                        captured_to_write_age_ns: captured_to_write_age_ns
                            .expect("metrics enabled"),
                        write_duration_ns: write_started
                            .expect("metrics enabled")
                            .elapsed()
                            .as_nanos()
                            .min(u64::MAX as u128)
                            as u64,
                    });
                }
            }
            let _ = recycle_tx.try_send(packets);
            if let Some(error) = write_error {
                break Err(error);
            }
            if cancellation.is_cancelled() {
                break Ok(());
            }
        };

        // Drop the receiver before joining so any blocked `blocking_send`
        // wakes immediately on shutdown.
        drop(encoded_rx);
        guard.stop.store(true, Ordering::Release);
        let _ = tokio::task::spawn_blocking(move || guard.stop_and_join()).await;
        result
    }
}
