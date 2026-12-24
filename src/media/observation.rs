//! Model-facing observation sampling.
//!
//! `LatestFrameMailbox` -> bounded sampler -> JPEG payload for inference
//! adapters. It is deliberately model-neutral: the adapter receives a
//! sampled frame plus the capture sequence (`observation_id`) that actions
//! must cite. A slow model cannot build a backlog because only one sample is
//! produced per `interval` and the newest frame is always used.

use std::collections::VecDeque;
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

use jpeg_encoder::{ColorType, Encoder};

use super::{FramePixels, LatestFrameMailbox};

/// Sample rate of the mono PCM sent to the model (`input_audio` WAV).
pub const AUDIO_MODEL_SAMPLE_RATE: u32 = 16_000;
/// Sample rate delivered by WASAPI capture (`PcmBlock`).
pub const AUDIO_CAPTURE_SAMPLE_RATE: u32 = 48_000;
/// Default peak amplitude floor (-40 dBFS) for the simple energy VAD: blocks
/// below this level are treated as silence and no audio part is attached.
pub const AUDIO_DEFAULT_SILENCE_PEAK: u16 = 300;
/// Default observation audio window length in milliseconds (500 ms ≈ 8,000
/// mono 16 kHz samples).
pub const AUDIO_DEFAULT_WINDOW_MS: u32 = 500;
/// Minimum window accepted by [`AudioObservationTap::with_window_ms`].
pub const AUDIO_MIN_WINDOW_MS: u32 = 100;
/// Maximum window accepted by [`AudioObservationTap::with_window_ms`].
pub const AUDIO_MAX_WINDOW_MS: u32 = 1000;
/// Tile grid columns for deterministic frame-diff bitmaps (16x10 = 160 tiles).
pub const DIFF_GRID_COLS: u8 = 16;
/// Tile grid rows for deterministic frame-diff bitmaps (16x10 = 160 tiles).
pub const DIFF_GRID_ROWS: u8 = 10;
/// Default per-pixel luma delta threshold to filter capture/compression jitter.
pub const DIFF_DEFAULT_DELTA_THRESH: u8 = 16;
/// Default minimum changed pixels inside a tile to mark the tile dirty.
pub const DIFF_DEFAULT_MIN_CHANGED_PIXELS: u16 = 12;
/// Default heartbeat interval forcing a keyframe even on a static screen.
pub const DIFF_DEFAULT_HEARTBEAT_MS: u64 = 1000;

/// Deterministic tile-level frame diff metadata produced by the sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ObservationDiffMeta {
    pub prev_observation_id: Option<u64>,
    pub is_keyframe: bool,
    pub grid_cols: u8,
    pub grid_rows: u8,
    /// 160-bit dirty tile bitmap (`diff_mask[0]` bits 0..64, `[1]` 64..128,
    /// `[2]` 128..160).
    pub diff_mask: [u64; 3],
    pub changed_tiles: u16,
    /// Changed tile ratio in basis points (`0..=10000`).
    pub change_ratio_bps: u16,
    /// Bounding box `[x0, y0, x1, y1]` of dirty tiles in `0..=1000` normalized
    /// coordinates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_bbox: Option<[u16; 4]>,
}

impl ObservationDiffMeta {
    /// Encode `diff_mask` as 48 lowercase hex characters (`mask[0]`, `mask[1]`,
    /// `mask[2]`).
    pub fn diff_mask_hex(&self) -> String {
        format!(
            "{:016x}{:016x}{:016x}",
            self.diff_mask[0], self.diff_mask[1], self.diff_mask[2]
        )
    }
}

/// Latest-window PCM tap for model audio input.
///
/// WASAPI capture produces interleaved stereo 48 kHz `i16` blocks. The tap
/// downmixes to mono and decimates 48 kHz -> 16 kHz (3-sample box average,
/// phase retained across block boundaries) into a bounded ring holding the
/// newest `window_ms`. [`Self::snapshot_wav`] renders the current window as a
/// RIFF/WAVE (PCM16 mono 16 kHz) payload for OpenAI-compatible
/// `input_audio`, or `None` when the window is silent (energy VAD).
pub struct AudioObservationTap {
    window_samples: usize,
    silence_peak: u16,
    audio_source: Option<String>,
    state: Mutex<AudioTapState>,
}

struct AudioTapState {
    ring: VecDeque<i16>,
    pending: [i16; 2],
    pending_len: u8,
}

impl Default for AudioObservationTap {
    fn default() -> Self {
        Self::new(AUDIO_DEFAULT_WINDOW_MS)
    }
}

impl AudioObservationTap {
    /// `window_ms` is the amount of most-recent audio attached per observation.
    pub fn new(window_ms: u32) -> Self {
        let samples = AUDIO_MODEL_SAMPLE_RATE as usize * window_ms.max(20) as usize / 1000;
        let window_samples = samples.max(1);
        Self {
            window_samples,
            silence_peak: AUDIO_DEFAULT_SILENCE_PEAK,
            audio_source: None,
            state: Mutex::new(AudioTapState {
                ring: VecDeque::with_capacity(window_samples),
                pending: [0; 2],
                pending_len: 0,
            }),
        }
    }

    /// Reconfigure the retained audio window length in milliseconds, clamped
    /// to [`AUDIO_MIN_WINDOW_MS`]..=[`AUDIO_MAX_WINDOW_MS`] (`100..=1000`).
    ///
    /// Defaults to [`AUDIO_DEFAULT_WINDOW_MS`] (`500` ms). Reducing the window
    /// immediately trims older samples so only the newest `window_ms` remains.
    pub fn with_window_ms(mut self, window_ms: u32) -> Self {
        let clamped = window_ms.clamp(AUDIO_MIN_WINDOW_MS, AUDIO_MAX_WINDOW_MS);
        let window_samples = (AUDIO_MODEL_SAMPLE_RATE as usize * clamped as usize / 1000).max(1);
        self.window_samples = window_samples;
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.ring.len() > window_samples {
            let drop_n = guard.ring.len() - window_samples;
            guard.ring.drain(..drop_n);
        } else if guard.ring.capacity() < window_samples {
            let additional = window_samples - guard.ring.len();
            guard.ring.reserve(additional);
        }
        drop(guard);
        self
    }

    /// Current retained audio window length in milliseconds.
    pub fn window_ms(&self) -> u32 {
        (self.window_samples * 1000 / AUDIO_MODEL_SAMPLE_RATE as usize) as u32
    }

    pub fn with_silence_peak(mut self, peak: u16) -> Self {
        self.silence_peak = peak;
        self
    }

    /// Tag observations produced by this tap with an audio source (`"mic"` or
    /// `"loopback"`).
    pub fn with_audio_source(mut self, source: impl Into<String>) -> Self {
        self.audio_source = Some(source.into());
        self
    }

    pub fn audio_source(&self) -> Option<&str> {
        self.audio_source.as_deref()
    }

    /// Feed interleaved stereo 48 kHz `i16` capture samples.
    pub fn push_stereo(&self, samples: &[i16]) {
        if samples.len() < 2 {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let AudioTapState {
            ring,
            pending,
            pending_len,
        } = &mut *guard;
        let cap = self.window_samples;
        let push_sample = |ring: &mut VecDeque<i16>, sample: i16| {
            if ring.len() == cap {
                ring.pop_front();
            }
            ring.push_back(sample);
        };

        let mut iter = samples.as_chunks::<2>().0;
        if *pending_len > 0 {
            let need = (3 - usize::from(*pending_len)).min(iter.len());
            for pair in &iter[..need] {
                let mono = ((i32::from(pair[0]) + i32::from(pair[1])) / 2) as i16;
                pending[usize::from(*pending_len)] = mono;
                *pending_len += 1;
                if *pending_len == 3 {
                    let sum = i32::from(pending[0]) + i32::from(pending[1]) + i32::from(mono);
                    push_sample(ring, (sum / 3) as i16);
                    *pending_len = 0;
                    break;
                }
            }
            iter = &iter[need..];
        }

        let (triples, rem) = iter.as_chunks::<3>();
        if !triples.is_empty() {
            let total = ring.len().saturating_add(triples.len());
            if total > cap {
                let drop_n = (total - cap).min(ring.len());
                ring.drain(..drop_n);
            }
            for t in triples {
                let m0 = (i32::from(t[0][0]) + i32::from(t[0][1])) / 2;
                let m1 = (i32::from(t[1][0]) + i32::from(t[1][1])) / 2;
                let m2 = (i32::from(t[2][0]) + i32::from(t[2][1])) / 2;
                push_sample(ring, ((m0 + m1 + m2) / 3) as i16);
            }
        }
        for pair in rem {
            let mono = ((i32::from(pair[0]) + i32::from(pair[1])) / 2) as i16;
            pending[usize::from(*pending_len)] = mono;
            *pending_len += 1;
        }
    }

    /// Render the newest window as WAV, or `None` when empty/silent.
    pub fn snapshot_wav(&self) -> Option<Vec<u8>> {
        let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.ring.is_empty() {
            return None;
        }
        let (s1, s2) = guard.ring.as_slices();
        let mut peak = 0i16;
        for &sample in s1 {
            peak = peak.max(sample.saturating_abs());
        }
        for &sample in s2 {
            peak = peak.max(sample.saturating_abs());
        }
        if i32::from(peak) < i32::from(self.silence_peak) {
            return None;
        }
        let data_len = guard.ring.len() * 2;
        let mut wav = Vec::with_capacity(44 + data_len);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&AUDIO_MODEL_SAMPLE_RATE.to_le_bytes());
        wav.extend_from_slice(&(AUDIO_MODEL_SAMPLE_RATE * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_len as u32).to_le_bytes());
        let pcm_at = wav.len();
        wav.resize(pcm_at + data_len, 0);
        let (dst1, dst2) = wav[pcm_at..].split_at_mut(s1.len() * 2);
        for (destination, &sample) in dst1.as_chunks_mut::<2>().0.iter_mut().zip(s1) {
            *destination = sample.to_le_bytes();
        }
        for (destination, &sample) in dst2.as_chunks_mut::<2>().0.iter_mut().zip(s2) {
            *destination = sample.to_le_bytes();
        }
        Some(wav)
    }
}

/// Configuration for the model observation sampler.
#[derive(Clone, Copy, Debug)]
pub struct SamplerConfig {
    /// Minimum interval between samples (100 ms for 10 Hz).
    pub interval: Duration,
    /// Frames older than this are dropped instead of sent to a model.
    pub max_frame_age: Duration,
    /// Optional target size; smaller targets reduce model prompt tokens and
    /// JPEG cost. `None` sends the captured dimensions.
    pub target: Option<(u32, u32)>,
    /// JPEG quality (1..=100).
    pub quality: u8,
    /// Maximum accepted captured pixels; larger frames are an error.
    pub max_pixels: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_millis(100),
            max_frame_age: Duration::from_millis(500),
            target: Some((320, 200)),
            quality: 80,
            // Matches the capture ceiling in `realtime/desktop.rs`
            // (3840x2160): a 1080p/4K window must still be observable for
            // the model loop. With a downscale target only the target-sized
            // pixel grid is sampled, so source resolution does not change
            // the per-sample scan work.
            max_pixels: 3840 * 2160,
        }
    }
}

impl SamplerConfig {
    /// CUDAGraph-aligned Ring-1 HD preset (`1024x576`, matching `(576, 1024)`).
    pub fn ring1_hd() -> Self {
        Self {
            target: Some((1024, 576)),
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct Observation {
    /// Mailbox sequence of the captured frame. Use it as `observation_id`
    /// when proposing an action derived from this observation.
    pub observation_id: u64,
    /// Encoded JPEG (RGB, baseline) for `data:image/jpeg;base64,...`.
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Dimensions of the captured frame before downscaling. Gateways use it to
    /// map observation-pixel action coordinates back to window client pixels.
    pub source_width: u32,
    pub source_height: u32,
    pub captured_at: Instant,
    /// Optional WAV (PCM16 mono 16 kHz) of the newest non-silent audio window.
    pub audio_wav: Option<Vec<u8>>,
    /// Deterministic tile-level frame diff against the previous sampled frame.
    pub diff: Option<ObservationDiffMeta>,
    /// Optional pre-encoded base64 JPEG payload (avoids re-encoding in adapters).
    pub image_base64: Option<String>,
    /// Optional pre-encoded base64 WAV payload (avoids re-encoding in adapters).
    pub audio_base64: Option<String>,
    /// Optional audio capture source tag (`"mic"` or `"loopback"`).
    pub audio_source: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct SamplerSnapshot {
    pub sampled: u64,
    pub stale_drops: u64,
    pub encode_errors: u64,
    pub skipped_pacing: u64,
    pub empty: u64,
    pub last_observation_id: u64,
    pub mean_encode_ns: u64,
}

#[derive(Default)]
struct SamplerScratch {
    rgb: Vec<u8>,
    curr_luma: Vec<u8>,
    x_offsets: Vec<usize>,
    x_offsets_dims: (u32, u32),
}

struct SamplerState {
    last_sample: Instant,
    prev_luma: Vec<u8>,
    prev_dims: (u32, u32),
    prev_observation_id: Option<u64>,
    last_keyframe_at: Option<Instant>,
    scratch: SamplerScratch,
}

/// Latest-frame mailbox + pacing gate + JPEG encode. Only one sample is kept.
pub struct ObservationSampler {
    mailbox: Arc<LatestFrameMailbox>,
    config: Mutex<SamplerConfig>,
    state: Mutex<SamplerState>,
    audio: Option<Arc<AudioObservationTap>>,
    sampled: AtomicU64,
    stale_drops: AtomicU64,
    encode_errors: AtomicU64,
    skipped_pacing: AtomicU64,
    empty: AtomicU64,
    latest_id: AtomicU64,
    encode_ns_total: AtomicU64,
    encode_count: AtomicU64,
}

impl ObservationSampler {
    pub fn new(mailbox: Arc<LatestFrameMailbox>, config: SamplerConfig) -> Self {
        let now = Instant::now();
        Self {
            mailbox,
            config: Mutex::new(config),
            state: Mutex::new(SamplerState {
                last_sample: now.checked_sub(config.interval).unwrap_or(now),
                prev_luma: Vec::new(),
                prev_dims: (0, 0),
                prev_observation_id: None,
                last_keyframe_at: None,
                scratch: SamplerScratch::default(),
            }),
            audio: None,
            sampled: AtomicU64::new(0),
            stale_drops: AtomicU64::new(0),
            encode_errors: AtomicU64::new(0),
            skipped_pacing: AtomicU64::new(0),
            empty: AtomicU64::new(0),
            latest_id: AtomicU64::new(0),
            encode_ns_total: AtomicU64::new(0),
            encode_count: AtomicU64::new(0),
        }
    }

    /// Attach the capture audio tap so observations carry a WAV window when
    /// non-silent (`input_audio` for omni models).
    pub fn with_audio(mut self, audio: Arc<AudioObservationTap>) -> Self {
        self.audio = Some(audio);
        self
    }

    pub fn config(&self) -> SamplerConfig {
        *self.config.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Inference-side tuning: change the pacing interval and/or target size.
    pub fn set_pacing(&self, interval: Option<Duration>, target: Option<(u32, u32)>) {
        let mut config = self.config.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(interval) = interval {
            config.interval = interval.max(Duration::from_millis(20));
        }
        if let Some(target) = target {
            config.target = Some(target);
        }
    }

    pub fn mailbox(&self) -> Arc<LatestFrameMailbox> {
        Arc::clone(&self.mailbox)
    }

    pub fn interval(&self) -> Duration {
        self.config().interval
    }

    /// Return the elapsed time since the last sample was attempted.
    pub fn since_last_sample(&self) -> Duration {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last_sample
            .elapsed()
    }

    /// Test/benchmark hook: move the pacing clock back as if the last sample
    /// happened `elapsed` ago.
    pub fn backdate(&self, elapsed: Duration) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.last_sample = Instant::now()
            .checked_sub(elapsed)
            .unwrap_or_else(Instant::now);
    }

    /// Sample immediately if the pacing interval elapsed and the newest frame
    /// is fresh; returns `None` when the caller should wait.
    pub fn try_sample(&self, now: Instant) -> Option<Observation> {
        let config = self.config();
        {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if now.duration_since(state.last_sample) < config.interval {
                return None;
            }
            // Claim the pacing slot before releasing the lock so concurrent
            // callers back off immediately instead of blocking behind this
            // sample's mailbox read and JPEG encode.
            state.last_sample = now;
        }
        let Some(snapshot) = self.mailbox.latest() else {
            self.empty.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        if snapshot.age_at(now) > config.max_frame_age {
            self.mailbox.recycle_pixels(snapshot.pixels);
            self.stale_drops.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let (source_width, source_height) = snapshot.pixels.dimensions();
        let (width, height) = (source_width, source_height);
        if u64::from(width) * u64::from(height) > config.max_pixels {
            self.mailbox.recycle_pixels(snapshot.pixels);
            self.encode_errors.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let encode_started = Instant::now();
        let mut scratch = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut state.scratch)
        };
        let encoded = encode_snapshot_jpeg_with_luma(
            &snapshot.pixels,
            config.target,
            config.quality,
            &mut scratch,
        );
        let encode_ns = encode_started
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        let sequence = snapshot.sequence;
        let captured_at = snapshot.captured_at;
        self.mailbox.recycle_pixels(snapshot.pixels);
        let Ok((width, height, jpeg)) = encoded else {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.scratch = scratch;
            self.encode_errors.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let diff = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let heartbeat_due = state.last_keyframe_at.is_none_or(|last| {
                now.saturating_duration_since(last)
                    >= Duration::from_millis(DIFF_DEFAULT_HEARTBEAT_MS)
            });
            let meta = compute_tile_diff(
                &scratch.curr_luma,
                &state.prev_luma,
                (width, height),
                state.prev_dims,
                state.prev_observation_id,
                heartbeat_due,
                DIFF_DEFAULT_DELTA_THRESH,
                DIFF_DEFAULT_MIN_CHANGED_PIXELS,
            );
            // Swap buffers instead of freeing/re-allocating luma planes each sample.
            std::mem::swap(&mut state.prev_luma, &mut scratch.curr_luma);
            state.scratch = scratch;
            state.prev_dims = (width, height);
            state.prev_observation_id = Some(sequence);
            if meta.is_keyframe {
                state.last_keyframe_at = Some(now);
            }
            meta
        };
        self.sampled.fetch_add(1, Ordering::Relaxed);
        self.latest_id.store(sequence, Ordering::Release);
        self.encode_ns_total.fetch_add(encode_ns, Ordering::Relaxed);
        self.encode_count.fetch_add(1, Ordering::Relaxed);
        let audio_wav = self.audio.as_ref().and_then(|tap| tap.snapshot_wav());
        let audio_source = if audio_wav.is_some() {
            self.audio
                .as_ref()
                .and_then(|tap| tap.audio_source().map(str::to_owned))
        } else {
            None
        };
        Some(Observation {
            observation_id: sequence,
            jpeg,
            width,
            height,
            source_width,
            source_height,
            captured_at,
            audio_wav,
            diff: Some(diff),
            image_base64: None,
            audio_base64: None,
            audio_source,
        })
    }

    /// Wait for the pacing deadline or cancellation, then sample the newest
    /// frame. Returns `None` only when cancelled or the mailbox closes.
    pub async fn next_sample(
        &self,
        cancellation: &tokio_util::sync::CancellationToken,
    ) -> Option<Observation> {
        loop {
            if cancellation.is_cancelled() || self.mailbox.is_closed() {
                return None;
            }
            let now = Instant::now();
            if let Some(observation) = self.try_sample(now) {
                return Some(observation);
            }
            let config = self.config();
            let previous = self
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .last_sample
                .elapsed();
            if previous < config.interval {
                let wait = config.interval - previous;
                tokio::select! {
                    () = cancellation.cancelled() => {}
                    () = tokio::time::sleep(wait) => {}
                    () = self.mailbox.wait_closed_async() => {}
                }
            } else {
                // Missing or stale frame: wait asynchronously on mailbox
                // notification with a bounded 5 ms fallback, avoiding
                // per-wait `spawn_blocking` tasks and thread leaks on cancel.
                self.skipped_pacing.fetch_add(1, Ordering::Relaxed);
                let after_seq = {
                    let seq = self.mailbox.latest_sequence();
                    if seq > 0 {
                        seq
                    } else {
                        self.latest_id.load(Ordering::Acquire)
                    }
                };
                tokio::select! {
                    () = cancellation.cancelled() => {}
                    () = tokio::time::sleep(Duration::from_millis(5)) => {}
                    () = self.mailbox.wait_after_async(after_seq) => {}
                }
            }
        }
    }

    pub fn snapshot(&self) -> SamplerSnapshot {
        let count = self.encode_count.load(Ordering::Relaxed);
        SamplerSnapshot {
            sampled: self.sampled.load(Ordering::Relaxed),
            stale_drops: self.stale_drops.load(Ordering::Relaxed),
            encode_errors: self.encode_errors.load(Ordering::Relaxed),
            skipped_pacing: self.skipped_pacing.load(Ordering::Relaxed),
            empty: self.empty.load(Ordering::Relaxed),
            last_observation_id: self.latest_id.load(Ordering::Acquire),
            mean_encode_ns: self
                .encode_ns_total
                .load(Ordering::Relaxed)
                .checked_div(count)
                .unwrap_or(0),
        }
    }
}

#[inline]
fn rgb_to_luma(r: u8, g: u8, b: u8) -> u8 {
    ((u16::from(r) * 77 + u16::from(g) * 150 + u16::from(b) * 29) >> 8) as u8
}

/// Compute deterministic `16x10` tile diff metadata between two luma planes.
#[allow(clippy::too_many_arguments)]
pub fn compute_tile_diff(
    curr_luma: &[u8],
    prev_luma: &[u8],
    dims: (u32, u32),
    prev_dims: (u32, u32),
    prev_observation_id: Option<u64>,
    force_keyframe: bool,
    delta_thresh: u8,
    min_changed_pixels: u16,
) -> ObservationDiffMeta {
    let cols = usize::from(DIFF_GRID_COLS);
    let rows = usize::from(DIFF_GRID_ROWS);
    let total_tiles = cols * rows;
    let expected = dims.0 as usize * dims.1 as usize;
    let same_layout = dims == prev_dims
        && dims.0 > 0
        && dims.1 > 0
        && curr_luma.len() == expected
        && prev_luma.len() == expected
        && prev_observation_id.is_some();

    if !same_layout {
        let mut mask = [0u64; 3];
        mask[0] = u64::MAX;
        mask[1] = u64::MAX;
        mask[2] = (1u64 << (total_tiles - 128)) - 1;
        return ObservationDiffMeta {
            prev_observation_id,
            is_keyframe: true,
            grid_cols: DIFF_GRID_COLS,
            grid_rows: DIFF_GRID_ROWS,
            diff_mask: mask,
            changed_tiles: total_tiles as u16,
            change_ratio_bps: 10_000,
            changed_bbox: Some([0, 0, 1000, 1000]),
        };
    }

    let w = dims.0 as usize;
    let h = dims.1 as usize;
    let mut mask = [0u64; 3];
    let mut changed_tiles = 0u16;
    let mut min_col = cols;
    let mut max_col = 0usize;
    let mut min_row = rows;
    let mut max_row = 0usize;

    for ty in 0..rows {
        let y0 = ty * h / rows;
        let y1 = ((ty + 1) * h / rows).max(y0 + 1).min(h);
        for tx in 0..cols {
            let x0 = tx * w / cols;
            let x1 = ((tx + 1) * w / cols).max(x0 + 1).min(w);
            let mut changed_px = 0u16;
            'tile: for y in y0..y1 {
                let row_off = y * w;
                let c_row = &curr_luma[row_off + x0..row_off + x1];
                let p_row = &prev_luma[row_off + x0..row_off + x1];
                // Slice comparison without an inner-loop branch lets LLVM auto-vectorize.
                let mut row_changed = 0u16;
                for (&c, &p) in c_row.iter().zip(p_row) {
                    row_changed += u16::from(c.abs_diff(p) >= delta_thresh);
                }
                changed_px = changed_px.saturating_add(row_changed);
                if changed_px >= min_changed_pixels {
                    break 'tile;
                }
            }
            if changed_px >= min_changed_pixels {
                let bit = ty * cols + tx;
                mask[bit / 64] |= 1u64 << (bit % 64);
                changed_tiles += 1;
                min_col = min_col.min(tx);
                max_col = max_col.max(tx);
                min_row = min_row.min(ty);
                max_row = max_row.max(ty);
            }
        }
    }

    let changed_bbox = if changed_tiles > 0 {
        let x0 = ((min_col * 1000) / cols) as u16;
        let y0 = ((min_row * 1000) / rows) as u16;
        let x1 = (((max_col + 1) * 1000) / cols).min(1000) as u16;
        let y1 = (((max_row + 1) * 1000) / rows).min(1000) as u16;
        Some([x0, y0, x1, y1])
    } else {
        None
    };

    let change_ratio_bps = ((u32::from(changed_tiles) * 10_000) / total_tiles as u32) as u16;
    ObservationDiffMeta {
        prev_observation_id,
        is_keyframe: force_keyframe,
        grid_cols: DIFF_GRID_COLS,
        grid_rows: DIFF_GRID_ROWS,
        diff_mask: mask,
        changed_tiles,
        change_ratio_bps,
        changed_bbox,
    }
}

/// Encode a mailbox snapshot as JPEG, optionally resized to `target`.
/// The snapshot is borrowed; `Mapped` padding is stripped only if present.
pub fn encode_snapshot_jpeg(
    pixels: &FramePixels,
    target: Option<(u32, u32)>,
    quality: u8,
) -> Result<(u32, u32, Vec<u8>), String> {
    let mut scratch = SamplerScratch::default();
    encode_snapshot_jpeg_with_luma(pixels, target, quality, &mut scratch)
}

fn encode_snapshot_jpeg_with_luma(
    pixels: &FramePixels,
    target: Option<(u32, u32)>,
    quality: u8,
    scratch: &mut SamplerScratch,
) -> Result<(u32, u32, Vec<u8>), String> {
    let (src_w, src_h) = pixels.dimensions();
    if src_w == 0 || src_h == 0 {
        return Err("empty frame".into());
    }
    let row_bytes = src_w as usize * 4;
    let raw: &[u8] = match pixels {
        FramePixels::Bgra(frame) => frame.bgra.as_slice(),
        FramePixels::Mapped(frame) => frame.raw_bytes(),
    };
    let pitch = match pixels {
        FramePixels::Bgra(_) => row_bytes,
        FramePixels::Mapped(frame) => frame.row_pitch,
    };
    if pitch < row_bytes || raw.len() < pitch.saturating_mul(src_h as usize) {
        return Err("frame buffer shorter than dimensions".into());
    }
    let (out_w, out_h) = target.unwrap_or((src_w, src_h));
    if out_w == 0 || out_h == 0 || src_w == 0 || src_h == 0 {
        return Err("empty target".into());
    }
    if (out_w, out_h) == (src_w, src_h) {
        let pixel_count = out_w as usize * out_h as usize;
        scratch.curr_luma.clear();
        scratch.curr_luma.reserve(pixel_count);
        // Encode the destination in one direct pass: BGRA->RGBA + luma into the
        // reused RGB scratch (or directly from the source when compact).
        let mut output = Vec::with_capacity(pixel_count * 3 / 8 + 1024);
        if pitch == row_bytes {
            let slice = &raw[..pixel_count * 4];
            for px in slice.as_chunks::<4>().0 {
                scratch.curr_luma.push(rgb_to_luma(px[2], px[1], px[0]));
            }
            Encoder::new(&mut output, quality)
                .encode(slice, out_w as u16, out_h as u16, ColorType::Bgra)
                .map_err(|error| format!("jpeg encode failed: {error}"))?;
        } else {
            // Strip row padding into the reused RGB scratch without zero-fill.
            scratch.rgb.clear();
            scratch.rgb.reserve(pixel_count * 3);
            for source in raw.chunks_exact(pitch).take(out_h as usize) {
                let row = &source[..row_bytes];
                for px in row.as_chunks::<4>().0 {
                    scratch.rgb.extend_from_slice(&[px[2], px[1], px[0]]);
                    scratch.curr_luma.push(rgb_to_luma(px[2], px[1], px[0]));
                }
            }
            Encoder::new(&mut output, quality)
                .encode(&scratch.rgb, out_w as u16, out_h as u16, ColorType::Rgb)
                .map_err(|error| format!("jpeg encode failed: {error}"))?;
        }
        return Ok((out_w, out_h, output));
    }
    let out_w_usize = out_w as usize;
    let out_h_usize = out_h as usize;
    let src_w_usize = src_w as usize;
    let src_h_usize = src_h as usize;
    if scratch.x_offsets_dims != (src_w, out_w) {
        scratch.x_offsets.clear();
        scratch.x_offsets.reserve(out_w_usize);
        for x in 0..out_w_usize {
            scratch
                .x_offsets
                .push(((x * src_w_usize) / out_w_usize).min(src_w_usize - 1));
        }
        scratch.x_offsets_dims = (src_w, out_w);
    }
    let rgb_len = out_w_usize * out_h_usize * 3;
    let luma_len = out_w_usize * out_h_usize;
    scratch.rgb.clear();
    scratch.rgb.reserve(rgb_len);
    scratch.curr_luma.clear();
    scratch.curr_luma.reserve(luma_len);
    for y in 0..out_h_usize {
        let sy = ((y * src_h_usize) / out_h_usize).min(src_h_usize - 1);
        let row = raw[sy * pitch..sy * pitch + row_bytes].as_chunks::<4>().0;
        for &sx in &scratch.x_offsets {
            let src = &row[sx];
            scratch.rgb.extend_from_slice(&[src[2], src[1], src[0]]);
            scratch.curr_luma.push(rgb_to_luma(src[2], src[1], src[0]));
        }
    }
    let mut output = Vec::with_capacity(luma_len * 3 / 8 + 1024);
    let encoder = Encoder::new(&mut output, quality);
    encoder
        .encode(&scratch.rgb, out_w as u16, out_h as u16, ColorType::Rgb)
        .map_err(|error| format!("jpeg encode failed: {error}"))?;
    Ok((out_w, out_h, output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Frame;

    fn frame(width: u32, height: u32, color: [u8; 4]) -> Frame {
        Frame {
            width,
            height,
            bgra: color.repeat(width as usize * height as usize),
        }
    }

    #[test]
    fn sampler_respects_pacing_and_staleness() {
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                target: None,
                ..Default::default()
            },
        );
        let t0 = Instant::now();
        let sequence = mailbox
            .publish(frame(32, 32, [10, 20, 30, 255]), t0)
            .unwrap();
        // Force the sampler clock into the past so t0 is eligible.
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler.try_sample(t0).unwrap();
        assert_eq!(observation.observation_id, sequence);
        assert_eq!((observation.width, observation.height), (32, 32));
        assert!(observation.jpeg.starts_with(&[0xFF, 0xD8]));
        // Pacing gate blocks an immediate second sample.
        assert!(sampler.try_sample(t0).is_none());
        // A frame older than max_frame_age is dropped.
        let stale_time = t0 + Duration::from_secs(2);
        assert!(sampler.try_sample(stale_time).is_none());
        assert_eq!(sampler.snapshot().stale_drops, 1);
    }

    #[test]
    fn sampler_downscales_target_and_reports_statistics() {
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                target: Some((16, 16)),
                ..Default::default()
            },
        );
        mailbox
            .publish(frame(32, 32, [200, 10, 10, 255]), Instant::now())
            .unwrap();
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler.try_sample(Instant::now()).unwrap();
        assert_eq!((observation.width, observation.height), (16, 16));
        assert!(observation.jpeg.len() < 16 * 16 * 3);
        assert_eq!(sampler.snapshot().sampled, 1);
        assert!(sampler.snapshot().mean_encode_ns > 0);
    }

    #[test]
    fn default_sampler_accepts_1080p_frames() {
        let mailbox = Arc::new(LatestFrameMailbox::new(3840 * 2160));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                ..Default::default()
            },
        );
        mailbox
            .publish(frame(1920, 1080, [80, 160, 240, 255]), Instant::now())
            .unwrap();
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler
            .try_sample(Instant::now())
            .expect("1080p observation");
        assert_eq!((observation.width, observation.height), (320, 200));
        assert!(observation.jpeg.starts_with(&[0xFF, 0xD8]));
        assert_eq!(sampler.snapshot().encode_errors, 0);
    }

    fn stereo_tone(frames: usize, amplitude: i16) -> Vec<i16> {
        let mut samples = Vec::with_capacity(frames * 2);
        for index in 0..frames {
            let phase = 2.0 * std::f32::consts::PI * 440.0 * index as f32 / 48_000.0;
            let value = (amplitude as f32 * phase.sin()) as i16;
            samples.push(value);
            samples.push(value);
        }
        samples
    }

    #[test]
    fn audio_tap_builds_16khz_mono_wav_and_filters_silence() {
        let tap = AudioObservationTap::new(100);
        assert!(tap.snapshot_wav().is_none());
        // 100 ms of 48 kHz stereo tone -> 100 ms (1600 samples) at 16 kHz mono.
        for _ in 0..10 {
            tap.push_stereo(&stereo_tone(480, 12_000));
        }
        let wav = tap.snapshot_wav().expect("active audio window");
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1, "mono");
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            AUDIO_MODEL_SAMPLE_RATE
        );
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16, "PCM16");
        let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize;
        assert_eq!(data_len, 1600 * 2);
        assert_eq!(wav.len(), 44 + data_len);
        // A full silent window must be filtered by the energy VAD.
        for _ in 0..50 {
            tap.push_stereo(&vec![0i16; 480 * 2]);
        }
        assert!(tap.snapshot_wav().is_none());
    }

    #[test]
    fn audio_tap_with_window_ms_clamps_and_trims() {
        let default_tap = AudioObservationTap::default();
        assert_eq!(default_tap.window_ms(), AUDIO_DEFAULT_WINDOW_MS);
        assert_eq!(default_tap.window_ms(), 500);

        let min_tap = AudioObservationTap::default().with_window_ms(50);
        assert_eq!(min_tap.window_ms(), AUDIO_MIN_WINDOW_MS);
        let max_tap = AudioObservationTap::default().with_window_ms(2000);
        assert_eq!(max_tap.window_ms(), AUDIO_MAX_WINDOW_MS);

        // Push 500 ms of active audio, then shrink to 200 ms.
        let tap = AudioObservationTap::default();
        for _ in 0..50 {
            tap.push_stereo(&stereo_tone(480, 12_000));
        }
        let full_wav = tap.snapshot_wav().expect("500 ms wav");
        let full_data_len =
            u32::from_le_bytes([full_wav[40], full_wav[41], full_wav[42], full_wav[43]]) as usize;
        assert_eq!(full_data_len, 8000 * 2);

        let trimmed = tap.with_window_ms(200);
        assert_eq!(trimmed.window_ms(), 200);
        let wav = trimmed.snapshot_wav().expect("200 ms wav");
        let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize;
        assert_eq!(data_len, 3200 * 2);
        assert_eq!(wav.len(), 44 + data_len);
    }

    #[test]
    fn audio_tap_keeps_decimation_phase_and_bounds_window() {
        let tap = AudioObservationTap::new(20); // 320 samples at 16 kHz
        // Constant stereo sample = 2000 -> box average stays 2000.
        for _ in 0..3 {
            tap.push_stereo(&[2000i16; 960 * 2]);
        }
        let wav = tap.snapshot_wav().unwrap();
        let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize;
        assert_eq!(data_len, 320 * 2, "window trimmed to 20 ms");
        let samples: Vec<i16> = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| i16::from_le_bytes(*pair))
            .collect();
        assert!(samples.iter().all(|&sample| sample == 2000));
    }

    #[test]
    fn sampler_attaches_audio_when_tap_is_active() {
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let tap = Arc::new(AudioObservationTap::new(100));
        tap.push_stereo(&stereo_tone(4800, 10_000));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                target: Some((16, 16)),
                ..Default::default()
            },
        )
        .with_audio(Arc::clone(&tap));
        mailbox
            .publish(frame(32, 32, [1, 2, 3, 255]), Instant::now())
            .unwrap();
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler.try_sample(Instant::now()).unwrap();
        let wav = observation.audio_wav.expect("audio attached");
        assert!(wav.starts_with(b"RIFF"));
    }

    /// `target: None` takes the direct `ColorType::Bgra` path; it must emit the
    /// same dimensions and a valid JPEG rather than panicking on colour order.
    #[test]
    fn unscaled_observation_encodes_directly_from_bgra() {
        let mut bgra = vec![0u8; 64 * 48 * 4];
        for (index, pixel) in bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let x = index % 64;
            let y = index / 64;
            pixel.copy_from_slice(&[(x * 4) as u8, (y * 5) as u8, 0x40, 0xFF]);
        }
        let frame = Frame {
            width: 64,
            height: 48,
            bgra: bgra.clone(),
        };
        let (width, height, jpeg) =
            encode_snapshot_jpeg(&FramePixels::Bgra(Arc::new(frame)), None, 90)
                .expect("unscaled encode");
        assert_eq!((width, height), (64, 48));
        assert!(jpeg.starts_with(&[0xFF, 0xD8]));
        // The scoped-off RGBYUV path reorders channels; the direct path must not
        // copy, so the returned payload has to fit the original colour density.
        assert!(jpeg.len() < bgra.len());
        // Downscaling still takes the resampling path and stays valid.
        let scaled = encode_snapshot_jpeg(
            &FramePixels::Bgra(Arc::new(Frame {
                width: 64,
                height: 48,
                bgra,
            })),
            Some((16, 16)),
            90,
        )
        .expect("scaled encode");
        assert_eq!((scaled.0, scaled.1), (16, 16));
        assert!(scaled.2.starts_with(&[0xFF, 0xD8]));
    }

    /// Benchmark probe: `cargo test --release --all-features --lib
    /// probe_observation_encode -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn probe_observation_encode() {
        // 1366-wide frames are the padded-mapping case (dense row 5,464 B vs
        // DWM pitch 5,504 B); 1920/3840 are already 256-aligned.
        for (width, height) in [(1366u32, 768u32), (1920, 1080), (3840, 2160)] {
            let mut bgra = vec![0u8; width as usize * height as usize * 4];
            for (index, px) in bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = index % width as usize;
                let y = index / width as usize;
                let (r, g, b) = if (x / 240) % 3 == 1 && (y / 180).is_multiple_of(2) {
                    ((x % 256) as u8, 140, (y % 256) as u8)
                } else if (y / 12).is_multiple_of(4) && (y % 12) < 7 && ((x / 3 + y / 5) % 7) < 4 {
                    (24, 28, 36)
                } else {
                    (244, 246, 250)
                };
                px[0] = b;
                px[1] = g;
                px[2] = r;
                px[3] = 0xFF;
            }
            let pixels = FramePixels::Bgra(Arc::new(Frame {
                width,
                height,
                bgra: bgra.clone(),
            }));
            let config = SamplerConfig::default();
            // Padded mapping shape: DWM row pitch is 256-byte aligned, so a
            // 1366-wide frame arrives at pitch 5504 vs 5464 dense bytes.
            let padded_pitch = (width as usize * 4).div_ceil(256) * 256;
            if padded_pitch != width as usize * 4 {
                let padded_len = padded_pitch * height as usize;
                let mut padded = vec![0u8; padded_len];
                for (destination, source) in padded
                    .chunks_exact_mut(padded_pitch)
                    .zip(bgra.chunks_exact(width as usize * 4))
                {
                    destination[..source.len()].copy_from_slice(source);
                }
                let leaked: &'static mut [u8] = Box::leak(padded.into_boxed_slice());
                let lease = Arc::new(crate::media::MappedLease::new());
                lease.set_mapping(leaked.as_mut_ptr(), leaked.len());
                let mapping = crate::media::MappedFrame::new(
                    Arc::clone(&lease),
                    width,
                    height,
                    padded_pitch,
                    padded_len,
                );
                let pixels = FramePixels::Mapped(mapping);
                let mut samples = Vec::new();
                for _ in 0..12 {
                    let started = Instant::now();
                    let (_, _, jpeg) =
                        encode_snapshot_jpeg(&pixels, config.target, config.quality).unwrap();
                    samples.push((started.elapsed().as_secs_f64() * 1_000.0, jpeg.len()));
                }
                samples.sort_by(|a, b| a.0.total_cmp(&b.0));
                println!(
                    "{width}x{height} padded pitch {padded_pitch} -> 320x200: p50 {:.3} ms, jpeg {} B",
                    samples[samples.len() / 2].0,
                    samples[samples.len() / 2].1
                );
                // Legacy shape: densify every padded row into a dense frame
                // first (the allocation this change removed).
                let row_bytes = width as usize * 4;
                let mut densify = Vec::new();
                for _ in 0..12 {
                    let started = Instant::now();
                    let mut dense = vec![0u8; row_bytes * height as usize];
                    for (destination, source) in dense
                        .chunks_exact_mut(row_bytes)
                        .zip(leaked.chunks_exact(padded_pitch))
                    {
                        destination.copy_from_slice(&source[..row_bytes]);
                    }
                    std::hint::black_box(&dense);
                    densify.push(started.elapsed().as_secs_f64() * 1_000.0);
                }
                densify.sort_by(f64::total_cmp);
                println!(
                    "{width}x{height} legacy padded densify: p50 {:.3} ms",
                    densify[densify.len() / 2]
                );
                lease.clear_mapping();
            }
            // WAV window cost: 500 ms @ 16 kHz mono PCM16 = 8,000 samples.
            let tap = AudioObservationTap::new(500);
            for _ in 0..40 {
                tap.push_stereo(&[1200i16; 960 * 2]);
            }
            let mut wav_samples = Vec::new();
            for _ in 0..20 {
                let started = Instant::now();
                let wav = tap.snapshot_wav().expect("active window");
                wav_samples.push((started.elapsed().as_secs_f64() * 1_000_000.0, wav.len()));
            }
            wav_samples.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "wav 500ms window: p50 {:.1} us, {} B",
                wav_samples[wav_samples.len() / 2].0,
                wav_samples[wav_samples.len() / 2].1
            );
            // Legacy per-sample tail: 8,000 two-byte extends per window.
            let samples: Vec<i16> = (0..8_000).map(|index| (index % 1000) as i16).collect();
            let data_len = samples.len() * 2;
            let mut legacy_wav = Vec::new();
            for _ in 0..20 {
                let started = Instant::now();
                let mut wav = Vec::with_capacity(44 + data_len);
                wav.extend_from_slice(&[0u8; 44]);
                for &sample in &samples {
                    wav.extend_from_slice(&sample.to_le_bytes());
                }
                legacy_wav.push((started.elapsed().as_secs_f64() * 1_000_000.0, wav.len()));
            }
            legacy_wav.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "wav 500ms legacy per-sample: p50 {:.1} us, {} B",
                legacy_wav[legacy_wav.len() / 2].0,
                legacy_wav[legacy_wav.len() / 2].1
            );
            // Both call shapes: the default sampler downscales to 320x200, and a
            // target-free config takes the direct BGRA path.
            // Legacy unscaled shape: full BGRA->RGB reorder, then `ColorType::Rgb`.
            // Kept in the probe as the before/after baseline of the direct path.
            let FramePixels::Bgra(frame) = &pixels else {
                unreachable!()
            };
            let mut rgb_legacy = vec![0u8; width as usize * height as usize * 3];
            for (dst, src) in rgb_legacy
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(frame.bgra.as_chunks::<4>().0)
            {
                dst[0] = src[2];
                dst[1] = src[1];
                dst[2] = src[0];
            }
            let mut legacy = Vec::new();
            for _ in 0..12 {
                let started = Instant::now();
                let mut output = Vec::with_capacity(64 + width as usize * height as usize);
                Encoder::new(&mut output, config.quality)
                    .encode(&rgb_legacy, width as u16, height as u16, ColorType::Rgb)
                    .unwrap();
                legacy.push((started.elapsed().as_secs_f64() * 1000.0, output.len()));
            }
            legacy.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "{width}x{height} -> unscaled legacy RGB path: p50 {:.3} ms, jpeg {} B",
                legacy[legacy.len() / 2].0,
                legacy[legacy.len() / 2].1
            );
            for target in [config.target, None] {
                let mut samples = Vec::new();
                for _ in 0..12 {
                    let started = Instant::now();
                    let (out_w, out_h, jpeg) =
                        encode_snapshot_jpeg(&pixels, target, config.quality).unwrap();
                    samples.push((
                        (started.elapsed().as_secs_f64() * 1000.0),
                        out_w,
                        out_h,
                        jpeg.len(),
                    ));
                }
                samples.sort_by(|a, b| a.0.total_cmp(&b.0));
                let p50 = samples[samples.len() / 2];
                let p95 = samples[samples.len() * 19 / 20];
                println!(
                    "{width}x{height} -> {}x{} quality {}: p50 {:.3} ms, p95 {:.3} ms, jpeg {} B",
                    p50.1, p50.2, config.quality, p50.0, p95.0, p50.3
                );
            }
        }
    }

    #[test]
    fn sampler_emits_tile_diff_metadata_for_static_and_changed_frames() {
        let mailbox = Arc::new(LatestFrameMailbox::new(320 * 200));
        let sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(20),
                target: Some((320, 200)),
                ..Default::default()
            },
        );
        let t0 = Instant::now();
        let base = frame(320, 200, [40, 40, 40, 255]);
        mailbox.publish(base.clone(), t0).unwrap();
        sampler.backdate(Duration::from_millis(50));
        let first = sampler.try_sample(t0).expect("first sample");
        let first_diff = first.diff.expect("first diff");
        assert!(first_diff.is_keyframe);
        assert_eq!(first_diff.prev_observation_id, None);
        assert_eq!(first_diff.changed_tiles, 160);
        assert_eq!(first_diff.change_ratio_bps, 10_000);
        assert_eq!(first_diff.changed_bbox, Some([0, 0, 1000, 1000]));

        // Identical frame within heartbeat produces zero dirty tiles.
        let t1 = t0 + Duration::from_millis(40);
        mailbox.publish(base.clone(), t1).unwrap();
        let second = sampler.try_sample(t1).expect("second sample");
        let second_diff = second.diff.expect("second diff");
        assert!(!second_diff.is_keyframe);
        assert_eq!(second_diff.prev_observation_id, Some(first.observation_id));
        assert_eq!(second_diff.changed_tiles, 0);
        assert_eq!(second_diff.diff_mask, [0, 0, 0]);
        assert_eq!(second_diff.changed_bbox, None);
        assert_eq!(second_diff.diff_mask_hex().len(), 48);

        // Paint one 20x20 tile at grid (col=3, row=2) -> x in 60..80, y in 40..60.
        let mut mutated = base;
        for y in 40..60 {
            for x in 60..80 {
                let offset = (y * 320 + x) * 4;
                mutated.bgra[offset..offset + 4].copy_from_slice(&[240, 240, 240, 255]);
            }
        }
        let t2 = t1 + Duration::from_millis(40);
        mailbox.publish(mutated, t2).unwrap();
        let third = sampler.try_sample(t2).expect("third sample");
        let third_diff = third.diff.expect("third diff");
        assert!(!third_diff.is_keyframe);
        assert_eq!(third_diff.changed_tiles, 1);
        let expected_bit = 2 * 16 + 3;
        assert_eq!(third_diff.diff_mask[0], 1u64 << expected_bit);
        assert_eq!(third_diff.diff_mask[1], 0);
        assert_eq!(third_diff.diff_mask[2], 0);
        assert_eq!(third_diff.changed_bbox, Some([187, 200, 250, 300]));
    }

    #[test]
    fn ring1_hd_sampler_config_targets_1024x576() {
        let cfg = SamplerConfig::ring1_hd();
        assert_eq!(cfg.target, Some((1024, 576)));
        assert_eq!(SamplerConfig::default().target, Some((320, 200)));
    }

    #[tokio::test]
    async fn next_sample_cancels_cleanly_without_blocking_leak() {
        let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
        let sampler = Arc::new(ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(100),
                target: Some((16, 16)),
                ..Default::default()
            },
        ));
        let token = tokio_util::sync::CancellationToken::new();
        let s = Arc::clone(&sampler);
        let t = token.clone();
        let waiter = tokio::spawn(async move { s.next_sample(&t).await });
        tokio::time::sleep(Duration::from_millis(15)).await;
        token.cancel();
        let res = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .unwrap()
            .unwrap();
        assert!(res.is_none());
    }
}
