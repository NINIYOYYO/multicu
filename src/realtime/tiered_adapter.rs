//! Tiered fast/slow model router (`T0_Skip` / `T1_Fast` / `T2_Slow`) with
//! hysteresis thresholds, stall escalation, and voice barge-in escalation.
//!
//! Aligns with `docs/model-primitives-and-trace.md`:
//! - `T0_Skip`: zero-inference skip when `changed_tiles == 0`, `!is_keyframe`,
//!   no audio VAD, and instruction is unchanged.
//! - `T1_Fast`: Route B (`DiffReflexNet`, 5–15 ms, non-autoregressive).
//! - `T2_Slow`: Route A (2B–3B QLoRA VLM / Omni, `CompactNorm1000`).
//! - Hysteresis: `theta_down > theta_up` prevents rapid tier oscillation.

use std::{
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use base64::Engine as _;
use serde::Deserialize;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpStream,
    sync::Mutex as AsyncMutex,
};

use crate::media::observation::Observation;

use super::{
    model_adapter::{ModelAdapter, ProposedAction, norm1000_to_pixel},
    trace::TraceDecisionTier,
};

/// Proposal returned by a Route B (`T1_Fast`) non-autoregressive reflex model.
#[derive(Clone, Debug, PartialEq)]
pub struct FastReflexProposal {
    pub action: ProposedAction,
    /// Calibrated confidence in `0.0..=1.0`.
    pub confidence: f32,
    /// When `Some(reason)`, the reflex model explicitly requests `T2_Slow`.
    pub escalate_reason: Option<String>,
    pub raw_text: String,
}

/// Abstraction over a System-1 (`T1_Fast`) reflex model backend (e.g. local
/// ONNX Runtime or IPC worker).
#[async_trait]
pub trait FastReflexAdapter: Send + Sync {
    async fn propose_fast(
        &self,
        observation: &Observation,
        instruction: &str,
        subgoal_hint: Option<&str>,
    ) -> Result<FastReflexProposal, String>;
}

/// Hysteresis and escalation thresholds for [`TieredModelAdapter`].
#[derive(Clone, Copy, Debug)]
pub struct TierRouterConfig {
    /// Escalate `T1 -> T2` when `confidence < theta_up`.
    pub theta_up: f32,
    /// Return `T2 -> T1` only when `confidence >= theta_down` for
    /// `down_streak_required` consecutive frames (`theta_down > theta_up`).
    pub theta_down: f32,
    /// Consecutive high-confidence `T1` probes required before handing control
    /// back from `T2_Slow` to `T1_Fast`.
    pub down_streak_required: u32,
    /// Escalate `T1 -> T2` when this many consecutive non-noop `T1` actions
    /// fail to produce visual tile changes on the subsequent observation.
    pub stall_limit: u32,
    /// Enable `T0_Skip` on static non-keyframe observations without audio.
    pub skip_static_frames: bool,
    /// Escalate immediately to `T2_Slow` when non-silent audio (VAD) arrives.
    pub escalate_on_audio: bool,
}

impl Default for TierRouterConfig {
    fn default() -> Self {
        Self {
            theta_up: 0.65,
            theta_down: 0.80,
            down_streak_required: 2,
            stall_limit: 3,
            skip_static_frames: true,
            escalate_on_audio: false,
        }
    }
}

/// Snapshot of routing counters for diagnostics and latency reporting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct TierRouterStats {
    pub t0_skips: u64,
    pub t1_fast_calls: u64,
    pub t2_slow_calls: u64,
    pub confidence_escalations: u64,
    pub explicit_escalations: u64,
    pub stall_escalations: u64,
    pub audio_escalations: u64,
}

/// Metadata describing how the most recent observation was routed.
#[derive(Clone, Debug, PartialEq)]
pub struct TierDecisionSnapshot {
    pub tier: TraceDecisionTier,
    pub confidence: Option<f32>,
    pub escalate_reason: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveTier {
    Fast,
    Slow,
}

struct RouterState {
    active: ActiveTier,
    last_instruction: Option<String>,
    subgoal_hint: Option<String>,
    t1_probe_streak: u32,
    t2_cooldown: u32,
    pending_t1_action: bool,
    stall_count: u32,
    last_decision: TierDecisionSnapshot,
}

/// Composite [`ModelAdapter`] that routes observations across `T0_Skip`,
/// `T1_Fast`, and `T2_Slow`.
pub struct TieredModelAdapter {
    fast: Arc<dyn FastReflexAdapter>,
    slow: Arc<dyn ModelAdapter>,
    config: TierRouterConfig,
    state: Mutex<RouterState>,
    t0_skips: AtomicU64,
    t1_fast_calls: AtomicU64,
    t2_slow_calls: AtomicU64,
    confidence_escalations: AtomicU64,
    explicit_escalations: AtomicU64,
    stall_escalations: AtomicU64,
    audio_escalations: AtomicU64,
}

impl TieredModelAdapter {
    pub fn new(
        fast: Arc<dyn FastReflexAdapter>,
        slow: Arc<dyn ModelAdapter>,
        config: TierRouterConfig,
    ) -> Self {
        let mut config = config;
        config.theta_up = config.theta_up.clamp(0.0, 1.0);
        config.theta_down = config.theta_down.clamp(config.theta_up, 1.0);
        config.down_streak_required = config.down_streak_required.max(1);
        config.stall_limit = config.stall_limit.max(1);
        Self {
            fast,
            slow,
            config,
            state: Mutex::new(RouterState {
                active: ActiveTier::Slow,
                last_instruction: None,
                subgoal_hint: None,
                t1_probe_streak: 0,
                t2_cooldown: 1,
                pending_t1_action: false,
                stall_count: 0,
                last_decision: TierDecisionSnapshot {
                    tier: TraceDecisionTier::T2Slow,
                    confidence: None,
                    escalate_reason: None,
                },
            }),
            t0_skips: AtomicU64::new(0),
            t1_fast_calls: AtomicU64::new(0),
            t2_slow_calls: AtomicU64::new(0),
            confidence_escalations: AtomicU64::new(0),
            explicit_escalations: AtomicU64::new(0),
            stall_escalations: AtomicU64::new(0),
            audio_escalations: AtomicU64::new(0),
        }
    }

    pub fn config(&self) -> TierRouterConfig {
        self.config
    }

    pub fn set_subgoal_hint(&self, hint: Option<String>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.subgoal_hint = hint;
    }

    pub fn stats(&self) -> TierRouterStats {
        TierRouterStats {
            t0_skips: self.t0_skips.load(Ordering::Relaxed),
            t1_fast_calls: self.t1_fast_calls.load(Ordering::Relaxed),
            t2_slow_calls: self.t2_slow_calls.load(Ordering::Relaxed),
            confidence_escalations: self.confidence_escalations.load(Ordering::Relaxed),
            explicit_escalations: self.explicit_escalations.load(Ordering::Relaxed),
            stall_escalations: self.stall_escalations.load(Ordering::Relaxed),
            audio_escalations: self.audio_escalations.load(Ordering::Relaxed),
        }
    }

    pub fn last_decision(&self) -> TierDecisionSnapshot {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last_decision
            .clone()
    }
}

enum PreRoutePlan {
    Skip,
    RunSlow {
        reason: Option<String>,
    },
    RunFast {
        subgoal_hint: Option<String>,
        active: ActiveTier,
    },
}

#[derive(Default)]
struct SharedMediaB64Cache {
    observation_id: u64,
    jpeg_len: usize,
    jpeg_b64: Option<Arc<str>>,
    audio_len: usize,
    audio_b64: Option<Arc<str>>,
}

tokio::task_local! {
    static MEDIA_B64_CACHE: Arc<Mutex<SharedMediaB64Cache>>;
}

pub(crate) fn try_get_cached_jpeg_b64(observation: &Observation) -> Option<Arc<str>> {
    MEDIA_B64_CACHE
        .try_with(|cache| {
            let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
            (guard.observation_id == observation.observation_id
                && guard.jpeg_len == observation.jpeg.len())
            .then(|| guard.jpeg_b64.clone())
            .flatten()
        })
        .ok()
        .flatten()
}

pub(crate) fn try_get_cached_audio_b64(observation: &Observation) -> Option<Arc<str>> {
    let audio = observation.audio_wav.as_deref()?;
    MEDIA_B64_CACHE
        .try_with(|cache| {
            let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
            (guard.observation_id == observation.observation_id && guard.audio_len == audio.len())
                .then(|| guard.audio_b64.clone())
                .flatten()
        })
        .ok()
        .flatten()
}

fn get_or_encode_jpeg_b64(observation: &Observation) -> Arc<str> {
    if let Some(cached) = try_get_cached_jpeg_b64(observation) {
        return cached;
    }
    let encoded: Arc<str> = base64::engine::general_purpose::STANDARD
        .encode(&observation.jpeg)
        .into();
    let _ = MEDIA_B64_CACHE.try_with(|cache| {
        let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        guard.observation_id = observation.observation_id;
        guard.jpeg_len = observation.jpeg.len();
        guard.jpeg_b64 = Some(Arc::clone(&encoded));
    });
    encoded
}

fn get_or_encode_audio_b64(observation: &Observation) -> Option<Arc<str>> {
    let wav = observation.audio_wav.as_deref().filter(|w| !w.is_empty())?;
    if let Some(cached) = try_get_cached_audio_b64(observation) {
        return Some(cached);
    }
    let encoded: Arc<str> = base64::engine::general_purpose::STANDARD.encode(wav).into();
    let _ = MEDIA_B64_CACHE.try_with(|cache| {
        let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        guard.observation_id = observation.observation_id;
        guard.audio_len = wav.len();
        guard.audio_b64 = Some(Arc::clone(&encoded));
    });
    Some(encoded)
}

#[async_trait]
impl ModelAdapter for TieredModelAdapter {
    async fn propose(
        &self,
        observation: &Observation,
        instruction: &str,
    ) -> Result<(ProposedAction, String), String> {
        let has_audio = observation.audio_wav.is_some() || observation.audio_base64.is_some();
        let (is_static, changed_tiles) = match observation.diff {
            Some(diff) => (
                !diff.is_keyframe && diff.changed_tiles == 0,
                diff.changed_tiles,
            ),
            None => (false, 1),
        };

        let plan = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let instruction_changed = state
                .last_instruction
                .as_deref()
                .is_none_or(|prev| prev != instruction);
            if instruction_changed {
                state.last_instruction = Some(instruction.to_owned());
                state.active = ActiveTier::Slow;
                state.t1_probe_streak = 0;
                state.t2_cooldown = 1;
                state.pending_t1_action = false;
                state.stall_count = 0;
            }

            // Track visual progress after the previous T1 action.
            if state.pending_t1_action {
                state.pending_t1_action = false;
                if changed_tiles == 0 {
                    state.stall_count = state.stall_count.saturating_add(1);
                } else {
                    state.stall_count = 0;
                }
            }

            if self.config.escalate_on_audio && has_audio {
                self.audio_escalations.fetch_add(1, Ordering::Relaxed);
                state.active = ActiveTier::Slow;
                state.t1_probe_streak = 0;
                state.t2_cooldown = 0;
                state.stall_count = 0;
                PreRoutePlan::RunSlow {
                    reason: Some("vad_audio_barge_in".into()),
                }
            } else if state.stall_count >= self.config.stall_limit {
                self.stall_escalations.fetch_add(1, Ordering::Relaxed);
                state.active = ActiveTier::Slow;
                state.t1_probe_streak = 0;
                state.t2_cooldown = 0;
                state.stall_count = 0;
                PreRoutePlan::RunSlow {
                    reason: Some("visual_stall".into()),
                }
            } else if self.config.skip_static_frames
                && is_static
                && !instruction_changed
                && !has_audio
            {
                state.last_decision = TierDecisionSnapshot {
                    tier: TraceDecisionTier::T0Skip,
                    confidence: Some(1.0),
                    escalate_reason: None,
                };
                PreRoutePlan::Skip
            } else if state.active == ActiveTier::Slow && state.t2_cooldown > 0 {
                state.t2_cooldown -= 1;
                PreRoutePlan::RunSlow { reason: None }
            } else {
                PreRoutePlan::RunFast {
                    subgoal_hint: state.subgoal_hint.clone(),
                    active: state.active,
                }
            }
        };

        match plan {
            PreRoutePlan::Skip => {
                self.t0_skips.fetch_add(1, Ordering::Relaxed);
                Ok((ProposedAction::Noop, "n".into()))
            }
            PreRoutePlan::RunSlow { reason } => {
                self.t2_slow_calls.fetch_add(1, Ordering::Relaxed);
                let result = self.slow.propose(observation, instruction).await?;
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                state.last_decision = TierDecisionSnapshot {
                    tier: TraceDecisionTier::T2Slow,
                    confidence: None,
                    escalate_reason: reason,
                };
                Ok(result)
            }
            PreRoutePlan::RunFast {
                subgoal_hint,
                active,
            } => {
                let cache = Arc::new(Mutex::new(SharedMediaB64Cache::default()));
                MEDIA_B64_CACHE
                    .scope(cache, async {
                        self.t1_fast_calls.fetch_add(1, Ordering::Relaxed);
                        let fast_outcome = self
                            .fast
                            .propose_fast(observation, instruction, subgoal_hint.as_deref())
                            .await;

                        let (accept_fast, escalate_reason, fast_result) = match fast_outcome {
                            Ok(proposal) => {
                                let mut state =
                                    self.state.lock().unwrap_or_else(PoisonError::into_inner);
                                if let Some(reason) = proposal.escalate_reason {
                                    self.explicit_escalations.fetch_add(1, Ordering::Relaxed);
                                    state.active = ActiveTier::Slow;
                                    state.t1_probe_streak = 0;
                                    state.t2_cooldown = 1;
                                    (false, Some(reason), None)
                                } else if matches!(proposal.action, ProposedAction::TypeText { .. })
                                {
                                    self.explicit_escalations.fetch_add(1, Ordering::Relaxed);
                                    state.active = ActiveTier::Slow;
                                    state.t1_probe_streak = 0;
                                    state.t2_cooldown = 1;
                                    (false, Some("type_text_requires_slow".into()), None)
                                } else {
                                    match active {
                                        ActiveTier::Fast => {
                                            if proposal.confidence < self.config.theta_up {
                                                self.confidence_escalations
                                                    .fetch_add(1, Ordering::Relaxed);
                                                state.active = ActiveTier::Slow;
                                                state.t1_probe_streak = 0;
                                                state.t2_cooldown = 1;
                                                (false, Some("low_confidence".into()), None)
                                            } else {
                                                state.pending_t1_action = !matches!(
                                                    proposal.action,
                                                    ProposedAction::Noop
                                                );
                                                state.last_decision = TierDecisionSnapshot {
                                                    tier: TraceDecisionTier::T1Fast,
                                                    confidence: Some(proposal.confidence),
                                                    escalate_reason: None,
                                                };
                                                (
                                                    true,
                                                    None,
                                                    Some((proposal.action, proposal.raw_text)),
                                                )
                                            }
                                        }
                                        ActiveTier::Slow => {
                                            if proposal.confidence >= self.config.theta_down {
                                                state.t1_probe_streak =
                                                    state.t1_probe_streak.saturating_add(1);
                                                if state.t1_probe_streak
                                                    >= self.config.down_streak_required
                                                {
                                                    state.active = ActiveTier::Fast;
                                                    state.t1_probe_streak = 0;
                                                    state.pending_t1_action = !matches!(
                                                        proposal.action,
                                                        ProposedAction::Noop
                                                    );
                                                    state.last_decision = TierDecisionSnapshot {
                                                        tier: TraceDecisionTier::T1Fast,
                                                        confidence: Some(proposal.confidence),
                                                        escalate_reason: None,
                                                    };
                                                    (
                                                        true,
                                                        None,
                                                        Some((proposal.action, proposal.raw_text)),
                                                    )
                                                } else {
                                                    (false, Some("t1_warmup_probe".into()), None)
                                                }
                                            } else {
                                                state.t1_probe_streak = 0;
                                                (false, Some("below_theta_down".into()), None)
                                            }
                                        }
                                    }
                                }
                            }
                            Err(err) => {
                                let mut state =
                                    self.state.lock().unwrap_or_else(PoisonError::into_inner);
                                state.active = ActiveTier::Slow;
                                state.t1_probe_streak = 0;
                                state.t2_cooldown = 1;
                                (false, Some(format!("fast_error:{err}")), None)
                            }
                        };

                        if accept_fast && let Some(res) = fast_result {
                            return Ok(res);
                        }

                        self.t2_slow_calls.fetch_add(1, Ordering::Relaxed);
                        let slow_result = self.slow.propose(observation, instruction).await?;
                        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                        state.last_decision = TierDecisionSnapshot {
                            tier: TraceDecisionTier::T2Slow,
                            confidence: None,
                            escalate_reason,
                        };
                        Ok(slow_result)
                    })
                    .await
            }
        }
    }
}

/// Loopback HTTP client for `training/serve_system1.py` (`POST /v1/reflex`).
///
/// Sends observation JPEG (or a zero-copy `dxgi_shared_name`), `16x10` tile
/// `diff_mask_hex`, `changed_bbox`, and `instruction` / `subgoal_hint`, and
/// maps returned `0..=1000` normalized coordinates back into observation pixel
/// coordinates.
#[derive(Clone, Debug)]
pub struct HttpFastReflexConfig {
    pub address: String,
    pub timeout: Duration,
    pub prefer_dxgi_zero_copy: bool,
}

impl Default for HttpFastReflexConfig {
    fn default() -> Self {
        Self {
            address: "127.0.0.1:18081".into(),
            timeout: Duration::from_millis(500),
            prefer_dxgi_zero_copy: false,
        }
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ReflexHttpRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dxgi_shared_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_wav_base64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_source: Option<String>,
    pub source_width: u32,
    pub source_height: u32,
    pub instruction: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subgoal_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff_mask_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_bbox: Option<[u16; 4]>,
}

#[derive(serde::Serialize)]
struct ReflexHttpRequestRef<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    image_base64: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dxgi_shared_name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_wav_base64: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_source: Option<&'a str>,
    source_width: u32,
    source_height: u32,
    instruction: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    subgoal_hint: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diff_mask_hex: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    changed_bbox: Option<[u16; 4]>,
}

/// Latest zero-copy DXGI shared-texture frame descriptor supplied by a local
/// capture producer when [`HttpFastReflexConfig::prefer_dxgi_zero_copy`] is
/// enabled. Keeping this hook on [`HttpFastReflexAdapter`] preserves an
/// endpoint-neutral [`Observation`] contract for remote WebRTC paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxgiFrameSource {
    pub shared_name: String,
    pub width: u32,
    pub height: u32,
    pub diff_mask_hex: Option<String>,
    pub changed_bbox: Option<[u16; 4]>,
}

pub type DxgiSourceProvider = Arc<dyn Fn(&Observation) -> Option<DxgiFrameSource> + Send + Sync>;

const MAX_REFLEX_RESPONSE_BYTES: usize = 1024 * 1024;
const MAX_REFLEX_HEADER_LINES: usize = 128;
const MAX_REFLEX_HEADER_LINE_BYTES: usize = 8192;

struct ReflexConn {
    reader: BufReader<TcpStream>,
    line_buf: String,
    body_buf: Vec<u8>,
}

fn is_stale_retryable(err: &str) -> bool {
    err.starts_with("reflex write:")
        || err.contains("UnexpectedEof")
        || err.contains("eof on status line")
}

pub struct HttpFastReflexAdapter {
    config: HttpFastReflexConfig,
    stream: AsyncMutex<Option<ReflexConn>>,
    dxgi_provider: Option<DxgiSourceProvider>,
}

#[derive(Deserialize)]
struct ReflexHttpResponse {
    action: ReflexHttpAction,
    #[serde(default)]
    compact: String,
    #[serde(default)]
    confidence: f32,
    #[serde(default)]
    escalate_reason: Option<String>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ReflexHttpAction {
    Noop,
    Click { x: u16, y: u16 },
    TypeText { text: String },
}

impl HttpFastReflexAdapter {
    pub fn new(config: HttpFastReflexConfig) -> Self {
        Self {
            config,
            stream: AsyncMutex::new(None),
            dxgi_provider: None,
        }
    }

    /// Attach a local DXGI shared-texture provider consulted when
    /// [`HttpFastReflexConfig::prefer_dxgi_zero_copy`] is `true`.
    pub fn with_dxgi_provider(mut self, provider: DxgiSourceProvider) -> Self {
        self.dxgi_provider = Some(provider);
        self
    }

    /// Attach a live [`crate::media::dxgi_capture::DxgiCaptureProvider`] if
    /// DXGI Desktop Duplication is available, gracefully falling back to JPEG
    /// on headless/unavailable sessions.
    pub fn with_live_dxgi(self) -> Self {
        match crate::media::dxgi_capture::DxgiCaptureProvider::try_new() {
            Ok(provider) => self.with_dxgi_provider(Arc::new(move |_obs| {
                provider.acquire_frame_info(0).map(|info| DxgiFrameSource {
                    shared_name: info.shared_name,
                    width: info.width,
                    height: info.height,
                    diff_mask_hex: info.diff_mask_hex,
                    changed_bbox: info.changed_bbox,
                })
            })),
            Err(_) => self,
        }
    }

    pub fn config(&self) -> &HttpFastReflexConfig {
        &self.config
    }

    /// Send a [`ReflexHttpRequest`] (supporting either `image_base64` or
    /// zero-copy `dxgi_shared_name`) and map normalized `0..=1000` coordinates
    /// into `(target_width, target_height)`.
    pub async fn propose_fast_request(
        &self,
        payload: &ReflexHttpRequest,
        target_width: u32,
        target_height: u32,
    ) -> Result<FastReflexProposal, String> {
        let borrowed = ReflexHttpRequestRef {
            image_base64: payload.image_base64.as_deref(),
            dxgi_shared_name: payload.dxgi_shared_name.as_deref(),
            audio_wav_base64: payload.audio_wav_base64.as_deref(),
            audio_source: payload.audio_source.as_deref(),
            source_width: payload.source_width,
            source_height: payload.source_height,
            instruction: &payload.instruction,
            subgoal_hint: payload.subgoal_hint.as_deref(),
            diff_mask_hex: payload.diff_mask_hex.as_deref(),
            changed_bbox: payload.changed_bbox,
        };
        self.send_request_ref(&borrowed, target_width, target_height)
            .await
    }

    async fn send_request_ref(
        &self,
        payload: &ReflexHttpRequestRef<'_>,
        target_width: u32,
        target_height: u32,
    ) -> Result<FastReflexProposal, String> {
        if payload.image_base64.is_none() && payload.dxgi_shared_name.is_none() {
            return Err("reflex request requires image_base64 or dxgi_shared_name".to_owned());
        }
        let body = serde_json::to_vec(payload).map_err(|e| format!("reflex encode: {e}"))?;
        let req = format!(
            "POST /v1/reflex HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            self.config.address,
            body.len()
        );
        let deadline = tokio::time::Instant::now() + self.config.timeout;

        let mut guard = self.stream.lock().await;
        let mut parsed_opt: Option<ReflexHttpResponse> = None;

        if let Some(mut conn) = guard.take() {
            match self
                .send_and_read_once(&mut conn, req.as_bytes(), &body, deadline)
                .await
            {
                Ok((resp, close_conn)) => {
                    if !close_conn {
                        *guard = Some(conn);
                    }
                    parsed_opt = Some(resp);
                }
                Err(err) if is_stale_retryable(&err) => {
                    // Reused keep-alive socket went stale/EOF before response; reconnect once.
                }
                Err(err) => return Err(err),
            }
        }

        let parsed = match parsed_opt {
            Some(resp) => resp,
            None => {
                let stream =
                    tokio::time::timeout_at(deadline, TcpStream::connect(&self.config.address))
                        .await
                        .map_err(|_| "reflex connect timeout".to_owned())?
                        .map_err(|e| format!("reflex connect: {e}"))?;
                let _ = stream.set_nodelay(true);
                let mut conn = ReflexConn {
                    reader: BufReader::new(stream),
                    line_buf: String::with_capacity(128),
                    body_buf: Vec::with_capacity(512),
                };
                let (resp, close_conn) = self
                    .send_and_read_once(&mut conn, req.as_bytes(), &body, deadline)
                    .await?;
                if !close_conn {
                    *guard = Some(conn);
                }
                resp
            }
        };
        drop(guard);

        let action = match parsed.action {
            ReflexHttpAction::Noop => ProposedAction::Noop,
            ReflexHttpAction::Click { x, y } => ProposedAction::Click {
                x: norm1000_to_pixel(x, target_width),
                y: norm1000_to_pixel(y, target_height),
            },
            ReflexHttpAction::TypeText { text } => ProposedAction::TypeText { text },
        };
        Ok(FastReflexProposal {
            action,
            confidence: parsed.confidence,
            escalate_reason: parsed.escalate_reason,
            raw_text: parsed.compact,
        })
    }

    /// Zero-copy DXGI path: send `dxgi_shared_name` + `source_width` +
    /// `source_height` + `diff_mask_hex` + `changed_bbox` without JPEG encoding.
    #[allow(clippy::too_many_arguments)]
    pub async fn propose_fast_dxgi(
        &self,
        dxgi_shared_name: &str,
        source_width: u32,
        source_height: u32,
        instruction: &str,
        subgoal_hint: Option<&str>,
        diff_mask_hex: Option<String>,
        changed_bbox: Option<[u16; 4]>,
    ) -> Result<FastReflexProposal, String> {
        let payload = ReflexHttpRequestRef {
            image_base64: None,
            dxgi_shared_name: Some(dxgi_shared_name),
            audio_wav_base64: None,
            audio_source: None,
            source_width,
            source_height,
            instruction,
            subgoal_hint,
            diff_mask_hex: diff_mask_hex.as_deref(),
            changed_bbox,
        };
        self.send_request_ref(&payload, source_width, source_height)
            .await
    }

    async fn send_and_read_once(
        &self,
        conn: &mut ReflexConn,
        req_headers: &[u8],
        body: &[u8],
        deadline: tokio::time::Instant,
    ) -> Result<(ReflexHttpResponse, bool), String> {
        use std::io::IoSlice;
        let reader = &mut conn.reader;
        let line = &mut conn.line_buf;
        let out_buf = &mut conn.body_buf;

        tokio::time::timeout_at(deadline, async {
            let sock = reader.get_mut();
            let mut h_off = 0usize;
            let mut b_off = 0usize;
            while h_off < req_headers.len() || b_off < body.len() {
                let n = if h_off < req_headers.len() && b_off < body.len() {
                    sock.write_vectored(&[
                        IoSlice::new(&req_headers[h_off..]),
                        IoSlice::new(&body[b_off..]),
                    ])
                    .await?
                } else if h_off < req_headers.len() {
                    sock.write(&req_headers[h_off..]).await?
                } else {
                    sock.write(&body[b_off..]).await?
                };
                if n == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "write returned 0 bytes",
                    ));
                }
                if h_off < req_headers.len() {
                    let adv_h = n.min(req_headers.len() - h_off);
                    h_off += adv_h;
                    b_off += n - adv_h;
                } else {
                    b_off += n;
                }
            }
            Ok::<(), std::io::Error>(())
        })
        .await
        .map_err(|_| "reflex write timeout".to_owned())?
        .map_err(|e| format!("reflex write: {e}"))?;

        let (status_code, content_length, close_conn, chunked) =
            tokio::time::timeout_at(deadline, async {
                line.clear();
                let n = reader.read_line(line).await?;
                if n == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "eof on status line",
                    ));
                }
                if line.len() > MAX_REFLEX_HEADER_LINE_BYTES {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "status line too long",
                    ));
                }
                let mut status_parts = line.split_whitespace();
                let version = status_parts.next().unwrap_or("");
                let status_code = status_parts
                    .next()
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(0);
                let mut content_length: Option<usize> = None;
                let mut close_conn = version.eq_ignore_ascii_case("HTTP/1.0");
                let mut chunked = false;
                let mut header_count = 0usize;
                loop {
                    header_count += 1;
                    if header_count > MAX_REFLEX_HEADER_LINES {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "too many response headers",
                        ));
                    }
                    line.clear();
                    let n = reader.read_line(line).await?;
                    if n == 0 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::UnexpectedEof,
                            "eof in headers",
                        ));
                    }
                    if line.len() > MAX_REFLEX_HEADER_LINE_BYTES {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "header line too long",
                        ));
                    }
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            let parsed = v.trim().parse::<usize>().map_err(|_| {
                                std::io::Error::new(
                                    std::io::ErrorKind::InvalidData,
                                    "invalid Content-Length",
                                )
                            })?;
                            if parsed > MAX_REFLEX_RESPONSE_BYTES {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::InvalidData,
                                    "reflex response exceeds limit",
                                ));
                            }
                            content_length = Some(parsed);
                        } else if k.eq_ignore_ascii_case("connection")
                            && v.trim().eq_ignore_ascii_case("close")
                        {
                            close_conn = true;
                        } else if k.eq_ignore_ascii_case("transfer-encoding")
                            && v.to_ascii_lowercase().contains("chunked")
                        {
                            chunked = true;
                        }
                    }
                }
                Ok::<(u16, Option<usize>, bool, bool), std::io::Error>((
                    status_code,
                    content_length,
                    close_conn,
                    chunked,
                ))
            })
            .await
            .map_err(|_| "reflex read timeout".to_owned())?
            .map_err(|e| format!("reflex read: {e}"))?;

        if !(200..300).contains(&status_code) {
            return Err(format!("reflex HTTP status {status_code}"));
        }
        if chunked {
            return Err("reflex chunked transfer-encoding unsupported".to_owned());
        }

        out_buf.clear();
        let force_close = if let Some(len) = content_length {
            out_buf.resize(len, 0);
            tokio::time::timeout_at(deadline, reader.read_exact(out_buf))
                .await
                .map_err(|_| "reflex read timeout".to_owned())?
                .map_err(|e| format!("reflex read: {e}"))?;
            close_conn
        } else {
            let mut total = 0usize;
            let mut tmp = [0u8; 4096];
            loop {
                let n = tokio::time::timeout_at(deadline, reader.read(&mut tmp))
                    .await
                    .map_err(|_| "reflex read timeout".to_owned())?
                    .map_err(|e| format!("reflex read: {e}"))?;
                if n == 0 {
                    break;
                }
                total = total.saturating_add(n);
                if total > MAX_REFLEX_RESPONSE_BYTES {
                    return Err("reflex response exceeds limit".to_owned());
                }
                out_buf.extend_from_slice(&tmp[..n]);
            }
            true
        };
        let parsed: ReflexHttpResponse =
            serde_json::from_slice(out_buf).map_err(|e| format!("reflex json: {e}"))?;
        Ok((parsed, force_close))
    }
}

#[async_trait]
impl FastReflexAdapter for HttpFastReflexAdapter {
    async fn propose_fast(
        &self,
        observation: &Observation,
        instruction: &str,
        subgoal_hint: Option<&str>,
    ) -> Result<FastReflexProposal, String> {
        let cached_audio_b64;
        let audio_wav_base64: Option<&str> = match observation
            .audio_base64
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            Some(pre_encoded) => Some(pre_encoded),
            None => {
                cached_audio_b64 = get_or_encode_audio_b64(observation);
                cached_audio_b64.as_deref()
            }
        };
        let audio_source = observation.audio_source.as_deref();
        let mut obs_diff_hex: Option<String> = None;
        let obs_changed_bbox = observation.diff.and_then(|d| d.changed_bbox);

        if self.config.prefer_dxgi_zero_copy
            && let Some(dxgi) = self.dxgi_provider.as_ref().and_then(|p| p(observation))
        {
            let diff_mask_hex = match dxgi.diff_mask_hex.as_deref() {
                Some(hex) => Some(hex),
                None => observation.diff.map(|d| {
                    obs_diff_hex
                        .get_or_insert_with(|| d.diff_mask_hex())
                        .as_str()
                }),
            };
            let dxgi_payload = ReflexHttpRequestRef {
                image_base64: None,
                dxgi_shared_name: Some(&dxgi.shared_name),
                audio_wav_base64,
                audio_source,
                source_width: dxgi.width,
                source_height: dxgi.height,
                instruction,
                subgoal_hint,
                diff_mask_hex,
                changed_bbox: dxgi.changed_bbox.or(obs_changed_bbox),
            };
            match self
                .send_request_ref(&dxgi_payload, observation.width, observation.height)
                .await
            {
                Ok(prop) => return Ok(prop),
                Err(err)
                    if observation.jpeg.is_empty()
                        && observation
                            .image_base64
                            .as_deref()
                            .is_none_or(str::is_empty) =>
                {
                    return Err(err);
                }
                Err(_) => {
                    // Shared handle unavailable or server rejected DXGI; fall back to JPEG.
                }
            }
        }

        let diff_mask_hex = observation.diff.map(|d| {
            obs_diff_hex
                .get_or_insert_with(|| d.diff_mask_hex())
                .as_str()
        });
        let cached_image_b64;
        let image_base64: &str = match observation
            .image_base64
            .as_deref()
            .filter(|s| !s.is_empty())
        {
            Some(pre_encoded) => pre_encoded,
            None => {
                cached_image_b64 = get_or_encode_jpeg_b64(observation);
                &cached_image_b64
            }
        };
        let payload = ReflexHttpRequestRef {
            image_base64: Some(image_base64),
            dxgi_shared_name: None,
            audio_wav_base64,
            audio_source,
            source_width: observation.source_width,
            source_height: observation.source_height,
            instruction,
            subgoal_hint,
            diff_mask_hex,
            changed_bbox: obs_changed_bbox,
        };
        self.send_request_ref(&payload, observation.width, observation.height)
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::media::observation::{DIFF_GRID_COLS, DIFF_GRID_ROWS, ObservationDiffMeta};

    struct ScriptedFast {
        replies: Mutex<std::collections::VecDeque<FastReflexProposal>>,
    }

    impl ScriptedFast {
        fn new(items: Vec<FastReflexProposal>) -> Arc<Self> {
            Arc::new(Self {
                replies: Mutex::new(items.into()),
            })
        }
    }

    #[async_trait]
    impl FastReflexAdapter for ScriptedFast {
        async fn propose_fast(
            &self,
            _observation: &Observation,
            _instruction: &str,
            _subgoal_hint: Option<&str>,
        ) -> Result<FastReflexProposal, String> {
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| "no scripted fast reply".into())
        }
    }

    struct CountingSlow {
        calls: AtomicU64,
    }

    impl CountingSlow {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicU64::new(0),
            })
        }
    }

    #[async_trait]
    impl ModelAdapter for CountingSlow {
        async fn propose(
            &self,
            _observation: &Observation,
            _instruction: &str,
        ) -> Result<(ProposedAction, String), String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok((ProposedAction::Click { x: 100, y: 100 }, "c 313 503".into()))
        }
    }

    fn make_obs(id: u64, changed_tiles: u16, is_keyframe: bool, has_audio: bool) -> Observation {
        Observation {
            observation_id: id,
            jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
            width: 320,
            height: 200,
            source_width: 1280,
            source_height: 800,
            captured_at: Instant::now(),
            audio_wav: has_audio.then(|| b"RIFFdemo".to_vec()),
            diff: Some(ObservationDiffMeta {
                prev_observation_id: id.checked_sub(1).filter(|&p| p > 0),
                is_keyframe,
                grid_cols: DIFF_GRID_COLS,
                grid_rows: DIFF_GRID_ROWS,
                diff_mask: if changed_tiles > 0 {
                    [1, 0, 0]
                } else {
                    [0, 0, 0]
                },
                changed_tiles,
                change_ratio_bps: changed_tiles * 62,
                changed_bbox: (changed_tiles > 0).then_some([0, 0, 100, 100]),
            }),
            image_base64: None,
            audio_base64: None,
            audio_source: None,
        }
    }

    #[tokio::test]
    async fn tiered_router_skips_static_frames_and_applies_hysteresis() {
        let fast = ScriptedFast::new(vec![
            // Probe 1 while Slow -> warmup streak=1 (< 2), still confirmed by Slow
            FastReflexProposal {
                action: ProposedAction::Click { x: 20, y: 30 },
                confidence: 0.85,
                escalate_reason: None,
                raw_text: "c 63 151".into(),
            },
            // Probe 2 while Slow -> streak=2, hands over to Fast!
            FastReflexProposal {
                action: ProposedAction::Click { x: 25, y: 35 },
                confidence: 0.90,
                escalate_reason: None,
                raw_text: "c 78 176".into(),
            },
            // While Fast, confidence=0.70 (>= theta_up=0.65, < theta_down=0.80) stays Fast!
            FastReflexProposal {
                action: ProposedAction::Click { x: 26, y: 36 },
                confidence: 0.70,
                escalate_reason: None,
                raw_text: "c 82 181".into(),
            },
            // While Fast, confidence=0.50 (< theta_up=0.65) escalates to Slow!
            FastReflexProposal {
                action: ProposedAction::Click { x: 26, y: 36 },
                confidence: 0.50,
                escalate_reason: None,
                raw_text: "c 82 181".into(),
            },
        ]);
        let slow = CountingSlow::new();
        let router = TieredModelAdapter::new(
            Arc::clone(&fast) as Arc<dyn FastReflexAdapter>,
            Arc::clone(&slow) as Arc<dyn ModelAdapter>,
            TierRouterConfig::default(),
        );

        // 1. Cold start -> Slow
        let (a1, _) = router
            .propose(&make_obs(1, 160, true, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a1, ProposedAction::Click { x: 100, y: 100 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);

        // 2. Static non-keyframe -> T0_Skip (no fast or slow call)
        let (a2, _) = router
            .propose(&make_obs(2, 0, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a2, ProposedAction::Noop);
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T0Skip);

        // 3. Probe 1 (0.85) -> still Slow (needs 2 consecutive >= 0.80)
        let (a3, _) = router
            .propose(&make_obs(3, 2, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a3, ProposedAction::Click { x: 100, y: 100 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);

        // 4. Probe 2 (0.90) -> switches to Fast!
        let (a4, _) = router
            .propose(&make_obs(4, 2, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a4, ProposedAction::Click { x: 25, y: 35 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T1Fast);

        // 5. Hysteresis band (0.70 >= 0.65) -> stays Fast without oscillating!
        let (a5, _) = router
            .propose(&make_obs(5, 3, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a5, ProposedAction::Click { x: 26, y: 36 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T1Fast);

        // 6. Low confidence (0.50 < 0.65) -> escalates to Slow!
        let (a6, _) = router
            .propose(&make_obs(6, 3, false, false), "click ok")
            .await
            .unwrap();
        assert_eq!(a6, ProposedAction::Click { x: 100, y: 100 });
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);

        let stats = router.stats();
        assert_eq!(stats.t0_skips, 1);
        assert_eq!(stats.t1_fast_calls, 4);
        assert_eq!(stats.t2_slow_calls, 3);
        assert_eq!(stats.confidence_escalations, 1);
    }

    #[tokio::test]
    async fn tiered_router_escalates_on_audio_barge_in_and_visual_stall() {
        let fast = ScriptedFast::new(vec![
            FastReflexProposal {
                action: ProposedAction::Click { x: 10, y: 10 },
                confidence: 0.95,
                escalate_reason: None,
                raw_text: "c 31 50".into(),
            },
            FastReflexProposal {
                action: ProposedAction::Click { x: 10, y: 10 },
                confidence: 0.95,
                escalate_reason: None,
                raw_text: "c 31 50".into(),
            },
        ]);
        let slow = CountingSlow::new();
        let router = TieredModelAdapter::new(
            Arc::clone(&fast) as Arc<dyn FastReflexAdapter>,
            Arc::clone(&slow) as Arc<dyn ModelAdapter>,
            TierRouterConfig {
                down_streak_required: 1,
                stall_limit: 2,
                skip_static_frames: false,
                escalate_on_audio: true,
                ..Default::default()
            },
        );

        // Cold start -> Slow
        let _ = router
            .propose(&make_obs(1, 160, true, false), "task")
            .await
            .unwrap();
        // Fast takes over and clicks twice with zero subsequent visual change
        let _ = router
            .propose(&make_obs(2, 2, false, false), "task")
            .await
            .unwrap();
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T1Fast);
        let _ = router
            .propose(&make_obs(3, 0, false, false), "task")
            .await
            .unwrap();
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T1Fast);
        // Second 0-change observation hits stall_limit=2 -> escalates to Slow!
        let _ = router
            .propose(&make_obs(4, 0, false, false), "task")
            .await
            .unwrap();
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);
        assert_eq!(router.stats().stall_escalations, 1);

        // Voice barge-in always routes immediately to Slow
        let _ = router
            .propose(&make_obs(5, 4, false, true), "task")
            .await
            .unwrap();
        assert_eq!(router.last_decision().tier, TraceDecisionTier::T2Slow);
        assert_eq!(router.stats().audio_escalations, 1);
    }

    #[tokio::test]
    async fn http_fast_reflex_adapter_maps_norm1000_response() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await.unwrap();
            let body = r#"{"action":{"kind":"click","x":500,"y":250},"compact":"c 500 250","confidence":0.91,"escalate_reason":null}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            ..Default::default()
        });
        let obs = make_obs(1, 3, false, false);
        let prop = adapter
            .propose_fast(&obs, "click save", Some("save btn"))
            .await
            .expect("http fast reflex");
        assert_eq!(prop.action, ProposedAction::Click { x: 160, y: 50 });
        assert!((prop.confidence - 0.91).abs() < 1e-4);
        assert_eq!(prop.raw_text, "c 500 250");
        let _ = srv.await;
    }

    #[tokio::test]
    async fn http_fast_reflex_adapter_reuses_keepalive_connection() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            // Accept only ONE TCP connection and serve 2 sequential HTTP/1.1 keep-alive requests
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8192];
            for i in 0..2 {
                let n = sock.read(&mut buf).await.unwrap();
                assert!(n > 0, "expected request {i}");
                let body = r#"{"action":{"kind":"click","x":250,"y":500},"compact":"c 250 500","confidence":0.92,"escalate_reason":null}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            ..Default::default()
        });
        assert_eq!(
            HttpFastReflexConfig::default().timeout,
            Duration::from_millis(500)
        );
        assert!(!HttpFastReflexConfig::default().prefer_dxgi_zero_copy);
        let obs = make_obs(1, 3, false, false);
        for _ in 0..2 {
            let prop = adapter
                .propose_fast(&obs, "click ok", None)
                .await
                .expect("keep-alive fast reflex");
            assert_eq!(prop.action, ProposedAction::Click { x: 80, y: 100 });
        }
        let _ = srv.await;
    }

    #[tokio::test]
    async fn http_fast_reflex_adapter_sends_dxgi_shared_name_without_image_base64() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let req_str = std::str::from_utf8(&buf[..n]).unwrap();
            let (_, json_part) = req_str.split_once("\r\n\r\n").unwrap();
            let req_json: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert!(req_json.get("image_base64").is_none());
            assert_eq!(req_json["dxgi_shared_name"], "Local\\multicu_dxgi_42");
            assert_eq!(req_json["source_width"], 1920);
            assert_eq!(req_json["source_height"], 1080);
            assert_eq!(
                req_json["diff_mask_hex"],
                "000000000000000100000000000000000000000000000000"
            );
            assert_eq!(req_json["changed_bbox"], serde_json::json!([0, 0, 62, 100]));

            let body = r#"{"action":{"kind":"click","x":500,"y":500},"compact":"c 500 500","confidence":0.94,"escalate_reason":null}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            prefer_dxgi_zero_copy: true,
        });
        let prop = adapter
            .propose_fast_dxgi(
                "Local\\multicu_dxgi_42",
                1920,
                1080,
                "click start",
                None,
                Some("000000000000000100000000000000000000000000000000".into()),
                Some([0, 0, 62, 100]),
            )
            .await
            .expect("dxgi fast reflex");
        assert_eq!(prop.action, ProposedAction::Click { x: 960, y: 540 });
        assert!((prop.confidence - 0.94).abs() < 1e-4);
        let _ = srv.await;
    }

    #[tokio::test]
    async fn propose_fast_uses_dxgi_provider_and_falls_back_to_jpeg() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            // Request 1: DXGI succeeds -> must omit image_base64 and keep audio_wav_base64.
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req1: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert!(req1.get("image_base64").is_none());
            assert_eq!(req1["dxgi_shared_name"], "Local\\multicu_dxgi_99");
            assert_eq!(req1["source_width"], 1920);
            assert_eq!(req1["source_height"], 1080);
            assert!(req1.get("audio_wav_base64").is_some());
            let body1 = r#"{"action":{"kind":"click","x":500,"y":500},"compact":"c 500 500","confidence":0.91,"escalate_reason":null}"#;
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body1.len(),
                body1
            );
            sock.write_all(resp1.as_bytes()).await.unwrap();
            drop(sock);

            // Request 2: DXGI fails with 500 -> adapter retries with JPEG fallback.
            let (mut sock, _) = listener.accept().await.unwrap();
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req2: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert_eq!(req2["dxgi_shared_name"], "Local\\multicu_dxgi_99");
            let err_body = r#"{"error":"dxgi handle expired"}"#;
            let resp_err = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err_body.len(),
                err_body
            );
            sock.write_all(resp_err.as_bytes()).await.unwrap();
            drop(sock);

            let (mut sock, _) = listener.accept().await.unwrap();
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req3: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert!(req3.get("dxgi_shared_name").is_none());
            assert!(req3.get("image_base64").is_some());
            assert!(req3.get("audio_wav_base64").is_some());
            let body3 = r#"{"action":{"kind":"click","x":250,"y":500},"compact":"c 250 500","confidence":0.88,"escalate_reason":null}"#;
            let resp3 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body3.len(),
                body3
            );
            sock.write_all(resp3.as_bytes()).await.unwrap();
        });

        let provider: DxgiSourceProvider = Arc::new(|_obs| {
            Some(DxgiFrameSource {
                shared_name: "Local\\multicu_dxgi_99".into(),
                width: 1920,
                height: 1080,
                diff_mask_hex: None,
                changed_bbox: None,
            })
        });
        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            prefer_dxgi_zero_copy: true,
        })
        .with_dxgi_provider(provider);

        let obs = make_obs(7, 2, false, true);
        let p1 = adapter
            .propose_fast(&obs, "click", None)
            .await
            .expect("dxgi ok");
        assert_eq!(p1.action, ProposedAction::Click { x: 160, y: 100 });
        let p2 = adapter
            .propose_fast(&obs, "click", None)
            .await
            .expect("jpeg fallback ok");
        assert_eq!(p2.action, ProposedAction::Click { x: 80, y: 100 });
        let _ = srv.await;
    }

    #[tokio::test]
    async fn propose_fast_ignores_dxgi_provider_when_disabled() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert!(req.get("dxgi_shared_name").is_none());
            assert!(req.get("image_base64").is_some());
            let body = r#"{"action":{"kind":"noop"},"compact":"n","confidence":0.9,"escalate_reason":null}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            prefer_dxgi_zero_copy: false,
        })
        .with_dxgi_provider(Arc::new(|_obs| {
            Some(DxgiFrameSource {
                shared_name: "Local\\should_not_send".into(),
                width: 1920,
                height: 1080,
                diff_mask_hex: None,
                changed_bbox: None,
            })
        }));
        let obs = make_obs(3, 1, false, false);
        let prop = adapter
            .propose_fast(&obs, "noop", None)
            .await
            .expect("jpeg ok");
        assert_eq!(prop.action, ProposedAction::Noop);
        let _ = srv.await;
    }

    #[tokio::test]
    async fn http_fast_reflex_forwards_preencoded_base64_and_audio_source() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let (_, json_part) = std::str::from_utf8(&buf[..n])
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap();
            let req: serde_json::Value = serde_json::from_str(json_part).unwrap();
            assert_eq!(req["image_base64"], "PREENCODED_JPEG_B64");
            assert_eq!(req["audio_wav_base64"], "PREENCODED_WAV_B64");
            assert_eq!(req["audio_source"], "mic");
            let body = r#"{"action":{"kind":"noop"},"compact":"n","confidence":0.95,"escalate_reason":null}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let adapter = HttpFastReflexAdapter::new(HttpFastReflexConfig {
            address: addr,
            timeout: Duration::from_secs(2),
            prefer_dxgi_zero_copy: false,
        })
        .with_live_dxgi();
        let mut obs = make_obs(11, 1, false, false);
        obs.jpeg.clear();
        obs.image_base64 = Some("PREENCODED_JPEG_B64".into());
        obs.audio_base64 = Some("PREENCODED_WAV_B64".into());
        obs.audio_source = Some("mic".into());
        let prop = adapter
            .propose_fast(&obs, "listen", None)
            .await
            .expect("preencoded ok");
        assert_eq!(prop.action, ProposedAction::Noop);
        let _ = srv.await;
    }
}
