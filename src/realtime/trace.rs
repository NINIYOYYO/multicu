//! Dual-use trace recorder for Route A (System-2 QLoRA) and Route B (System-1
//! diff-reflex) training pipelines.
//!
//! Layout per session directory (`traces/<session_id>/`):
//! - `meta.json`: session environment, sampler/grid config, privacy flags.
//! - `events.jsonl`: one lightweight [`TraceStep`] JSON line per gateway cycle.
//! - `frames/<observation_id:08>.jpg`: raw sampled JPEG frames.
//! - `audio/<observation_id:08>.wav`: written only when audio is present (VAD active).
//!
//! Recording is opt-in and never logs `LeaseId` credentials.

use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use serde::{Deserialize, Serialize};

use crate::media::observation::{
    DIFF_DEFAULT_DELTA_THRESH, DIFF_DEFAULT_MIN_CHANGED_PIXELS, DIFF_GRID_COLS, DIFF_GRID_ROWS,
    ObservationDiffMeta,
};

use super::model_adapter::{ProposedAction, format_compact_norm1000, pixel_to_norm1000};

pub const TRACE_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceDecisionTier {
    T0Skip,
    T1Fast,
    T2Slow,
    Human,
    Teacher,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceOutcome {
    Skipped,
    Rejected,
    Submitted,
    PartialUnknown,
    OkNoVisualChange,
    OkVisualChanged,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceSessionMeta {
    pub schema_version: u32,
    pub session_id: String,
    pub endpoint_os: String,
    pub window_title_redacted: String,
    pub sampler: TraceSamplerMeta,
    pub privacy: TracePrivacyMeta,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceSamplerMeta {
    pub grid_cols: u8,
    pub grid_rows: u8,
    pub delta_thresh: u8,
    pub min_changed_pixels: u16,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TracePrivacyMeta {
    pub lease_token_redacted: bool,
    pub redact_typed_text: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceObsRecord {
    pub frame_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prev_frame_path: Option<String>,
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
    pub is_keyframe: bool,
    pub diff_mask_hex: String,
    pub changed_tiles: u16,
    pub change_ratio_bps: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_bbox: Option<[u16; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_path: Option<String>,
    pub vad_active: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceTaskRecord {
    pub instruction: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subgoal_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subgoal_roi: Option<[u16; 4]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TraceActionRecord {
    Noop,
    Click { x: u16, y: u16 },
    TypeText { text: String },
    Escalate { reason: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceDecisionRecord {
    pub tier: TraceDecisionTier,
    pub source: String,
    pub model_id: String,
    pub coord_space: String,
    pub action: TraceActionRecord,
    pub compact: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub escalate_reason: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TraceTimingUs {
    pub inference: u64,
    pub act_submit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceExecutionRecord {
    pub outcome: TraceOutcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_category: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_observation_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_change_tiles: Option<u16>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceStep {
    pub v: u32,
    pub step_id: u64,
    pub mono_ts_us: u64,
    pub observation_id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prev_observation_id: Option<u64>,
    pub interrupt_gen: u64,
    pub obs: TraceObsRecord,
    pub task: TraceTaskRecord,
    pub decision: TraceDecisionRecord,
    pub timing_us: TraceTimingUs,
    pub execution: TraceExecutionRecord,
}

#[derive(Clone, Debug)]
pub struct TraceRecorderConfig {
    pub root_dir: PathBuf,
    pub session_id: String,
    pub window_title_redacted: String,
    pub model_id: String,
    pub source: String,
    pub default_tier: TraceDecisionTier,
    pub redact_typed_text: bool,
}

impl TraceRecorderConfig {
    pub fn new(root_dir: impl Into<PathBuf>, session_id: impl Into<String>) -> Self {
        Self {
            root_dir: root_dir.into(),
            session_id: session_id.into(),
            window_title_redacted: "redacted".into(),
            model_id: "unknown".into(),
            source: "gateway".into(),
            default_tier: TraceDecisionTier::T2Slow,
            redact_typed_text: false,
        }
    }
}

/// Input bundle for recording one completed gateway cycle.
pub struct TraceCycleInput<'a> {
    pub observation_id: u64,
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
    pub jpeg: &'a [u8],
    pub audio_wav: Option<&'a [u8]>,
    pub diff: Option<ObservationDiffMeta>,
    pub interrupt_gen: u64,
    pub instruction: &'a str,
    pub action: &'a ProposedAction,
    pub inference_us: u64,
    pub act_submit_us: u64,
    pub outcome: TraceOutcome,
    pub error_category: Option<String>,
}

struct RecorderLinkState {
    last_frame_path: Option<String>,
    last_observation_id: Option<u64>,
}

enum TraceCommand {
    Step {
        frame_abs: PathBuf,
        frame_bytes: Vec<u8>,
        audio_abs: Option<PathBuf>,
        audio_bytes: Option<Vec<u8>>,
        json_line: Vec<u8>,
    },
    Flush(mpsc::SyncSender<()>),
    Shutdown,
}

const TRACE_QUEUE_CAPACITY: usize = 256;

fn write_file_if_new(path: &Path, bytes: &[u8]) {
    if let Ok(mut f) = OpenOptions::new().write(true).create_new(true).open(path) {
        let _ = f.write_all(bytes);
    }
}

fn writer_loop(mut writer: BufWriter<File>, rx: mpsc::Receiver<TraceCommand>) {
    loop {
        let Ok(cmd) = rx.recv() else {
            let _ = writer.flush();
            break;
        };
        let mut should_flush = false;
        let mut should_exit = false;
        let mut pending = Some(cmd);
        while let Some(current) = pending.take() {
            match current {
                TraceCommand::Step {
                    frame_abs,
                    frame_bytes,
                    audio_abs,
                    audio_bytes,
                    json_line,
                } => {
                    if !frame_bytes.is_empty() {
                        write_file_if_new(&frame_abs, &frame_bytes);
                    }
                    if let (Some(a_path), Some(a_bytes)) = (audio_abs, audio_bytes)
                        && !a_bytes.is_empty()
                    {
                        write_file_if_new(&a_path, &a_bytes);
                    }
                    let _ = writer.write_all(&json_line);
                    let _ = writer.write_all(b"\n");
                    should_flush = true;
                }
                TraceCommand::Flush(ack) => {
                    let _ = writer.flush();
                    should_flush = false;
                    let _ = ack.send(());
                }
                TraceCommand::Shutdown => {
                    should_exit = true;
                    break;
                }
            }
            if let Ok(next_cmd) = rx.try_recv() {
                pending = Some(next_cmd);
            }
        }
        if should_flush || should_exit {
            let _ = writer.flush();
        }
        if should_exit {
            break;
        }
    }
}

/// Append-only trace writer for one gateway session backed by a dedicated
/// background I/O thread (zero disk writes or `flush()` on caller threads).
pub struct TraceRecorder {
    config: TraceRecorderConfig,
    session_dir: PathBuf,
    started_at: Instant,
    next_step_id: AtomicU64,
    link_state: Mutex<RecorderLinkState>,
    tx: Option<mpsc::SyncSender<TraceCommand>>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for TraceRecorder {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(TraceCommand::Shutdown);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl TraceRecorder {
    pub fn create(config: TraceRecorderConfig) -> Result<Self, String> {
        if config.session_id.is_empty()
            || config.session_id.contains(['/', '\\'])
            || config.session_id.contains("..")
        {
            return Err("invalid trace session_id".into());
        }
        let session_dir = config.root_dir.join(&config.session_id);
        fs::create_dir_all(session_dir.join("frames"))
            .map_err(|e| format!("create trace frames dir: {e}"))?;
        fs::create_dir_all(session_dir.join("audio"))
            .map_err(|e| format!("create trace audio dir: {e}"))?;

        let meta = TraceSessionMeta {
            schema_version: TRACE_SCHEMA_VERSION,
            session_id: config.session_id.clone(),
            endpoint_os: std::env::consts::OS.into(),
            window_title_redacted: config.window_title_redacted.clone(),
            sampler: TraceSamplerMeta {
                grid_cols: DIFF_GRID_COLS,
                grid_rows: DIFF_GRID_ROWS,
                delta_thresh: DIFF_DEFAULT_DELTA_THRESH,
                min_changed_pixels: DIFF_DEFAULT_MIN_CHANGED_PIXELS,
            },
            privacy: TracePrivacyMeta {
                lease_token_redacted: true,
                redact_typed_text: config.redact_typed_text,
            },
        };
        let meta_bytes =
            serde_json::to_vec_pretty(&meta).map_err(|e| format!("serialize trace meta: {e}"))?;
        fs::write(session_dir.join("meta.json"), meta_bytes)
            .map_err(|e| format!("write trace meta.json: {e}"))?;

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(session_dir.join("events.jsonl"))
            .map_err(|e| format!("open trace events.jsonl: {e}"))?;
        let (tx, rx) = mpsc::sync_channel(TRACE_QUEUE_CAPACITY);
        let worker = thread::Builder::new()
            .name("multicu-trace-writer".into())
            .spawn(move || writer_loop(BufWriter::new(file), rx))
            .map_err(|e| format!("spawn trace writer thread: {e}"))?;

        Ok(Self {
            config,
            session_dir,
            started_at: Instant::now(),
            next_step_id: AtomicU64::new(1),
            link_state: Mutex::new(RecorderLinkState {
                last_frame_path: None,
                last_observation_id: None,
            }),
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    /// Wait until all queued trace steps are flushed to disk.
    pub fn flush(&self) -> Result<(), String> {
        let Some(tx) = &self.tx else {
            return Err("trace writer stopped".into());
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        tx.send(TraceCommand::Flush(ack_tx))
            .map_err(|e| format!("trace flush send: {e}"))?;
        ack_rx.recv().map_err(|e| format!("trace flush wait: {e}"))
    }

    pub fn record_cycle(&self, input: TraceCycleInput<'_>) -> Result<u64, String> {
        let step_id = self.next_step_id.fetch_add(1, Ordering::Relaxed);
        let mono_ts_us = self
            .started_at
            .elapsed()
            .as_micros()
            .min(u128::from(u64::MAX)) as u64;

        let frame_rel = format!("frames/{:08}.jpg", input.observation_id);
        let frame_abs = self.session_dir.join(&frame_rel);
        let (audio_rel, audio_abs, audio_bytes) = match input.audio_wav {
            Some(wav) if !wav.is_empty() => {
                let rel = format!("audio/{:08}.wav", input.observation_id);
                let abs = self.session_dir.join(&rel);
                (Some(rel), Some(abs), Some(wav.to_vec()))
            }
            _ => (None, None, None),
        };

        let sanitized_action = match input.action {
            ProposedAction::TypeText { .. } if self.config.redact_typed_text => {
                ProposedAction::TypeText {
                    text: "[REDACTED]".into(),
                }
            }
            other => other.clone(),
        };

        let compact = format_compact_norm1000(&sanitized_action, input.width, input.height);
        let action_record = match &sanitized_action {
            ProposedAction::Noop => TraceActionRecord::Noop,
            ProposedAction::Click { x, y } => TraceActionRecord::Click {
                x: pixel_to_norm1000(*x, input.width),
                y: pixel_to_norm1000(*y, input.height),
            },
            ProposedAction::TypeText { text } => TraceActionRecord::TypeText { text: text.clone() },
        };

        let (prev_frame_path, prev_observation_id) = {
            let mut guard = self
                .link_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let prev_frame_path = guard.last_frame_path.replace(frame_rel.clone());
            let prev_obs = input
                .diff
                .and_then(|d| d.prev_observation_id)
                .or(guard.last_observation_id);
            guard.last_observation_id = Some(input.observation_id);
            (prev_frame_path, prev_obs)
        };

        let (is_keyframe, diff_mask_hex, changed_tiles, change_ratio_bps, changed_bbox) =
            match input.diff {
                Some(diff) => (
                    diff.is_keyframe,
                    diff.diff_mask_hex(),
                    diff.changed_tiles,
                    diff.change_ratio_bps,
                    diff.changed_bbox,
                ),
                None => {
                    if prev_observation_id.is_none() {
                        let total_tiles = u16::from(DIFF_GRID_COLS) * u16::from(DIFF_GRID_ROWS);
                        let full_hex = format!(
                            "{:016x}{:016x}{:016x}",
                            u64::MAX,
                            u64::MAX,
                            (1u64 << (total_tiles - 128)) - 1
                        );
                        (
                            true,
                            full_hex,
                            total_tiles,
                            10_000,
                            Some([0, 0, 1000, 1000]),
                        )
                    } else {
                        (false, "0".repeat(48), 0, 0, None)
                    }
                }
            };

        let step = TraceStep {
            v: TRACE_SCHEMA_VERSION,
            step_id,
            mono_ts_us,
            observation_id: input.observation_id,
            prev_observation_id,
            interrupt_gen: input.interrupt_gen,
            obs: TraceObsRecord {
                frame_path: frame_rel,
                prev_frame_path,
                width: input.width,
                height: input.height,
                source_width: input.source_width,
                source_height: input.source_height,
                is_keyframe,
                diff_mask_hex,
                changed_tiles,
                change_ratio_bps,
                changed_bbox,
                vad_active: audio_rel.is_some(),
                audio_path: audio_rel,
            },
            task: TraceTaskRecord {
                instruction: input.instruction.to_owned(),
                subgoal_hint: None,
                subgoal_roi: None,
            },
            decision: TraceDecisionRecord {
                tier: self.config.default_tier,
                source: self.config.source.clone(),
                model_id: self.config.model_id.clone(),
                coord_space: "window_client_norm_1000".into(),
                action: action_record,
                compact,
                confidence: None,
                escalate_reason: None,
            },
            timing_us: TraceTimingUs {
                inference: input.inference_us,
                act_submit: input.act_submit_us,
            },
            execution: TraceExecutionRecord {
                outcome: input.outcome,
                error_category: input.error_category,
                post_observation_id: None,
                post_change_tiles: None,
            },
        };

        let json_line =
            serde_json::to_vec(&step).map_err(|e| format!("serialize trace step: {e}"))?;
        let Some(tx) = &self.tx else {
            return Err("trace writer stopped".into());
        };
        tx.send(TraceCommand::Step {
            frame_abs,
            frame_bytes: input.jpeg.to_vec(),
            audio_abs,
            audio_bytes,
            json_line,
        })
        .map_err(|e| format!("enqueue trace step: {e}"))?;
        Ok(step_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_recorder_writes_meta_jsonl_frames_and_optional_audio() {
        let root =
            std::env::temp_dir().join(format!("multicu-trace-test-{}", uuid::Uuid::new_v4()));
        let mut config = TraceRecorderConfig::new(&root, "session-01");
        config.model_id = "qwen2.5-vl-3b".into();
        let recorder = TraceRecorder::create(config).expect("create recorder");

        let diff = ObservationDiffMeta {
            prev_observation_id: None,
            is_keyframe: true,
            grid_cols: DIFF_GRID_COLS,
            grid_rows: DIFF_GRID_ROWS,
            diff_mask: [1, 0, 0],
            changed_tiles: 1,
            change_ratio_bps: 62,
            changed_bbox: Some([0, 0, 62, 100]),
        };

        let step1 = recorder
            .record_cycle(TraceCycleInput {
                observation_id: 1,
                width: 320,
                height: 200,
                source_width: 1280,
                source_height: 800,
                jpeg: &[0xFF, 0xD8, 0xFF, 0xD9],
                audio_wav: None,
                diff: Some(diff),
                interrupt_gen: 0,
                instruction: "click ok",
                action: &ProposedAction::Click { x: 160, y: 100 },
                inference_us: 12_000,
                act_submit_us: 300,
                outcome: TraceOutcome::Submitted,
                error_category: None,
            })
            .expect("step 1");
        assert_eq!(step1, 1);

        let step2 = recorder
            .record_cycle(TraceCycleInput {
                observation_id: 2,
                width: 320,
                height: 200,
                source_width: 1280,
                source_height: 800,
                jpeg: &[0xFF, 0xD8, 0x00, 0xD9],
                audio_wav: Some(b"RIFFdemo"),
                diff: None,
                interrupt_gen: 1,
                instruction: "type hi",
                action: &ProposedAction::TypeText { text: "hi".into() },
                inference_us: 8_000,
                act_submit_us: 200,
                outcome: TraceOutcome::Submitted,
                error_category: None,
            })
            .expect("step 2");
        assert_eq!(step2, 2);
        recorder.flush().expect("flush trace");

        let dir = recorder.session_dir();
        assert!(dir.join("meta.json").exists());
        assert!(dir.join("frames/00000001.jpg").exists());
        assert!(dir.join("frames/00000002.jpg").exists());
        assert!(!dir.join("audio/00000001.wav").exists());
        assert!(dir.join("audio/00000002.wav").exists());

        let content = fs::read_to_string(dir.join("events.jsonl")).expect("read events");
        let lines: Vec<TraceStep> = content
            .lines()
            .map(|line| serde_json::from_str(line).expect("parse trace step"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].decision.compact, "c 502 503");
        assert!(!lines[0].obs.vad_active);
        assert_eq!(lines[1].prev_observation_id, Some(1));
        assert_eq!(
            lines[1].obs.prev_frame_path.as_deref(),
            Some("frames/00000001.jpg")
        );
        assert!(lines[1].obs.vad_active);
        assert_eq!(lines[1].decision.compact, "t hi");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn trace_recorder_emits_full_mask_for_initial_keyframe_without_diff() {
        let root =
            std::env::temp_dir().join(format!("multicu-trace-kf-test-{}", uuid::Uuid::new_v4()));
        let recorder =
            TraceRecorder::create(TraceRecorderConfig::new(&root, "kf-session")).expect("create");
        recorder
            .record_cycle(TraceCycleInput {
                observation_id: 1,
                width: 320,
                height: 200,
                source_width: 1280,
                source_height: 800,
                jpeg: &[0xFF, 0xD8, 0xFF, 0xD9],
                audio_wav: None,
                diff: None,
                interrupt_gen: 0,
                instruction: "init",
                action: &ProposedAction::Noop,
                inference_us: 100,
                act_submit_us: 0,
                outcome: TraceOutcome::Skipped,
                error_category: None,
            })
            .expect("record step 1");
        recorder
            .record_cycle(TraceCycleInput {
                observation_id: 2,
                width: 320,
                height: 200,
                source_width: 1280,
                source_height: 800,
                jpeg: &[0xFF, 0xD8, 0xFF, 0xD9],
                audio_wav: None,
                diff: None,
                interrupt_gen: 0,
                instruction: "next",
                action: &ProposedAction::Noop,
                inference_us: 100,
                act_submit_us: 0,
                outcome: TraceOutcome::Skipped,
                error_category: None,
            })
            .expect("record step 2");
        recorder.flush().expect("flush kf trace");

        let content =
            fs::read_to_string(recorder.session_dir().join("events.jsonl")).expect("read events");
        let lines: Vec<TraceStep> = content
            .lines()
            .map(|line| serde_json::from_str(line).expect("parse"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].obs.is_keyframe);
        assert_eq!(
            lines[0].obs.diff_mask_hex,
            "ffffffffffffffffffffffffffffffff00000000ffffffff"
        );
        assert_eq!(lines[0].obs.changed_tiles, 160);
        assert_eq!(lines[0].obs.change_ratio_bps, 10_000);
        assert_eq!(lines[0].obs.changed_bbox, Some([0, 0, 1000, 1000]));
        assert!(!lines[1].obs.is_keyframe);
        assert_eq!(lines[1].obs.diff_mask_hex, "0".repeat(48));
        assert_eq!(lines[1].obs.changed_tiles, 0);

        let _ = fs::remove_dir_all(&root);
    }
}
