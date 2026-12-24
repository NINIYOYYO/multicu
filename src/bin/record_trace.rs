//! Real desktop Trace recorder entrypoint for multicu A+B model training.
//!
//! Captures live window observations through the platform backend into
//! `LatestFrameMailbox` + `ObservationSampler` (producing deterministic 16x10
//! `ObservationDiffMeta`), optionally drives actions via an OpenAI-compatible
//! teacher/model endpoint (`CompactNorm1000`), and persists dual-use traces
//! (`meta.json`, `events.jsonl`, `frames/*.jpg`) via `TraceRecorder`.
//!
//! Examples:
//!   cargo run --all-features --bin record_trace -- --list
//!   cargo run --all-features --bin record_trace -- --title Notepad --steps 30 --out traces
//!   cargo run --all-features --bin record_trace -- --title Notepad --model-addr 127.0.0.1:18080 --instruction "click File" --steps 20

use std::{
    error::Error,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use multicu_computer_use::{
    application::ComputerUseApplication,
    control::ControlRegistry,
    media::{
        LatestFrameMailbox,
        observation::{ObservationSampler, SamplerConfig},
    },
    platform,
    realtime::{
        model_adapter::{
            ActionFormat, ModelAdapter, OpenAiCompatibleAdapter, OpenAiCompatibleConfig,
            ProposedAction,
        },
        trace::{
            TraceCycleInput, TraceDecisionTier, TraceOutcome, TraceRecorder, TraceRecorderConfig,
        },
    },
};

struct CliArgs {
    list_only: bool,
    title_filter: Option<String>,
    out_dir: PathBuf,
    session_id: Option<String>,
    instruction: String,
    model_addr: Option<String>,
    model_name: String,
    api_key: Option<String>,
    steps: u64,
    interval_ms: u64,
    dry_run: bool,
    redact_typed_text: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            list_only: false,
            title_filter: None,
            out_dir: PathBuf::from("traces"),
            session_id: None,
            instruction: "observe desktop".into(),
            model_addr: None,
            model_name: "qwen2.5-vl-3b".into(),
            api_key: None,
            steps: 30,
            interval_ms: 100,
            dry_run: false,
            redact_typed_text: false,
        }
    }
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = CliArgs::default();
    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--help" | "-h" => {
                println!(
                    "Usage: record_trace [OPTIONS]\n\
                     Options:\n\
                       --list                     List observable desktop windows and exit\n\
                       --title <SUBSTR>           Match target window title (case-insensitive)\n\
                       --out <DIR>                Trace root directory (default: traces)\n\
                       --session-id <ID>          Custom session id (default: unix timestamp)\n\
                       --instruction <TEXT>       Task instruction stored in trace\n\
                       --model-addr <HOST:PORT>   Optional OpenAI-compatible teacher/model server\n\
                       --model-name <NAME>        Model id (default: qwen2.5-vl-3b)\n\
                       --api-key <KEY>            Optional Bearer API key\n\
                       --steps <N>                Number of steps to record (default: 30)\n\
                       --interval-ms <MS>         Sampling interval in ms (default: 100)\n\
                       --dry-run                  Record model proposals without executing desktop actions\n\
                       --redact-text              Redact TypeText payloads in recorded traces"
                );
                std::process::exit(0);
            }
            "--list" => args.list_only = true,
            "--dry-run" => args.dry_run = true,
            "--redact-text" => args.redact_typed_text = true,
            "--title" => args.title_filter = Some(iter.next().ok_or("--title requires a value")?),
            "--out" => {
                args.out_dir = PathBuf::from(iter.next().ok_or("--out requires a value")?);
            }
            "--session-id" => {
                args.session_id = Some(iter.next().ok_or("--session-id requires a value")?);
            }
            "--instruction" => {
                args.instruction = iter.next().ok_or("--instruction requires a value")?;
            }
            "--model-addr" => {
                args.model_addr = Some(iter.next().ok_or("--model-addr requires a value")?);
            }
            "--model-name" => {
                args.model_name = iter.next().ok_or("--model-name requires a value")?;
            }
            "--api-key" => {
                args.api_key = Some(iter.next().ok_or("--api-key requires a value")?);
            }
            "--steps" => {
                let raw = iter.next().ok_or("--steps requires a value")?;
                args.steps = raw.parse::<u64>().map_err(|_| "invalid --steps")?;
            }
            "--interval-ms" => {
                let raw = iter.next().ok_or("--interval-ms requires a value")?;
                args.interval_ms = raw.parse::<u64>().map_err(|_| "invalid --interval-ms")?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(args)
}

fn map_obs_to_source_px(coord: i32, obs_extent: u32, src_extent: u32) -> i32 {
    if src_extent <= 1 || obs_extent <= 1 {
        return 0;
    }
    let obs_max = i64::from(obs_extent - 1);
    let src_max = i64::from(src_extent - 1);
    let clamped = i64::from(coord).clamp(0, obs_max);
    ((clamped * src_max + obs_max / 2) / obs_max) as i32
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(|e| format!("argument error: {e}"))?;
    let controls = Arc::new(ControlRegistry::default());
    let backend = platform::backend();
    let app = Arc::new(ComputerUseApplication::new(controls, Arc::clone(&backend)));

    let windows = app.list_windows()?;
    if args.list_only {
        for win in &windows {
            println!(
                "{} | pid={} | {}",
                win.window_id.as_str(),
                win.process_id,
                win.title
            );
        }
        return Ok(());
    }

    let target = match &args.title_filter {
        Some(filter) => {
            let needle = filter.to_ascii_lowercase();
            windows
                .into_iter()
                .find(|w| w.title.to_ascii_lowercase().contains(&needle))
                .ok_or_else(|| format!("no window matching title substring '{filter}'"))?
        }
        None => windows
            .into_iter()
            .next()
            .ok_or("no observable desktop windows found")?,
    };

    let session_id = args.session_id.unwrap_or_else(|| {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format!("desktop-{secs}")
    });

    let mut trace_cfg = TraceRecorderConfig::new(&args.out_dir, &session_id);
    trace_cfg.window_title_redacted = target.title.chars().take(32).collect();
    trace_cfg.redact_typed_text = args.redact_typed_text;
    trace_cfg.model_id = if args.model_addr.is_some() {
        args.model_name.clone()
    } else {
        "observe-only".into()
    };
    trace_cfg.source = if args.model_addr.is_some() {
        "teacher".into()
    } else {
        "human_observe".into()
    };
    trace_cfg.default_tier = if args.model_addr.is_some() {
        TraceDecisionTier::Teacher
    } else {
        TraceDecisionTier::Human
    };
    let recorder = TraceRecorder::create(trace_cfg)?;

    let adapter = args.model_addr.as_ref().map(|addr| {
        OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
            address: addr.clone(),
            model: args.model_name.clone(),
            api_key: args.api_key.clone(),
            format: ActionFormat::CompactNorm1000,
            ..Default::default()
        })
    });

    let lease = if adapter.is_some() && !args.dry_run {
        Some(app.acquire_control("record_trace".to_owned())?)
    } else {
        None
    };

    let interval = Duration::from_millis(args.interval_ms.max(20));
    let mailbox = Arc::new(LatestFrameMailbox::new(3840 * 2160));
    let sampler = Arc::new(ObservationSampler::new(
        Arc::clone(&mailbox),
        SamplerConfig {
            interval,
            target: Some((320, 200)),
            ..Default::default()
        },
    ));
    sampler.backdate(interval + Duration::from_millis(50));

    println!(
        "Recording {} steps from window '{}' (pid={}) -> {}",
        args.steps,
        target.title,
        target.process_id,
        recorder.session_dir().display()
    );

    let mut recorded_steps = 0u64;
    while recorded_steps < args.steps {
        let loop_started = tokio::time::Instant::now();
        let cap_backend = Arc::clone(&backend);
        let cap_win = target.window_id.clone();
        let cap_mailbox = Arc::clone(&mailbox);
        let cap_sampler = Arc::clone(&sampler);
        let obs =
            tokio::task::spawn_blocking(move || -> Result<_, Box<dyn Error + Send + Sync>> {
                let captured = cap_backend.capture_window(&cap_win)?;
                let now = Instant::now();
                let _ = cap_mailbox.publish(captured, now);
                Ok(cap_sampler.try_sample(now))
            })
            .await
            .map_err(|e| format!("capture worker failed: {e}"))?
            .map_err(|e| format!("{e}"))?;
        let Some(obs) = obs else {
            let wait = interval.saturating_sub(loop_started.elapsed());
            if !wait.is_zero() {
                tokio::time::sleep(wait).await;
            }
            continue;
        };

        let (action, inference_us) = match &adapter {
            Some(model) => {
                let inf_started = tokio::time::Instant::now();
                let (proposed, _) = model.propose(&obs, &args.instruction).await?;
                let elapsed = inf_started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                (proposed, elapsed)
            }
            None => (ProposedAction::Noop, 0),
        };

        let (act_submit_us, outcome, error_category) = match (&action, &lease) {
            (ProposedAction::Noop, _) | (_, None) => (0, TraceOutcome::Skipped, None),
            (ProposedAction::Click { x, y }, Some(lease_info)) => {
                let sx = map_obs_to_source_px(*x, obs.width, obs.source_width);
                let sy = map_obs_to_source_px(*y, obs.height, obs.source_height);
                let act_app = Arc::clone(&app);
                let lease_id = lease_info.lease_id.clone();
                let win_id = target.window_id.clone();
                tokio::task::spawn_blocking(move || {
                    let act_started = Instant::now();
                    let res = act_app.click_window(&lease_id, &win_id, sx, sy);
                    let us = act_started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                    match res {
                        Ok(()) => (us, TraceOutcome::Submitted, None),
                        Err(err) => (us, TraceOutcome::Rejected, Some(err.category().into())),
                    }
                })
                .await
                .map_err(|e| format!("click worker failed: {e}"))?
            }
            (ProposedAction::TypeText { text }, Some(lease_info)) => {
                let act_app = Arc::clone(&app);
                let lease_id = lease_info.lease_id.clone();
                let win_id = target.window_id.clone();
                let text = text.clone();
                tokio::task::spawn_blocking(move || {
                    let act_started = Instant::now();
                    let res = act_app.type_text(&lease_id, &win_id, &text);
                    let us = act_started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
                    match res {
                        Ok(()) => (us, TraceOutcome::Submitted, None),
                        Err(err) => (us, TraceOutcome::Rejected, Some(err.category().into())),
                    }
                })
                .await
                .map_err(|e| format!("type worker failed: {e}"))?
            }
        };

        recorder.record_cycle(TraceCycleInput {
            observation_id: obs.observation_id,
            width: obs.width,
            height: obs.height,
            source_width: obs.source_width,
            source_height: obs.source_height,
            jpeg: &obs.jpeg,
            audio_wav: obs.audio_wav.as_deref(),
            diff: obs.diff,
            interrupt_gen: 0,
            instruction: &args.instruction,
            action: &action,
            inference_us,
            act_submit_us,
            outcome,
            error_category,
        })?;
        recorded_steps += 1;

        let wait = interval.saturating_sub(loop_started.elapsed());
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }
    }

    if let Some(lease_info) = lease {
        let _ = app.release_control(&lease_info.lease_id);
    }

    println!(
        "Done. Validate with: python training/validate_trace.py {}",
        recorder.session_dir().display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::map_obs_to_source_px;

    #[test]
    fn map_obs_to_source_px_rounds_and_clamps_endpoints() {
        assert_eq!(map_obs_to_source_px(-10, 320, 1280), 0);
        assert_eq!(map_obs_to_source_px(0, 320, 1280), 0);
        assert_eq!(map_obs_to_source_px(319, 320, 1280), 1279);
        assert_eq!(map_obs_to_source_px(999, 320, 1280), 1279);
        assert_eq!(map_obs_to_source_px(160, 320, 1280), 642);
        assert_eq!(map_obs_to_source_px(10, 1, 1280), 0);
        assert_eq!(map_obs_to_source_px(10, 320, 0), 0);
    }
}
