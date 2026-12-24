#![cfg(feature = "realtime")]

use multicu_computer_use::{
    backend::Frame,
    media::{
        LatestFrameMailbox,
        observation::{ObservationSampler, SamplerConfig},
    },
    realtime::model_adapter::{
        ActionFormat, BudgetChange, InferenceBudget, ModelAdapter, ModelLoop,
        OpenAiCompatibleAdapter, OpenAiCompatibleConfig, ProposedAction, parse_action,
    },
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};
use tokio_util::sync::CancellationToken;

const BODY: &str =
    r#"{"choices":[{"message":{"content":"{\"action\":\"click\",\"x\":10,\"y\":20}"}}]}"#;

async fn start_stub(
    delay: Duration,
) -> (
    String,
    Arc<AtomicU64>,
    Arc<AtomicU64>,
    CancellationToken,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let connections = Arc::new(AtomicU64::new(0));
    let requests = Arc::new(AtomicU64::new(0));
    let cancellation = CancellationToken::new();
    let connection_counter = Arc::clone(&connections);
    let request_counter = Arc::clone(&requests);
    let stop = cancellation.clone();
    let listener_stop = stop.clone();
    let task = tokio::spawn(async move {
        loop {
            let accepted = tokio::select! {
                _ = listener_stop.cancelled() => break,
                accepted = listener.accept() => accepted,
            };
            let Ok((mut stream, _)) = accepted else { break };
            connection_counter.fetch_add(1, Ordering::Relaxed);
            let request_counter = Arc::clone(&request_counter);
            let conn_stop = stop.clone();
            tokio::spawn(async move {
                let stop = conn_stop;
                loop {
                    let mut header = Vec::new();
                    let mut byte = [0u8; 1];
                    let mut content_length = 0usize;
                    loop {
                        if tokio::select! {
                            _ = stop.cancelled() => { return; }
                            read = stream.read_exact(&mut byte) => read.is_err(),
                        } {
                            return;
                        }
                        header.push(byte[0]);
                        if header.ends_with(b"\r\n\r\n") {
                            let text = String::from_utf8_lossy(&header);
                            for line in text.split("\r\n") {
                                if let Some(value) =
                                    line.to_ascii_lowercase().strip_prefix("content-length:")
                                {
                                    content_length = value.trim().parse().unwrap_or(0);
                                }
                            }
                            break;
                        }
                    }
                    let mut body = vec![0u8; content_length];
                    if tokio::select! {
                        _ = stop.cancelled() => { return; }
                        read = stream.read_exact(&mut body) => read.is_err(),
                    } {
                        return;
                    }
                    request_counter.fetch_add(1, Ordering::Relaxed);
                    assert!(String::from_utf8_lossy(&body).contains("data:image/jpeg;base64,"));
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                        BODY.len(),
                        BODY
                    );
                    if stream.write_all(response.as_bytes()).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    (address, connections, requests, cancellation, task)
}

#[tokio::test]
async fn adapter_reuses_keepalive_connection_and_parses_action() {
    let (address, connections, requests, stop, task) = start_stub(Duration::ZERO).await;
    let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
        address,
        ..Default::default()
    });
    let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
    mailbox
        .publish(
            Frame {
                width: 32,
                height: 32,
                bgra: [10, 20, 30, 255].repeat(32 * 32),
            },
            Instant::now(),
        )
        .unwrap();
    let sampler = ObservationSampler::new(
        mailbox,
        SamplerConfig {
            interval: Duration::from_millis(1),
            target: Some((16, 16)),
            ..Default::default()
        },
    );
    sampler.backdate(Duration::from_millis(200));
    let observation = sampler.try_sample(Instant::now()).unwrap();
    let (first, _) = adapter.propose(&observation, "click").await.unwrap();
    assert_eq!(first, ProposedAction::Click { x: 10, y: 20 });
    sampler.backdate(Duration::from_millis(200));
    let observation = sampler.try_sample(Instant::now()).unwrap();
    let (second, _) = adapter.propose(&observation, "click").await.unwrap();
    assert_eq!(second, ProposedAction::Click { x: 10, y: 20 });
    assert_eq!(requests.load(Ordering::Relaxed), 2);
    // One TCP connection is kept alive for both requests.
    assert_eq!(connections.load(Ordering::Relaxed), 1);
    stop.cancel();
    let _ = task.await;
}

#[tokio::test]
async fn model_loop_is_single_flight_and_reports_latest_observation() {
    let (address, _connections, requests, stop, task) = start_stub(Duration::from_millis(30)).await;
    let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
        address,
        ..Default::default()
    });
    let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
    let publisher = {
        let mailbox = Arc::clone(&mailbox);
        let stop = stop.clone();
        tokio::spawn(async move {
            let mut sequence = 0u32;
            while !stop.is_cancelled() {
                sequence = sequence.wrapping_add(1);
                let color = [(sequence & 0xff) as u8, 20, 30, 255];
                let _ = mailbox.publish(
                    Frame {
                        width: 32,
                        height: 32,
                        bgra: color.repeat(32 * 32),
                    },
                    Instant::now(),
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
    };
    let sampler = ObservationSampler::new(
        mailbox,
        SamplerConfig {
            interval: Duration::from_millis(40),
            target: Some((16, 16)),
            ..Default::default()
        },
    );
    let budget = InferenceBudget::new(Duration::from_millis(100), (64, 64), (16, 16));
    let mut model_loop = ModelLoop::new(sampler, adapter, budget, "click");
    let cancel = stop.clone();
    let controller = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        cancel.cancel();
    });
    let mut proposals = Vec::new();
    let count = model_loop
        .run(&stop, |proposal| proposals.push(proposal))
        .await;
    controller.await.unwrap();
    let _ = publisher.await;
    let _ = task.await;
    assert!(count >= 1, "expected at least one proposal");
    assert_eq!(count, proposals.len() as u64);
    // Requests are single-flight: requests == proposals (no overlapped calls).
    assert_eq!(requests.load(Ordering::Relaxed), count);
    // The loop always cites a real capture sequence and faster frames advance it.
    assert!(proposals.iter().all(|p| p.observation_id > 0));
    assert!(
        proposals
            .iter()
            .all(|p| p.inference >= Duration::from_millis(30))
    );
    // Slow inference (30 ms) within a 100 ms budget must not trigger back-off.
    assert_eq!(model_loop.budget().target, (64, 64));
}

#[test]
fn fast_inference_restores_resolution_and_parse_rejects_unknown() {
    let mut budget = InferenceBudget::new(Duration::from_millis(100), (640, 400), (320, 200));
    assert_eq!(
        budget.observe_latency(Duration::from_millis(200)),
        Some(BudgetChange::Resolution((480, 300)))
    );
    for _ in 0..12 {
        budget.observe_latency(Duration::from_millis(5));
    }
    assert_eq!(budget.target, (640, 400));
    assert!(parse_action("{\"action\":\"scroll\"}").is_err());
}

/// Live probe against a running OpenAI-compatible multimodal server (for
/// example local llama-server on `http://127.0.0.1:18080/v1`). Ignored by
/// default; set `MULTICU_MODEL_ADAPTER_ADDRESS` or pass `--ignored`.
#[tokio::test]
#[ignore]
async fn live_openai_adapter_returns_action_from_local_omni_model() {
    let address =
        std::env::var("MULTICU_MODEL_ADAPTER_ADDRESS").unwrap_or_else(|_| "127.0.0.1:18080".into());
    let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
        address,
        ..Default::default()
    });
    let mailbox = Arc::new(LatestFrameMailbox::new(640 * 400));
    let mut frame = vec![0u8; 320 * 200 * 4];
    for (index, px) in frame.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (x, y) = ((index % 320) as u32, (index / 320) as u32);
        let click = ((120..160).contains(&x) && (60..100).contains(&y)) as u8;
        px[0] = if click == 1 { 40 } else { 230 };
        px[1] = 230;
        px[2] = if click == 1 { 230 } else { 40 };
        px[3] = 255;
    }
    mailbox
        .publish(
            Frame {
                width: 320,
                height: 200,
                bgra: frame,
            },
            Instant::now(),
        )
        .unwrap();
    let sampler = ObservationSampler::new(
        mailbox,
        SamplerConfig {
            interval: Duration::from_millis(1),
            target: Some((320, 200)),
            ..Default::default()
        },
    );
    sampler.backdate(Duration::from_millis(200));
    let observation = sampler.try_sample(Instant::now()).expect("sample");
    let started = Instant::now();
    let (action, text) = adapter
        .propose(&observation, "click the red box")
        .await
        .unwrap();
    let elapsed = started.elapsed();
    println!(
        "live adapter: observation={} {}x{} jpeg={}B latency={:?} text={} action={:?}",
        observation.observation_id,
        observation.width,
        observation.height,
        observation.jpeg.len(),
        elapsed,
        text,
        action
    );
    assert!(
        elapsed < Duration::from_secs(3),
        "inference too slow: {elapsed:?}"
    );
}

/// Live probe of the compact llama.cpp grammar format (`ActionFormat::Compact`).
/// Ignored by default; run against a local llama-server with `--jinja`.
#[tokio::test]
#[ignore]
async fn live_compact_grammar_adapter_is_faster_than_json() {
    let address =
        std::env::var("MULTICU_MODEL_ADAPTER_ADDRESS").unwrap_or_else(|_| "127.0.0.1:18080".into());
    let mailbox = Arc::new(LatestFrameMailbox::new(640 * 400));

    async fn measure(
        address: &str,
        mailbox: &Arc<LatestFrameMailbox>,
        sampler: &ObservationSampler,
        format: ActionFormat,
    ) -> (Duration, Duration) {
        let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
            address: address.to_owned(),
            format,
            ..Default::default()
        });
        let mut total = Vec::new();
        for iteration in 0u32..8 {
            // Publish a fresh frame (moved red box) so the image prefix is
            // not served from the prompt cache.
            let mut frame = vec![0u8; 320 * 200 * 4];
            for (index, px) in frame.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let (x, y) = ((index % 320) as u32, (index / 320) as u32);
                let click = ((40 + iteration * 12..100 + iteration * 12).contains(&x)
                    && (40 + iteration * 8..90 + iteration * 8).contains(&y))
                    as u8;
                px[0] = if click == 1 { 40 } else { 240 };
                px[1] = if click == 1 { 40 } else { 245 };
                px[2] = if click == 1 { 230 } else { 250 };
                px[3] = 255;
            }
            mailbox
                .publish(
                    Frame {
                        width: 320,
                        height: 200,
                        bgra: frame,
                    },
                    Instant::now(),
                )
                .unwrap();
            sampler.backdate(Duration::from_millis(200));
            let observation = sampler.try_sample(Instant::now()).expect("sample");
            let started = Instant::now();
            let (action, text) = adapter
                .propose(&observation, "Click the red button.")
                .await
                .unwrap();
            let elapsed = started.elapsed();
            if iteration > 0 {
                total.push(elapsed);
            }
            println!("{format:?}: {elapsed:?} text={text} action={action:?}");
        }
        total.sort();
        let median = total[total.len() / 2];
        let p95 = total[(total.len() - 1) * 95 / 100];
        println!("{format:?}: median {median:?} p95 {p95:?}");
        (median, p95)
    }
    let samplers = [ActionFormat::Json, ActionFormat::Compact];
    let mut medians = Vec::new();
    for format in samplers {
        let fresh_sampler = ObservationSampler::new(
            Arc::clone(&mailbox),
            SamplerConfig {
                interval: Duration::from_millis(1),
                target: Some((320, 200)),
                ..Default::default()
            },
        );
        let (median, _p95) = measure(&address, &mailbox, &fresh_sampler, format).await;
        medians.push(median);
    }
    println!(
        "json median {:?}, compact median {:?}",
        medians[0], medians[1]
    );
    assert!(medians[1] < medians[0]);
}

fn sse_chunk(payload: &str) -> Vec<u8> {
    format!("{:x}\r\n{}\r\n", payload.len(), payload).into_bytes()
}

/// Minimal SSE (chunked) stub. Each request gets `events` as `data:` payloads;
/// with `finish` it also sends `data: [DONE]` and the terminal chunk. With
/// `hold_after` it keeps the connection open without finishing so tests can
/// observe early action returns.
async fn start_sse_stub(
    events: Vec<&'static str>,
    finish: bool,
    hold_after: bool,
) -> (
    String,
    Arc<AtomicU64>,
    Arc<AtomicU64>,
    CancellationToken,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let connections = Arc::new(AtomicU64::new(0));
    let requests = Arc::new(AtomicU64::new(0));
    let cancellation = CancellationToken::new();
    let connection_counter = Arc::clone(&connections);
    let request_counter = Arc::clone(&requests);
    let stop = cancellation.clone();
    let listener_stop = stop.clone();
    let task = tokio::spawn(async move {
        loop {
            let accepted = tokio::select! {
                _ = listener_stop.cancelled() => break,
                accepted = listener.accept() => accepted,
            };
            let Ok((mut stream, _)) = accepted else { break };
            connection_counter.fetch_add(1, Ordering::Relaxed);
            let request_counter = Arc::clone(&request_counter);
            let conn_stop = stop.clone();
            let events = events.clone();
            tokio::spawn(async move {
                let stop = conn_stop;
                loop {
                    let mut header = Vec::new();
                    let mut byte = [0u8; 1];
                    let mut content_length = 0usize;
                    loop {
                        if tokio::select! {
                            _ = stop.cancelled() => { return; }
                            read = stream.read_exact(&mut byte) => read.is_err(),
                        } {
                            return;
                        }
                        header.push(byte[0]);
                        if header.ends_with(b"\r\n\r\n") {
                            let text = String::from_utf8_lossy(&header);
                            for line in text.split("\r\n") {
                                if let Some(value) =
                                    line.to_ascii_lowercase().strip_prefix("content-length:")
                                {
                                    content_length = value.trim().parse().unwrap_or(0);
                                }
                            }
                            break;
                        }
                    }
                    let mut body = vec![0u8; content_length];
                    if tokio::select! {
                        _ = stop.cancelled() => { return; }
                        read = stream.read_exact(&mut body) => read.is_err(),
                    } {
                        return;
                    }
                    request_counter.fetch_add(1, Ordering::Relaxed);
                    assert!(
                        String::from_utf8_lossy(&body).contains("\"stream\":true"),
                        "adapter must request streaming by default"
                    );
                    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";
                    if stream.write_all(head.as_bytes()).await.is_err() {
                        return;
                    }
                    for event in &events {
                        let payload = format!("data: {event}\n\n");
                        if stream.write_all(&sse_chunk(&payload)).await.is_err() {
                            return;
                        }
                    }
                    if finish {
                        if stream
                            .write_all(&sse_chunk("data: [DONE]\n\n"))
                            .await
                            .is_err()
                        {
                            return;
                        }
                        if stream.write_all(b"0\r\n\r\n").await.is_err() {
                            return;
                        }
                    } else if hold_after {
                        tokio::select! {
                            _ = stop.cancelled() => {}
                            _ = tokio::time::sleep(Duration::from_secs(10)) => {}
                        }
                        return;
                    }
                }
            });
        }
    });
    (address, connections, requests, cancellation, task)
}

fn small_observation() -> multicu_computer_use::media::observation::Observation {
    let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
    mailbox
        .publish(
            Frame {
                width: 32,
                height: 32,
                bgra: [10, 20, 30, 255].repeat(32 * 32),
            },
            Instant::now(),
        )
        .unwrap();
    let sampler = ObservationSampler::new(
        mailbox,
        SamplerConfig {
            interval: Duration::from_millis(1),
            target: Some((16, 16)),
            ..Default::default()
        },
    );
    sampler.backdate(Duration::from_millis(200));
    sampler.try_sample(Instant::now()).unwrap()
}

#[tokio::test]
async fn streaming_sse_returns_action_before_stream_end() {
    let (address, connections, requests, stop, task) = start_sse_stub(
        vec![
            r#"{"choices":[{"delta":{"content":"{\"action\":\"click\","}}]}"#,
            r#"{"choices":[{"delta":{"content":"\"x\":10,\"y\":20}"}}]}"#,
        ],
        false,
        true,
    )
    .await;
    let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
        address,
        timeout: Duration::from_secs(5),
        ..Default::default()
    });
    let observation = small_observation();
    let started = Instant::now();
    let (action, text) = adapter
        .propose(&observation, "click")
        .await
        .expect("streamed action");
    let elapsed = started.elapsed();
    assert_eq!(action, ProposedAction::Click { x: 10, y: 20 });
    assert!(text.contains("\"x\":10"), "text={text}");
    // The stub holds the connection open without [DONE]; the adapter must
    // return as soon as the closing brace arrived.
    assert!(
        elapsed < Duration::from_millis(1500),
        "adapter waited for stream end: {elapsed:?}"
    );
    assert_eq!(requests.load(Ordering::Relaxed), 1);
    assert_eq!(connections.load(Ordering::Relaxed), 1);
    stop.cancel();
    let _ = task.await;
}

#[tokio::test]
async fn streaming_sse_chunked_stream_keeps_keepalive_and_parses_compact() {
    let (address, connections, requests, stop, task) = start_sse_stub(
        vec![
            r#"{"choices":[{"delta":{"content":"c 50"}}]}"#,
            r#"{"choices":[{"delta":{"content":" 50"}}]}"#,
        ],
        true,
        false,
    )
    .await;
    let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
        address,
        format: ActionFormat::Compact,
        ..Default::default()
    });
    let observation = small_observation();
    let (first, _) = adapter.propose(&observation, "click").await.unwrap();
    // 16x16 observation, 50% -> (8, 8).
    assert_eq!(first, ProposedAction::Click { x: 8, y: 8 });
    let (second, _) = adapter.propose(&observation, "click").await.unwrap();
    assert_eq!(second, ProposedAction::Click { x: 8, y: 8 });
    assert_eq!(requests.load(Ordering::Relaxed), 2);
    // A fully drained SSE stream (chunk terminator + [DONE]) stays reusable.
    assert_eq!(connections.load(Ordering::Relaxed), 1);
    stop.cancel();
    let _ = task.await;
}

#[tokio::test]
async fn streaming_sse_noop_returns_on_single_token() {
    let (address, _connections, _requests, stop, task) = start_sse_stub(
        vec![r#"{"choices":[{"delta":{"content":"n"}}]}"#],
        false,
        true,
    )
    .await;
    let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
        address,
        format: ActionFormat::Compact,
        timeout: Duration::from_secs(5),
        ..Default::default()
    });
    let observation = small_observation();
    let started = Instant::now();
    let (action, _) = adapter.propose(&observation, "wait").await.unwrap();
    assert_eq!(action, ProposedAction::Noop);
    assert!(started.elapsed() < Duration::from_millis(1500));
    stop.cancel();
    let _ = task.await;
}

/// One-request stub that records the raw JSON request body for inspection.
async fn start_recording_stub() -> (
    String,
    Arc<std::sync::Mutex<String>>,
    CancellationToken,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let recorded = Arc::new(std::sync::Mutex::new(String::new()));
    let record = Arc::clone(&recorded);
    let stop = CancellationToken::new();
    let listener_stop = stop.clone();
    let task = tokio::spawn(async move {
        let mut accepted = 0usize;
        loop {
            let accepted_stream = tokio::select! {
                _ = listener_stop.cancelled() => break,
                result = listener.accept() => result,
            };
            let Ok((mut stream, _)) = accepted_stream else {
                break;
            };
            accepted += 1;
            let mut header = Vec::new();
            let mut byte = [0u8; 1];
            let mut content_length = 0usize;
            loop {
                if stream.read_exact(&mut byte).await.is_err() {
                    return;
                }
                header.push(byte[0]);
                if header.ends_with(b"\r\n\r\n") {
                    for line in String::from_utf8_lossy(&header).split("\r\n") {
                        if let Some(value) =
                            line.to_ascii_lowercase().strip_prefix("content-length:")
                        {
                            content_length = value.trim().parse().unwrap_or(0);
                        }
                    }
                    break;
                }
            }
            let mut body = vec![0u8; content_length];
            if stream.read_exact(&mut body).await.is_err() {
                return;
            }
            if accepted == 1 {
                *record.lock().unwrap() = String::from_utf8_lossy(&body).into_owned();
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                BODY.len(),
                BODY
            );
            if stream.write_all(response.as_bytes()).await.is_err() {
                return;
            }
        }
    });
    (address, recorded, stop, task)
}

#[tokio::test]
async fn adapter_sends_input_audio_when_observation_has_audio() {
    use multicu_computer_use::media::observation::AudioObservationTap;

    let (address, recorded, stop, task) = start_recording_stub().await;
    let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
    let tap = Arc::new(AudioObservationTap::new(50));
    // 30 ms of a 16 kHz-representable tone at 48 kHz stereo (Phase 1 = 1 kHz).
    let mut samples = Vec::with_capacity(1440 * 2);
    for index in 0..1440 {
        let value = if (index / 24) % 2 == 0 {
            8000i16
        } else {
            -8000
        };
        samples.push(value);
        samples.push(value);
    }
    tap.push_stereo(&samples);
    let sampler = ObservationSampler::new(
        Arc::clone(&mailbox),
        SamplerConfig {
            interval: Duration::from_millis(1),
            target: Some((16, 16)),
            ..Default::default()
        },
    )
    .with_audio(Arc::clone(&tap));
    mailbox
        .publish(
            Frame {
                width: 32,
                height: 32,
                bgra: [10, 20, 30, 255].repeat(32 * 32),
            },
            Instant::now(),
        )
        .unwrap();
    sampler.backdate(Duration::from_millis(200));
    let observation = sampler.try_sample(Instant::now()).unwrap();
    assert!(observation.audio_wav.is_some());

    let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
        address,
        ..Default::default()
    });
    let (action, _) = adapter.propose(&observation, "click").await.unwrap();
    assert_eq!(action, ProposedAction::Click { x: 10, y: 20 });
    let body = recorded.lock().unwrap().clone();
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("valid JSON body");
    let content = parsed["messages"][1]["content"].as_array().unwrap();
    assert_eq!(content[0]["type"], "image_url");
    assert_eq!(content[1]["type"], "input_audio");
    assert_eq!(content[1]["input_audio"]["format"], "wav");
    let audio_b64 = content[1]["input_audio"]["data"].as_str().unwrap();
    assert!(
        audio_b64.starts_with("UklGR"),
        "base64 WAV must start with RIFF header"
    );
    assert_eq!(content[2]["type"], "text");
    assert_eq!(content[2]["text"], "click");
    assert_eq!(parsed["stream"], true);

    // Without the tap the request has no input_audio part.
    let mailbox = Arc::new(LatestFrameMailbox::new(64 * 64));
    mailbox
        .publish(
            Frame {
                width: 32,
                height: 32,
                bgra: [10, 20, 30, 255].repeat(32 * 32),
            },
            Instant::now(),
        )
        .unwrap();
    let plain = ObservationSampler::new(
        mailbox,
        SamplerConfig {
            interval: Duration::from_millis(1),
            target: Some((16, 16)),
            ..Default::default()
        },
    );
    plain.backdate(Duration::from_millis(200));
    let observation = plain.try_sample(Instant::now()).unwrap();
    assert!(observation.audio_wav.is_none());
    let (second, _) = adapter.propose(&observation, "click").await.unwrap();
    assert_eq!(second, ProposedAction::Click { x: 10, y: 20 });
    stop.cancel();
    let _ = task.await;
}
