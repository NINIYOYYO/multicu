use std::{
    collections::{HashMap, HashSet},
    hint::black_box,
    sync::{Arc, Barrier, Mutex},
    time::{Duration, Instant},
};

use multicu_computer_use::{
    control::ControlRegistry,
    realtime::{CommandQueue, RealtimeEnvelope},
};

const ITERATIONS: usize = 100_000;
const QUEUE_CAPACITY: usize = 32;

fn main() {
    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("realtime-admission-bench").unwrap();
    let (queue, receiver) = CommandQueue::bounded(
        Arc::clone(&controls),
        "benchmark-session",
        QUEUE_CAPACITY,
        lease.lease_epoch,
    );

    let envelope = RealtimeEnvelope {
        session_id: "benchmark-session".to_owned(),
        lease_epoch: lease.lease_epoch,
        observation_id: "observation-00000001".to_owned(),
        command_id: "command-00000001".to_owned(),
        payload: "pointer_move:640,360",
    };
    let encoded = serde_json::to_vec(&envelope).unwrap();

    let mut json_round_trip = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let start = Instant::now();
        let wire = serde_json::to_vec(black_box(&envelope)).unwrap();
        let decoded: RealtimeEnvelope<String> = serde_json::from_slice(&wire).unwrap();
        black_box(decoded);
        json_round_trip.push(start.elapsed());
    }

    let mut fenced_queue_round_trip = Vec::with_capacity(ITERATIONS);
    let mut submit_fence = Vec::with_capacity(ITERATIONS);
    let mut fenced_handoff = Vec::with_capacity(ITERATIONS);
    for index in 0..ITERATIONS {
        let command = RealtimeEnvelope {
            session_id: "benchmark-session".to_owned(),
            lease_epoch: lease.lease_epoch,
            observation_id: "observation-00000001".to_owned(),
            command_id: format!("command-{index:08}"),
            payload: "pointer_move:640,360",
        };
        let start = Instant::now();
        queue.admit(black_box(command)).unwrap();
        receiver.try_execute_next(black_box).unwrap();
        fenced_queue_round_trip.push(start.elapsed());

        let start = Instant::now();
        controls
            .run_if_epoch_authorized(lease.lease_epoch, || black_box(()))
            .unwrap();
        submit_fence.push(start.elapsed());

        let command = RealtimeEnvelope {
            session_id: "benchmark-session".to_owned(),
            lease_epoch: lease.lease_epoch,
            observation_id: "observation-00000001".to_owned(),
            command_id: format!("handoff-{index:08}"),
            payload: "pointer_move:640,360",
        };
        let start = Instant::now();
        queue.admit(black_box(command)).unwrap();
        receiver
            .try_execute_next(|received| {
                black_box(received);
            })
            .unwrap();
        fenced_handoff.push(start.elapsed());
    }

    println!(
        "realtime admission microbenchmark; iterations={ITERATIONS}; queue_capacity={QUEUE_CAPACITY}"
    );
    println!("wire_envelope_bytes={}", encoded.len());
    report("json_serialize_deserialize", json_round_trip);
    report("lease_fenced_queue_admit_dequeue", fenced_queue_round_trip);
    report("lease_fenced_submit_gate", submit_fence);
    report("admit_dequeue_submit_gate_local_handoff", fenced_handoff);
    benchmark_concurrent_lease_gate(Arc::clone(&controls), lease.lease_epoch);
    benchmark_window_reconciliation();
    println!(
        "scope=local process only; excludes WebRTC/ICE/network, capture, encode/decode, MCP, Windows input, model inference, and visible feedback"
    );
}

fn benchmark_concurrent_lease_gate(controls: Arc<ControlRegistry>, epoch: u64) {
    const WORKERS: usize = 8;
    const ITERATIONS_PER_WORKER: usize = 1_000;
    const SIMULATED_ACTION: Duration = Duration::from_micros(50);

    let order = if std::env::var_os("PERF_PARALLEL_FIRST").is_some() {
        [false, true]
    } else {
        [true, false]
    };
    for serialized in order {
        let gate = Arc::new(Mutex::new(()));
        let start_barrier = Arc::new(Barrier::new(WORKERS + 1));
        let mut workers = Vec::with_capacity(WORKERS);
        for _ in 0..WORKERS {
            let controls = Arc::clone(&controls);
            let gate = Arc::clone(&gate);
            let start_barrier = Arc::clone(&start_barrier);
            workers.push(std::thread::spawn(move || {
                let mut latencies = Vec::with_capacity(ITERATIONS_PER_WORKER);
                start_barrier.wait();
                for _ in 0..ITERATIONS_PER_WORKER {
                    let started = Instant::now();
                    if serialized {
                        let _serial = gate.lock().unwrap();
                        controls.authorize_epoch(epoch).unwrap();
                        spin_for(SIMULATED_ACTION);
                    } else {
                        controls
                            .run_if_epoch_authorized(epoch, || spin_for(SIMULATED_ACTION))
                            .unwrap();
                    }
                    latencies.push(started.elapsed());
                }
                latencies
            }));
        }

        let wall_started = Instant::now();
        start_barrier.wait();
        let samples = workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>();
        let wall = wall_started.elapsed();
        let label = if serialized {
            "serial_gate_simulation"
        } else {
            "parallel_epoch_submission"
        };
        report(label, samples);
        println!(
            "{label}_workers={WORKERS} iterations_per_worker={ITERATIONS_PER_WORKER} simulated_cpu_work_us={} wall_ms={:.3} throughput_ops_s={:.0}",
            SIMULATED_ACTION.as_micros(),
            wall.as_secs_f64() * 1_000.0,
            (WORKERS * ITERATIONS_PER_WORKER) as f64 / wall.as_secs_f64(),
        );
    }
    println!(
        "scope=synthetic local lease gate; serial case models the former global fence, and both cases use the same 50us CPU work; excludes backend, MCP transport, and desktop scheduling"
    );
}

fn spin_for(duration: Duration) {
    let started = Instant::now();
    while started.elapsed() < duration {
        std::hint::spin_loop();
    }
    black_box(started);
}

type WindowKey = (usize, u32);

fn benchmark_window_reconciliation() {
    println!("window registry reconciliation benchmark; synthetic HWND/PID tuples");
    for size in [100, 1_000, 10_000] {
        let snapshot = (0..size * 2)
            .map(|index| (index, (index % 17) as u32))
            .collect::<Vec<_>>();
        let raw = (0..size)
            .map(|index| (index, (index % 17) as u32))
            .collect::<Vec<_>>();
        assert_eq!(
            reconcile_nested(&snapshot, &raw),
            reconcile_indexed(&snapshot, &raw)
        );

        let mut nested = Vec::with_capacity(11);
        let mut indexed = Vec::with_capacity(11);
        for _ in 0..11 {
            let start = Instant::now();
            black_box(reconcile_nested(black_box(&snapshot), black_box(&raw)));
            nested.push(start.elapsed());

            let start = Instant::now();
            black_box(reconcile_indexed(black_box(&snapshot), black_box(&raw)));
            indexed.push(start.elapsed());
        }
        report(&format!("window_reconcile_nested_size_{size}"), nested);
        report(&format!("window_reconcile_indexed_size_{size}"), indexed);
    }
}

fn reconcile_nested(
    snapshot: &[(usize, u32)],
    raw: &[WindowKey],
) -> (HashSet<usize>, Vec<Option<usize>>) {
    let live = snapshot
        .iter()
        .enumerate()
        .filter(|(_, (hwnd, pid))| {
            raw.iter()
                .any(|(raw_hwnd, raw_pid)| raw_hwnd == hwnd && raw_pid == pid)
        })
        .map(|(index, _)| index)
        .collect::<HashSet<_>>();
    let existing = raw
        .iter()
        .map(|(hwnd, pid)| {
            snapshot
                .iter()
                .enumerate()
                .find_map(|(index, (snapshot_hwnd, snapshot_pid))| {
                    (live.contains(&index) && snapshot_hwnd == hwnd && snapshot_pid == pid)
                        .then_some(index)
                })
        })
        .collect();
    (live, existing)
}

fn reconcile_indexed(
    snapshot: &[(usize, u32)],
    raw: &[WindowKey],
) -> (HashSet<usize>, Vec<Option<usize>>) {
    let raw_keys = raw.iter().copied().collect::<HashSet<_>>();
    let live = snapshot
        .iter()
        .enumerate()
        .filter(|(_, key)| raw_keys.contains(key))
        .map(|(index, _)| index)
        .collect::<HashSet<_>>();
    let mut existing_by_key = HashMap::with_capacity(live.len());
    for (index, key) in snapshot.iter().enumerate() {
        if live.contains(&index) {
            existing_by_key.entry(*key).or_insert(index);
        }
    }
    let existing = raw
        .iter()
        .map(|key| existing_by_key.get(key).copied())
        .collect();
    (live, existing)
}

fn report(name: &str, mut samples: Vec<Duration>) {
    samples.sort_unstable();
    save_raw_samples(name, &samples);
    let percentile = |percent: usize| {
        let index = ((samples.len() - 1) * percent).div_ceil(100);
        samples[index]
    };
    let total: Duration = samples.iter().copied().sum();
    let mean_ns = total.as_nanos() as f64 / samples.len() as f64;
    let variance = samples
        .iter()
        .map(|sample| {
            let delta = sample.as_nanos() as f64 - mean_ns;
            delta * delta
        })
        .sum::<f64>()
        / samples.len() as f64;
    println!(
        "{name}: p50={}ns p95={}ns p99={}ns mean={:.1}ns stdev={:.1}ns n={}",
        percentile(50).as_nanos(),
        percentile(95).as_nanos(),
        percentile(99).as_nanos(),
        mean_ns,
        variance.sqrt(),
        samples.len(),
    );
}

fn save_raw_samples(name: &str, samples: &[Duration]) {
    let Ok(directory) = std::env::var("PERF_RAW_DIR") else {
        return;
    };
    std::fs::create_dir_all(&directory).expect("create benchmark raw output directory");
    let path = std::path::Path::new(&directory).join(format!("{name}.csv"));
    let file = std::fs::File::create(path).expect("create benchmark raw output file");
    let mut output = std::io::BufWriter::new(file);
    use std::io::Write as _;
    writeln!(output, "latency_ns").expect("write benchmark raw header");
    for sample in samples {
        writeln!(output, "{}", sample.as_nanos()).expect("write benchmark raw sample");
    }
}
