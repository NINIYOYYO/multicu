#![cfg(windows)]

//! Repeatable high-rate click/touch action latency measurement.
//!
//! Creates a temporary topmost fixture window (same fixture as
//! `windows_touch_integration`), registers it through the real
//! `WindowsBackend::list_windows` identity path, then times:
//!
//! * `click_window` (WM_LBUTTONDOWN + WM_LBUTTONUP posted to the fixture)
//! * `inject_touch_frame` with 1 contact and with 10 simultaneous contacts
//!   (synthetic pointer device; each frame DOWN + UPDATE + UP cycles).
//!
//! The numbers are backend execution latency only (Win32 calls + per-message
//! identity/hit-test validation). They exclude MCP/WebRTC network framing,
//! client display and model inference. Run via `scripts/benchmark-actions.sh`.

#[path = "support/windows_touch_fixture.rs"]
mod fixture;

use multicu_computer_use::{
    backend::{ComputerBackend, TouchAction, TouchContact},
    win32::WindowsBackend,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

const DEFAULT_ITERATIONS: usize = 500;
const MAX_POINTS: usize = 10;

fn iterations() -> usize {
    std::env::var("ACTION_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value >= 10)
        .unwrap_or(DEFAULT_ITERATIONS)
}

fn percentile(sorted: &[Duration], p: usize) -> Duration {
    let index = ((sorted.len().saturating_sub(1)) * p) / 100;
    sorted[index]
}

fn summarize(label: &str, mut samples: Vec<Duration>, iterations: usize) {
    samples.sort_unstable();
    let p50 = percentile(&samples, 50);
    let p95 = percentile(&samples, 95);
    let p99 = percentile(&samples, 99);
    let mean_ns = samples.iter().map(|d| d.as_nanos()).sum::<u128>() / samples.len().max(1) as u128;
    let throughput = iterations as f64 / samples.iter().map(Duration::as_secs_f64).sum::<f64>();
    println!(
        "{label}: n={} p50={:.1}us p95={:.1}us p99={:.1}us max={:.1}us mean={:.1}us throughput={:.1}/s",
        samples.len(),
        p50.as_secs_f64() * 1e6,
        p95.as_secs_f64() * 1e6,
        p99.as_secs_f64() * 1e6,
        samples.last().map_or(0.0, |d| d.as_secs_f64() * 1e6),
        mean_ns as f64 / 1e3,
        throughput,
    );
}

/// Ten distinct points inside the fixture's 260x180 client area, expressed in
/// physical desktop coordinates. The fixture's default test points are at
/// client (55, 65) and (155, 95); this places 10 contacts inside the window.
fn touch_points(fixture: &fixture::WindowFixture) -> Vec<(i32, i32)> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::ClientToScreen;
    let mut points = Vec::with_capacity(MAX_POINTS);
    for row in 0..2 {
        for column in 0..5 {
            let mut point = POINT {
                x: 30 + column * 24,
                y: 30 + row * 30,
            };
            unsafe {
                let _ = ClientToScreen(fixture.hwnd(), &mut point);
            };
            points.push((point.x, point.y));
        }
    }
    points
}

#[test]
#[ignore = "opt-in Windows desktop probe; injects synthetic clicks/touch into a temporary topmost fixture window"]
fn action_click_and_touch_latency_measurement() {
    let _dpi_awareness = fixture::DpiAwarenessGuard::per_monitor_v2().unwrap();
    let fixture = fixture::WindowFixture::create().unwrap();
    // The fixture is created topmost and foregrounded; give the desktop one
    // frame to settle before hit-testing its points.
    std::thread::sleep(Duration::from_millis(150));
    let backend = WindowsBackend::default();

    // Register the fixture through the production window identity path.
    let windows = backend.list_windows().expect("list_windows");
    let window = windows
        .into_iter()
        .find(|window| window.title == "MultiCU private touch fixture")
        .expect("fixture window was not registered");

    let iterations = iterations();
    let (click_x, click_y) = touch_points(&fixture)[0];

    // --- click_window -----------------------------------------------------
    // Warm up the identity/target property path once.
    backend
        .click_window(&window.window_id, click_x, click_y)
        .expect("warmup click");
    let before = fixture.event_count();
    let mut click_samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        backend
            .click_window(&window.window_id, black_box(click_x), black_box(click_y))
            .expect("click_window");
        click_samples.push(start.elapsed());
    }
    summarize("click_window", click_samples, iterations);

    // --- single-contact touch frames -------------------------------------
    let contact_id = 1_u32;
    let baseline_events = fixture.recorded_events().len();
    backend
        .inject_touch_frame(&[TouchContact {
            pointer_id: contact_id,
            action: TouchAction::Down,
            x: click_x,
            y: click_y,
        }])
        .expect("touch warmup down");
    let hold_x = click_x + 4;
    let mut single_samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let move_contact = TouchContact {
            pointer_id: contact_id,
            action: TouchAction::Move,
            x: hold_x,
            y: click_y,
        };
        let up_contact = TouchContact {
            pointer_id: contact_id,
            action: TouchAction::Up,
            x: hold_x,
            y: click_y,
        };
        let down_contact = TouchContact {
            pointer_id: contact_id,
            action: TouchAction::Down,
            x: click_x,
            y: click_y,
        };
        let start = Instant::now();
        backend
            .inject_touch_frame(&[move_contact])
            .expect("touch move");
        backend.inject_touch_frame(&[up_contact]).expect("touch up");
        backend
            .inject_touch_frame(&[down_contact])
            .expect("touch down");
        single_samples.push(start.elapsed());
    }
    backend
        .inject_touch_frame(&[TouchContact {
            pointer_id: contact_id,
            action: TouchAction::Up,
            x: click_x,
            y: click_y,
        }])
        .expect("touch final up");
    summarize(
        "touch_1_contact_down_move_up_cycle",
        single_samples,
        iterations,
    );

    // --- ten-contact touch frames ----------------------------------------
    let touch_points = touch_points(&fixture);
    let contacts: Vec<TouchContact> = touch_points
        .iter()
        .enumerate()
        .map(|(index, &(x, y))| TouchContact {
            pointer_id: index as u32 + 1,
            action: TouchAction::Down,
            x,
            y,
        })
        .collect();
    backend
        .inject_touch_frame(&contacts)
        .expect("10-contact warmup down");
    let hold_points: Vec<(i32, i32)> = touch_points.iter().map(|&(x, y)| (x + 3, y + 2)).collect();
    let mut ten_samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let ups: Vec<TouchContact> = hold_points
            .iter()
            .enumerate()
            .map(|(index, &(x, y))| TouchContact {
                pointer_id: index as u32 + 1,
                action: TouchAction::Up,
                x,
                y,
            })
            .collect();
        let moves: Vec<TouchContact> = hold_points
            .iter()
            .enumerate()
            .map(|(index, &(x, y))| TouchContact {
                pointer_id: index as u32 + 1,
                action: TouchAction::Move,
                x,
                y,
            })
            .collect();
        let downs: Vec<TouchContact> = touch_points
            .iter()
            .enumerate()
            .map(|(index, &(x, y))| TouchContact {
                pointer_id: index as u32 + 1,
                action: TouchAction::Down,
                x,
                y,
            })
            .collect();
        let start = Instant::now();
        backend.inject_touch_frame(&moves).expect("10-contact move");
        backend.inject_touch_frame(&ups).expect("10-contact up");
        backend.inject_touch_frame(&downs).expect("10-contact down");
        ten_samples.push(start.elapsed());
    }
    let ups: Vec<TouchContact> = touch_points
        .iter()
        .enumerate()
        .map(|(index, &(x, y))| TouchContact {
            pointer_id: index as u32 + 1,
            action: TouchAction::Up,
            x,
            y,
        })
        .collect();
    backend
        .inject_touch_frame(&ups)
        .expect("10-contact final up");
    summarize(
        "touch_10_contact_down_move_up_cycle",
        ten_samples,
        iterations,
    );

    // Verify the OS actually delivered touch events to the fixture. On a
    // locked/secure desktop the injected pointer input is consumed by the lock
    // screen instead, so this is reported rather than asserted.
    let new_events = fixture
        .recorded_events()
        .len()
        .saturating_sub(baseline_events);
    println!(
        "fixture_pointer_events_received: {new_events} (before={baseline_events}; 0 expected when the desktop is locked or covered)"
    );
    if let Some(last) = fixture.recorded_events().last() {
        println!(
            "last_pointer_event: msg=0x{:x} pointer_id={} flags=0x{:x} ({}, {})",
            last.message, last.pointer_id, last.flags, last.x, last.y
        );
    }
    backend.reset_touch_device();
    let _ = before;
}
