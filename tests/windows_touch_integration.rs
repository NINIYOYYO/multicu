#![cfg(windows)]

#[path = "support/windows_touch_fixture.rs"]
mod fixture;

use multicu_computer_use::backend::{TouchAction, TouchContact};
use multicu_computer_use::win32::TouchInjector;
use std::time::Duration;
use windows::Win32::UI::Input::Pointer::{
    POINTER_FLAG_CONFIDENCE, POINTER_FLAG_DOWN, POINTER_FLAG_INCONTACT, POINTER_FLAG_UP,
    POINTER_FLAG_UPDATE,
};
use windows::Win32::UI::WindowsAndMessaging::{WM_POINTERDOWN, WM_POINTERUP, WM_POINTERUPDATE};

#[test]
#[ignore = "opt-in Windows desktop probe; injects touch into a temporary topmost fixture window"]
fn synthetic_two_contact_frames_reach_private_window_as_wm_pointer() {
    let _dpi_awareness = fixture::DpiAwarenessGuard::per_monitor_v2().unwrap();
    eprintln!(
        "fixture DPI awareness={} (2=per-monitor)",
        fixture::DpiAwarenessGuard::current_awareness()
    );
    let fixture = fixture::WindowFixture::create().unwrap();
    let injector = TouchInjector::default();
    let points = fixture.test_points().unwrap();
    let down_a = points[0];
    let down_b = points[1];
    let ids = [71_u32, 72_u32];
    fixture.assert_hits_own_window(&[down_a, down_b]).unwrap();
    let hold_a = (down_a.0 + 8, down_a.1);
    injector
        .inject_frame(&[contact(ids[0], TouchAction::Down, down_a)])
        .unwrap();
    // Leave one display frame for Windows to dispatch DOWN before UPDATE.
    std::thread::sleep(Duration::from_millis(16));
    injector
        .inject_frame(&[contact(ids[0], TouchAction::Move, hold_a)])
        .unwrap();
    let after_down = fixture.pump_until(2, Duration::from_secs(3));
    assert_eq!(
        after_down.len(),
        2,
        "unexpected first contact frames: {after_down:#?}"
    );
    let first_down = after_down
        .iter()
        .find(|event| event.message == WM_POINTERDOWN)
        .expect("first contact DOWN was not delivered");
    assert_eq!((first_down.x, first_down.y), down_a);
    assert_eq!(
        first_down.flags
            & (POINTER_FLAG_DOWN.0 | POINTER_FLAG_INCONTACT.0 | POINTER_FLAG_CONFIDENCE.0),
        POINTER_FLAG_DOWN.0 | POINTER_FLAG_INCONTACT.0 | POINTER_FLAG_CONFIDENCE.0
    );
    let first_update = after_down
        .iter()
        .find(|event| event.message == WM_POINTERUPDATE)
        .expect("first contact UPDATE was not delivered");
    assert_eq!((first_update.x, first_update.y), hold_a);
    assert_eq!(
        first_update.flags
            & (POINTER_FLAG_UPDATE.0 | POINTER_FLAG_INCONTACT.0 | POINTER_FLAG_CONFIDENCE.0),
        POINTER_FLAG_UPDATE.0 | POINTER_FLAG_INCONTACT.0 | POINTER_FLAG_CONFIDENCE.0
    );
    let mut os_ids = [first_down.pointer_id, 0];

    let base = fixture.event_count();
    injector
        .inject_frame(&[contact(ids[1], TouchAction::Down, down_b)])
        .unwrap();
    let after_second_down_all = fixture.pump_until(base + 2, Duration::from_secs(3));
    let after_second_down = after_second_down_all
        .into_iter()
        .skip(base)
        .collect::<Vec<_>>();
    assert_eq!(
        after_second_down.len(),
        2,
        "unexpected second DOWN frame: {after_second_down:#?}"
    );
    let second_down = after_second_down
        .iter()
        .find(|event| event.message == WM_POINTERDOWN && (event.x, event.y) == down_b)
        .expect("second contact DOWN was not delivered");
    os_ids[1] = second_down.pointer_id;
    assert_ne!(os_ids[0], os_ids[1], "OS pointer IDs must be unique");
    assert!(
        after_second_down.iter().any(|event| {
            event.message == WM_POINTERUPDATE
                && event.pointer_id == os_ids[0]
                && (event.x, event.y) == hold_a
        }),
        "adding a contact must preserve the first contact: {after_second_down:#?}"
    );
    assert_eq!(
        second_down.flags
            & (POINTER_FLAG_DOWN.0 | POINTER_FLAG_INCONTACT.0 | POINTER_FLAG_CONFIDENCE.0),
        POINTER_FLAG_DOWN.0 | POINTER_FLAG_INCONTACT.0 | POINTER_FLAG_CONFIDENCE.0
    );

    let move_a = (down_a.0 + 12, down_a.1 + 9);
    let move_b = (down_b.0 - 12, down_b.1 + 9);
    fixture.assert_hits_own_window(&[move_a, move_b]).unwrap();
    injector
        .inject_frame(&[
            contact(ids[0], TouchAction::Move, move_a),
            contact(ids[1], TouchAction::Move, move_b),
        ])
        .unwrap();
    let base = fixture.event_count();
    let after_move_all = fixture.pump_until(base + 2, Duration::from_secs(3));
    let after_move = after_move_all.into_iter().skip(base).collect::<Vec<_>>();
    fixture.assert_hits_own_window(&[move_a, move_b]).unwrap();
    injector
        .inject_frame(&[
            contact(ids[0], TouchAction::Up, move_a),
            contact(ids[1], TouchAction::Up, move_b),
        ])
        .unwrap();
    let base = fixture.event_count();
    let received_all = fixture.pump_until(base + 2, Duration::from_secs(3));
    let received = received_all.into_iter().skip(base).collect::<Vec<_>>();
    injector.reset_device();
    assert_eq!(
        after_move.len(),
        2,
        "unexpected MOVE frame: {after_move:#?}"
    );
    assert_eq!(received.len(), 2, "unexpected UP frame: {received:#?}");
    for id in os_ids {
        assert_ne!(id, 0);
    }
    for (id, point) in os_ids.into_iter().zip([move_a, move_b]) {
        let update = after_move
            .iter()
            .find(|event| event.pointer_id == id && event.message == WM_POINTERUPDATE)
            .unwrap_or_else(|| panic!("missing UPDATE for OS pointer {id}: {after_move:#?}"));
        assert_eq!((update.x, update.y), point);
        assert_eq!(
            update.flags
                & (POINTER_FLAG_UPDATE.0 | POINTER_FLAG_INCONTACT.0 | POINTER_FLAG_CONFIDENCE.0),
            POINTER_FLAG_UPDATE.0 | POINTER_FLAG_INCONTACT.0 | POINTER_FLAG_CONFIDENCE.0
        );
        let up = received
            .iter()
            .find(|event| event.pointer_id == id && event.message == WM_POINTERUP)
            .unwrap_or_else(|| panic!("missing UP for OS pointer {id}: {received:#?}"));
        assert_eq!((up.x, up.y), point);
        assert_eq!(up.flags & POINTER_FLAG_UP.0, POINTER_FLAG_UP.0);
    }
    assert_eq!(injector.active_count(), 0);
}

fn contact(pointer_id: u32, action: TouchAction, (x, y): (i32, i32)) -> TouchContact {
    TouchContact {
        pointer_id,
        action,
        x,
        y,
    }
}
