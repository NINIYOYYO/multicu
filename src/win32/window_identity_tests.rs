use std::sync::Arc;

use windows::{
    Win32::{
        Foundation::{HANDLE, HWND},
        UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, GetPropW, RemovePropW, SetPropW, WINDOW_EX_STYLE,
            WINDOW_STYLE, WS_CHILD,
        },
    },
    core::{PCWSTR, w},
};

use super::{WindowIdentity, guarded_submit, guarded_submit_with_recovery, validate_stable_hit};
use crate::backend::{BackendErrorKind, WindowId};

struct TestWindow(HWND);

impl TestWindow {
    fn new() -> Self {
        // No WS_VISIBLE: this fixture never activates or displays a window.
        Self(
            unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE::default(),
                    w!("STATIC"),
                    w!("MultiCU lifecycle fixture"),
                    WINDOW_STYLE::default(),
                    0,
                    0,
                    1,
                    1,
                    None,
                    None,
                    None,
                    None,
                )
            }
            .expect("hidden fixture window must be created"),
        )
    }
}

impl Drop for TestWindow {
    fn drop(&mut self) {
        let _ = unsafe { DestroyWindow(self.0) };
    }
}

struct TestChild(HWND);

impl TestChild {
    fn new(parent: HWND) -> Self {
        // WS_CHILD without WS_VISIBLE keeps this fixture off the user's desktop.
        let child = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                w!("STATIC"),
                w!("hidden child fixture"),
                WS_CHILD,
                0,
                0,
                1,
                1,
                Some(parent),
                None,
                None,
                None,
            )
        }
        .expect("hidden child fixture must be created");
        Self(child)
    }
}

impl Drop for TestChild {
    fn drop(&mut self) {
        let _ = unsafe { DestroyWindow(self.0) };
    }
}

fn property() -> Arc<[u16]> {
    format!("MultiCU.TestIdentity.{}", uuid::Uuid::new_v4())
        .encode_utf16()
        .chain(Some(0))
        .collect::<Vec<_>>()
        .into()
}

#[test]
fn replacing_a_marker_rejects_same_hwnd_pid_and_thread() {
    let fixture = TestWindow::new();
    let identity = WindowIdentity::register(fixture.0.0 as isize, std::process::id(), property());
    identity.validate().unwrap();
    let changed_marker = identity.marker.wrapping_add(1).max(1);
    unsafe {
        SetPropW(
            fixture.0,
            PCWSTR(identity.property.as_ptr()),
            Some(HANDLE(changed_marker as *mut _)),
        )
    }
    .unwrap();

    assert_eq!(
        identity.validate().unwrap_err().kind,
        BackendErrorKind::InvalidWindow
    );
    let _ = unsafe { RemovePropW(fixture.0, PCWSTR(identity.property.as_ptr())) };
}

#[test]
fn target_identity_installs_and_validates_a_child_marker() {
    let parent = TestWindow::new();
    let child = TestChild::new(parent.0);
    let identity = WindowIdentity::register(parent.0.0 as isize, std::process::id(), property());
    let target = identity.snapshot_guard().target(child.0).unwrap();

    let marker = unsafe { GetPropW(child.0, PCWSTR(target.property.as_ptr())) };
    assert_eq!(marker.0 as usize, target.marker);
    target.validate().unwrap();
}

#[test]
fn target_identity_rejects_a_replaced_child_marker() {
    let parent = TestWindow::new();
    let child = TestChild::new(parent.0);
    let identity = WindowIdentity::register(parent.0.0 as isize, std::process::id(), property());
    let target = identity.snapshot_guard().target(child.0).unwrap();
    unsafe {
        SetPropW(
            child.0,
            PCWSTR(target.property.as_ptr()),
            Some(HANDLE(target.marker.wrapping_add(1).max(1) as *mut _)),
        )
    }
    .unwrap();

    assert!(target.validate().is_err());
    let _ = unsafe { RemovePropW(child.0, PCWSTR(target.property.as_ptr())) };
}

#[test]
fn target_identity_reuses_cached_property_until_root_identity_drops() {
    let parent = TestWindow::new();
    let child = TestChild::new(parent.0);
    let identity = WindowIdentity::register(parent.0.0 as isize, std::process::id(), property());
    let guard = identity.snapshot_guard();

    let first = guard.target(child.0).unwrap();
    let first_property = first.property;
    let first_marker = first.marker;
    assert!(!unsafe { GetPropW(child.0, PCWSTR(first_property.as_ptr())) }.is_invalid());
    drop(first);

    // Property remains installed in the per-root LRU cache for reuse.
    assert_eq!(
        unsafe { GetPropW(child.0, PCWSTR(first_property.as_ptr())) }.0 as usize,
        first_marker
    );
    let second = guard.target(child.0).unwrap();
    assert_eq!(second.property, first_property);
    assert_eq!(second.marker, first_marker);
    drop(second);
    drop(guard);
    drop(identity);

    assert!(unsafe { GetPropW(child.0, PCWSTR(first_property.as_ptr())) }.is_invalid());
}

#[test]
fn target_identity_cache_evicts_least_recently_used_child_property() {
    let parent = TestWindow::new();
    let identity = WindowIdentity::register(parent.0.0 as isize, std::process::id(), property());
    let guard = identity.snapshot_guard();
    let children: Vec<_> = (0..=super::TARGET_CACHE_CAPACITY)
        .map(|_| TestChild::new(parent.0))
        .collect();

    let mut properties = Vec::with_capacity(children.len());
    for child in &children[..super::TARGET_CACHE_CAPACITY] {
        let target = guard.target(child.0).unwrap();
        properties.push(target.property);
    }

    // Touch child 0 so child 1 becomes the least-recently-used entry.
    let touched = guard.target(children[0].0).unwrap();
    assert_eq!(touched.property, properties[0]);
    drop(touched);

    // Inserting one more distinct child evicts child 1, not child 0.
    let overflow = guard
        .target(children[super::TARGET_CACHE_CAPACITY].0)
        .unwrap();
    let overflow_property = overflow.property;
    drop(overflow);

    assert!(!unsafe { GetPropW(children[0].0, PCWSTR(properties[0].as_ptr())) }.is_invalid());
    assert!(unsafe { GetPropW(children[1].0, PCWSTR(properties[1].as_ptr())) }.is_invalid());
    assert!(
        !unsafe {
            GetPropW(
                children[super::TARGET_CACHE_CAPACITY].0,
                PCWSTR(overflow_property.as_ptr()),
            )
        }
        .is_invalid()
    );
}

#[test]
fn target_identity_cache_replaces_stale_marker_on_next_lookup() {
    let parent = TestWindow::new();
    let child = TestChild::new(parent.0);
    let identity = WindowIdentity::register(parent.0.0 as isize, std::process::id(), property());
    let guard = identity.snapshot_guard();

    let first = guard.target(child.0).unwrap();
    let first_property = first.property;
    let changed_marker = first.marker.wrapping_add(1).max(1);
    drop(first);

    unsafe {
        SetPropW(
            child.0,
            PCWSTR(first_property.as_ptr()),
            Some(HANDLE(changed_marker as *mut _)),
        )
    }
    .unwrap();

    let refreshed = guard.target(child.0).unwrap();
    assert_ne!(refreshed.property, first_property);
    refreshed.validate().unwrap();
    let _ = unsafe { RemovePropW(child.0, PCWSTR(first_property.as_ptr())) };
}

#[test]
fn destroying_a_window_invalidates_the_instance() {
    let fixture = TestWindow::new();
    let identity = WindowIdentity::register(fixture.0.0 as isize, std::process::id(), property());
    identity.validate().unwrap();
    drop(fixture);

    assert_eq!(
        identity.validate().unwrap_err().kind,
        BackendErrorKind::InvalidWindow
    );
}

#[test]
fn dropping_an_identity_removes_only_its_own_property() {
    let fixture = TestWindow::new();
    let property = property();
    let identity =
        WindowIdentity::register(fixture.0.0 as isize, std::process::id(), property.clone());
    identity.validate().unwrap();
    drop(identity);

    assert!(unsafe { GetPropW(fixture.0, PCWSTR(property.as_ptr())) }.is_invalid());
}

#[test]
fn failed_validation_permanently_retires_the_old_window_id() {
    let fixture = TestWindow::new();
    let backend = super::super::WindowsBackend::default();
    let id = WindowId::parse("test-window".into()).unwrap();
    let identity = WindowIdentity::register(fixture.0.0 as isize, std::process::id(), property());
    let property = identity.property.clone();
    let marker = identity.marker;
    backend.windows.lock().unwrap().insert(id.clone(), identity);
    backend.window_guard(&id).unwrap();
    let _ = unsafe { RemovePropW(fixture.0, PCWSTR(property.as_ptr())) };

    assert_eq!(
        backend.window_guard(&id).unwrap_err().kind,
        BackendErrorKind::InvalidWindow
    );
    unsafe {
        SetPropW(
            fixture.0,
            PCWSTR(property.as_ptr()),
            Some(HANDLE(marker as *mut _)),
        )
    }
    .unwrap();
    assert_eq!(
        backend.window_guard(&id).unwrap_err().kind,
        BackendErrorKind::InvalidWindow
    );
    let _ = unsafe { RemovePropW(fixture.0, PCWSTR(property.as_ptr())) };
}

#[test]
fn mismatched_pid_cannot_receive_an_identity_proof() {
    let fixture = TestWindow::new();
    let property = property();
    let identity = WindowIdentity::register(
        fixture.0.0 as isize,
        std::process::id().wrapping_add(1),
        property.clone(),
    );

    assert_eq!(
        identity.validate().unwrap_err().kind,
        BackendErrorKind::InvalidWindow
    );
    assert!(unsafe { GetPropW(fixture.0, PCWSTR(property.as_ptr())) }.is_invalid());
}

#[test]
fn backend_instances_keep_independent_window_proofs() {
    let fixture = TestWindow::new();
    let first = WindowIdentity::register(fixture.0.0 as isize, std::process::id(), property());
    let second = WindowIdentity::register(fixture.0.0 as isize, std::process::id(), property());
    first.validate().unwrap();
    second.validate().unwrap();
    drop(first);

    second.validate().unwrap();
}

#[test]
fn dropping_a_stale_identity_preserves_the_replacement_marker() {
    let fixture = TestWindow::new();
    let property = property();
    let old = WindowIdentity::register(fixture.0.0 as isize, std::process::id(), property.clone());
    old.validate().unwrap();
    let replacement = WindowIdentity::register(fixture.0.0 as isize, std::process::id(), property);
    assert_eq!(
        old.validate().unwrap_err().kind,
        BackendErrorKind::InvalidWindow
    );
    drop(old);

    replacement.validate().unwrap();
}

#[test]
fn guarded_submission_stops_after_identity_changes_and_reports_unknown_delivery() {
    let valid = std::cell::Cell::new(true);
    let mut submitted = Vec::new();
    let result = guarded_submit(
        ["down", "up", "next"],
        || {
            valid
                .get()
                .then_some(())
                .ok_or_else(|| "identity changed".to_owned())
        },
        |message| {
            submitted.push(message);
            if message == "down" {
                valid.set(false);
            }
            Ok(())
        },
    );

    assert_eq!(submitted, ["down"]);
    let error = result.unwrap_err();
    assert_eq!(error.submitted, 1);
    assert_eq!(error.attempted, 1);
    assert!(error.submission_outcome_unknown);
}

#[test]
fn hit_test_change_between_click_messages_stops_the_remaining_sequence() {
    let current_target = std::cell::Cell::new((10isize, 4i32, 8i32));
    let expected_target = (10isize, 4i32, 8i32);
    let mut submitted = Vec::new();
    let result = guarded_submit(
        ["down", "up"],
        || validate_stable_hit(&expected_target, Ok(current_target.get())),
        |message| {
            submitted.push(message);
            if message == "down" {
                // The hit test now resolves to a different child after layout
                // changes; the up message must not be sent to the stale target.
                current_target.set((11, 4, 8));
            }
            Ok(())
        },
    );

    assert_eq!(submitted, ["down"]);
    let error = result.unwrap_err();
    assert_eq!(error.submitted, 1);
    assert_eq!(error.attempted, 1);
    assert!(error.submission_outcome_unknown);
    assert_eq!(
        error.reason,
        "click target or target-relative coordinate changed"
    );
}

#[test]
fn guarded_submission_that_fails_validation_first_reports_no_messages_sent() {
    let mut submitted = Vec::new();
    let result = guarded_submit(
        [1, 2],
        || Err("identity invalid".to_owned()),
        |message| {
            submitted.push(message);
            Ok(())
        },
    );

    assert!(submitted.is_empty());
    let error = result.unwrap_err();
    assert_eq!(error.submitted, 0);
    assert_eq!(error.attempted, 0);
    assert!(!error.submission_outcome_unknown);
}

#[test]
fn submit_error_marks_delivery_unknown_and_stops_the_sequence() {
    let mut submitted = Vec::new();
    let result = guarded_submit(
        [1, 2, 3],
        || Ok(()),
        |message| {
            submitted.push(message);
            Err("post failed".to_owned())
        },
    );

    assert_eq!(submitted, [1]);
    let error = result.unwrap_err();
    assert_eq!(error.submitted, 0);
    assert_eq!(error.attempted, 1);
    assert!(error.submission_outcome_unknown);
}

#[test]
fn partial_click_attempt_runs_identity_checked_release_recovery() {
    let submitted = std::cell::RefCell::new(Vec::new());
    let mut validation = 0;
    let result = guarded_submit_with_recovery(
        ["down", "up"],
        || {
            validation += 1;
            if validation == 2 {
                Err("layout changed".into())
            } else {
                Ok(())
            }
        },
        |message| {
            submitted.borrow_mut().push(message);
            Ok(())
        },
        || {
            submitted.borrow_mut().push("recovery_up");
            Ok(())
        },
    );

    let error = result.unwrap_err();
    assert_eq!(*submitted.borrow(), ["down", "recovery_up"]);
    assert_eq!(error.submitted, 2);
    assert_eq!(error.attempted, 2);
    assert!(error.submission_outcome_unknown);
}

#[test]
fn guarded_text_submission_stops_when_focus_switches_between_characters() {
    let focused = std::cell::Cell::new(10usize);
    let mut posted = Vec::new();
    let result = guarded_submit(
        ['a', 'b', 'c'],
        || {
            (focused.get() == 10)
                .then_some(())
                .ok_or_else(|| "focused control changed".to_owned())
        },
        |character| {
            posted.push(character);
            focused.set(11);
            Ok(())
        },
    );

    assert_eq!(posted, ['a']);
    let error = result.unwrap_err();
    assert_eq!(error.submitted, 1);
    assert_eq!(error.attempted, 1);
    assert!(error.submission_outcome_unknown);
    assert_eq!(error.reason, "focused control changed");
}
