use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use multicu_computer_use::{
    application::{ApplicationError, ComputerUseApplication},
    backend::{
        Availability, BackendError, BackendErrorKind, Capability, ComputerBackend,
        DeliverySemantics, ExecutionPath, Frame, Operation, TouchContact, WindowId, WindowInfo,
    },
    control::{ControlError, ControlRegistry},
};

struct FakeBackend {
    clicks: AtomicUsize,
    fail_touch_release: AtomicBool,
    touch_resets: AtomicUsize,
}

impl ComputerBackend for FakeBackend {
    fn capabilities(&self) -> std::sync::Arc<[Capability]> {
        let capabilities: Vec<Capability> = [
            Operation::ListWindows,
            Operation::CaptureWindow,
            Operation::ClickWindow,
            Operation::InjectTouchFrame,
        ]
        .into_iter()
        .map(|operation| Capability {
            operation,
            availability: Availability::Supported,
            execution_path: match operation {
                Operation::ListWindows => ExecutionPath::WindowEnumeration,
                Operation::CaptureWindow => ExecutionPath::PrintWindow,
                Operation::ClickWindow | Operation::TypeText => ExecutionPath::WindowMessages,
                Operation::InjectTouchFrame => ExecutionPath::SyntheticDesktopTouch,
            },
            effects: vec![],
            delivery: match operation {
                Operation::ClickWindow | Operation::TypeText => DeliverySemantics::MessagesQueued,
                Operation::InjectTouchFrame => DeliverySemantics::ApiAccepted,
                Operation::ListWindows | Operation::CaptureWindow => DeliverySemantics::Snapshot,
            },
            limits: None,
        })
        .collect();
        capabilities.into()
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        Ok(vec![])
    }

    fn capture_window(&self, window_id: &WindowId) -> Result<Frame, BackendError> {
        self.validate_window(window_id)?;
        Ok(Frame {
            width: 1,
            height: 1,
            bgra: vec![0; 4],
        })
    }

    fn click_window(&self, window_id: &WindowId, _x: i32, _y: i32) -> Result<(), BackendError> {
        self.validate_window(window_id)?;
        self.clicks.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn type_text(&self, window_id: &WindowId, _text: &str) -> Result<(), BackendError> {
        self.validate_window(window_id)
    }

    fn inject_touch_frame(&self, _contacts: &[TouchContact]) -> Result<usize, BackendError> {
        Ok(0)
    }

    fn active_touch_count(&self) -> usize {
        0
    }
    fn release_touches(&self) -> Result<(), BackendError> {
        if self.fail_touch_release.load(Ordering::SeqCst) {
            Err(BackendError::new(
                BackendErrorKind::PlatformFailure,
                "synthetic touch release failed",
            ))
        } else {
            Ok(())
        }
    }
    fn reset_touch_device(&self) {
        self.touch_resets.fetch_add(1, Ordering::SeqCst);
    }
}

impl FakeBackend {
    fn validate_window(&self, window_id: &WindowId) -> Result<(), BackendError> {
        if window_id.as_str() == "known-window" {
            Ok(())
        } else {
            Err(BackendError::new(
                BackendErrorKind::InvalidWindow,
                "window is stale",
            ))
        }
    }
}

fn application() -> (ComputerUseApplication, Arc<FakeBackend>) {
    let backend = Arc::new(FakeBackend {
        clicks: AtomicUsize::new(0),
        fail_touch_release: AtomicBool::new(false),
        touch_resets: AtomicUsize::new(0),
    });
    let application =
        ComputerUseApplication::new(Arc::new(ControlRegistry::default()), backend.clone());
    (application, backend)
}

#[test]
fn failed_touch_release_resets_device_and_releases_lease() {
    let (application, backend) = application();
    let lease = application.acquire_control("agent-alpha".into()).unwrap();
    backend.fail_touch_release.store(true, Ordering::SeqCst);

    application.release_control(&lease.lease_id).unwrap();

    assert_eq!(backend.touch_resets.load(Ordering::SeqCst), 1);
    assert_eq!(application.status().control_lease, None);
}

#[test]
fn control_actions_require_a_lease_and_reach_the_backend_when_authorized() {
    let (application, backend) = application();
    let window_id = WindowId::parse("known-window".into()).unwrap();

    assert!(matches!(
        application.click_window("missing", &window_id, 10, 20),
        Err(ApplicationError::Control(ControlError::LeaseExpired))
    ));
    assert_eq!(backend.clicks.load(Ordering::SeqCst), 0);

    let lease = application.acquire_control("agent-alpha".into()).unwrap();
    application
        .click_window(&lease.lease_id, &window_id, 10, 20)
        .unwrap();
    assert_eq!(backend.clicks.load(Ordering::SeqCst), 1);
}

#[test]
fn realtime_submission_is_fenced_against_released_and_replaced_leases() {
    let (application, backend) = application();
    let first = application.acquire_control("agent-alpha".into()).unwrap();
    let old_epoch = first.lease_epoch;
    let renewed = application.renew_control(&first.lease_id).unwrap();
    assert_eq!(renewed.lease_epoch, old_epoch);

    application
        .execute_realtime_command(old_epoch, || backend.clicks.fetch_add(1, Ordering::SeqCst))
        .unwrap();
    assert_eq!(backend.clicks.load(Ordering::SeqCst), 1);

    application.release_control(&first.lease_id).unwrap();
    let replacement = application.acquire_control("agent-beta".into()).unwrap();
    assert!(replacement.lease_epoch > old_epoch);

    let stale = application.execute_realtime_command(old_epoch, || {
        backend.clicks.fetch_add(1, Ordering::SeqCst);
    });
    assert!(matches!(
        stale,
        Err(ApplicationError::Control(ControlError::LeaseRejected))
    ));
    assert_eq!(backend.clicks.load(Ordering::SeqCst), 1);

    application
        .execute_realtime_command(replacement.lease_epoch, || {
            backend.clicks.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();
    assert_eq!(backend.clicks.load(Ordering::SeqCst), 2);
}

#[test]
fn invalid_window_and_agent_arguments_have_stable_categories() {
    let (application, _) = application();

    let error = application.acquire_control("  ".into()).unwrap_err();
    assert_eq!(error.category(), "invalid_argument");

    let id = WindowId::parse("stale-window".into()).unwrap();
    let error = application.capture_window(&id).unwrap_err();
    assert_eq!(error.category(), "window_unavailable");
}

#[test]
fn control_errors_use_types_instead_of_message_text() {
    let (application, _) = application();
    let error = application.renew_control("foreign").unwrap_err();
    assert_eq!(error.category(), "lease_expired");
    assert_eq!(
        error.to_string(),
        "control lease is absent or expired; acquire a new lease"
    );
}

#[test]
fn unsupported_backend_capability_is_rejected_before_calling_the_port() {
    let (application, _) = application();
    let window_id = WindowId::parse("known-window".into()).unwrap();
    let lease = application.acquire_control("agent-alpha".into()).unwrap();
    let error = application
        .type_text(&lease.lease_id, &window_id, "text")
        .unwrap_err();
    assert_eq!(error.category(), "unsupported");
}

#[derive(Default)]
struct SlowClickBackend {
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    clicks: AtomicUsize,
}

impl ComputerBackend for SlowClickBackend {
    fn capabilities(&self) -> std::sync::Arc<[Capability]> {
        let capabilities: Vec<Capability> = [Operation::ClickWindow, Operation::InjectTouchFrame]
            .into_iter()
            .map(|operation| Capability {
                operation,
                availability: Availability::Supported,
                execution_path: match operation {
                    Operation::InjectTouchFrame => ExecutionPath::SyntheticDesktopTouch,
                    _ => ExecutionPath::WindowMessages,
                },
                effects: vec![],
                delivery: match operation {
                    Operation::InjectTouchFrame => DeliverySemantics::ApiAccepted,
                    _ => DeliverySemantics::MessagesQueued,
                },
                limits: None,
            })
            .collect();
        capabilities.into()
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        Ok(Vec::new())
    }

    fn capture_window(&self, _window_id: &WindowId) -> Result<Frame, BackendError> {
        Ok(Frame {
            width: 1,
            height: 1,
            bgra: vec![0; 4],
        })
    }

    fn click_window(&self, _window_id: &WindowId, _x: i32, _y: i32) -> Result<(), BackendError> {
        let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(current, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(30));
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        self.clicks.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn type_text(&self, _window_id: &WindowId, _text: &str) -> Result<(), BackendError> {
        Ok(())
    }

    fn inject_touch_frame(&self, contacts: &[TouchContact]) -> Result<usize, BackendError> {
        Ok(contacts.len())
    }

    fn active_touch_count(&self) -> usize {
        0
    }

    fn release_touches(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn reset_touch_device(&self) {}
}

#[test]
fn batch_executes_with_bounded_parallelism_and_preserves_order() {
    use multicu_computer_use::application::BatchAction;

    let backend = Arc::new(SlowClickBackend::default());
    let application =
        ComputerUseApplication::new(Arc::new(ControlRegistry::default()), backend.clone());
    let lease = application.acquire_control("agent-alpha".into()).unwrap();
    let windows: Vec<WindowId> = (0..8)
        .map(|i| WindowId::parse(format!("window-{i}")).unwrap())
        .collect();
    let actions: Vec<BatchAction> = windows
        .iter()
        .enumerate()
        .map(|(i, window_id)| BatchAction::Click {
            window_id: window_id.clone(),
            x: i as i32,
            y: 0,
        })
        .collect();
    let started = std::time::Instant::now();
    let results = application
        .batch_execute(&lease.lease_id, &actions)
        .unwrap();
    let elapsed = started.elapsed();
    assert_eq!(results.len(), 8);
    assert!(
        results
            .iter()
            .enumerate()
            .all(|(i, r)| r.ok && r.index == i)
    );
    assert_eq!(backend.clicks.load(Ordering::SeqCst), 8);
    // Up to 4 workers overlap; 8 x 30 ms serial would be >= 240 ms.
    assert_eq!(backend.max_in_flight.load(Ordering::SeqCst), 4);
    assert!(
        elapsed < std::time::Duration::from_millis(200),
        "took {elapsed:?}"
    );
}

#[test]
fn batch_requires_lease_and_reports_per_item_errors() {
    use multicu_computer_use::application::BatchAction;

    let backend = Arc::new(SlowClickBackend::default());
    let application =
        ComputerUseApplication::new(Arc::new(ControlRegistry::default()), backend.clone());
    let window = WindowId::parse("known-window".into()).unwrap();
    let actions = vec![
        BatchAction::Click {
            window_id: window.clone(),
            x: 1,
            y: 1,
        },
        BatchAction::TouchFrame {
            contacts: vec![TouchContact {
                pointer_id: 1,
                action: multicu_computer_use::backend::TouchAction::Down,
                x: 5,
                y: 5,
            }],
        },
        BatchAction::Click {
            window_id: window,
            x: 2,
            y: 2,
        },
    ];
    // No lease: the whole batch is rejected before executing anything.
    assert_eq!(
        application
            .batch_execute("missing", &actions)
            .unwrap_err()
            .category(),
        "lease_expired"
    );
    assert_eq!(backend.clicks.load(Ordering::SeqCst), 0);
    let lease = application.acquire_control("agent-alpha".into()).unwrap();
    let results = application
        .batch_execute(&lease.lease_id, &actions)
        .unwrap();
    assert!(results[0].ok);
    assert_eq!(results[1].touched_contacts, Some(1));
    assert!(results[2].ok);
    assert!(application.batch_execute(&lease.lease_id, &[]).is_err());
    let too_many = vec![
        BatchAction::Click {
            window_id: WindowId::parse("w".into()).unwrap(),
            x: 0,
            y: 0,
        };
        65
    ];
    assert_eq!(
        application
            .batch_execute(&lease.lease_id, &too_many)
            .unwrap_err()
            .category(),
        "invalid_argument"
    );
}
