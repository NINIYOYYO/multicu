use std::{
    sync::{Arc, mpsc},
    thread,
    time::Duration,
};

use multicu_computer_use::control::{AcquireError, ControlError, ControlRegistry, LEASE_TTL};

#[test]
fn holds_ownership_across_actions_until_release() {
    let registry = ControlRegistry::default();
    let lease = registry.acquire("agent-alpha").unwrap();

    assert!(registry.authorize(&lease.lease_id).is_ok());
    assert_eq!(registry.current_lease().unwrap().agent_id, "agent-alpha");
    assert!(matches!(
        registry.acquire("agent-beta"),
        Err(AcquireError::Busy { .. })
    ));

    registry.release_with(&lease.lease_id, || Ok(())).unwrap();
    assert_eq!(registry.current_lease(), None);
    assert!(registry.acquire("agent-beta").is_ok());
}

#[test]
fn rejects_foreign_lease_ids() {
    let registry = ControlRegistry::default();
    registry.acquire("agent-alpha").unwrap();

    assert_eq!(
        registry.authorize("foreign-token"),
        Err(ControlError::LeaseRejected)
    );
    assert_eq!(
        registry.release_with("foreign-token", || Ok(())),
        Err(ControlError::LeaseRejected)
    );
}

#[test]
fn renew_extends_the_same_lease() {
    let registry = ControlRegistry::default();
    let lease = registry.acquire("agent-alpha").unwrap();

    let renewed = registry.renew(&lease.lease_id).unwrap();

    assert_eq!(renewed.lease_id, lease.lease_id);
    assert_eq!(renewed.agent_id, lease.agent_id);
    assert!(renewed.expires_in_seconds >= LEASE_TTL.as_secs() - 1);
}

#[test]
fn failed_release_preserves_ownership() {
    let registry = ControlRegistry::default();
    let lease = registry.acquire("agent-alpha").unwrap();

    assert_eq!(
        registry.release_with(&lease.lease_id, || Err::<(), _>(
            ControlError::ReleaseFailed
        )),
        Err(ControlError::ReleaseFailed)
    );
    assert!(registry.authorize(&lease.lease_id).is_ok());
}

#[test]
fn public_status_does_not_expose_the_control_token() {
    let registry = ControlRegistry::default();
    let lease = registry.acquire("agent-alpha").unwrap();
    let status = serde_json::to_value(registry.current_lease().unwrap()).unwrap();

    assert_eq!(status["agent_id"], "agent-alpha");
    assert!(status.get("lease_id").is_none());
    assert!(!status.to_string().contains(&lease.lease_id));
}

#[test]
fn status_reads_do_not_wait_for_native_release_cleanup() {
    let registry = Arc::new(ControlRegistry::default());
    let lease = registry.acquire("agent-alpha").unwrap();
    let (cleanup_started_tx, cleanup_started_rx) = mpsc::channel();
    let (finish_cleanup_tx, finish_cleanup_rx) = mpsc::channel();
    let release_registry = Arc::clone(&registry);
    let release = thread::spawn(move || {
        release_registry.release_with(&lease.lease_id, || {
            cleanup_started_tx.send(()).unwrap();
            finish_cleanup_rx.recv().unwrap();
            Ok(())
        })
    });
    cleanup_started_rx
        .recv_timeout(Duration::from_secs(1))
        .unwrap();

    let (status_tx, status_rx) = mpsc::channel();
    let status_registry = Arc::clone(&registry);
    let status = thread::spawn(move || {
        status_tx.send(status_registry.current_lease()).unwrap();
    });
    let observed = status_rx.recv_timeout(Duration::from_secs(1));

    finish_cleanup_tx.send(()).unwrap();
    release.join().unwrap().unwrap();
    status.join().unwrap();
    assert_eq!(observed.unwrap().unwrap().agent_id, "agent-alpha");
}

#[test]
fn admitted_actions_for_one_lease_can_overlap() {
    let registry = Arc::new(ControlRegistry::default());
    let lease = registry.acquire("agent-alpha").unwrap();
    let (started_tx, started_rx) = mpsc::channel();
    let mut workers = Vec::new();
    let mut finishers = Vec::new();

    for _ in 0..2 {
        let registry = Arc::clone(&registry);
        let lease_id = lease.lease_id.clone();
        let started_tx = started_tx.clone();
        let (finish_tx, finish_rx) = mpsc::channel();
        finishers.push(finish_tx);
        workers.push(thread::spawn(move || {
            registry
                .run_if_authorized(&lease_id, || {
                    started_tx.send(()).unwrap();
                    finish_rx.recv().unwrap();
                })
                .unwrap();
        }));
    }

    let started = started_rx.recv_timeout(Duration::from_millis(100)).is_ok()
        && started_rx.recv_timeout(Duration::from_millis(100)).is_ok();
    for finish in finishers {
        finish.send(()).unwrap();
    }
    for worker in workers {
        worker.join().unwrap();
    }
    assert!(
        started,
        "the second action did not enter while the first was active"
    );
}

#[test]
fn renew_does_not_wait_for_an_admitted_action() {
    let registry = Arc::new(ControlRegistry::default());
    let lease = registry.acquire("agent-alpha").unwrap();
    let (started_tx, started_rx) = mpsc::channel();
    let (finish_tx, finish_rx) = mpsc::channel();
    let action_registry = Arc::clone(&registry);
    let action_lease = lease.lease_id.clone();
    let action = thread::spawn(move || {
        action_registry.run_if_authorized(&action_lease, || {
            started_tx.send(()).unwrap();
            finish_rx.recv().unwrap();
        })
    });
    started_rx.recv_timeout(Duration::from_secs(1)).unwrap();

    let (renewed_tx, renewed_rx) = mpsc::channel();
    let renew_registry = Arc::clone(&registry);
    let renew_lease = lease.lease_id.clone();
    let renew = thread::spawn(move || {
        renewed_tx.send(renew_registry.renew(&renew_lease)).unwrap();
    });
    let renewed = renewed_rx.recv_timeout(Duration::from_millis(100));

    finish_tx.send(()).unwrap();
    action.join().unwrap().unwrap();
    renew.join().unwrap();
    assert_eq!(renewed.unwrap().unwrap().lease_id, lease.lease_id);
}

#[test]
fn release_waits_for_admitted_actions_before_cleanup() {
    let registry = Arc::new(ControlRegistry::default());
    let lease = registry.acquire("agent-alpha").unwrap();
    let (started_tx, started_rx) = mpsc::channel();
    let (finish_tx, finish_rx) = mpsc::channel();
    let action_registry = Arc::clone(&registry);
    let action_lease = lease.lease_id.clone();
    let action = thread::spawn(move || {
        action_registry.run_if_authorized(&action_lease, || {
            started_tx.send(()).unwrap();
            finish_rx.recv().unwrap();
        })
    });
    started_rx.recv_timeout(Duration::from_secs(1)).unwrap();

    let (cleanup_tx, cleanup_rx) = mpsc::channel();
    let release_registry = Arc::clone(&registry);
    let release_lease = lease.lease_id.clone();
    let release = thread::spawn(move || {
        release_registry.release_with(&release_lease, || {
            cleanup_tx.send(()).unwrap();
            Ok(())
        })
    });
    assert!(cleanup_rx.recv_timeout(Duration::from_millis(30)).is_err());

    finish_tx.send(()).unwrap();
    action.join().unwrap().unwrap();
    cleanup_rx.recv_timeout(Duration::from_secs(1)).unwrap();
    release.join().unwrap().unwrap();
    assert_eq!(registry.current_lease(), None);
}
