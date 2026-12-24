use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};
use uuid::Uuid;

pub const LEASE_TTL: Duration = Duration::from_secs(120);

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LeaseInfo {
    pub agent_id: String,
    pub lease_id: String,
    /// Monotonically increasing fencing token for this endpoint lease.
    pub lease_epoch: u64,
    pub expires_in_seconds: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LeaseStatus {
    pub agent_id: String,
    pub expires_in_seconds: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcquireError {
    Busy {
        current_owner: String,
        expires_in_seconds: u64,
    },
    LeaseEpochExhausted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlError {
    LeaseExpired,
    LeaseRejected,
    ReleaseFailed,
    LeaseEpochExhausted,
}

impl std::fmt::Display for ControlError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::LeaseExpired => "control lease is absent or expired; acquire a new lease",
            Self::LeaseRejected => "lease_id does not own this endpoint",
            Self::ReleaseFailed => "could not release active touch contacts",
            Self::LeaseEpochExhausted => "endpoint lease epoch space is exhausted",
        })
    }
}

impl std::error::Error for ControlError {}

#[derive(Clone, Debug)]
struct ActiveLease {
    agent_id: String,
    lease_id: String,
    lease_epoch: u64,
    expires_at: Instant,
}

struct State {
    active: Option<ActiveLease>,
    next_lease_epoch: u64,
    in_flight: usize,
}

impl Default for State {
    fn default() -> Self {
        Self {
            active: None,
            next_lease_epoch: 1,
            in_flight: 0,
        }
    }
}

#[derive(Default)]
pub struct ControlRegistry {
    state: Mutex<State>,
    // Serializes admission with lease transitions, not the admitted action
    // itself. Release and expiry wait for all admitted actions to drain.
    operation: Mutex<()>,
    idle: Condvar,
}

struct ActionPermit<'a> {
    registry: &'a ControlRegistry,
}

impl Drop for ActionPermit<'_> {
    fn drop(&mut self) {
        let mut state = self
            .registry
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.in_flight -= 1;
        if state.in_flight == 0 {
            self.registry.idle.notify_all();
        }
    }
}

impl ControlRegistry {
    /// Admission check only; execution must additionally hold the operation fence.
    pub fn authorize_epoch(&self, epoch: u64) -> Result<(), ControlError> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match state.active.as_ref() {
            Some(active) if active.expires_at <= Instant::now() => Err(ControlError::LeaseExpired),
            Some(active) if active.lease_epoch == epoch => Ok(()),
            Some(_) => Err(ControlError::LeaseRejected),
            None => Err(ControlError::LeaseExpired),
        }
    }

    pub fn current_lease(&self) -> Option<LeaseStatus> {
        let now = Instant::now();
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state
            .active
            .as_ref()
            .filter(|lease| lease.expires_at > now)
            .map(|lease| LeaseStatus {
                agent_id: lease.agent_id.clone(),
                expires_in_seconds: lease.expires_at.saturating_duration_since(now).as_secs(),
            })
    }

    pub fn acquire(&self, agent_id: impl Into<String>) -> Result<LeaseInfo, AcquireError> {
        let _operation = self
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(active) = state.active.as_ref() {
            if active.expires_at <= now {
                return Err(AcquireError::Busy {
                    current_owner: active.agent_id.clone(),
                    expires_in_seconds: 0,
                });
            }
            return Err(AcquireError::Busy {
                current_owner: active.agent_id.clone(),
                expires_in_seconds: active.expires_at.saturating_duration_since(now).as_secs(),
            });
        }

        let lease_epoch = state.next_lease_epoch;
        let Some(next_lease_epoch) = lease_epoch.checked_add(1) else {
            return Err(AcquireError::LeaseEpochExhausted);
        };
        let lease = ActiveLease {
            agent_id: agent_id.into(),
            lease_id: Uuid::new_v4().to_string(),
            lease_epoch,
            expires_at: now + LEASE_TTL,
        };
        let info = lease_info(&lease, now);
        state.next_lease_epoch = next_lease_epoch;
        state.active = Some(lease);
        Ok(info)
    }

    pub fn renew(&self, lease_id: &str) -> Result<LeaseInfo, ControlError> {
        let _operation = self
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(active) = state.active.as_mut() else {
            return Err(ControlError::LeaseExpired);
        };
        if active.expires_at <= now {
            return Err(ControlError::LeaseExpired);
        }
        if active.lease_id != lease_id {
            return Err(ControlError::LeaseRejected);
        }
        active.expires_at = now + LEASE_TTL;
        Ok(lease_info(active, now))
    }

    pub fn authorize(&self, lease_id: &str) -> Result<(), ControlError> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match state.active.as_ref() {
            Some(active) if active.lease_id == lease_id && active.expires_at > Instant::now() => {
                Ok(())
            }
            Some(active) if active.lease_id == lease_id => Err(ControlError::LeaseExpired),
            Some(_) => Err(ControlError::LeaseRejected),
            None => Err(ControlError::LeaseExpired),
        }
    }

    /// Validate token and epoch against the same state snapshot.
    pub fn authorize_binding(&self, lease_id: &str, epoch: u64) -> Result<(), ControlError> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match state.active.as_ref() {
            Some(active) if active.lease_id != lease_id || active.lease_epoch != epoch => {
                Err(ControlError::LeaseRejected)
            }
            Some(active) if active.expires_at > Instant::now() => Ok(()),
            _ => Err(ControlError::LeaseExpired),
        }
    }

    pub fn run_if_authorized<T>(
        &self,
        lease_id: &str,
        action: impl FnOnce() -> T,
    ) -> Result<T, ControlError> {
        let operation = self
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _permit = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            match state.active.as_ref() {
                Some(active)
                    if active.lease_id == lease_id && active.expires_at > Instant::now() => {}
                Some(active) if active.lease_id == lease_id => {
                    return Err(ControlError::LeaseExpired);
                }
                Some(_) => return Err(ControlError::LeaseRejected),
                None => return Err(ControlError::LeaseExpired),
            }
            state.in_flight += 1;
            ActionPermit { registry: self }
        };
        drop(operation);
        Ok(action())
    }

    /// Runs a realtime command only while the exact lease generation remains active.
    /// Admission is ordered against lease transitions. Release and expiry wait
    /// for admitted commands before clearing ownership or native input state.
    pub fn run_if_epoch_authorized<T>(
        &self,
        lease_epoch: u64,
        action: impl FnOnce() -> T,
    ) -> Result<T, ControlError> {
        let operation = self
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _permit = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            match state.active.as_ref() {
                Some(active) if active.expires_at <= Instant::now() => {
                    return Err(ControlError::LeaseExpired);
                }
                Some(active) if active.lease_epoch != lease_epoch => {
                    return Err(ControlError::LeaseRejected);
                }
                None => return Err(ControlError::LeaseExpired),
                Some(_) => {}
            }
            state.in_flight += 1;
            ActionPermit { registry: self }
        };
        drop(operation);
        Ok(action())
    }

    pub fn release_with<T>(
        &self,
        lease_id: &str,
        before_release: impl FnOnce() -> Result<T, ControlError>,
    ) -> Result<T, ControlError> {
        let _operation = self
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match state.active.as_ref() {
            Some(active) if active.lease_id == lease_id && active.expires_at > Instant::now() => {
                drop(state);
                self.wait_for_actions();
                let result = before_release()?;
                self.state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .active = None;
                Ok(result)
            }
            Some(_) => Err(ControlError::LeaseRejected),
            None => Err(ControlError::LeaseExpired),
        }
    }

    pub fn expire_with(&self, cleanup: impl FnOnce() -> bool) -> bool {
        // Fast path: skip the operation fence when no lease exists or none is expired.
        let maybe_expired = {
            let now = Instant::now();
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .active
                .as_ref()
                .is_some_and(|lease| lease.expires_at <= now)
        };
        if !maybe_expired {
            return false;
        }
        let _operation = self
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let expired = {
            let now = Instant::now();
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .active
                .as_ref()
                .is_some_and(|lease| lease.expires_at <= now)
        };
        if expired {
            self.wait_for_actions();
            let cleanup_succeeded = cleanup();
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .active = None;
            !cleanup_succeeded
        } else {
            false
        }
    }

    fn wait_for_actions(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while state.in_flight != 0 {
            state = self
                .idle
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

fn lease_info(lease: &ActiveLease, now: Instant) -> LeaseInfo {
    LeaseInfo {
        agent_id: lease.agent_id.clone(),
        lease_id: lease.lease_id.clone(),
        lease_epoch: lease.lease_epoch,
        expires_in_seconds: lease.expires_at.saturating_duration_since(now).as_secs(),
    }
}
