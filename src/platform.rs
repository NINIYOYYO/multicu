use std::sync::Arc;

use crate::backend::ComputerBackend;
#[cfg(any(not(windows), test))]
use crate::backend::{
    Availability, BackendError, BackendErrorKind, Capability, DeliverySemantics, ExecutionPath,
    Frame, Operation, TouchContact, WindowId, WindowInfo,
};

/// Select the native desktop adapter for the current endpoint process.
pub fn backend() -> Arc<dyn ComputerBackend> {
    #[cfg(windows)]
    {
        Arc::new(crate::win32::WindowsBackend::default())
    }
    #[cfg(not(windows))]
    {
        Arc::new(UnsupportedBackend)
    }
}

/// Keeps unsupported targets explicit while native adapters are implemented.
/// This lets the shared service and MCP schemas build without claiming desktop support.
#[cfg(any(not(windows), test))]
struct UnsupportedBackend;

#[cfg(any(not(windows), test))]
impl UnsupportedBackend {
    fn unavailable(operation: &str) -> BackendError {
        BackendError::new(
            BackendErrorKind::Unsupported,
            format!("{operation} is not implemented for this platform"),
        )
    }
}

#[cfg(any(not(windows), test))]
impl ComputerBackend for UnsupportedBackend {
    fn capability_availability(&self, _operation: Operation) -> Option<Availability> {
        Some(Availability::Unsupported)
    }

    fn capabilities(&self) -> std::sync::Arc<[Capability]> {
        // Static table: `computer.status` rebuilds its payload per call and
        // must not re-allocate an identical capability list each time.
        static CACHED: std::sync::OnceLock<std::sync::Arc<[Capability]>> =
            std::sync::OnceLock::new();
        std::sync::Arc::clone(CACHED.get_or_init(|| {
            [
                (Operation::ListWindows, ExecutionPath::WindowEnumeration),
                (Operation::CaptureWindow, ExecutionPath::PrintWindow),
                (Operation::ClickWindow, ExecutionPath::WindowMessages),
                (Operation::TypeText, ExecutionPath::WindowMessages),
                (
                    Operation::InjectTouchFrame,
                    ExecutionPath::SyntheticDesktopTouch,
                ),
            ]
            .into_iter()
            .map(|(operation, execution_path)| Capability {
                operation,
                availability: Availability::Unsupported,
                execution_path,
                effects: Vec::new(),
                delivery: DeliverySemantics::Snapshot,
                limits: None,
            })
            .collect()
        }))
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        Err(Self::unavailable("window enumeration"))
    }

    fn capture_window(&self, _window_id: &WindowId) -> Result<Frame, BackendError> {
        Err(Self::unavailable("window capture"))
    }

    fn click_window(&self, _window_id: &WindowId, _x: i32, _y: i32) -> Result<(), BackendError> {
        Err(Self::unavailable("window click"))
    }

    fn type_text(&self, _window_id: &WindowId, _text: &str) -> Result<(), BackendError> {
        Err(Self::unavailable("text input"))
    }

    fn inject_touch_frame(&self, _contacts: &[TouchContact]) -> Result<usize, BackendError> {
        Err(Self::unavailable("touch input"))
    }

    fn active_touch_count(&self) -> usize {
        0
    }

    fn release_touches(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn reset_touch_device(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_adapter_never_advertises_or_executes_desktop_operations() {
        let backend = UnsupportedBackend;
        let capabilities = backend.capabilities();

        assert_eq!(capabilities.len(), 5);
        assert!(
            capabilities
                .iter()
                .all(|capability| capability.availability == Availability::Unsupported)
        );
        assert_eq!(
            backend.list_windows().unwrap_err().kind,
            BackendErrorKind::Unsupported
        );
    }
}
