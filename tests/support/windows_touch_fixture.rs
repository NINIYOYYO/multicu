#![allow(dead_code)]

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::Pointer::{GetPointerInfo, POINTER_INFO};
use windows::Win32::UI::WindowsAndMessaging::{
    BringWindowToTop, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
    GetClientRect, PM_REMOVE, PeekMessageW, RegisterClassW, SW_SHOW, SetForegroundWindow,
    ShowWindow, TranslateMessage, UnregisterClassW, WM_POINTERDOWN, WM_POINTERUP, WM_POINTERUPDATE,
    WNDCLASSW, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP, WindowFromPoint,
};
use windows::core::{PCWSTR, w};

#[link(name = "user32")]
unsafe extern "system" {
    fn SetThreadDpiAwarenessContext(context: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
    fn GetThreadDpiAwarenessContext() -> *mut std::ffi::c_void;
    fn GetAwarenessFromDpiAwarenessContext(context: *mut std::ffi::c_void) -> i32;
}

pub struct DpiAwarenessGuard(*mut std::ffi::c_void);

impl DpiAwarenessGuard {
    pub fn per_monitor_v2() -> windows::core::Result<Self> {
        // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 is the documented -4 sentinel.
        let previous = unsafe { SetThreadDpiAwarenessContext((-4_isize) as *mut _) };
        if previous.is_null() {
            return Err(windows::core::Error::from_thread());
        }
        Ok(Self(previous))
    }

    pub fn current_awareness() -> i32 {
        let context = unsafe { GetThreadDpiAwarenessContext() };
        unsafe { GetAwarenessFromDpiAwarenessContext(context) }
    }
}

impl Drop for DpiAwarenessGuard {
    fn drop(&mut self) {
        let _ = unsafe { SetThreadDpiAwarenessContext(self.0) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointerEvent {
    pub message: u32,
    pub pointer_id: u32,
    pub flags: u32,
    pub x: i32,
    pub y: i32,
    pub info_error: Option<i32>,
}

static POINTER_EVENTS: OnceLock<Mutex<std::collections::HashMap<isize, Vec<PointerEvent>>>> =
    OnceLock::new();

fn events() -> &'static Mutex<std::collections::HashMap<isize, Vec<PointerEvent>>> {
    POINTER_EVENTS.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

unsafe extern "system" fn fixture_window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if matches!(message, WM_POINTERDOWN | WM_POINTERUPDATE | WM_POINTERUP) {
        let pointer_id = (wparam.0 & 0xffff) as u32;
        let mut info = POINTER_INFO::default();
        let event = match unsafe { GetPointerInfo(pointer_id, &mut info) } {
            Ok(()) => PointerEvent {
                message,
                pointer_id: info.pointerId,
                flags: info.pointerFlags.0,
                x: info.ptPixelLocation.x,
                y: info.ptPixelLocation.y,
                info_error: None,
            },
            Err(error) => PointerEvent {
                message,
                pointer_id,
                flags: 0,
                x: 0,
                y: 0,
                info_error: Some(error.code().0),
            },
        };
        events()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(hwnd.0 as isize)
            .or_default()
            .push(event);
        return unsafe { DefWindowProcW(hwnd, message, wparam, lparam) };
    }

    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

pub struct WindowFixture {
    hwnd: HWND,
    instance: HINSTANCE,
    class_name: Vec<u16>,
}

impl WindowFixture {
    pub fn create() -> windows::core::Result<Self> {
        let instance = unsafe { GetModuleHandleW(None)? }.into();
        let class_name = format!("MultiCuTouchFixture-{}", std::process::id())
            .encode_utf16()
            .chain(Some(0))
            .collect::<Vec<_>>();
        let class = WNDCLASSW {
            lpfnWndProc: Some(fixture_window_proc),
            hInstance: instance,
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..Default::default()
        };

        if unsafe { RegisterClassW(&class) } == 0 {
            return Err(windows::core::Error::from_thread());
        }

        let hwnd = unsafe {
            CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
                PCWSTR(class_name.as_ptr()),
                w!("MultiCU private touch fixture"),
                WS_POPUP,
                0,
                0,
                260,
                180,
                None,
                None,
                Some(instance),
                None,
            )
        }?;
        unsafe {
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = SetForegroundWindow(hwnd);
            let _ = BringWindowToTop(hwnd);
        };

        events()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd.0 as isize, Vec::new());

        Ok(Self {
            hwnd,
            instance,
            class_name,
        })
    }

    pub fn hwnd(&self) -> HWND {
        self.hwnd
    }

    pub fn test_points(&self) -> windows::core::Result<[(i32, i32); 2]> {
        let mut rect = RECT::default();
        unsafe { GetClientRect(self.hwnd, &mut rect)? };
        let mut first = POINT {
            x: rect.left + 55,
            y: rect.top + 65,
        };
        let mut second = POINT {
            x: rect.left + 155,
            y: rect.top + 95,
        };
        unsafe {
            ClientToScreen(self.hwnd, &mut first).ok()?;
            ClientToScreen(self.hwnd, &mut second).ok()?;
        }

        let points = [(first.x, first.y), (second.x, second.y)];
        self.assert_hits_own_window(&points)?;
        Ok(points)
    }

    pub fn assert_hits_own_window(&self, points: &[(i32, i32)]) -> windows::core::Result<()> {
        for (x, y) in points {
            let hit = unsafe { WindowFromPoint(POINT { x: *x, y: *y }) };
            if hit != self.hwnd {
                return Err(windows::core::Error::new(
                    windows::core::HRESULT(0x8000_4005_u32 as i32),
                    format!(
                        "fixture safety hit-test failed at ({x}, {y}); hit HWND={hit:?}, fixture HWND={:?}",
                        self.hwnd
                    ),
                ));
            }
        }
        Ok(())
    }

    pub fn event_count(&self) -> usize {
        events()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(self.hwnd.0 as isize))
            .map_or(0, Vec::len)
    }

    pub fn recorded_events(&self) -> Vec<PointerEvent> {
        events()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(self.hwnd.0 as isize))
            .cloned()
            .unwrap_or_default()
    }

    pub fn pump_until(&self, expected_events: usize, timeout: Duration) -> Vec<PointerEvent> {
        let deadline = Instant::now() + timeout;
        loop {
            let mut message = windows::Win32::UI::WindowsAndMessaging::MSG::default();
            while unsafe { PeekMessageW(&mut message, Some(self.hwnd), 0, 0, PM_REMOVE) }.as_bool()
            {
                unsafe {
                    let _ = TranslateMessage(&message);
                    DispatchMessageW(&message);
                }
            }

            let received = self.recorded_events();
            if received.len() >= expected_events || Instant::now() >= deadline {
                return received;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for WindowFixture {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
            let _ = UnregisterClassW(PCWSTR(self.class_name.as_ptr()), Some(self.instance));
        }
        events()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(self.hwnd.0 as isize));
    }
}
