#![cfg(all(windows, feature = "realtime"))]

//! End-to-end "actual task" probe using the current defaults:
//! real Win32 fixture window -> real `WindowsBackend::capture_window` ->
//! `ObservationSampler` default (320x200, 3840x2160 max_pixels) ->
//! `OpenAiCompatibleAdapter` default (JSON + json_schema) and compact grammar
//! -> `ComputerUseApplication` lease + `click_window` -> fixture receives the
//! click.
//!
//! Ignored by default because it needs a running llama-server on
//! `127.0.0.1:18080` (scripts/start-inference.ps1) and a Windows desktop.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use multicu_computer_use::{
    application::ComputerUseApplication,
    backend::ComputerBackend,
    control::ControlRegistry,
    media::{
        LatestFrameMailbox,
        observation::{ObservationSampler, SamplerConfig},
    },
    realtime::model_adapter::{
        ActionFormat, ModelAdapter, OpenAiCompatibleAdapter, OpenAiCompatibleConfig, ProposedAction,
    },
    win32::WindowsBackend,
};
use windows::{
    Win32::{
        Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM},
        Graphics::Gdi::{
            BeginPaint, CreateSolidBrush, DeleteObject, EndPaint, FillRect, InvalidateRect,
            PAINTSTRUCT, UpdateWindow,
        },
        System::LibraryLoader::GetModuleHandleW,
        UI::WindowsAndMessaging::{
            CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, MSG, PM_REMOVE,
            PeekMessageW, RegisterClassW, SW_SHOWNOACTIVATE, ShowWindow, TranslateMessage,
            UnregisterClassW, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_PAINT, WNDCLASSW, WS_POPUP,
        },
    },
    core::{PCWSTR, w},
};

const WINDOW_WIDTH: i32 = 640;
const WINDOW_HEIGHT: i32 = 360;
// Red button rectangle in window client coordinates (off-center on purpose).
const BUTTON_LEFT: i32 = 80;
const BUTTON_TOP: i32 = 110;
const BUTTON_RIGHT: i32 = 240;
const BUTTON_BOTTOM: i32 = 190;

static BUTTON_ACTIVE: AtomicBool = AtomicBool::new(false);
static CLICK_COUNT: AtomicUsize = AtomicUsize::new(0);
static LAST_CLICK_X: AtomicI32 = AtomicI32::new(-1);
static LAST_CLICK_Y: AtomicI32 = AtomicI32::new(-1);

unsafe extern "system" fn procedure(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if message == WM_PAINT {
        let mut paint = PAINTSTRUCT::default();
        let dc = unsafe { BeginPaint(hwnd, &mut paint) };
        // Light background, then the red button.
        let background = unsafe { CreateSolidBrush(COLORREF(0x00f5f5f5)) };
        let button_color = if BUTTON_ACTIVE.load(Ordering::Acquire) {
            0x0000c000 // green after click (BGR)
        } else {
            0x000000e0 // red
        };
        let button = unsafe { CreateSolidBrush(COLORREF(button_color)) };
        let button_rect = RECT {
            left: BUTTON_LEFT,
            top: BUTTON_TOP,
            right: BUTTON_RIGHT,
            bottom: BUTTON_BOTTOM,
        };
        unsafe {
            let _ = FillRect(dc, &paint.rcPaint, background);
            let _ = FillRect(dc, &button_rect, button);
            let _ = DeleteObject(background.into());
            let _ = DeleteObject(button.into());
            let _ = EndPaint(hwnd, &paint);
        }
        return LRESULT(0);
    }
    if message == WM_LBUTTONDOWN {
        let x = (lparam.0 & 0xffff) as i16 as i32;
        let y = ((lparam.0 >> 16) & 0xffff) as i16 as i32;
        LAST_CLICK_X.store(x, Ordering::Release);
        LAST_CLICK_Y.store(y, Ordering::Release);
        CLICK_COUNT.fetch_add(1, Ordering::AcqRel);
        if (BUTTON_LEFT..BUTTON_RIGHT).contains(&x) && (BUTTON_TOP..BUTTON_BOTTOM).contains(&y) {
            BUTTON_ACTIVE.store(true, Ordering::Release);
            let _ = unsafe { InvalidateRect(Some(hwnd), None, true) };
        }
        return LRESULT(0);
    }
    if message == WM_LBUTTONUP {
        return LRESULT(0);
    }
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

struct Fixture {
    hwnd: isize,
    stop: mpsc::Sender<()>,
}

impl Fixture {
    fn start() -> Result<Self, String> {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        std::thread::spawn(move || {
            let instance: HINSTANCE = match unsafe { GetModuleHandleW(None) } {
                Ok(module) => module.into(),
                Err(error) => {
                    let _ = ready_tx.send(Err(error.to_string()));
                    return;
                }
            };
            let class: Vec<u16> = format!("MultiCU-ModelTaskFixture-{}", std::process::id())
                .encode_utf16()
                .chain(Some(0))
                .collect();
            if unsafe {
                RegisterClassW(&WNDCLASSW {
                    lpfnWndProc: Some(procedure),
                    hInstance: instance,
                    lpszClassName: PCWSTR(class.as_ptr()),
                    ..Default::default()
                })
            } == 0
            {
                let _ = ready_tx.send(Err("RegisterClassW failed".into()));
                return;
            }
            let hwnd = match unsafe {
                CreateWindowExW(
                    Default::default(),
                    PCWSTR(class.as_ptr()),
                    w!("MultiCU model task fixture"),
                    WS_POPUP,
                    60,
                    60,
                    WINDOW_WIDTH,
                    WINDOW_HEIGHT,
                    None,
                    None,
                    Some(instance),
                    None,
                )
            } {
                Ok(hwnd) => hwnd,
                Err(error) => {
                    let _ = ready_tx.send(Err(format!("CreateWindowExW failed: {error}")));
                    return;
                }
            };
            unsafe {
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                let _ = UpdateWindow(hwnd);
            }
            let _ = ready_tx.send(Ok(hwnd.0 as isize));
            loop {
                if stop_rx.try_recv().is_ok() {
                    break;
                }
                let mut message = MSG::default();
                while unsafe { PeekMessageW(&mut message, Some(hwnd), 0, 0, PM_REMOVE) }.as_bool() {
                    unsafe {
                        let _ = TranslateMessage(&message);
                        DispatchMessageW(&message);
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            unsafe {
                let _ = DestroyWindow(hwnd);
                let _ = UnregisterClassW(PCWSTR(class.as_ptr()), Some(instance));
            }
        });
        let hwnd = ready_rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|error| format!("fixture start timeout: {error}"))?
            .map_err(|error| format!("fixture start: {error}"))?;
        Ok(Self {
            hwnd,
            stop: stop_tx,
        })
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        let _ = self.hwnd;
    }
}

#[tokio::test]
#[ignore = "needs llama-server on 127.0.0.1:18080 and a Windows desktop; real capture -> model -> click task"]
async fn default_model_loop_clicks_red_button_in_real_window() {
    let address =
        std::env::var("MULTICU_MODEL_ADAPTER_ADDRESS").unwrap_or_else(|_| "127.0.0.1:18080".into());
    let fixture = Fixture::start().expect("fixture window");
    std::thread::sleep(Duration::from_millis(120));
    let backend = Arc::new(WindowsBackend::default());
    let window = backend
        .list_windows()
        .expect("list_windows")
        .into_iter()
        .find(|window| window.title == "MultiCU model task fixture")
        .expect("fixture window was not registered");
    let frame = backend
        .capture_window(&window.window_id)
        .expect("capture_window");
    println!(
        "captured real window {}x{} from hwnd={}",
        frame.width, frame.height, fixture.hwnd
    );

    let application = ComputerUseApplication::new(
        Arc::new(ControlRegistry::default()),
        Arc::clone(&backend) as Arc<dyn ComputerBackend>,
    );
    let lease = application
        .acquire_control("model-agent".into())
        .expect("lease");

    // The default adapter config (JSON + json_schema) is exercised as a real
    // task three times: capture -> observe -> model -> click -> fixture message.
    for pass in 0..3 {
        CLICK_COUNT.store(0, Ordering::Release);
        BUTTON_ACTIVE.store(false, Ordering::Release);
        let mailbox = Arc::new(LatestFrameMailbox::new(3840 * 2160));
        mailbox
            .publish(
                multicu_computer_use::backend::Frame {
                    width: frame.width,
                    height: frame.height,
                    bgra: frame.bgra.clone(),
                },
                Instant::now(),
            )
            .unwrap();
        let sampler = ObservationSampler::new(Arc::clone(&mailbox), SamplerConfig::default());
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler
            .try_sample(Instant::now())
            .expect("observation from real capture");
        let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
            address: address.clone(),
            ..Default::default()
        });
        let started = Instant::now();
        let (action, text) = adapter
            .propose(&observation, "Click the red button.")
            .await
            .expect("model proposal");
        let inference = started.elapsed();
        println!(
            "default[{pass}]: observation {}x{} jpeg={}B latency={inference:?} text={text} action={action:?}",
            observation.width,
            observation.height,
            observation.jpeg.len(),
        );
        let (click_x, click_y) = match action {
            ProposedAction::Click { x, y } => (
                x * frame.width as i32 / observation.width as i32,
                y * frame.height as i32 / observation.height as i32,
            ),
            other => panic!("expected click, got {other:?}"),
        };
        let click_started = Instant::now();
        application
            .click_window(&lease.lease_id, &window.window_id, click_x, click_y)
            .expect("click_window");
        let click_latency = click_started.elapsed();
        let deadline = Instant::now() + Duration::from_millis(800);
        while CLICK_COUNT.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let count = CLICK_COUNT.load(Ordering::Acquire);
        let hit_x = LAST_CLICK_X.load(Ordering::Acquire);
        let hit_y = LAST_CLICK_Y.load(Ordering::Acquire);
        let inside_button = (BUTTON_LEFT..BUTTON_RIGHT).contains(&hit_x)
            && (BUTTON_TOP..BUTTON_BOTTOM).contains(&hit_y);
        println!(
            "default[{pass}]: click at ({click_x},{click_y}) -> fixture messages={count} at ({hit_x},{hit_y}) inside_red_button={inside_button} click_latency={click_latency:?} total_action_loop={:?}",
            inference + click_latency
        );
        assert!(count > 0, "default[{pass}]: fixture received no click");
        assert!(
            inside_button,
            "default[{pass}]: click ({hit_x},{hit_y}) missed red button {BUTTON_LEFT}..{BUTTON_RIGHT} x {BUTTON_TOP}..{BUTTON_BOTTOM}"
        );
    }

    // The optional compact GBNF format is exercised for latency comparison;
    // the 3B model's grounding is less stable in percent coordinates, so the
    // outcome is reported rather than asserted.
    {
        CLICK_COUNT.store(0, Ordering::Release);
        BUTTON_ACTIVE.store(false, Ordering::Release);
        let mailbox = Arc::new(LatestFrameMailbox::new(3840 * 2160));
        mailbox
            .publish(
                multicu_computer_use::backend::Frame {
                    width: frame.width,
                    height: frame.height,
                    bgra: frame.bgra.clone(),
                },
                Instant::now(),
            )
            .unwrap();
        let sampler = ObservationSampler::new(Arc::clone(&mailbox), SamplerConfig::default());
        sampler.backdate(Duration::from_millis(200));
        let observation = sampler
            .try_sample(Instant::now())
            .expect("observation from real capture");
        let adapter = OpenAiCompatibleAdapter::new(OpenAiCompatibleConfig {
            address: address.clone(),
            format: ActionFormat::Compact,
            ..Default::default()
        });
        let started = Instant::now();
        let (action, text) = adapter
            .propose(&observation, "Click the red button.")
            .await
            .expect("compact model proposal");
        let inference = started.elapsed();
        println!("compact: latency={inference:?} text={text} action={action:?}");
        if let ProposedAction::Click { x, y } = action {
            let click_x = x * frame.width as i32 / observation.width as i32;
            let click_y = y * frame.height as i32 / observation.height as i32;
            application
                .click_window(&lease.lease_id, &window.window_id, click_x, click_y)
                .expect("compact click_window");
            std::thread::sleep(Duration::from_millis(60));
            let hit_x = LAST_CLICK_X.load(Ordering::Acquire);
            let hit_y = LAST_CLICK_Y.load(Ordering::Acquire);
            let inside_button = (BUTTON_LEFT..BUTTON_RIGHT).contains(&hit_x)
                && (BUTTON_TOP..BUTTON_BOTTOM).contains(&hit_y);
            println!(
                "compact: click at ({click_x},{click_y}) fixture_messages={} at ({hit_x},{hit_y}) inside_red_button={inside_button}",
                CLICK_COUNT.load(Ordering::Acquire)
            );
        }
    }
    application
        .release_control(&lease.lease_id)
        .expect("release");
}
