use std::{
    future::Future,
    sync::{Arc, Mutex},
    time::Duration,
};

use base64::Engine as _;
use multicu_computer_use::{
    application::ComputerUseApplication,
    backend::{
        Availability, BackendError, BackendErrorKind, Capability, ComputerBackend,
        DeliverySemantics, ExecutionOutcome, ExecutionPath, ExecutionProgress, Frame, Operation,
        SideEffect, TouchContact, WindowId, WindowInfo,
    },
    control::ControlRegistry,
    server::ComputerServer,
};
use rmcp::{
    ClientHandler, RoleClient, RoleServer, ServiceExt,
    model::{CallToolRequestParams, CallToolResult, ClientConfig},
    service::{RunningService, ServiceError},
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Default)]
struct FakeBackend {
    calls: Mutex<Vec<&'static str>>,
    error: Option<BackendErrorKind>,
    execution: Option<ExecutionProgress>,
    touch_supported: bool,
}

impl FakeBackend {
    fn record(&self, name: &'static str) {
        self.calls.lock().unwrap().push(name);
    }
    fn check(&self) -> Result<(), BackendError> {
        self.error.map_or(Ok(()), |kind| {
            let error = BackendError::new(kind, "controlled backend failure");
            Err(self
                .execution
                .map_or(error.clone(), |progress| error.with_execution(progress)))
        })
    }
}

impl ComputerBackend for FakeBackend {
    fn capabilities(&self) -> std::sync::Arc<[Capability]> {
        let mut capabilities = [
            (
                Operation::ListWindows,
                ExecutionPath::WindowEnumeration,
                DeliverySemantics::Snapshot,
            ),
            (
                Operation::CaptureWindow,
                ExecutionPath::PrintWindow,
                DeliverySemantics::Snapshot,
            ),
            (
                Operation::ClickWindow,
                ExecutionPath::WindowMessages,
                DeliverySemantics::MessagesQueued,
            ),
            (
                Operation::TypeText,
                ExecutionPath::WindowMessages,
                DeliverySemantics::MessagesQueued,
            ),
        ]
        .into_iter()
        .map(|(operation, execution_path, delivery)| Capability {
            operation,
            availability: Availability::Supported,
            execution_path,
            effects: if delivery == DeliverySemantics::MessagesQueued {
                vec![SideEffect::EnqueuesWindowMessages]
            } else {
                vec![]
            },
            delivery,
            limits: None,
        })
        .collect::<Vec<_>>();
        capabilities.push(if self.touch_supported {
            Capability {
                operation: Operation::InjectTouchFrame,
                availability: Availability::Conditional,
                execution_path: ExecutionPath::SyntheticDesktopTouch,
                effects: vec![
                    SideEffect::MayActivateWindow,
                    SideEffect::AffectsInteractiveDesktop,
                ],
                delivery: DeliverySemantics::ApiAccepted,
                limits: None,
            }
        } else {
            Capability::unsupported(
                Operation::InjectTouchFrame,
                ExecutionPath::SyntheticDesktopTouch,
            )
        });
        capabilities.into()
    }
    fn list_windows(&self) -> Result<Vec<WindowInfo>, BackendError> {
        self.record("list");
        self.check()?;
        Ok(vec![WindowInfo {
            window_id: WindowId::parse("opaque-window".into()).unwrap(),
            title: "Fixture".into(),
            process_id: 42,
        }])
    }
    fn capture_window(&self, _id: &WindowId) -> Result<Frame, BackendError> {
        self.record("capture");
        self.check()?;
        Ok(Frame {
            width: 1,
            height: 1,
            bgra: vec![3, 2, 1, 255],
        })
    }
    fn click_window(&self, _id: &WindowId, _x: i32, _y: i32) -> Result<(), BackendError> {
        self.record("click");
        self.check()
    }
    fn type_text(&self, _id: &WindowId, _text: &str) -> Result<(), BackendError> {
        self.record("type");
        self.check()
    }
    fn inject_touch_frame(&self, contacts: &[TouchContact]) -> Result<usize, BackendError> {
        self.record("touch");
        self.check()?;
        Ok(contacts.len())
    }
    fn active_touch_count(&self) -> usize {
        0
    }
    fn release_touches(&self) -> Result<(), BackendError> {
        self.record("release");
        Ok(())
    }
    fn reset_touch_device(&self) {
        self.record("reset");
    }
}

struct Client;
impl ClientHandler for Client {
    fn get_info(&self) -> ClientConfig {
        ClientConfig::default()
    }
}

struct Session {
    client: RunningService<RoleClient, Client>,
    server: RunningService<RoleServer, ComputerServer>,
}

async fn bounded<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(TIMEOUT, future)
        .await
        .expect("MCP request timed out")
}

impl Session {
    async fn new(backend: Arc<FakeBackend>) -> Self {
        Self::with_application(Arc::new(ComputerUseApplication::new(
            Arc::new(ControlRegistry::default()),
            backend,
        )))
        .await
    }
    async fn with_application(application: Arc<ComputerUseApplication>) -> Self {
        let (server_io, client_io) = tokio::io::duplex(65536);
        let server =
            tokio::spawn(async move { ComputerServer::new(application).serve(server_io).await });
        let client = bounded(Client.serve(client_io)).await.unwrap();
        let server = bounded(server).await.unwrap().unwrap();
        Self { client, server }
    }
    async fn call(
        &self,
        name: &'static str,
        arguments: Value,
    ) -> Result<CallToolResult, ServiceError> {
        bounded(self.client.call_tool(
            CallToolRequestParams::new(name).with_arguments(arguments.as_object().unwrap().clone()),
        ))
        .await
    }
    async fn close(self) {
        bounded(self.client.cancel()).await.unwrap();
        bounded(self.server.cancel()).await.unwrap();
    }
}

fn body(result: &CallToolResult) -> Value {
    let text = result
        .content
        .first()
        .and_then(|item| item.as_text())
        .expect("text result");
    serde_json::from_str(&text.text).expect("JSON text result")
}

#[cfg(feature = "realtime")]
#[tokio::test]
async fn realtime_tools_discover_create_reject_foreign_client_and_close() {
    use multicu_computer_use::realtime::session::RealtimeSessionManager;
    let controls = Arc::new(ControlRegistry::default());
    let lease = controls.acquire("stream-agent").unwrap();
    let application = Arc::new(ComputerUseApplication::new(
        controls.clone(),
        Arc::new(FakeBackend::default()),
    ));
    let manager = Arc::new(RealtimeSessionManager::new(controls, Arc::new(|_| Ok(()))));
    let mut sessions = Vec::new();
    for _ in 0..2 {
        let (server_io, client_io) = tokio::io::duplex(65536);
        let handler = ComputerServer::with_realtime(application.clone(), manager.clone());
        let server = tokio::spawn(async move { handler.serve(server_io).await });
        let client = bounded(Client.serve(client_io)).await.unwrap();
        let server = bounded(server).await.unwrap().unwrap();
        sessions.push(Session { client, server });
    }
    let tools = bounded(sessions[0].client.list_all_tools()).await.unwrap();
    assert_eq!(tools.len(), 12);
    for name in [
        "computer.stream.create",
        "computer.stream.answer",
        "computer.stream.status",
        "computer.stream.close",
        "computer.stream.observe",
        "computer.batch",
    ] {
        assert!(tools.iter().any(|tool| tool.name == name));
    }
    let request = json!({"lease_id":lease.lease_id, "lease_epoch":lease.lease_epoch, "window_id":"opaque-window"});
    let offer = sessions[0]
        .call("computer.stream.create", request)
        .await
        .unwrap();
    assert_ne!(offer.is_error, Some(true));
    let offer = body(&offer);
    assert_eq!(offer["transport_scope"], "loopback_only");
    let owned = json!({"lease_id":lease.lease_id, "lease_epoch":lease.lease_epoch, "session_id":offer["session_id"]});
    let foreign = sessions[1]
        .call("computer.stream.status", owned.clone())
        .await
        .unwrap();
    assert_eq!(category(&foreign), "session_unavailable");
    let status = sessions[0]
        .call("computer.stream.status", owned.clone())
        .await
        .unwrap();
    assert_eq!(body(&status)["phase"], "awaiting_answer");
    assert_eq!(
        body(&status)["latest_observation_id"],
        serde_json::Value::Null
    );
    // Media counters are additive; empty until the media factory attaches.
    assert!(body(&status)["media"].is_object());
    let absent_observation = sessions[0]
        .call("computer.stream.observe", owned.clone())
        .await
        .unwrap();
    assert_eq!(category(&absent_observation), "media_failed");
    let closed = sessions[0]
        .call("computer.stream.close", owned.clone())
        .await
        .unwrap();
    assert_eq!(body(&closed)["admission_closed"], true);
    let absent = sessions[0]
        .call("computer.stream.status", owned)
        .await
        .unwrap();
    assert_eq!(category(&absent), "session_unavailable");
    for session in sessions {
        session.close().await;
    }
    manager.close_all().await;
}

fn category(result: &CallToolResult) -> &str {
    assert_eq!(result.is_error, Some(true));
    result
        .structured_content
        .as_ref()
        .expect("structured error")["category"]
        .as_str()
        .expect("error category")
}

async fn lease(session: &Session, agent_id: &str) -> String {
    let result = session
        .call("computer.control.acquire", json!({"agent_id":agent_id}))
        .await
        .unwrap();
    assert_ne!(result.is_error, Some(true));
    body(&result)["lease_id"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn initialize_discovers_tools_and_opaque_window_schema() {
    let session = Session::new(Arc::new(FakeBackend::default())).await;
    let info = session.client.peer_info().expect("initialize completed");
    assert_eq!(
        info.server_info.as_ref().unwrap().name,
        "multicu-computer-use"
    );
    assert!(info.capabilities.tools.is_some());
    let tools = bounded(session.client.list_all_tools()).await.unwrap();
    let expected = [
        "computer.status",
        "computer.control.acquire",
        "computer.control.renew",
        "computer.control.release",
        "computer.windows.list",
        "computer.window.screenshot",
        "computer.batch",
    ];
    assert_eq!(tools.len(), expected.len());
    for name in expected {
        assert!(tools.iter().any(|tool| tool.name == name), "missing {name}");
    }
    let batch = tools
        .iter()
        .find(|tool| tool.name == "computer.batch")
        .unwrap();
    let schema = serde_json::to_value(&batch.input_schema).unwrap();
    assert!(
        schema["required"]
            .as_array()
            .unwrap()
            .contains(&json!("lease_id"))
    );
    assert!(schema["properties"].get("hwnd").is_none());
    // WindowId keeps its opaque string contract inside the batch action union.
    let opaque_window = schema
        .pointer("/$defs/BatchAction/oneOf/0/properties/window_id/$ref")
        .and_then(serde_json::Value::as_str)
        .expect("batch click carries an opaque window_id");
    assert_eq!(opaque_window, "#/$defs/WindowId");
    let window_schema = schema
        .pointer("/$defs/WindowId")
        .expect("WindowId definition");
    assert_eq!(window_schema["type"], "string", "{schema}");
    assert_eq!(window_schema["minLength"], 1, "{schema}");
    assert_eq!(window_schema["maxLength"], 128, "{schema}");
    let listed = session
        .call("computer.windows.list", json!({}))
        .await
        .unwrap();
    assert_eq!(body(&listed)[0]["window_id"], "opaque-window");
    assert!(body(&listed)[0].get("hwnd").is_none());
    session.close().await;
}

#[tokio::test]
async fn tool_schema_errors_are_marked_as_errors_and_do_not_call_backend() {
    let backend = Arc::new(FakeBackend::default());
    let session = Session::new(backend.clone()).await;
    for arguments in [
        json!({}),
        json!({"lease_id":"x","actions":"click"}),
        json!({"lease_id":"x","actions":[{"action":"click","window_id":"","x":0,"y":0}]}),
        json!({"lease_id":"x","actions":[{"action":"click","window_id":"w".repeat(129),"x":0,"y":0}]}),
        json!({"lease_id":"x","actions":[{"action":"click","window_id":"opaque-window","x":"bad","y":0}]}),
    ] {
        let result = session.call("computer.batch", arguments).await.unwrap();
        assert_eq!(result.is_error, Some(true));
        assert!(
            result.content[0]
                .as_text()
                .unwrap()
                .text
                .contains("deserialize parameters")
        );
    }
    assert!(backend.calls.lock().unwrap().is_empty());
    session.close().await;
}

#[tokio::test]
async fn leases_are_shared_across_connections_and_tokens_stay_out_of_status() {
    let backend = Arc::new(FakeBackend::default());
    let application = Arc::new(ComputerUseApplication::new(
        Arc::new(ControlRegistry::default()),
        backend.clone(),
    ));
    let alpha = Session::with_application(application.clone()).await;
    let beta = Session::with_application(application).await;
    let token = lease(&alpha, "alpha").await;
    let busy = beta
        .call("computer.control.acquire", json!({"agent_id":"beta"}))
        .await
        .unwrap();
    assert_eq!(category(&busy), "endpoint_busy");
    let status = body(&beta.call("computer.status", json!({})).await.unwrap());
    assert_eq!(status["control_lease"]["agent_id"], "alpha");
    assert!(!status.to_string().contains(&token));
    let rejected = beta
        .call(
            "computer.batch",
            json!({"lease_id":"foreign","actions":[{"action":"click","window_id":"opaque-window","x":1,"y":2}]}),
        )
        .await
        .unwrap();
    assert_eq!(category(&rejected), "lease_rejected");
    let click = beta
        .call(
            "computer.batch",
            json!({"lease_id":token,"actions":[{"action":"click","window_id":"opaque-window","x":1,"y":2}]}),
        )
        .await
        .unwrap();
    assert_ne!(click.is_error, Some(true));
    assert_eq!(body(&click)["results"][0]["ok"], true);
    let renewed = beta
        .call("computer.control.renew", json!({"lease_id":token}))
        .await
        .unwrap();
    assert_eq!(body(&renewed)["lease_id"], token);
    alpha
        .call("computer.control.release", json!({"lease_id":token}))
        .await
        .unwrap();
    let expired = alpha
        .call(
            "computer.batch",
            json!({"lease_id":token,"actions":[{"action":"type_text","window_id":"opaque-window","text":"hello"}]}),
        )
        .await
        .unwrap();
    assert_eq!(category(&expired), "lease_expired");
    lease(&beta, "beta").await;
    assert_eq!(
        backend
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|&&name| name == "click")
            .count(),
        1
    );
    alpha.close().await;
    beta.close().await;
}

#[tokio::test]
async fn capability_contract_reports_effects_and_blocks_unsupported_operations() {
    let backend = Arc::new(FakeBackend::default());
    let session = Session::new(backend.clone()).await;
    let status = body(&session.call("computer.status", json!({})).await.unwrap());
    let capabilities = status["capabilities"].as_array().unwrap();
    let touch = capabilities
        .iter()
        .find(|cap| cap["operation"] == "inject_touch_frame")
        .unwrap();
    assert_eq!(touch["availability"], "unsupported");
    let click = capabilities
        .iter()
        .find(|cap| cap["operation"] == "click_window")
        .unwrap();
    assert_eq!(click["delivery"], "messages_queued");
    assert!(
        click["effects"]
            .as_array()
            .unwrap()
            .contains(&json!("enqueues_window_messages"))
    );
    let token = lease(&session, "alpha").await;
    let result = session
        .call(
            "computer.batch",
            json!({"lease_id":token,"actions":[{"action":"touch_frame","contacts":[]}]}),
        )
        .await
        .unwrap();
    assert_eq!(category(&result), "unsupported");
    assert!(!backend.calls.lock().unwrap().contains(&"touch"));
    session.close().await;
}

#[tokio::test]
async fn backend_failures_have_stable_tool_error_categories_on_read_and_write_paths() {
    for (kind, expected) in [
        (BackendErrorKind::InvalidWindow, "window_unavailable"),
        (BackendErrorKind::PermissionDenied, "permission_denied"),
        (BackendErrorKind::Timeout, "timeout"),
        (BackendErrorKind::Conflict, "conflict"),
        (
            BackendErrorKind::ResourceUnavailable,
            "resource_unavailable",
        ),
        (BackendErrorKind::PlatformFailure, "platform_failure"),
    ] {
        let session = Session::new(Arc::new(FakeBackend {
            error: Some(kind),
            ..Default::default()
        }))
        .await;
        let token = lease(&session, "alpha").await;
        for (name, arguments) in [
            ("computer.windows.list", json!({})),
            (
                "computer.window.screenshot",
                json!({"window_id":"opaque-window"}),
            ),
        ] {
            let result = session.call(name, arguments).await.unwrap();
            assert_eq!(category(&result), expected, "{name}");
            assert!(result.structured_content.as_ref().unwrap()["message"].is_string());
        }
        let batch = session
            .call(
                "computer.batch",
                json!({"lease_id":token,"actions":[{"action":"click","window_id":"opaque-window","x":0,"y":0}]}),
            )
            .await
            .unwrap();
        assert_ne!(batch.is_error, Some(true));
        assert_eq!(body(&batch)["results"][0]["error"]["category"], expected);
        session.close().await;
    }
}

#[tokio::test]
async fn partial_execution_failure_exposes_stable_progress_fields() {
    let session = Session::new(Arc::new(FakeBackend {
        error: Some(BackendErrorKind::PartialExecution),
        execution: Some(ExecutionProgress {
            outcome: ExecutionOutcome::PartialOrUnknown,
            submitted: 2,
            attempted: 3,
        }),
        ..Default::default()
    }))
    .await;
    let token = lease(&session, "alpha").await;
    let result = session
        .call(
            "computer.batch",
            json!({"lease_id":token,"actions":[{"action":"click","window_id":"opaque-window","x":0,"y":0}]}),
        )
        .await
        .unwrap();
    assert_ne!(result.is_error, Some(true));
    let error = &body(&result)["results"][0]["error"];
    assert_eq!(error["category"], "partial_execution");
    let expected = json!({
        "outcome": "partial_or_unknown",
        "submitted": 2,
        "attempted": 3,
    });
    assert_eq!(error["execution"], expected);
    session.close().await;
}

#[tokio::test]
async fn screenshot_is_valid_png_and_touch_only_claims_api_acceptance() {
    let backend = Arc::new(FakeBackend {
        touch_supported: true,
        ..Default::default()
    });
    let session = Session::new(backend).await;
    let screenshot = session
        .call(
            "computer.window.screenshot",
            json!({"window_id":"opaque-window"}),
        )
        .await
        .unwrap();
    let image = screenshot
        .content
        .first()
        .and_then(|item| item.as_image())
        .unwrap();
    assert_eq!(image.mime_type, "image/png");
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(&image.data)
        .unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .unwrap();
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((frame.width, frame.height), (1, 1));
    assert_eq!(&pixels[..frame.buffer_size()], &[1, 2, 3, 255]);
    let token = lease(&session, "alpha").await;
    let touch = session
        .call(
            "computer.batch",
            json!({"lease_id":token,"actions":[{"action":"touch_frame","contacts":[{"pointer_id":1,"action":"down","x":-10,"y":20}]}]}),
        )
        .await
        .unwrap();
    assert_eq!(body(&touch)["results"][0]["ok"], true);
    assert_eq!(body(&touch)["results"][0]["touched_contacts"], 1);
    session.close().await;
}

#[tokio::test]
async fn batch_tool_executes_mixed_actions_in_order_and_isolates_item_errors() {
    let backend = Arc::new(FakeBackend {
        touch_supported: true,
        ..Default::default()
    });
    let session = Session::new(backend.clone()).await;
    let token = lease(&session, "alpha").await;
    let result = session
        .call(
            "computer.batch",
            json!({
                "lease_id": token,
                "actions": [
                    {"action":"click","window_id":"opaque-window","x":4,"y":5},
                    {"action":"touch_frame","contacts":[{"pointer_id":1,"action":"down","x":7,"y":8}]},
                    {"action":"type_text","window_id":"opaque-window","text":"hello"}
                ]
            }),
        )
        .await
        .unwrap();
    assert_ne!(result.is_error, Some(true));
    let response = body(&result);
    let items = response["results"].as_array().unwrap();
    assert_eq!(items.len(), 3);
    for (index, item) in items.iter().enumerate() {
        assert_eq!(item["index"], index);
        assert_eq!(item["ok"], true);
        assert!(item.get("error").is_none());
    }
    assert_eq!(items[1]["touched_contacts"], 1);
    let calls = backend.calls.lock().unwrap().clone();
    assert_eq!(calls.iter().filter(|&&c| c == "click").count(), 1);
    assert_eq!(calls.iter().filter(|&&c| c == "touch").count(), 1);
    assert_eq!(calls.iter().filter(|&&c| c == "type").count(), 1);

    // Empty batch is rejected as an invalid argument before touching the backend.
    let empty = session
        .call("computer.batch", json!({"lease_id": token, "actions": []}))
        .await
        .unwrap();
    assert_eq!(category(&empty), "invalid_argument");
    // Unknown action fails schema validation.
    let unknown = session
        .call(
            "computer.batch",
            json!({"lease_id": token, "actions": [{"action":"explode"}]}),
        )
        .await
        .unwrap();
    assert_eq!(unknown.is_error, Some(true));
    session.close().await;
}

struct HttpReply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpReply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    fn rpc(&self) -> Value {
        let body = String::from_utf8(self.body.clone()).unwrap();
        if self
            .header("content-type")
            .unwrap_or_default()
            .starts_with("text/event-stream")
        {
            body.lines()
                .filter_map(|line| {
                    line.strip_prefix("data: ")
                        .or_else(|| line.strip_prefix("data:"))
                })
                .find_map(|data| {
                    serde_json::from_str::<Value>(data)
                        .ok()
                        .filter(|item| item.get("id").is_some())
                })
                .expect("JSON-RPC SSE response")
        } else {
            serde_json::from_str(&body).expect("JSON-RPC HTTP response")
        }
    }
}

async fn http_post(
    address: std::net::SocketAddr,
    session: Option<&str>,
    message: Value,
    origin: Option<&str>,
) -> HttpReply {
    bounded(async move {
        let mut socket = tokio::net::TcpStream::connect(address).await.unwrap();
        let body = serde_json::to_string(&message).unwrap();
        let mut request = format!("POST /mcp HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n", body.len());
        if let Some(session) = session { request.push_str(&format!("Mcp-Session-Id: {session}\r\nMCP-Protocol-Version: 2025-11-25\r\n")); }
        if let Some(origin) = origin { request.push_str(&format!("Origin: {origin}\r\n")); }
        request.push_str("\r\n");
        request.push_str(&body);
        socket.write_all(request.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        socket.take(1_048_576).read_to_end(&mut raw).await.unwrap();
        assert!(raw.len() < 1_048_576, "HTTP reply exceeded test bound");
        let end = raw.windows(4).position(|part| part == b"\r\n\r\n").expect("HTTP headers");
        let head = std::str::from_utf8(&raw[..end]).unwrap();
        let mut lines = head.split("\r\n");
        let status = lines.next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
        let headers = lines.map(|line| { let (name, value) = line.split_once(':').unwrap(); (name.to_owned(), value.trim().to_owned()) }).collect::<Vec<_>>();
        let mut reply = HttpReply { status, headers, body: raw[end+4..].to_vec() };
        if reply.header("transfer-encoding").is_some_and(|value| value.eq_ignore_ascii_case("chunked")) {
            let mut decoded = Vec::new();
            let mut remaining = reply.body.as_slice();
            loop {
                let line = remaining.windows(2).position(|part| part == b"\r\n").expect("chunk size");
                let size = usize::from_str_radix(std::str::from_utf8(&remaining[..line]).unwrap().split(';').next().unwrap(), 16).unwrap();
                if size == 0 { break; }
                remaining = &remaining[line+2..];
                decoded.extend_from_slice(&remaining[..size]);
                remaining = &remaining[size+2..];
            }
            reply.body = decoded;
        }
        reply
    }).await
}

#[tokio::test]
async fn streamable_http_round_trip_preserves_contract_and_origin_guard() {
    use rmcp::transport::{
        StreamableHttpServerConfig,
        streamable_http_server::{
            session::local::LocalSessionManager, tower::StreamableHttpService,
        },
    };

    let application = Arc::new(ComputerUseApplication::new(
        Arc::new(ControlRegistry::default()),
        Arc::new(FakeBackend::default()),
    ));
    let service: StreamableHttpService<ComputerServer, LocalSessionManager> =
        StreamableHttpService::new(
            move || Ok(ComputerServer::new(application.clone())),
            Default::default(),
            StreamableHttpServerConfig::default().enforce_origin_validation(),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let shutdown = tokio_util::sync::CancellationToken::new();
    let stop = shutdown.clone();
    let server = tokio::spawn(async move {
        axum::serve(listener, axum::Router::new().route_service("/mcp", service))
            .with_graceful_shutdown(stop.cancelled_owned())
            .await
            .unwrap();
    });
    let initialize = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"contract-test","version":"1"}}});
    let blocked = http_post(
        address,
        None,
        initialize.clone(),
        Some("https://untrusted.invalid"),
    )
    .await;
    assert_eq!(blocked.status, 403);
    let reply = http_post(address, None, initialize, None).await;
    assert_eq!(reply.status, 200);
    assert_eq!(
        reply.rpc()["result"]["serverInfo"]["name"],
        "multicu-computer-use"
    );
    let session = reply
        .header("mcp-session-id")
        .expect("HTTP session")
        .to_owned();
    let initialized = http_post(
        address,
        Some(&session),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        None,
    )
    .await;
    assert_eq!(initialized.status, 202);
    let tools = http_post(
        address,
        Some(&session),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        None,
    )
    .await;
    assert_eq!(tools.status, 200);
    assert_eq!(tools.rpc()["result"]["tools"].as_array().unwrap().len(), 7);
    let missing_session = http_post(
        address,
        None,
        json!({"jsonrpc":"2.0","id":20,"method":"tools/list"}),
        None,
    )
    .await;
    assert_ne!(
        missing_session.status, 200,
        "initialized endpoint requires the MCP session header"
    );
    let bad = http_post(address, Some(&session), json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"computer.missing.tool","arguments":{}}}), None).await;
    // An unknown tool is a JSON-RPC error, not a tool result envelope.
    assert!(bad.rpc()["error"].is_object(), "{}", bad.rpc());
    let status = http_post(address, Some(&session), json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"computer.status","arguments":{}}}), None).await;
    let text = status.rpc()["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_owned();
    let status: Value = serde_json::from_str(&text).unwrap();
    assert!(status["capabilities"].is_array());
    shutdown.cancel();
    bounded(server).await.unwrap();
}

/// Schema-weight probe: `cargo test --release --all-features --test
/// mcp_contracts probe_tools_list_bytes -- --ignored --nocapture`.
#[tokio::test]
#[ignore]
async fn probe_tools_list_bytes() {
    let session = Session::new(Arc::new(FakeBackend::default())).await;
    let tools = bounded(session.client.list_all_tools()).await.unwrap();
    let json = serde_json::to_string(&tools).unwrap();
    let names = tools
        .iter()
        .map(|tool| tool.name.clone())
        .collect::<Vec<_>>();
    println!(
        "cli tools={} bytes={} per_tool={}",
        tools.len(),
        json.len(),
        json.len() / tools.len()
    );
    for tool in &tools {
        println!(
            "  {} desc={} schema={}",
            tool.name,
            tool.description.as_deref().map_or(0, |text| text.len()),
            serde_json::to_string(&tool.input_schema).unwrap().len()
        );
    }
    println!("names={names:?}");
    session.close().await;

    #[cfg(feature = "realtime")]
    {
        // Realtime endpoint advertises the five stream tools on top.
        use multicu_computer_use::realtime::session::RealtimeSessionManager;
        let controls = Arc::new(ControlRegistry::default());
        let application = Arc::new(ComputerUseApplication::new(
            controls.clone(),
            Arc::new(FakeBackend::default()),
        ));
        let manager = Arc::new(RealtimeSessionManager::new(controls, Arc::new(|_| Ok(()))));
        let (server_io, client_io) = tokio::io::duplex(65536);
        let handler = ComputerServer::with_realtime(application, manager);
        let server = tokio::spawn(async move { handler.serve(server_io).await });
        let client = bounded(Client.serve(client_io)).await.unwrap();
        let server = bounded(server).await.unwrap().unwrap();
        let rt = Session { client, server };
        let tools = bounded(rt.client.list_all_tools()).await.unwrap();
        let json = serde_json::to_string(&tools).unwrap();
        println!("realtime tools={} bytes={}", tools.len(), json.len());
        for tool in &tools {
            println!(
                "  {} desc={} schema={}",
                tool.name,
                tool.description.as_deref().map_or(0, |text| text.len()),
                serde_json::to_string(&tool.input_schema).unwrap().len()
            );
        }
        rt.close().await;
    }
}
