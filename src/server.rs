use std::io::Cursor;
use std::sync::{Arc, OnceLock};

use base64::Engine as _;
use rmcp::schemars::JsonSchema;
use rmcp::{
    ErrorData as McpError,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router,
};
use serde::Deserialize;

use crate::{
    application::{ApplicationError, ComputerUseApplication},
    backend::WindowId,
};

#[derive(Clone)]
pub struct ComputerServer {
    tool_router: rmcp::handler::server::router::tool::ToolRouter<Self>,
    application: Arc<ComputerUseApplication>,
    #[cfg(feature = "realtime")]
    realtime: Option<Arc<RealtimeClientScope>>,
    listen_address: Option<Arc<str>>,
}

fn computer_name() -> &'static str {
    static COMPUTER_NAME: OnceLock<String> = OnceLock::new();
    COMPUTER_NAME
        .get_or_init(|| {
            #[cfg(windows)]
            let name = std::env::var("COMPUTERNAME");
            #[cfg(not(windows))]
            let name = std::env::var("HOSTNAME");
            name.unwrap_or_else(|_| "unknown-host".into())
        })
        .as_str()
}

impl ComputerServer {
    fn base_tool_router() -> rmcp::handler::server::router::tool::ToolRouter<Self> {
        static ROUTER: OnceLock<rmcp::handler::server::router::tool::ToolRouter<ComputerServer>> =
            OnceLock::new();
        ROUTER.get_or_init(Self::tool_router).clone()
    }

    #[cfg(feature = "realtime")]
    fn full_tool_router() -> rmcp::handler::server::router::tool::ToolRouter<Self> {
        static ROUTER: OnceLock<rmcp::handler::server::router::tool::ToolRouter<ComputerServer>> =
            OnceLock::new();
        ROUTER
            .get_or_init(|| {
                let mut router = Self::base_tool_router();
                router += Self::realtime_tool_router();
                router
            })
            .clone()
    }

    pub fn new(application: Arc<ComputerUseApplication>) -> Self {
        Self {
            tool_router: Self::base_tool_router(),
            application,
            #[cfg(feature = "realtime")]
            realtime: None,
            listen_address: None,
        }
    }

    /// Report the actual HTTP bind address in `computer.status` instead of the
    /// built-in default.
    pub fn with_listen_address(mut self, listen_address: impl Into<String>) -> Self {
        self.listen_address = Some(Arc::from(listen_address.into()));
        self
    }

    #[cfg(feature = "realtime")]
    pub fn with_realtime(
        application: Arc<ComputerUseApplication>,
        manager: Arc<crate::realtime::session::RealtimeSessionManager>,
    ) -> Self {
        Self {
            tool_router: Self::full_tool_router(),
            application,
            realtime: Some(Arc::new(RealtimeClientScope {
                manager,
                client_id: OnceLock::new(),
            })),
            listen_address: None,
        }
    }
}

#[cfg(feature = "realtime")]
struct RealtimeClientScope {
    manager: Arc<crate::realtime::session::RealtimeSessionManager>,
    client_id: OnceLock<Arc<str>>,
}
#[cfg(feature = "realtime")]
impl RealtimeClientScope {
    fn client_id(&self) -> &Arc<str> {
        self.client_id
            .get_or_init(|| Arc::from(uuid::Uuid::new_v4().to_string()))
    }
}
#[cfg(feature = "realtime")]
impl Drop for RealtimeClientScope {
    fn drop(&mut self) {
        if let Some(client_id) = self.client_id.get() {
            self.manager.cancel_client(client_id);
        }
    }
}

#[cfg(feature = "realtime")]
#[derive(Debug, Deserialize, JsonSchema)]
struct RealtimeCreateRequest {
    lease_id: String,
    lease_epoch: u64,
    window_id: WindowId,
    /// disabled, system_loopback, or microphone. Microphone access is explicit.
    #[serde(default)]
    audio_capture: crate::realtime::session::AudioCaptureSource,
    #[serde(default)]
    audio_playback: bool,
}
#[cfg(feature = "realtime")]
#[derive(Debug, Deserialize, JsonSchema)]
struct RealtimeOwnedRequest {
    session_id: String,
    lease_id: String,
    lease_epoch: u64,
}
#[derive(Debug, Deserialize, JsonSchema)]
struct BatchRequest {
    lease_id: String,
    /// 1..=64 actions executed with bounded parallelism (up to 4 workers).
    /// Different windows may run concurrently; the same window keeps input
    /// order through the backend window lock. Results are returned in order.
    actions: Vec<crate::application::BatchAction>,
}
#[cfg(feature = "realtime")]
#[derive(Debug, Deserialize, JsonSchema)]
struct RealtimeObserveRequest {
    session_id: String,
    lease_id: String,
    lease_epoch: u64,
    /// Bypass the sampler pacing interval for an immediate post-action frame.
    #[serde(default)]
    force: bool,
    /// `blocks` returns native image/audio content blocks (far cheaper for a
    /// model adapter than base64 inside text); `json` keeps the legacy shape.
    #[serde(default)]
    format: ObservationFormat,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ObservationFormat {
    #[default]
    Json,
    Blocks,
}
#[cfg(feature = "realtime")]
#[derive(Debug, Deserialize, JsonSchema)]
struct RealtimeAnswerRequest {
    session_id: String,
    lease_id: String,
    lease_epoch: u64,
    /// Complete non-trickle RTCSessionDescription with type=answer and ICE candidates
    /// (loopback-only by default; non-loopback only when the endpoint enables remote transport).
    description: serde_json::Value,
}

#[tool_handler(router = self.tool_router)]
impl rmcp::ServerHandler for ComputerServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_server_info(
            Implementation::new("multicu-computer-use", env!("CARGO_PKG_VERSION")),
        )
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
struct WindowRequest {
    /// Opaque endpoint-scoped identifier returned by computer.windows.list.
    window_id: WindowId,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct AcquireControlRequest {
    /// Stable caller supplied identity shown in endpoint status.
    agent_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct LeaseRequest {
    /// Lease token returned by computer.control.acquire.
    lease_id: String,
}

#[cfg(feature = "realtime")]
#[tool_router(router = realtime_tool_router)]
impl ComputerServer {
    #[cfg(feature = "realtime")]
    #[tool(
        name = "computer.stream.create",
        description = "Lease-bound WebRTC offer for one opaque window; audio options explicit. Answer with computer.stream.answer."
    )]
    async fn create_stream(
        &self,
        Parameters(request): Parameters<RealtimeCreateRequest>,
    ) -> CallToolResult {
        let Some(scope) = self.realtime.as_ref() else {
            return tool_error("realtime sessions are unavailable in this endpoint");
        };
        let options = crate::realtime::session::SessionMediaOptions {
            window_id: request.window_id,
            audio_capture: request.audio_capture,
            audio_playback: request.audio_playback,
        };
        realtime_result(
            scope
                .manager
                .create(
                    scope.client_id(),
                    &request.lease_id,
                    request.lease_epoch,
                    options,
                )
                .await,
        )
    }

    #[cfg(feature = "realtime")]
    #[tool(
        name = "computer.stream.answer",
        description = "Apply a complete SDP answer to a session owned by this client and lease; starts media on success."
    )]
    async fn answer_stream(
        &self,
        Parameters(request): Parameters<RealtimeAnswerRequest>,
    ) -> CallToolResult {
        let Some(scope) = self.realtime.as_ref() else {
            return tool_error("realtime sessions are unavailable in this endpoint");
        };
        realtime_result(
            scope
                .manager
                .answer(
                    scope.client_id(),
                    &request.lease_id,
                    request.lease_epoch,
                    &request.session_id,
                    request.description,
                )
                .await,
        )
    }

    #[cfg(feature = "realtime")]
    #[tool(
        name = "computer.stream.status",
        description = "Session status; latest_observation_id is the newest captured frame."
    )]
    async fn stream_status(
        &self,
        Parameters(request): Parameters<RealtimeOwnedRequest>,
    ) -> CallToolResult {
        let Some(scope) = self.realtime.as_ref() else {
            return tool_error("realtime sessions are unavailable in this endpoint");
        };
        realtime_result(scope.manager.status(
            scope.client_id(),
            &request.lease_id,
            request.lease_epoch,
            &request.session_id,
        ))
    }

    #[cfg(feature = "realtime")]
    #[tool(
        name = "computer.stream.observe",
        description = "Sample the latest frame as a compact JPEG (observation_id + image_base64), sampler-paced unless force."
    )]
    async fn observe_stream(
        &self,
        Parameters(request): Parameters<RealtimeObserveRequest>,
    ) -> CallToolResult {
        let Some(scope) = self.realtime.as_ref() else {
            return tool_error("realtime sessions are unavailable in this endpoint");
        };
        let manager = Arc::clone(&scope.manager);
        let client_id = Arc::clone(scope.client_id());
        let observed = tokio::task::spawn_blocking(move || {
            manager.observe(
                &client_id,
                &request.lease_id,
                request.lease_epoch,
                &request.session_id,
                request.force,
            )
        })
        .await;
        match observed {
            Ok(Ok(observation)) if matches!(request.format, ObservationFormat::Blocks) => {
                observation_blocks(observation)
            }
            Ok(result) => realtime_result(result),
            Err(error) => tool_error(format!("observe worker failed: {error}")),
        }
    }

    #[cfg(feature = "realtime")]
    #[tool(
        name = "computer.stream.close",
        description = "Revoke a session and wait bounded cleanup; in-flight desktop calls have an unknown outcome."
    )]
    async fn close_stream(
        &self,
        Parameters(request): Parameters<RealtimeOwnedRequest>,
    ) -> CallToolResult {
        let Some(scope) = self.realtime.as_ref() else {
            return tool_error("realtime sessions are unavailable in this endpoint");
        };
        realtime_result(
            scope
                .manager
                .close(
                    scope.client_id(),
                    &request.lease_id,
                    request.lease_epoch,
                    &request.session_id,
                )
                .await,
        )
    }
}

#[tool_router]
impl ComputerServer {
    #[tool(
        name = "computer.status",
        description = "Endpoint status and control owner."
    )]
    async fn status(&self) -> CallToolResult {
        let computer_name = computer_name();
        let app_status = self.application.status();
        let listen_address = self.listen_address.as_deref().unwrap_or("127.0.0.1:17880");
        #[derive(serde::Serialize)]
        struct StatusPayload<'a> {
            name: &'static str,
            version: &'static str,
            platform: &'static str,
            computer_name: &'a str,
            transport: &'static str,
            listen_address: &'a str,
            control_lease: Option<&'a crate::control::LeaseStatus>,
            active_touch_contacts: usize,
            capabilities: &'a [crate::backend::Capability],
        }
        let status = StatusPayload {
            name: "multicu-computer-use",
            version: env!("CARGO_PKG_VERSION"),
            platform: std::env::consts::OS,
            computer_name,
            transport: "streamable-http",
            listen_address,
            control_lease: app_status.control_lease.as_ref(),
            active_touch_contacts: app_status.active_touch_contacts,
            capabilities: &app_status.capabilities,
        };
        CallToolResult::success(vec![
            ContentBlock::json(status).expect("status JSON is serializable"),
        ])
    }

    #[tool(
        name = "computer.control.acquire",
        description = "Acquire exclusive control for 120 s; renew before expiry."
    )]
    async fn acquire_control(
        &self,
        Parameters(request): Parameters<AcquireControlRequest>,
    ) -> CallToolResult {
        let application = Arc::clone(&self.application);
        match tokio::task::spawn_blocking(move || application.acquire_control(request.agent_id))
            .await
        {
            Ok(Ok(lease)) => CallToolResult::success(vec![
                ContentBlock::json(lease).expect("lease is serializable"),
            ]),
            Ok(Err(error)) => application_error(error),
            Err(error) => tool_error(format!("application worker failed: {error}")),
        }
    }

    #[tool(
        name = "computer.control.renew",
        description = "Renew a control lease for another 120 s."
    )]
    async fn renew_control(&self, Parameters(request): Parameters<LeaseRequest>) -> CallToolResult {
        let application = Arc::clone(&self.application);
        let lease_id = request.lease_id;
        match tokio::task::spawn_blocking(move || application.renew_control(&lease_id)).await {
            Ok(Ok(lease)) => CallToolResult::success(vec![
                ContentBlock::json(lease).expect("lease is serializable"),
            ]),
            Ok(Err(error)) => application_error(error),
            Err(error) => tool_error(format!("renew worker failed: {error}")),
        }
    }

    #[tool(
        name = "computer.control.release",
        description = "Release a control lease."
    )]
    async fn release_control(
        &self,
        Parameters(request): Parameters<LeaseRequest>,
    ) -> CallToolResult {
        let application = Arc::clone(&self.application);
        match tokio::task::spawn_blocking(move || application.release_control(&request.lease_id))
            .await
        {
            Ok(Ok(())) => CallToolResult::success(vec![ContentBlock::text(
                "control lease released; active contacts were lifted or the touch device was reset",
            )]),
            Ok(Err(error)) => application_error(error),
            Err(error) => tool_error(format!("application worker failed: {error}")),
        }
    }

    #[tool(
        name = "computer.batch",
        description = "Run 1..=64 click/type_text/touch_frame actions under one lease; up to 4 workers, same window stays ordered, per-item results in order."
    )]
    async fn batch(&self, Parameters(request): Parameters<BatchRequest>) -> CallToolResult {
        let application = Arc::clone(&self.application);
        let lease_id = request.lease_id;
        let actions = request.actions;
        match tokio::task::spawn_blocking(move || application.batch_execute(&lease_id, &actions))
            .await
        {
            Ok(Ok(results)) => {
                #[derive(serde::Serialize)]
                struct BatchResultsPayload<'a, T> {
                    results: &'a [T],
                }
                CallToolResult::success(vec![
                    ContentBlock::json(BatchResultsPayload { results: &results })
                        .expect("batch results are serializable"),
                ])
            }
            Ok(Err(error)) => application_error(error),
            Err(error) => tool_error(format!("batch worker failed: {error}")),
        }
    }

    #[tool(
        name = "computer.windows.list",
        description = "Visible titled top-level windows."
    )]
    async fn list_windows(&self) -> Result<CallToolResult, McpError> {
        let application = Arc::clone(&self.application);
        match tokio::task::spawn_blocking(move || application.list_windows()).await {
            Ok(Ok(result)) => Ok(CallToolResult::success(vec![ContentBlock::json(result)?])),
            Ok(Err(error)) => Ok(application_error(error)),
            Err(error) => Err(McpError::internal_error(
                format!("window enumeration worker failed: {error}"),
                None,
            )),
        }
    }

    #[tool(
        name = "computer.window.screenshot",
        description = "Window client area as PNG; no activation."
    )]
    async fn screenshot(
        &self,
        Parameters(request): Parameters<WindowRequest>,
    ) -> Result<CallToolResult, McpError> {
        let application = Arc::clone(&self.application);
        let outcome = tokio::task::spawn_blocking(move || {
            let frame = match application.capture_window(&request.window_id) {
                Ok(frame) => frame,
                Err(error) => return ScreenshotWorkerResult::CaptureFailed(error),
            };
            match encode_png_to_base64(frame.width, frame.height, frame.bgra) {
                Ok(encoded) => ScreenshotWorkerResult::Encoded(encoded),
                Err(error) => ScreenshotWorkerResult::EncodeFailed(error),
            }
        })
        .await
        .map_err(|error| {
            McpError::internal_error(format!("capture worker failed: {error}"), None)
        })?;
        match outcome {
            ScreenshotWorkerResult::Encoded(encoded) => {
                Ok(CallToolResult::success(vec![ContentBlock::image(
                    encoded,
                    "image/png",
                )]))
            }
            ScreenshotWorkerResult::CaptureFailed(error) => Ok(application_error(error)),
            ScreenshotWorkerResult::EncodeFailed(error) => {
                Err(McpError::internal_error(error, None))
            }
        }
    }
}

#[cfg(feature = "realtime")]
fn realtime_result<T: serde::Serialize>(
    result: Result<T, crate::realtime::session::SessionError>,
) -> CallToolResult {
    match result {
        Ok(value) => CallToolResult::success(vec![
            ContentBlock::json(value).expect("realtime result is serializable"),
        ]),
        Err(error) => CallToolResult::structured_error(
            serde_json::json!({ "category": error.category(), "message": error.to_string() }),
        ),
    }
}

/// Native content blocks for one observation: metadata text plus image and,
/// when present, the audio window as their own primitives instead of base64
/// inside a JSON text block.
#[cfg(feature = "realtime")]
fn observation_blocks(observation: crate::realtime::session::SessionObservation) -> CallToolResult {
    #[derive(serde::Serialize)]
    struct ObservationBlockMeta<'a> {
        observation_id: &'a str,
        width: u32,
        height: u32,
        source_width: u32,
        source_height: u32,
    }
    let mut content = Vec::with_capacity(3);
    content.push(ContentBlock::text(
        serde_json::to_string(&ObservationBlockMeta {
            observation_id: &observation.observation_id,
            width: observation.width,
            height: observation.height,
            source_width: observation.source_width,
            source_height: observation.source_height,
        })
        .expect("observation metadata is serializable"),
    ));
    content.push(ContentBlock::image(
        observation.image_base64,
        observation.media_type,
    ));
    if let (Some(mime), Some(data)) = (observation.audio_media_type, observation.audio_base64) {
        content.push(ContentBlock::audio(data, mime));
    }
    CallToolResult::success(content)
}

fn application_error(error: ApplicationError) -> CallToolResult {
    let structured = serde_json::json!({
        "category": error.category(),
        "message": error.to_string(),
        "execution": error.execution_progress(),
    });
    CallToolResult::structured_error(structured)
}

fn tool_error(message: impl Into<String>) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(message.into())])
}

/// Result of the combined capture/PNG/base64 blocking task for screenshots.
enum ScreenshotWorkerResult {
    Encoded(String),
    CaptureFailed(ApplicationError),
    EncodeFailed(String),
}

fn encode_png_to_base64(width: u32, height: u32, mut bgra: Vec<u8>) -> Result<String, String> {
    let png = encode_png_impl(width, height, &mut bgra)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(png))
}

fn encode_png_impl(width: u32, height: u32, bgra: &mut [u8]) -> Result<Vec<u8>, String> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|width| width.checked_mul(height as usize))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| "capture pixel size overflowed".to_owned())?;
    if bgra.len() != expected {
        return Err("capture returned an invalid pixel buffer".into());
    }
    // Swap channels in place so no full-frame RGBA copy is allocated.
    for pixel in bgra.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
    // BGRA->RGBA + PNG needs the full pixel payload; reserve it once instead
    // of growing the deflate stream's backing vector per block.
    let mut output = Cursor::new(Vec::with_capacity(64 + expected + expected / 8));
    {
        let mut encoder = png::Encoder::new(&mut output, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        // Screenshots are latency-sensitive and transient; fdeflate fast mode
        // avoids the default Balanced DEFLATE cost while keeping valid PNG.
        encoder.set_compression(png::Compression::Fastest);
        let mut writer = encoder.write_header().map_err(|error| error.to_string())?;
        writer
            .write_image_data(bgra)
            .map_err(|error| error.to_string())?;
    }
    Ok(output.into_inner())
}

#[cfg(all(test, feature = "realtime"))]
mod tests {
    use super::*;
    use crate::realtime::session::SessionObservation;

    fn observation(audio: Option<(&'static str, &str)>) -> SessionObservation {
        SessionObservation {
            observation_id: "42".into(),
            width: 320,
            height: 200,
            source_width: 1920,
            source_height: 1080,
            media_type: "image/jpeg",
            image_base64: "aW1n".into(),
            audio_media_type: audio.map(|(mime, _)| mime),
            audio_base64: audio.map(|(_, data)| data.to_owned()),
            diff: None,
        }
    }

    #[test]
    fn blocks_format_uses_native_image_and_audio_primitives() {
        let result = observation_blocks(observation(Some(("audio/wav", "d2F2"))));
        let kinds = result
            .content
            .iter()
            .map(|block| match block {
                ContentBlock::Text(_) => "text",
                ContentBlock::Image(_) => "image",
                ContentBlock::Audio(_) => "audio",
                _ => "other",
            })
            .collect::<Vec<_>>();
        assert_eq!(kinds, ["text", "image", "audio"]);
        let metadata: serde_json::Value =
            serde_json::from_str(result.content[0].as_text().unwrap().text.as_str()).unwrap();
        assert_eq!(metadata["observation_id"], "42");
        assert_eq!(metadata["source_width"], 1920);
        // Base64 payloads stay in the native blocks, never in the text block.
        assert!(!result.content[0].as_text().unwrap().text.contains("aW1n"));
    }

    #[test]
    fn blocks_format_omits_audio_block_when_the_window_is_silent() {
        let result = observation_blocks(observation(None));
        assert_eq!(result.content.len(), 2);
        assert!(result.content[1].as_image().is_some());
    }
}
