//! Model-side adapter contract for low-latency desktop loops.
//!
//! The endpoint stays model-neutral (see `docs/architecture.md`): it exports
//! sampled observations (`ObservationSampler` + `computer.stream.observe`) and
//! accepts actions over the existing DataChannel. This module is the
//! `Agent/Model Gateway` side of that contract: it fetches an observation,
//! asks a model for one action, and paces inference to the configured budget.
//!
//! Included OpenAI-compatible HTTP adapter works with local `llama.cpp`
//! (`llama-server`) multimodal models (for example Qwen2.5-Omni-3B at
//! `http://127.0.0.1:18080/v1`) and any compatible endpoint.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};
use tokio_util::sync::CancellationToken;

use crate::media::observation::{Observation, ObservationSampler};

/// A single action proposed from an observation. `observation_id` is the
/// capture sequence the proposal was derived from and must be cited verbatim
/// in the realtime command envelope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProposedAction {
    Noop,
    Click { x: i32, y: i32 },
    TypeText { text: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelProposal {
    pub observation_id: u64,
    pub action: ProposedAction,
    pub inference: Duration,
    pub model_text: String,
}

/// Abstraction over any model API. Implementations must be cancellation-safe:
/// the caller stops on cancellation without corrupting the connection.
#[async_trait::async_trait]
pub trait ModelAdapter: Send + Sync {
    /// Ask for one action derived from `observation` and `instruction`.
    async fn propose(
        &self,
        observation: &Observation,
        instruction: &str,
    ) -> Result<(ProposedAction, String), String>;
}

/// Action reply format negotiated with the model server.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActionFormat {
    /// JSON object (`{"action":...}`). With `json_schema` enabled the request
    /// carries an OpenAI-compatible `response_format` so replies always
    /// satisfy the action schema (works with llama.cpp and cloud providers).
    #[default]
    Json,
    /// Compact llama.cpp GBNF grammar (`c <x> <y>` in 0-99 percent image
    /// coordinates, `t <text>`, `n`). Cuts decode from ~23 JSON tokens to
    /// ~8 tokens on local llama.cpp servers.
    Compact,
    /// Normalized 0..=1000 compact grammar (`c <x> <y>`, `t <text>`, `n`)
    /// shared by Route A (System-2 QLoRA) and Route B (System-1) traces.
    CompactNorm1000,
}

#[derive(Clone, Debug)]
pub struct OpenAiCompatibleConfig {
    /// Host:port of the OpenAI-compatible server (must be loopback unless
    /// explicitly enabled by the caller).
    pub address: String,
    pub model: String,
    pub api_key: Option<String>,
    /// Maximum generated tokens for the JSON action proposal.
    pub max_tokens: u32,
    /// Total request deadline including connection setup. Keep it generous
    /// relative to the pacing target: an occasional slow frame is dropped by
    /// the adaptive budget instead of failing the loop.
    pub timeout: Duration,
    /// JPEG quality for the image payload (must match sampler output).
    pub max_image_bytes: usize,
    /// Action reply format (see [`ActionFormat`]).
    pub format: ActionFormat,
    /// In `Json` mode, send a strict `response_format: json_schema`.
    pub json_schema: bool,
    /// Request server-sent-event streaming (`"stream": true`) and return as
    /// soon as a complete action is parsed. Servers that answer with a plain
    /// JSON body (ignoring `stream`) are still accepted.
    pub stream: bool,
    /// Optional bounded drain timeout after an early SSE action is parsed.
    ///
    /// - `None` (default): abort reading immediately so local `llama-server`
    ///   frees its slot right away (connection is closed, not reused).
    /// - `Some(limit)`: drain the remaining HTTP body up to `limit` so the
    ///   keep-alive TCP connection can be reused; if the timeout expires or the
    ///   stream exceeds the drain safety limit, the connection is closed.
    pub sse_early_exit_drain_timeout: Option<Duration>,
}

impl Default for OpenAiCompatibleConfig {
    fn default() -> Self {
        Self {
            address: "127.0.0.1:18080".into(),
            model: "qwen2.5-omni-3b".into(),
            api_key: None,
            max_tokens: 24,
            timeout: Duration::from_millis(2000),
            max_image_bytes: 2 * 1024 * 1024,
            format: ActionFormat::Json,
            json_schema: true,
            stream: true,
            sse_early_exit_drain_timeout: None,
        }
    }
}

const JSON_SYSTEM_PROMPT: &str = "You are a desktop control model. Reply with ONE compact JSON object only: {\"action\":\"click\",\"x\":<int>,\"y\":<int>} or {\"action\":\"type\",\"text\":\"...\"} or {\"action\":\"noop\"}. Coordinates are in the image pixel space.";
const COMPACT_SYSTEM_PROMPT: &str = "You control a desktop. Reply with exactly one of: `c <x> <y>` (click at image pixel in 0-99 percent), `t <text>` (type text), or `n` (no-op). No punctuation or explanation.";
const COMPACT_NORM1000_SYSTEM_PROMPT: &str = "You control a desktop. Reply with exactly one of: `c <x> <y>` (click in 0-1000 normalized coordinates), `t <text>` (type text), or `n` (no-op). No punctuation or explanation.";
const COMPACT_GRAMMAR: &str = "root ::= noop | click | type\nnoop ::= \"n\"\nclick ::= \"c \" x \" \" y\nx ::= [0-9] | [1-9][0-9]\ny ::= [0-9] | [1-9][0-9]\ntype ::= \"t \" [a-zA-Z0-9 .,!?-]{1,120}\n";
const COMPACT_NORM1000_GRAMMAR: &str = "root ::= noop | click | type\nnoop ::= \"n\"\nclick ::= \"c \" coord \" \" coord\ncoord ::= \"1000\" | [1-9][0-9][0-9] | [1-9][0-9] | [0-9]\ntype ::= \"t \" [a-zA-Z0-9 .,!?-]{1,120}\n";
const JSON_RESPONSE_FORMAT: &str = r#"{"type":"json_schema","json_schema":{"name":"computer_realtime_action","strict":true,"schema":{"anyOf":[{"type":"object","properties":{"action":{"const":"click"},"x":{"type":"integer"},"y":{"type":"integer"}},"required":["action","x","y"],"additionalProperties":false},{"type":"object","properties":{"action":{"const":"type"},"text":{"type":"string"}},"required":["action","text"],"additionalProperties":false},{"type":"object","properties":{"action":{"const":"noop"}},"required":["action"],"additionalProperties":false}]}}}"#;

/// Reusable HTTP/1.1 connection to an OpenAI-compatible server. One request
/// in flight at a time (single-flight inference); the connection is kept
/// alive across observations to avoid TCP setup on every frame.
pub struct OpenAiCompatibleAdapter {
    config: OpenAiCompatibleConfig,
    connection: tokio::sync::Mutex<Option<TcpStream>>,
    static_http_header_prefix: String,
    static_prefix: String,
    static_suffix_tail: String,
}

const MAX_MODEL_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
const MAX_SSE_LINE_BYTES: usize = 64 * 1024;
const MAX_SSE_CONTENT_BYTES: usize = 256 * 1024;

impl OpenAiCompatibleAdapter {
    pub fn new(config: OpenAiCompatibleConfig) -> Self {
        let system = match config.format {
            ActionFormat::Json => JSON_SYSTEM_PROMPT,
            ActionFormat::Compact => COMPACT_SYSTEM_PROMPT,
            ActionFormat::CompactNorm1000 => COMPACT_NORM1000_SYSTEM_PROMPT,
        };
        let auth = config
            .api_key
            .as_ref()
            .map(|key| format!("Authorization: Bearer {key}\r\n"))
            .unwrap_or_default();
        let static_http_header_prefix = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: keep-alive\r\n{auth}Content-Length: ",
            config.address
        );
        let static_prefix = format!(
            "{{\"model\":{},\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/jpeg;base64,",
            serde_json::to_string(&config.model).unwrap_or_else(|_| "\"\"".into()),
            serde_json::to_string(system).unwrap_or_else(|_| "\"\"".into()),
        );
        let extra = match config.format {
            ActionFormat::Json if config.json_schema => {
                format!(",\"response_format\":{JSON_RESPONSE_FORMAT}")
            }
            ActionFormat::Json => String::new(),
            ActionFormat::Compact => format!(
                ",\"grammar\":{}",
                serde_json::to_string(COMPACT_GRAMMAR).unwrap_or_else(|_| "\"\"".into())
            ),
            ActionFormat::CompactNorm1000 => format!(
                ",\"grammar\":{}",
                serde_json::to_string(COMPACT_NORM1000_GRAMMAR).unwrap_or_else(|_| "\"\"".into())
            ),
        };
        let static_suffix_tail = format!(
            "}}]}}],\"max_tokens\":{},\"temperature\":0,\"stream\":{},\"cache_prompt\":true{extra}}}",
            config.max_tokens, config.stream
        );
        Self {
            config,
            connection: tokio::sync::Mutex::new(None),
            static_http_header_prefix,
            static_prefix,
            static_suffix_tail,
        }
    }

    fn append_request_suffix(&self, body: &mut String, instruction: &str) {
        let instruction = if instruction.trim().is_empty() {
            "Choose the next minimal action."
        } else {
            instruction
        };
        body.push_str(",{\"type\":\"text\",\"text\":");
        let text_json = serde_json::to_string(instruction).unwrap_or_else(|_| "\"\"".into());
        body.push_str(&text_json);
        body.push_str(&self.static_suffix_tail);
    }

    pub fn config(&self) -> &OpenAiCompatibleConfig {
        &self.config
    }

    async fn send(&self, body: &[u8]) -> Result<AdapterReply, String> {
        if body.len() > self.config.max_image_bytes {
            return Err("observation image exceeds adapter limit".into());
        }
        let deadline = tokio::time::Instant::now() + self.config.timeout;
        let mut connection = self.connection.lock().await;
        for attempt in 0..2 {
            if connection.is_none() {
                let stream =
                    tokio::time::timeout_at(deadline, TcpStream::connect(&self.config.address))
                        .await
                        .map_err(|_| "model server connect timeout".to_owned())?
                        .map_err(|error| format!("model server connect: {error}"))?;
                stream
                    .set_nodelay(true)
                    .map_err(|error| format!("model socket: {error}"))?;
                *connection = Some(stream);
            }
            let Some(stream) = connection.as_mut() else {
                return Err("model connection unavailable".into());
            };
            let mut len_buf = [0u8; 24];
            let len_bytes = {
                use std::io::Write as _;
                let mut cursor = &mut len_buf[..];
                let _ = write!(cursor, "{}\r\n\r\n", body.len());
                let remaining = cursor.len();
                &len_buf[..len_buf.len() - remaining]
            };
            let header_prefix = self.static_http_header_prefix.as_bytes();
            let write_result = tokio::time::timeout_at(deadline, async {
                use std::io::IoSlice;
                let parts = [header_prefix, len_bytes, body];
                let mut idx = 0usize;
                let mut off = 0usize;
                while idx < parts.len() {
                    let slices = [
                        IoSlice::new(if idx == 0 { &parts[0][off..] } else { &[] }),
                        IoSlice::new(if idx == 0 {
                            parts[1]
                        } else if idx == 1 {
                            &parts[1][off..]
                        } else {
                            &[]
                        }),
                        IoSlice::new(if idx <= 1 { parts[2] } else { &parts[2][off..] }),
                    ];
                    let n = stream.write_vectored(&slices).await?;
                    if n == 0 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::WriteZero,
                            "write returned 0 bytes",
                        ));
                    }
                    let mut left = n;
                    while idx < parts.len() && left > 0 {
                        let avail = parts[idx].len() - off;
                        if left < avail {
                            off += left;
                            left = 0;
                        } else {
                            left -= avail;
                            idx += 1;
                            off = 0;
                        }
                    }
                }
                Ok::<(), std::io::Error>(())
            })
            .await;
            let ok = matches!(write_result, Ok(Ok(())));
            if !ok {
                *connection = None;
                if matches!(write_result, Ok(Err(_))) && attempt == 0 {
                    continue;
                }
                if write_result.is_err() {
                    return Err("model request write timeout".into());
                }
                return Err("model request write failed".into());
            }
            let read = tokio::time::timeout_at(
                deadline,
                read_reply(
                    stream,
                    self.config.format,
                    self.config.sse_early_exit_drain_timeout,
                ),
            );
            match read.await {
                Ok(Ok((reply, reusable))) => {
                    if !reusable {
                        *connection = None;
                    }
                    return Ok(reply);
                }
                Ok(Err(error)) => {
                    *connection = None;
                    if attempt == 0 {
                        continue;
                    }
                    return Err(error);
                }
                Err(_) => {
                    *connection = None;
                    return Err("model inference timeout".into());
                }
            }
        }
        Err("model request failed".into())
    }
}

/// Result of one chat-completions request.
enum AdapterReply {
    /// Complete model text (plain JSON body or a fully drained SSE stream).
    Text(String),
    /// An SSE stream delivered a complete action before the stream ended.
    Early {
        action: ProposedAction,
        text: String,
    },
}

#[derive(Deserialize)]
struct ChatCompletionResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Deserialize, Default)]
#[serde(untagged)]
enum ChatContent {
    Text(String),
    Parts(Vec<ChatContentPart>),
    #[default]
    Missing,
}

#[derive(Deserialize)]
struct ChatContentPart {
    #[serde(default)]
    text: Option<String>,
}

impl ChatContent {
    fn into_text(self) -> Option<String> {
        match self {
            Self::Text(text) => Some(text),
            Self::Parts(parts) => {
                let mut joined = String::new();
                for part in parts {
                    if let Some(text) = part.text {
                        joined.push_str(&text);
                    }
                }
                Some(joined)
            }
            Self::Missing => None,
        }
    }
}

#[derive(Deserialize)]
struct ChatMessage {
    #[serde(default)]
    content: ChatContent,
}

#[derive(Deserialize, Default)]
struct StreamDelta {
    #[serde(default)]
    content: ChatContent,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: StreamDelta,
    #[serde(default)]
    message: Option<ChatMessage>,
}

#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
}

/// Return the action if `text` already contains a complete reply for the
/// configured format. `Json` is complete once the first balanced object
/// closes; `Compact` only for the single-token `n` (click/type coordinates
/// are variable-length under the grammar and complete at stream end).
fn try_parse_action(text: &str, format: ActionFormat) -> Option<ProposedAction> {
    match format {
        ActionFormat::Json => {
            if !has_balanced_object(text) {
                return None;
            }
            parse_action(text).ok()
        }
        ActionFormat::Compact | ActionFormat::CompactNorm1000 => {
            // Click/type coordinates are variable-length under the grammar and
            // only complete when the server ends the stream; `n` is final.
            if text.trim() == "n" {
                Some(ProposedAction::Noop)
            } else {
                None
            }
        }
    }
}

fn has_balanced_object(text: &str) -> bool {
    let Some(start) = text.find('{') else {
        return false;
    };
    let mut depth = 0usize;
    for ch in text[start..].chars() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

#[async_trait::async_trait]
impl ModelAdapter for OpenAiCompatibleAdapter {
    async fn propose(
        &self,
        observation: &Observation,
        instruction: &str,
    ) -> Result<(ProposedAction, String), String> {
        use base64::Engine as _;
        let audio_extra = observation
            .audio_wav
            .as_ref()
            .map_or(0, |wav| wav.len().div_ceil(3) * 4 + 96);
        // Build the JSON body directly: base64 appends into the same String
        // unless the tiered T1->T2 scope already encoded this observation.
        let mut body = String::with_capacity(
            self.static_prefix.len()
                + observation.jpeg.len().div_ceil(3) * 4
                + audio_extra
                + instruction.len()
                + 32
                + self.static_suffix_tail.len(),
        );
        body.push_str(&self.static_prefix);
        if let Some(cached) = super::tiered_adapter::try_get_cached_jpeg_b64(observation) {
            body.push_str(&cached);
        } else {
            base64::engine::general_purpose::STANDARD.encode_string(&observation.jpeg, &mut body);
        }
        body.push_str("\"}}");
        if let Some(audio) = &observation.audio_wav {
            body.push_str(",{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"");
            if let Some(cached) = super::tiered_adapter::try_get_cached_audio_b64(observation) {
                body.push_str(&cached);
            } else {
                base64::engine::general_purpose::STANDARD.encode_string(audio, &mut body);
            }
            body.push_str("\",\"format\":\"wav\"}}");
        }
        self.append_request_suffix(&mut body, instruction);
        let reply = self.send(body.as_bytes()).await?;
        let (action, content) = match reply {
            AdapterReply::Early { action, text } => (action, text),
            AdapterReply::Text(content) => {
                let action = match self.config.format {
                    ActionFormat::Json => parse_action(&content)?,
                    ActionFormat::Compact => {
                        parse_compact_action(&content, observation.width, observation.height)?
                    }
                    ActionFormat::CompactNorm1000 => parse_compact_norm1000_action(
                        &content,
                        observation.width,
                        observation.height,
                    )?,
                };
                (action, content)
            }
        };
        Ok((action, content))
    }
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Buffered body reader over a keep-alive `TcpStream`. Reads whole `read`
/// syscalls into `buffer` instead of one byte at a time, carrying the
/// leftover bytes already read alongside the headers.
struct BodyReader<'a> {
    stream: &'a mut TcpStream,
    buffer: Vec<u8>,
    start: usize,
}

impl<'a> BodyReader<'a> {
    fn new(stream: &'a mut TcpStream, leftover: Vec<u8>) -> Self {
        Self {
            stream,
            buffer: leftover,
            start: 0,
        }
    }

    fn available(&self) -> usize {
        self.buffer.len() - self.start
    }

    async fn fill(&mut self) -> Result<usize, String> {
        if self.start > 0 {
            self.buffer.drain(..self.start);
            self.start = 0;
        }
        let mut chunk = [0u8; 8192];
        let read = self
            .stream
            .read(&mut chunk)
            .await
            .map_err(|error| format!("model body: {error}"))?;
        self.buffer.extend_from_slice(&chunk[..read]);
        Ok(read)
    }

    async fn copy_into(&mut self, out: &mut [u8]) -> Result<(), String> {
        let mut filled = 0usize;
        while filled < out.len() {
            if self.available() == 0 && self.fill().await? == 0 {
                return Err("model response body truncated".into());
            }
            let take = (out.len() - filled).min(self.available());
            out[filled..filled + take].copy_from_slice(&self.buffer[self.start..self.start + take]);
            self.start += take;
            filled += take;
        }
        Ok(())
    }

    async fn read_line(&mut self) -> Result<String, String> {
        loop {
            if let Some(position) = find_subsequence(&self.buffer[self.start..], b"\r\n") {
                let line = String::from_utf8_lossy(&self.buffer[self.start..self.start + position])
                    .into_owned();
                self.start += position + 2;
                return Ok(line);
            }
            if self.buffer.len() > 64 * 1024 {
                return Err("model chunk line too long".into());
            }
            if self.fill().await? == 0 {
                return Err("model response body truncated".into());
            }
        }
    }

    async fn read_some(&mut self, out: &mut [u8]) -> Result<usize, String> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.available() == 0 && self.fill().await? == 0 {
            return Ok(0);
        }
        let take = out.len().min(self.available());
        out[..take].copy_from_slice(&self.buffer[self.start..self.start + take]);
        self.start += take;
        Ok(take)
    }
}

#[derive(Debug, Clone, Copy)]
struct ResponseHead {
    content_length: Option<usize>,
    chunked: bool,
    event_stream: bool,
    close: bool,
}

async fn read_response_head(stream: &mut TcpStream) -> Result<(ResponseHead, Vec<u8>), String> {
    let mut buffer = Vec::with_capacity(4096);
    let header_end;
    let mut chunk = [0u8; 4096];
    loop {
        let read = stream
            .read(&mut chunk)
            .await
            .map_err(|error| format!("model read: {error}"))?;
        if read == 0 {
            return Err("model connection closed before response headers".into());
        }
        let scan_from = buffer.len().saturating_sub(3);
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(position) = find_subsequence(&buffer[scan_from..], b"\r\n\r\n") {
            header_end = scan_from + position + 4;
            break;
        }
        if buffer.len() > 16 * 1024 {
            return Err("model response headers too large".into());
        }
    }
    let text =
        std::str::from_utf8(&buffer[..header_end]).map_err(|e| format!("model headers: {e}"))?;
    let mut lines = text.split("\r\n");
    let status = lines.next().unwrap_or_default();
    if !status.contains(" 200") {
        return Err(format!("model server status: {status}"));
    }
    let mut head = ResponseHead {
        content_length: None,
        chunked: false,
        event_stream: false,
        close: false,
    };
    for line in lines {
        let lower = line.to_ascii_lowercase();
        if let Some(value) = lower.strip_prefix("content-length:") {
            head.content_length = value.trim().parse::<usize>().ok();
        } else if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            head.chunked = true;
        } else if lower.starts_with("content-type:") && lower.contains("text/event-stream") {
            head.event_stream = true;
        } else if lower.starts_with("connection:") && lower.contains("close") {
            head.close = true;
        }
    }
    let leftover = buffer[header_end..].to_vec();
    Ok((head, leftover))
}

enum Framing {
    Length { remaining: usize },
    Chunked { remaining: usize, done: bool },
    Close,
}

/// Decoded HTTP response body: strips `Transfer-Encoding: chunked` framing
/// and enforces `Content-Length` while yielding bytes progressively for SSE.
struct BodyStream<'a> {
    reader: BodyReader<'a>,
    framing: Framing,
}

impl<'a> BodyStream<'a> {
    fn new(reader: BodyReader<'a>, head: ResponseHead) -> Self {
        let framing = if head.chunked {
            Framing::Chunked {
                remaining: 0,
                done: false,
            }
        } else if let Some(remaining) = head.content_length {
            Framing::Length { remaining }
        } else {
            Framing::Close
        };
        Self { reader, framing }
    }

    async fn read(&mut self, out: &mut [u8]) -> Result<usize, String> {
        if out.is_empty() {
            return Ok(0);
        }
        match &mut self.framing {
            Framing::Length { remaining } => {
                if *remaining == 0 {
                    return Ok(0);
                }
                let want = out.len().min(*remaining);
                let read = self.reader.read_some(&mut out[..want]).await?;
                if read == 0 {
                    return Err("model response body truncated".into());
                }
                *remaining -= read;
                Ok(read)
            }
            Framing::Close => self.reader.read_some(out).await,
            Framing::Chunked { remaining, done } => {
                if *done {
                    return Ok(0);
                }
                if *remaining == 0 {
                    let line = self.reader.read_line().await?;
                    let size = usize::from_str_radix(line.trim(), 16)
                        .map_err(|_| "invalid chunk size".to_owned())?;
                    if size == 0 {
                        // Consume optional trailer headers up to the final CRLF.
                        loop {
                            if self.reader.read_line().await?.is_empty() {
                                break;
                            }
                        }
                        *done = true;
                        return Ok(0);
                    }
                    *remaining = size;
                }
                let want = out.len().min(*remaining);
                let read = self.reader.read_some(&mut out[..want]).await?;
                if read == 0 {
                    return Err("model response body truncated".into());
                }
                *remaining -= read;
                if *remaining == 0 {
                    let mut crlf = [0u8; 2];
                    self.reader.copy_into(&mut crlf).await?;
                }
                Ok(read)
            }
        }
    }
}

/// Read one response: either a plain JSON body or an SSE stream (parsed and
/// completed early when possible). Returns the reply and whether the
/// keep-alive connection can be reused.
async fn read_reply(
    stream: &mut TcpStream,
    format: ActionFormat,
    sse_early_exit_drain_timeout: Option<Duration>,
) -> Result<(AdapterReply, bool), String> {
    let (head, leftover) = read_response_head(stream).await?;
    let reader = BodyReader::new(stream, leftover);
    let mut body = BodyStream::new(reader, head);
    if head.event_stream {
        return read_sse_reply(&mut body, head, format, sse_early_exit_drain_timeout).await;
    }
    if head
        .content_length
        .is_some_and(|n| n > MAX_MODEL_RESPONSE_BYTES)
    {
        return Err("model response exceeds limit".into());
    }
    let mut raw = Vec::with_capacity(head.content_length.unwrap_or(4096));
    let mut chunk = [0u8; 4096];
    loop {
        let read = body.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        if raw.len().saturating_add(read) > MAX_MODEL_RESPONSE_BYTES {
            return Err("model response exceeds limit".into());
        }
        raw.extend_from_slice(&chunk[..read]);
    }
    let parsed: ChatCompletionResponse =
        serde_json::from_slice(&raw).map_err(|e| format!("model json: {e}"))?;
    let content = parsed
        .choices
        .into_iter()
        .next()
        .and_then(|choice| choice.message.content.into_text())
        .ok_or("model response has no content")?;
    let reusable = !head.close && (head.chunked || head.content_length.is_some());
    Ok((AdapterReply::Text(content), reusable))
}

async fn read_sse_reply(
    body: &mut BodyStream<'_>,
    head: ResponseHead,
    format: ActionFormat,
    sse_early_exit_drain_timeout: Option<Duration>,
) -> Result<(AdapterReply, bool), String> {
    let reusable = !head.close && (head.chunked || head.content_length.is_some());
    let mut line: Vec<u8> = Vec::with_capacity(256);
    let mut data: Vec<u8> = Vec::with_capacity(512);
    let mut content = String::new();
    let mut buffer = [0u8; 4096];
    loop {
        let read = body.read(&mut buffer).await?;
        if read == 0 {
            let reusable = reusable && !matches!(body.framing, Framing::Close);
            if let Some(action) = try_parse_action(&content, format) {
                return Ok((
                    AdapterReply::Early {
                        action,
                        text: content,
                    },
                    reusable,
                ));
            }
            if content.is_empty() {
                return Err("model stream ended without content".into());
            }
            return Ok((AdapterReply::Text(content), reusable));
        }
        for &byte in &buffer[..read] {
            if byte != b'\n' {
                if line.len() >= MAX_SSE_LINE_BYTES {
                    return Err("model SSE line exceeds limit".into());
                }
                line.push(byte);
                continue;
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if line.is_empty() {
                if !data.is_empty() {
                    let payload = data.trim_ascii();
                    if payload == b"[DONE]" {
                        data.clear();
                        return Ok((AdapterReply::Text(content), reusable));
                    }
                    if let Ok(chunk) = serde_json::from_slice::<StreamChunk>(payload) {
                        for choice in chunk.choices {
                            let piece = choice.delta.content.into_text().or_else(|| {
                                choice
                                    .message
                                    .and_then(|message| message.content.into_text())
                            });
                            if let Some(piece) = piece {
                                if content.len().saturating_add(piece.len()) > MAX_SSE_CONTENT_BYTES
                                {
                                    return Err("model SSE content exceeds limit".into());
                                }
                                content.push_str(&piece);
                            }
                        }
                    }
                    data.clear();
                    if let Some(action) = try_parse_action(&content, format) {
                        let keep_alive = if reusable
                            && let Some(limit) = sse_early_exit_drain_timeout
                            && !limit.is_zero()
                        {
                            drain_sse_body(body, &mut buffer, limit).await
                        } else {
                            // The action is complete; stop reading immediately.
                            // The unread stream tail makes this connection
                            // non-reusable.
                            false
                        };
                        return Ok((
                            AdapterReply::Early {
                                action,
                                text: content,
                            },
                            keep_alive,
                        ));
                    }
                }
            } else if let Some(rest) = line.strip_prefix(b"data:") {
                let rest = if rest.first() == Some(&b' ') {
                    &rest[1..]
                } else {
                    rest
                };
                if data.len().saturating_add(rest.len()).saturating_add(1)
                    > MAX_MODEL_RESPONSE_BYTES
                {
                    return Err("model SSE data exceeds limit".into());
                }
                if !data.is_empty() {
                    data.push(b'\n');
                }
                data.extend_from_slice(rest);
                if data == b"[DONE]" {
                    return Ok((AdapterReply::Text(content), reusable));
                }
            }
            line.clear();
        }
    }
}

/// Drain the remainder of a framed SSE HTTP body up to `limit` so a keep-alive
/// connection can be reused cleanly after an early action parse. Returns `true`
/// only when EOF/chunk terminator is reached within `limit` and size bounds.
async fn drain_sse_body(body: &mut BodyStream<'_>, buffer: &mut [u8], limit: Duration) -> bool {
    let drained = tokio::time::timeout(limit, async {
        let mut total = 0usize;
        loop {
            match body.read(buffer).await {
                Ok(0) => return true,
                Ok(n) => {
                    total = total.saturating_add(n);
                    if total > MAX_MODEL_RESPONSE_BYTES {
                        return false;
                    }
                }
                Err(_) => return false,
            }
        }
    })
    .await;
    matches!(drained, Ok(true))
}

/// Extract one action JSON object from model text. Tolerates prose around
/// the first balanced `{...}` block and rejects unknown action kinds.
pub fn parse_action(text: &str) -> Result<ProposedAction, String> {
    let start = text
        .find('{')
        .ok_or("no JSON action object in model reply")?;
    let mut depth = 0usize;
    let mut end = None;
    for (index, ch) in text[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(start + index + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let slice = &text[start..end.ok_or("unbalanced JSON action object")?];
    #[derive(Deserialize)]
    #[serde(tag = "action", rename_all = "snake_case")]
    enum RawProposedAction {
        Noop,
        Click { x: i32, y: i32 },
        Type { text: String },
    }
    let raw: RawProposedAction =
        serde_json::from_str(slice).map_err(|e| format!("action json: {e}"))?;
    Ok(match raw {
        RawProposedAction::Noop => ProposedAction::Noop,
        RawProposedAction::Click { x, y } => ProposedAction::Click { x, y },
        RawProposedAction::Type { text } => ProposedAction::TypeText { text },
    })
}

/// Convert a pixel coordinate in `0..extent` to normalized `0..=1000`.
pub fn pixel_to_norm1000(coord: i32, extent: u32) -> u16 {
    if extent <= 1 {
        return 0;
    }
    let clamped = coord.clamp(0, (extent - 1) as i32) as u64;
    ((clamped * 1000 + u64::from(extent - 1) / 2) / u64::from(extent - 1)).min(1000) as u16
}

/// Convert a normalized `0..=1000` coordinate to a pixel coordinate in `0..extent`.
pub fn norm1000_to_pixel(coord: u16, extent: u32) -> i32 {
    if extent == 0 {
        return 0;
    }
    let max_px = extent.saturating_sub(1);
    ((u64::from(coord.min(1000)) * u64::from(max_px) + 500) / 1000).min(u64::from(max_px)) as i32
}

/// Format a [`ProposedAction`] into the canonical `CompactNorm1000` string
/// shared by Route A (System-2) SFT targets and trace records.
pub fn format_compact_norm1000(action: &ProposedAction, width: u32, height: u32) -> String {
    match action {
        ProposedAction::Noop => "n".into(),
        ProposedAction::Click { x, y } => format!(
            "c {} {}",
            pixel_to_norm1000(*x, width),
            pixel_to_norm1000(*y, height)
        ),
        ProposedAction::TypeText { text } => format!("t {text}"),
    }
}

/// Parse the [`ActionFormat::CompactNorm1000`] reply: `c <x> <y>` in `0..=1000`
/// normalized coordinates, `t <text>`, or `n`.
pub fn parse_compact_norm1000_action(
    text: &str,
    width: u32,
    height: u32,
) -> Result<ProposedAction, String> {
    let trimmed = text.trim();
    if trimmed == "n" {
        return Ok(ProposedAction::Noop);
    }
    if let Some(rest) = trimmed.strip_prefix("c ") {
        let mut coordinates = rest.split_whitespace();
        let x_norm = coordinates
            .next()
            .ok_or("click x missing")?
            .parse::<u16>()
            .map_err(|_| "click x not an integer".to_owned())?;
        let y_norm = coordinates
            .next()
            .ok_or("click y missing")?
            .parse::<u16>()
            .map_err(|_| "click y not an integer".to_owned())?;
        if coordinates.next().is_some() {
            return Err("click has extra fields".into());
        }
        if x_norm > 1000 || y_norm > 1000 {
            return Err("click coordinate out of range".into());
        }
        return Ok(ProposedAction::Click {
            x: norm1000_to_pixel(x_norm, width),
            y: norm1000_to_pixel(y_norm, height),
        });
    }
    if let Some(rest) = trimmed.strip_prefix("t ") {
        return Ok(ProposedAction::TypeText {
            text: rest.to_owned(),
        });
    }
    Err(format!("unrecognized compact norm1000 action: {trimmed}"))
}

/// Parse the compact [`ActionFormat::Compact`] reply: `c <x> <y>` (click at
/// 0-99 percent image coordinates), `t <text>`, or `n`.
pub fn parse_compact_action(text: &str, width: u32, height: u32) -> Result<ProposedAction, String> {
    let trimmed = text.trim();
    if trimmed == "n" {
        return Ok(ProposedAction::Noop);
    }
    if let Some(rest) = trimmed.strip_prefix("c ") {
        let mut coordinates = rest.split_whitespace();
        let x_percent = coordinates
            .next()
            .ok_or("click x missing")?
            .parse::<u32>()
            .map_err(|_| "click x not an integer".to_owned())?;
        let y_percent = coordinates
            .next()
            .ok_or("click y missing")?
            .parse::<u32>()
            .map_err(|_| "click y not an integer".to_owned())?;
        if coordinates.next().is_some() {
            return Err("click has extra fields".into());
        }
        if x_percent > 100 || y_percent > 100 {
            return Err("click coordinate out of range".into());
        }
        let x = (u64::from(x_percent) * u64::from(width) / 100) as i32;
        let y = (u64::from(y_percent) * u64::from(height) / 100) as i32;
        return Ok(ProposedAction::Click {
            x: x.min(width.saturating_sub(1) as i32),
            y: y.min(height.saturating_sub(1) as i32),
        });
    }
    if let Some(rest) = trimmed.strip_prefix("t ") {
        return Ok(ProposedAction::TypeText {
            text: rest.to_owned(),
        });
    }
    Err(format!("unrecognized compact action: {trimmed}"))
}

/// Inference-side adaptive pacing: keeps total loop latency inside the
/// configured budget (for example 100 ms = 10 Hz) by lowering the sampling
/// frequency and, when still too slow, the image resolution.
#[derive(Clone, Debug)]
pub struct InferenceBudget {
    /// Target frame period (100 ms for 10 Hz).
    pub target_interval: Duration,
    /// Slowest allowed pacing interval after back-off.
    pub max_interval: Duration,
    /// Fastest allowed pacing interval.
    pub min_interval: Duration,
    /// Current target (width, height) used by the sampler.
    pub target: (u32, u32),
    /// Highest target to restore once inference is fast again.
    pub start_target: (u32, u32),
    pub min_target: (u32, u32),
    /// Exponential moving average of loop latency (inference + encode).
    pub mean_latency: Duration,
    pub adjustments: u32,
}

impl InferenceBudget {
    pub fn new(target_interval: Duration, target: (u32, u32), min_target: (u32, u32)) -> Self {
        Self {
            target_interval,
            max_interval: target_interval * 4,
            min_interval: target_interval / 4,
            target,
            start_target: target,
            min_target,
            mean_latency: target_interval / 2,
            adjustments: 0,
        }
    }

    /// Feed one measured inference (or loop) latency and decide whether the
    /// pacing interval / resolution should change. Hysteresis avoids
    /// oscillation: back off when EMA exceeds 85% of budget, speed up only
    /// below 55%.
    pub fn observe_latency(&mut self, latency: Duration) -> Option<BudgetChange> {
        // EMA with 1/4 weight.
        let mean = (self.mean_latency * 3 + latency) / 4;
        self.mean_latency = mean;
        let budget = self.target_interval;
        let high = budget.mul_f64(0.85);
        let low = budget.mul_f64(0.55);
        if mean > high {
            if self.target > self.min_target {
                self.target = (
                    (self.target.0 * 3 / 4).max(self.min_target.0),
                    (self.target.1 * 3 / 4).max(self.min_target.1),
                );
                self.adjustments += 1;
                return Some(BudgetChange::Resolution(self.target));
            }
            return None;
        }
        if mean < low && self.target < self.start_target {
            let next = (
                (self.target.0 * 4 / 3).min(self.start_target.0),
                (self.target.1 * 4 / 3).min(self.start_target.1),
            );
            if next != self.target {
                self.target = next;
                self.adjustments += 1;
                return Some(BudgetChange::Resolution(self.target));
            }
        }
        None
    }

    /// Choose the pacing interval for the next loop iteration so that
    /// `interval >= latency` while never exceeding `max_interval`.
    pub fn next_interval(&self) -> Duration {
        self.target_interval
            .max(self.mean_latency)
            .clamp(self.min_interval, self.max_interval)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetChange {
    Resolution((u32, u32)),
}

/// Runs observations through a `ModelAdapter` with single-flight inference.
pub struct ModelLoop<A: ModelAdapter> {
    sampler: ObservationSampler,
    adapter: A,
    budget: InferenceBudget,
    instruction: String,
}

impl<A: ModelAdapter> ModelLoop<A> {
    pub fn new(
        sampler: ObservationSampler,
        adapter: A,
        budget: InferenceBudget,
        instruction: impl Into<String>,
    ) -> Self {
        Self {
            sampler,
            adapter,
            budget,
            instruction: instruction.into(),
        }
    }

    pub fn budget(&self) -> &InferenceBudget {
        &self.budget
    }

    pub fn budget_mut(&mut self) -> &mut InferenceBudget {
        &mut self.budget
    }

    /// Run until cancelled; returns the number of proposals produced. This is
    /// the inference-side loop: sample newest frame -> one model call ->
    /// proposal. There is no concurrent request, so a slow model never builds
    /// a backlog beyond the single latest frame.
    pub async fn run(
        &mut self,
        cancellation: &CancellationToken,
        mut on_proposal: impl FnMut(ModelProposal),
    ) -> u64 {
        let mut proposals = 0u64;
        let mut last_interval: Option<Duration> = None;
        while !cancellation.is_cancelled() {
            let interval = self.budget.next_interval();
            if last_interval != Some(interval) {
                self.sampler.set_pacing(Some(interval), None);
                last_interval = Some(interval);
            }
            let Some(observation) = self.sampler.next_sample(cancellation).await else {
                break;
            };
            let started = Instant::now();
            let result = tokio::select! {
                _ = cancellation.cancelled() => break,
                result = self.adapter.propose(&observation, &self.instruction) => result,
            };
            let inference = started.elapsed();
            if let Some(BudgetChange::Resolution(target)) = self.budget.observe_latency(inference) {
                self.sampler.set_pacing(None, Some(target));
            }
            if let Ok((action, text)) = result {
                proposals += 1;
                on_proposal(ModelProposal {
                    observation_id: observation.observation_id,
                    action,
                    inference,
                    model_text: text,
                });
            }
        }
        proposals
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_action_extracts_first_balanced_object() {
        assert_eq!(
            parse_action("好的 {\"action\":\"click\",\"x\":120,\"y\":45} 继续").unwrap(),
            ProposedAction::Click { x: 120, y: 45 }
        );
        assert_eq!(
            parse_action("{\"action\":\"noop\"}").unwrap(),
            ProposedAction::Noop
        );
        assert_eq!(
            parse_action("{\"action\":\"type\",\"text\":\"hello {world}\"}").unwrap(),
            ProposedAction::TypeText {
                text: "hello {world}".into()
            }
        );
        assert!(parse_action("no braces here").is_err());
        assert!(parse_action("{\"action\":\"teleport\"}").is_err());
    }

    #[test]
    fn parse_compact_action_maps_percent_coordinates_to_pixels() {
        assert_eq!(
            parse_compact_action("n", 320, 200).unwrap(),
            ProposedAction::Noop
        );
        assert_eq!(
            parse_compact_action("c 50 25", 320, 200).unwrap(),
            ProposedAction::Click { x: 160, y: 50 }
        );
        assert_eq!(
            parse_compact_action("c 100 100", 320, 200).unwrap(),
            ProposedAction::Click { x: 319, y: 199 }
        );
        assert_eq!(
            parse_compact_action("t hello world", 320, 200).unwrap(),
            ProposedAction::TypeText {
                text: "hello world".into()
            }
        );
        assert!(parse_compact_action("c 101 50", 320, 200).is_err());
        assert!(parse_compact_action("c 5", 320, 200).is_err());
        assert!(parse_compact_action("click", 320, 200).is_err());
    }

    #[test]
    fn compact_norm1000_roundtrips_and_validates_bounds() {
        assert_eq!(
            parse_compact_norm1000_action("n", 320, 200).unwrap(),
            ProposedAction::Noop
        );
        assert_eq!(
            parse_compact_norm1000_action("c 500 250", 320, 200).unwrap(),
            ProposedAction::Click { x: 160, y: 50 }
        );
        assert_eq!(
            parse_compact_norm1000_action("c 1000 1000", 1920, 1080).unwrap(),
            ProposedAction::Click { x: 1919, y: 1079 }
        );
        assert_eq!(
            format_compact_norm1000(&ProposedAction::Click { x: 160, y: 50 }, 320, 200),
            "c 502 251"
        );
        assert_eq!(
            parse_compact_norm1000_action("t hello world", 320, 200).unwrap(),
            ProposedAction::TypeText {
                text: "hello world".into()
            }
        );
        assert!(parse_compact_norm1000_action("c 1001 500", 320, 200).is_err());
        assert!(parse_compact_norm1000_action("c 500", 320, 200).is_err());
    }

    #[test]
    fn budget_backs_off_resolution_and_pacing_inside_bounds() {
        let mut budget = InferenceBudget::new(Duration::from_millis(100), (640, 400), (320, 200));
        assert_eq!(budget.next_interval(), Duration::from_millis(100));
        // Slow inference should shrink resolution twice then stop at min.
        let change = budget.observe_latency(Duration::from_millis(240));
        assert_eq!(change, Some(BudgetChange::Resolution((480, 300))));
        assert_eq!(
            budget.observe_latency(Duration::from_millis(240)),
            Some(BudgetChange::Resolution((360, 225)))
        );
        assert_eq!(
            budget.observe_latency(Duration::from_millis(240)),
            Some(BudgetChange::Resolution((320, 200)))
        );
        assert_eq!(budget.observe_latency(Duration::from_millis(240)), None);
        assert!(budget.next_interval() <= Duration::from_millis(400));
        assert!(budget.next_interval() >= Duration::from_millis(100));
    }

    #[tokio::test]
    async fn sse_early_exit_drain_timeout_controls_keep_alive_reuse() {
        use tokio::net::TcpListener;

        async fn serve_once(body: &'static [u8], delay_tail: bool) -> std::net::SocketAddr {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut req = [0u8; 256];
                let _ = sock.read(&mut req).await;
                let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
                sock.write_all(head).await.unwrap();
                let first = b"data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"action\\\":\\\"noop\\\"}\"}}]}\n\n";
                let first_chunk = format!("{:x}\r\n", first.len());
                sock.write_all(first_chunk.as_bytes()).await.unwrap();
                sock.write_all(first).await.unwrap();
                sock.write_all(b"\r\n").await.unwrap();
                if delay_tail {
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
                let tail_chunk = format!("{:x}\r\n", body.len());
                let _ = sock.write_all(tail_chunk.as_bytes()).await;
                let _ = sock.write_all(body).await;
                let _ = sock.write_all(b"\r\n0\r\n\r\n").await;
            });
            addr
        }

        // Default None: immediate abort, connection not reused.
        let addr = serve_once(b"data: [DONE]\n\n", false).await;
        let mut sock = TcpStream::connect(addr).await.unwrap();
        sock.write_all(b"POST / HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .unwrap();
        let (reply, reusable) = read_reply(&mut sock, ActionFormat::Json, None)
            .await
            .unwrap();
        assert!(!reusable);
        assert!(matches!(
            reply,
            AdapterReply::Early {
                action: ProposedAction::Noop,
                ..
            }
        ));

        // Some(limit) with fast tail: drains cleanly, connection reusable.
        let addr = serve_once(b"data: [DONE]\n\n", false).await;
        let mut sock = TcpStream::connect(addr).await.unwrap();
        sock.write_all(b"POST / HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .unwrap();
        let (reply, reusable) = read_reply(
            &mut sock,
            ActionFormat::Json,
            Some(Duration::from_millis(200)),
        )
        .await
        .unwrap();
        assert!(reusable);
        assert!(matches!(
            reply,
            AdapterReply::Early {
                action: ProposedAction::Noop,
                ..
            }
        ));

        // Some(limit) with stalled tail: hits timeout, closes connection.
        let addr = serve_once(b"data: [DONE]\n\n", true).await;
        let mut sock = TcpStream::connect(addr).await.unwrap();
        sock.write_all(b"POST / HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .unwrap();
        let (reply, reusable) = read_reply(
            &mut sock,
            ActionFormat::Json,
            Some(Duration::from_millis(30)),
        )
        .await
        .unwrap();
        assert!(!reusable);
        assert!(matches!(
            reply,
            AdapterReply::Early {
                action: ProposedAction::Noop,
                ..
            }
        ));
    }
}
