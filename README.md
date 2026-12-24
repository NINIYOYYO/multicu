# multicu

Low-latency native Windows desktop control & multimodal MCP server (`multicu-computer-use`), written in Rust.

## Key Capabilities

- **MCP Desktop Control Surface** (`src/server.rs`, `src/control.rs`, `src/win32/`):
  - Native Win32 input injection (mouse, keyboard, multi-touch, window identity & lease isolation for multi-terminal same-screen concurrency).
- **Zero-Copy Capture & Observation** (`src/media/`):
  - **DXGI Desktop Duplication** (`src/media/dxgi_capture.rs`) with `GetFrameDirtyRects` `16×10` tile diff bitmap (`[u64; 3]`) and named shared `ID3D11Texture2D` handle passthrough.
  - **WGC** (`src/media/wgc.rs`) & real-time audio/video capture (`OpenH264` / `Opus` / `WebRTC` optional codecs).
- **Dual-Ring Tiered Inference Gateway** (`src/realtime/`):
  - `TieredModelAdapter` + `HttpFastReflexAdapter` (`HTTP/1.1 keep-alive`, `dxgi_shared_name` zero-copy + `audio_wav_base64` + JPEG fallback) routing between sub-20ms System-1 reflex models and System-2 VLM/LLM planners.
  - Unified action/observation trace recorder (`src/realtime/trace.rs`).

## Quick Start (Rust MCP Server)

```powershell
# Run unit tests (all features)
cargo test --all-features --lib

# Build release binary
cargo build --release

# Run MCP server
cargo run --release
```

## License

This project is licensed under the [MIT License](LICENSE).
