# ducklingAI Services

Central local AI management background service for **ducklingOS**.

`ducklingAI Services` is a dedicated Rust systemd daemon (`ducklingai-services`) that manages local model lifecycle, hardware/memory safety, and local inference for **ducklingAI Bar** and other authorized ducklingOS applications. It is strictly background infrastructure—no chat UI is included, and no model is bundled with the ducklingOS ISO.

## Key Features

- **Native ducklingOS Stack**: Built in Rust (`tokio`, `axum`, `serde`) and packaged for Arch-based ducklingOS via `PKGBUILD` and `systemd`.
- **On-Demand Runtime**: Starts automatically on boot with zero models loaded in RAM; lazily loads **Max-1-Small** (4B quantized GGUF) on inference and automatically unloads after configurable inactivity (default: 5 minutes).
- **Hardware & Memory Protection**: Continuously monitors available RAM (`sysinfo`), reserves system RAM for the KDE Plasma desktop, warns when memory is tight, and refuses inference before causing desktop freezes or OOM crashes.
- **Resilient Model Management**: Optional user-initiated download with progress reporting, HTTP `Range` resume for interrupted downloads, cancellation, GGUF header + SHA-256 verification, corrupted/incomplete detection, version tracking, and clean removal.
- **Abstracted Inference Backend**: Clean `InferenceBackend` trait with `llama.cpp` (`llama-server`) as default, optional local `Ollama` adapter, and a `Mock` backend for testing.
- **Security & Privacy**: 100% local inference, zero telemetry, Unix domain socket (`/run/ducklingai/ducklingai.sock`) + optional loopback-only HTTP (`127.0.0.1`), bearer token auth, client allowlist (`X-Duckling-Client`), explicit confirmation for sensitive operations (`X-Duckling-Confirm: true`), and no shell execution from model output.

## Project Structure

```text
├── assets/
│   ├── config.toml                          # Default /etc/ducklingai/config.toml
│   └── systemd/
│       ├── ducklingai-services.service      # Hardened systemd unit
│       ├── ducklingai-services.sysusers     # System user/group definition
│       └── ducklingai-services.tmpfiles     # /var/lib/ducklingai & /run/ducklingai
├── docs/
│   └── API.md                               # Local IPC / HTTP API documentation
├── src/
│   ├── api.rs                               # Axum router, endpoints & SSE streaming
│   ├── backend/                             # InferenceBackend trait (llama.cpp, ollama, mock)
│   ├── config.rs                            # TOML config & loopback/security validation
│   ├── error.rs                             # Structured API error codes
│   ├── hardware.rs                          # RAM/CPU monitoring & feasibility checks
│   ├── main.rs                              # Daemon entrypoint, UDS/HTTP & graceful shutdown
│   ├── model/                               # Model registry, download/resume, SHA-256 verify
│   ├── runtime.rs                           # Lazy load, idle auto-unload, memory guard
│   └── security.rs                          # Bearer token, client allowlist & input validation
├── Cargo.toml
└── PKGBUILD
```

## Building & Testing

```bash
# Run unit and integration tests
cargo test

# Build release binary
cargo build --release

# Validate configuration
./target/release/ducklingai-services --config assets/config.toml --validate-config
```

## Arch / ducklingOS Installation

```bash
makepkg -si
sudo systemctl enable --now ducklingai-services.service
```

See [docs/API.md](docs/API.md) for the complete local API specification.
