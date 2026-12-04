# ducklingAI Services — Local API Reference

## Transport & Authentication

- **Primary IPC (Linux)**: Unix Domain Socket at `/run/ducklingai/ducklingai.sock` (permissions `0660`, group `ducklingai`).
- **Optional HTTP (Loopback-only)**: `http://127.0.0.1:41937` (when `ipc.http_enabled = true`). Public network binding is forbidden.

### Required Headers

Every request must include:
- `Authorization: Bearer <token>` (token generated at `/run/ducklingai/auth.token`)
- `X-Duckling-Client: <client-id>` (must be in `security.allowed_clients`, e.g. `ducklingai-bar`, `ducklingos-settings`, `ducklingai-cli`)

### Sensitive Operations

Operations that modify installed models or allocate/free system memory (`install`, `remove`, `load`, `unload`) additionally require explicit authorization:
- `X-Duckling-Confirm: true`

---

## Response Envelope

### Success
```json
{
  "ok": true,
  "data": { ... }
}
```

### Error
```json
{
  "ok": false,
  "error": {
    "code": "INSUFFICIENT_MEMORY",
    "message": "insufficient memory: Available RAM (2500 MB) is below...",
    "retryable": false,
    "details": {
      "available_ram_mb": 2500,
      "required_ram_mb": 3200,
      "reserve_system_ram_mb": 1024
    }
  }
}
```

### Error Codes

| Code | HTTP Status | Meaning |
| --- | --- | --- |
| `UNAUTHORIZED` | 401 | Missing or invalid bearer token |
| `CLIENT_NOT_ALLOWED` | 403 | `X-Duckling-Client` missing or not in allowlist |
| `SENSITIVE_OP_CONFIRMATION_REQUIRED` | 403 | Missing `X-Duckling-Confirm: true` |
| `VALIDATION_ERROR` | 400 | Invalid model ID, prompt length, or parameter bounds |
| `MODEL_NOT_FOUND` | 404 | Unknown model ID |
| `MODEL_NOT_INSTALLED` | 409 | Model has not been downloaded yet |
| `MODEL_ALREADY_INSTALLED` | 409 | Model already installed (pass `force: true` to reinstall) |
| `MODEL_INCOMPLETE` | 422 | Interrupted download or missing binary |
| `MODEL_CORRUPTED` | 422 | Size, GGUF header, or SHA-256 verification failed |
| `DOWNLOAD_IN_PROGRESS` | 409 | Download already active |
| `DOWNLOAD_NOT_ACTIVE` | 409 | No active download to cancel |
| `CHECKSUM_MISMATCH` | 422 | Downloaded SHA-256 did not match expected digest |
| `INSUFFICIENT_MEMORY` | 507 | Available RAM too low to run safely without freezing desktop |
| `BACKEND_UNAVAILABLE` | 503 | Local inference engine (`llama-server` / `ollama`) unavailable |
| `TIMEOUT` | 504 | Operation timed out |

---

## Endpoints

### Service & System
- `GET /v1/status` — Service status, uptime, IPC config, runtime state, loaded model, available RAM.
- `GET /v1/hardware` — CPU, RAM, swap, recommended threads, and `Max-1-Small` feasibility assessment.
- `GET /v1/runtime` — Runtime state, backend health, idle unload countdown, active/total requests.

### Model Management
- `GET /v1/models` — List all supported models and installation/integrity status.
- `GET /v1/models/:id` — Status for a specific model (default: `max-1-small`).
- `POST /v1/models/:id/install` *(Sensitive)* — Start or resume model download & verification.
  - Optional JSON body: `{ "source_url": "...", "sha256": "...", "expected_size_bytes": 123, "force": false }`
- `POST /v1/models/:id/install/cancel` — Cancel an active download (preserves `.part` file for retry).
- `GET /v1/models/:id/progress` — Current download progress (`bytes_downloaded`, `total_bytes`, `percent`, `speed_bytes_per_sec`, `eta_secs`, `resumed`, `state`).
- `DELETE /v1/models/:id` *(Sensitive)* — Unload (if loaded) and remove model from disk.
- `POST /v1/models/:id/load` *(Sensitive)* — Explicitly load model into memory (with RAM preflight check).
- `POST /v1/models/:id/unload` *(Sensitive)* — Explicitly unload model from memory.

### Inference
- `POST /v1/inference` — Run local inference (lazily loads `max-1-small` if installed).
  ```json
  {
    "model_id": "max-1-small",
    "prompt": "Summarize this note...",
    "system_prompt": "You are ducklingAI.",
    "max_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.9,
    "stop": []
  }
  ```
- `POST /v1/inference/stream` — Same request body; returns `text/event-stream` (SSE) with events:
  - `event: warning` (optional low-memory warning before tokens)
  - `event: token` (`{"token":"...","done":false}`)
  - `event: done` (`{"token":"","done":true,"finish_reason":"stop"}`)
  - `event: error` (structured `ApiErrorBody`)
