use std::convert::Infallible;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::{DateTime, Utc};
use futures::StreamExt;
use serde::Serialize;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

use crate::backend::InferenceRequest;
use crate::config::ServiceConfig;
use crate::error::ServiceResult;
use crate::model::{InstallRequest, ModelManager};
use crate::runtime::RuntimeManager;
use crate::security::AuthManager;

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<ServiceConfig>,
    pub auth: Arc<AuthManager>,
    pub models: Arc<ModelManager>,
    pub runtime: Arc<RuntimeManager>,
    pub started_at: DateTime<Utc>,
}

#[derive(Serialize)]
pub struct ApiOk<T: Serialize> {
    pub ok: bool,
    pub data: T,
}

fn ok<T: Serialize>(data: T) -> Json<ApiOk<T>> {
    Json(ApiOk { ok: true, data })
}

#[derive(Serialize)]
struct ServiceStatusPayload {
    service: &'static str,
    version: &'static str,
    started_at: DateTime<Utc>,
    uptime_secs: i64,
    default_model: &'static str,
    ipc: IpcSummary,
    runtime_state: crate::runtime::RuntimeState,
    loaded_model: Option<String>,
    available_ram_mb: u64,
}

#[derive(Serialize)]
struct IpcSummary {
    unix_socket_enabled: bool,
    http_enabled: bool,
    http_bind: Option<String>,
}

pub fn build_router(state: AppState) -> Router {
    let max_body = state.config.ipc.max_request_body_bytes;

    Router::new()
        .route("/v1/status", get(get_status))
        .route("/v1/hardware", get(get_hardware))
        .route("/v1/runtime", get(get_runtime))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model_status))
        .route("/v1/models/{id}", delete(remove_model))
        .route("/v1/models/{id}/install", post(install_model))
        .route("/v1/models/{id}/install/cancel", post(cancel_install))
        .route("/v1/models/{id}/progress", get(get_download_progress))
        .route("/v1/models/{id}/load", post(load_model))
        .route("/v1/models/{id}/unload", post(unload_model))
        .route("/v1/inference", post(infer))
        .route("/v1/inference/stream", post(infer_stream))
        .layer(RequestBodyLimitLayer::new(max_body))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn get_status(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ServiceResult<Json<ApiOk<ServiceStatusPayload>>> {
    state.auth.authorize_request(&headers)?;
    let rt = state.runtime.info().await;
    let hw = state.runtime.hardware().info();

    Ok(ok(ServiceStatusPayload {
        service: "ducklingai-services",
        version: env!("CARGO_PKG_VERSION"),
        started_at: state.started_at,
        uptime_secs: (Utc::now() - state.started_at).num_seconds().max(0),
        default_model: crate::model::registry::DEFAULT_MODEL_ID,
        ipc: IpcSummary {
            unix_socket_enabled: state.config.ipc.unix_socket_enabled,
            http_enabled: state.config.ipc.http_enabled,
            http_bind: state
                .config
                .ipc
                .http_enabled
                .then(|| state.config.ipc.http_bind.clone()),
        },
        runtime_state: rt.state,
        loaded_model: rt.loaded_model_id,
        available_ram_mb: hw.available_ram_mb,
    }))
}

async fn get_hardware(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ServiceResult<Json<ApiOk<serde_json::Value>>> {
    state.auth.authorize_request(&headers)?;
    let info = state.runtime.hardware().info();
    let default_desc = state
        .models
        .registry()
        .get(crate::model::registry::DEFAULT_MODEL_ID)?;
    let assessment = state.runtime.hardware().assess_for_model(
        default_desc
            .min_ram_mb
            .max(state.config.runtime.min_available_ram_mb),
        default_desc
            .recommended_ram_mb
            .max(state.config.runtime.recommended_ram_mb),
        state.config.runtime.reserve_system_ram_mb,
    );

    Ok(ok(serde_json::json!({
        "hardware": info,
        "default_model_assessment": assessment,
    })))
}

async fn get_runtime(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ServiceResult<Json<ApiOk<crate::runtime::RuntimeInfo>>> {
    state.auth.authorize_request(&headers)?;
    Ok(ok(state.runtime.info().await))
}

async fn list_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ServiceResult<Json<ApiOk<Vec<crate::model::ModelStatusReport>>>> {
    state.auth.authorize_request(&headers)?;
    let list = state.models.list_statuses().await?;
    Ok(ok(list))
}

async fn get_model_status(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ServiceResult<Json<ApiOk<crate::model::ModelStatusReport>>> {
    state.auth.authorize_request(&headers)?;
    let report = state.models.status(&id).await?;
    Ok(ok(report))
}

async fn install_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    body: Option<Json<InstallRequest>>,
) -> ServiceResult<Json<ApiOk<crate::model::DownloadProgress>>> {
    state.auth.authorize_sensitive_op(&headers, "install_model")?;
    let req = body.map(|b| b.0).unwrap_or_default();
    let progress = state.models.start_install(&id, req).await?;
    Ok(ok(progress))
}

async fn cancel_install(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ServiceResult<Json<ApiOk<crate::model::DownloadProgress>>> {
    state.auth.authorize_request(&headers)?;
    let progress = state.models.cancel_install(&id).await?;
    Ok(ok(progress))
}

async fn get_download_progress(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ServiceResult<Json<ApiOk<crate::model::DownloadProgress>>> {
    state.auth.authorize_request(&headers)?;
    let progress = state.models.get_progress(&id).await?;
    Ok(ok(progress))
}

async fn remove_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ServiceResult<Json<ApiOk<serde_json::Value>>> {
    state.auth.authorize_sensitive_op(&headers, "remove_model")?;
    let canonical = state.models.registry().normalize_id(&id)?;
    if state.runtime.loaded_model_id().await.as_deref() == Some(&canonical) {
        state.runtime.unload_model().await?;
    }
    state.models.remove_model(&canonical).await?;
    Ok(ok(serde_json::json!({
        "model_id": canonical,
        "removed": true
    })))
}

async fn load_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ServiceResult<Json<ApiOk<serde_json::Value>>> {
    state.auth.authorize_sensitive_op(&headers, "load_model")?;
    let warnings = state.runtime.load_model(&id).await?;
    let info = state.runtime.info().await;
    Ok(ok(serde_json::json!({
        "loaded_model_id": info.loaded_model_id,
        "state": info.state,
        "warnings": warnings,
    })))
}

async fn unload_model(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ServiceResult<Json<ApiOk<serde_json::Value>>> {
    state.auth.authorize_sensitive_op(&headers, "unload_model")?;
    let canonical = state.models.registry().normalize_id(&id)?;
    if state.runtime.loaded_model_id().await.as_deref() == Some(&canonical) {
        state.runtime.unload_model().await?;
    }
    Ok(ok(serde_json::json!({
        "model_id": canonical,
        "unloaded": true,
    })))
}

async fn infer(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<InferenceRequest>,
) -> ServiceResult<Json<ApiOk<crate::backend::InferenceResponse>>> {
    state.auth.authorize_request(&headers)?;
    let resp = state.runtime.infer(req).await?;
    Ok(ok(resp))
}

async fn infer_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<InferenceRequest>,
) -> ServiceResult<Sse<impl futures::Stream<Item = Result<Event, Infallible>>>> {
    state.auth.authorize_request(&headers)?;
    let (mut stream, warnings) = state.runtime.infer_stream(req).await?;

    let sse_stream = async_stream::stream! {
        if !warnings.is_empty() {
            let warn_json = serde_json::json!({ "warnings": warnings }).to_string();
            yield Ok(Event::default().event("warning").data(warn_json));
        }
        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => {
                    let data = serde_json::to_string(&chunk).unwrap_or_else(|_| "{}".into());
                    let evt_name = if chunk.done { "done" } else { "token" };
                    yield Ok(Event::default().event(evt_name).data(data));
                }
                Err(err) => {
                    let data = serde_json::to_string(&err.to_api_body()).unwrap_or_else(|_| "{}".into());
                    yield Ok(Event::default().event("error").data(data));
                    break;
                }
            }
        }
    };

    Ok(Sse::new(sse_stream).keep_alive(KeepAlive::default()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mock::MockBackend;
    use crate::config::{RuntimeSection, SecuritySection};
    use crate::hardware::{HardwareInfo, HardwareMonitor, HardwareProbe};
    use crate::model::ModelRegistry;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tempfile::TempDir;
    use tower::ServiceExt;

    struct OkProbe;
    impl HardwareProbe for OkProbe {
        fn snapshot(&self) -> HardwareInfo {
            HardwareInfo {
                arch: "x86_64".into(),
                cpu_brand: "Test".into(),
                physical_cores: 8,
                logical_cores: 16,
                recommended_threads: 7,
                total_ram_mb: 16384,
                available_ram_mb: 8192,
                used_ram_mb: 8192,
                total_swap_mb: 0,
                used_swap_mb: 0,
            }
        }
    }

    async fn test_app(tmp: &TempDir) -> (Router, String) {
        let mut cfg = ServiceConfig::default();
        cfg.service.models_dir = tmp.path().to_path_buf();
        cfg.ipc.http_enabled = true;
        cfg.ipc.unix_socket_enabled = false;
        let token = "test-token-0123456789abcdef0123456789abcdef".to_string();
        let auth = Arc::new(AuthManager::with_token(
            token.clone(),
            &SecuritySection::default(),
        ));
        let models = Arc::new(ModelManager::new(
            tmp.path().to_path_buf(),
            ModelRegistry::default(),
        ));
        let runtime = Arc::new(RuntimeManager::new(
            RuntimeSection::default(),
            models.clone(),
            HardwareMonitor::new(Arc::new(OkProbe)),
            Arc::new(MockBackend::default()),
        ));
        let state = AppState {
            config: Arc::new(cfg),
            auth,
            models,
            runtime,
            started_at: Utc::now(),
        };
        (build_router(state), token)
    }

    #[tokio::test]
    async fn api_enforces_auth_and_returns_structured_status() {
        let tmp = TempDir::new().unwrap();
        let (app, token) = test_app(&tmp).await;

        // Unauthenticated request rejected
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Authenticated request with allowed client succeeds
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/status")
                    .header("Authorization", format!("Bearer {token}"))
                    .header("X-Duckling-Client", "ducklingai-bar")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Sensitive op without X-Duckling-Confirm is forbidden
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/models/max-1-small/load")
                    .header("Authorization", format!("Bearer {token}"))
                    .header("X-Duckling-Client", "ducklingai-bar")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn api_hardware_runtime_inference_and_stream() {
        use axum::body::to_bytes;

        let tmp = TempDir::new().unwrap();
        let (app, token) = test_app(&tmp).await;

        // Setup installed model on disk
        let model_dir = tmp.path().join("max-1-small").join("1.0.0");
        tokio::fs::create_dir_all(&model_dir).await.unwrap();
        tokio::fs::write(model_dir.join("max-1-small-1.0.0-q4_k_m.gguf"), b"GGUFweights")
            .await
            .unwrap();
        let manifest = serde_json::json!({
            "model_id": "max-1-small",
            "version": "1.0.0",
            "filename": "max-1-small-1.0.0-q4_k_m.gguf",
            "sha256": "abc",
            "size_bytes": 11,
            "installed_at": Utc::now(),
            "source_url": "http://localhost/test"
        });
        tokio::fs::write(
            tmp.path().join("max-1-small").join("manifest.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .await
        .unwrap();

        // Hardware endpoint
        let hw_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/hardware")
                    .header("Authorization", format!("Bearer {token}"))
                    .header("X-Duckling-Client", "ducklingai-bar")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(hw_resp.status(), StatusCode::OK);

        // Inference endpoint (lazy loads model)
        let inf_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/inference")
                    .header("Authorization", format!("Bearer {token}"))
                    .header("X-Duckling-Client", "ducklingai-bar")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"prompt":"hello duckling"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(inf_resp.status(), StatusCode::OK);
        let bytes = to_bytes(inf_resp.into_body(), 64 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["ok"], true);
        assert!(json["data"]["text"].as_str().unwrap().contains("hello duckling"));

        // Streaming SSE endpoint
        let stream_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/inference/stream")
                    .header("Authorization", format!("Bearer {token}"))
                    .header("X-Duckling-Client", "ducklingai-bar")
                    .header("Content-Type", "application/json")
                    .body(Body::from(r#"{"prompt":"stream test"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(stream_resp.status(), StatusCode::OK);
        let stream_bytes = to_bytes(stream_resp.into_body(), 64 * 1024).await.unwrap();
        let stream_text = String::from_utf8_lossy(&stream_bytes);
        assert!(stream_text.contains("event: token"));
        assert!(stream_text.contains("event: done"));
    }
}
