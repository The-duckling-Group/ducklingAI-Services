use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::Serialize;
use serde_json::json;
use tokio::sync::{Mutex, RwLock};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::backend::{
    InferenceBackend, InferenceRequest, InferenceResponse, NormalizedInferenceRequest, TokenStream,
};
use crate::config::RuntimeSection;
use crate::error::{ServiceError, ServiceResult};
use crate::hardware::{HardwareAssessment, HardwareMonitor, MemoryFeasibility};
use crate::model::registry::DEFAULT_MODEL_ID;
use crate::model::ModelManager;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeState {
    Unloaded,
    Loading,
    Loaded,
    Unloading,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeInfo {
    pub state: RuntimeState,
    pub backend: &'static str,
    pub backend_healthy: bool,
    pub loaded_model_id: Option<String>,
    pub loaded_model_version: Option<String>,
    pub loaded_at: Option<DateTime<Utc>>,
    pub last_activity_at: Option<DateTime<Utc>>,
    pub idle_unload_secs: u64,
    pub seconds_until_idle_unload: Option<u64>,
    pub active_requests: usize,
    pub total_requests: u64,
    pub hardware_assessment: HardwareAssessment,
}

struct RuntimeInner {
    state: RuntimeState,
    loaded_model_id: Option<String>,
    loaded_model_version: Option<String>,
    loaded_at: Option<DateTime<Utc>>,
    last_activity_at: Option<DateTime<Utc>>,
    active_requests: usize,
    total_requests: u64,
}

/// Coordinates lazy model loading, inactivity auto-unloading,
/// memory pressure protection, and inference execution.
pub struct RuntimeManager {
    cfg: RuntimeSection,
    models: Arc<ModelManager>,
    hardware: HardwareMonitor,
    backend: Arc<dyn InferenceBackend>,
    inner: RwLock<RuntimeInner>,
    lifecycle_lock: Mutex<()>,
}

impl RuntimeManager {
    pub fn new(
        cfg: RuntimeSection,
        models: Arc<ModelManager>,
        hardware: HardwareMonitor,
        backend: Arc<dyn InferenceBackend>,
    ) -> Self {
        Self {
            cfg,
            models,
            hardware,
            backend,
            inner: RwLock::new(RuntimeInner {
                state: RuntimeState::Unloaded,
                loaded_model_id: None,
                loaded_model_version: None,
                loaded_at: None,
                last_activity_at: None,
                active_requests: 0,
                total_requests: 0,
            }),
            lifecycle_lock: Mutex::new(()),
        }
    }

    pub fn hardware(&self) -> &HardwareMonitor {
        &self.hardware
    }

    pub async fn info(&self) -> RuntimeInfo {
        let inner = self.inner.read().await;
        let default_model = self.models.registry().get(DEFAULT_MODEL_ID).ok();
        let (req_ram, rec_ram) = default_model
            .map(|m| (m.min_ram_mb, m.recommended_ram_mb))
            .unwrap_or((self.cfg.min_available_ram_mb, self.cfg.recommended_ram_mb));

        let assessment = self.hardware.assess_for_model(
            req_ram,
            rec_ram,
            self.cfg.reserve_system_ram_mb,
        );

        let seconds_until_idle_unload = if inner.state == RuntimeState::Loaded
            && self.cfg.idle_unload_secs > 0
            && inner.active_requests == 0
        {
            inner.last_activity_at.map(|last| {
                let elapsed = (Utc::now() - last).num_seconds().max(0) as u64;
                self.cfg.idle_unload_secs.saturating_sub(elapsed)
            })
        } else {
            None
        };

        let backend_healthy = if inner.state == RuntimeState::Loaded {
            self.backend.is_healthy().await
        } else {
            false
        };

        RuntimeInfo {
            state: inner.state,
            backend: self.backend.name(),
            backend_healthy,
            loaded_model_id: inner.loaded_model_id.clone(),
            loaded_model_version: inner.loaded_model_version.clone(),
            loaded_at: inner.loaded_at,
            last_activity_at: inner.last_activity_at,
            idle_unload_secs: self.cfg.idle_unload_secs,
            seconds_until_idle_unload,
            active_requests: inner.active_requests,
            total_requests: inner.total_requests,
            hardware_assessment: assessment,
        }
    }

    /// Loads the requested model (or returns immediately if already loaded),
    /// enforcing hardware/memory safety checks beforehand.
    pub async fn load_model(&self, model_id: &str) -> ServiceResult<Vec<String>> {
        let _guard = self.lifecycle_lock.lock().await;
        let canonical = self.models.registry().normalize_id(model_id)?;

        {
            let mut inner = self.inner.write().await;
            if inner.state == RuntimeState::Loaded
                && inner.loaded_model_id.as_deref() == Some(&canonical)
            {
                inner.last_activity_at = Some(Utc::now());
                return Ok(Vec::new());
            }
        }

        // Unload any previously loaded model first
        self.unload_locked().await?;

        let (desc, model_path) = self.models.resolve_installed_model_path(&canonical).await?;

        let assessment = self.hardware.assess_for_model(
            desc.min_ram_mb.max(self.cfg.min_available_ram_mb),
            desc.recommended_ram_mb.max(self.cfg.recommended_ram_mb),
            self.cfg.reserve_system_ram_mb,
        );

        if !assessment.can_load_now {
            warn!(
                model = %desc.id,
                available_ram_mb = assessment.available_ram_mb,
                required_ram_mb = assessment.required_ram_mb,
                "refusing to load model due to insufficient RAM"
            );
            return Err(ServiceError::InsufficientMemory {
                message: assessment
                    .warnings
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "insufficient available RAM to load model safely".into()),
                details: Some(json!({
                    "available_ram_mb": assessment.available_ram_mb,
                    "required_ram_mb": assessment.required_ram_mb,
                    "reserve_system_ram_mb": assessment.reserve_system_ram_mb,
                    "warnings": assessment.warnings,
                })),
            });
        }

        {
            let mut inner = self.inner.write().await;
            inner.state = RuntimeState::Loading;
        }

        let hw_info = self.hardware.info();
        let load_res = self
            .backend
            .load_model(&desc, &model_path, hw_info.recommended_threads)
            .await;

        let mut inner = self.inner.write().await;
        match load_res {
            Ok(()) => {
                let now = Utc::now();
                inner.state = RuntimeState::Loaded;
                inner.loaded_model_id = Some(desc.id.clone());
                inner.loaded_model_version = Some(desc.version.clone());
                inner.loaded_at = Some(now);
                inner.last_activity_at = Some(now);
                info!(model = %desc.id, version = %desc.version, "model loaded into runtime");
                Ok(assessment.warnings)
            }
            Err(e) => {
                inner.state = RuntimeState::Unloaded;
                inner.loaded_model_id = None;
                inner.loaded_model_version = None;
                inner.loaded_at = None;
                Err(e)
            }
        }
    }

    pub async fn unload_model(&self) -> ServiceResult<()> {
        let _guard = self.lifecycle_lock.lock().await;
        self.unload_locked().await
    }

    async fn unload_locked(&self) -> ServiceResult<()> {
        let was_loaded = {
            let mut inner = self.inner.write().await;
            if inner.state == RuntimeState::Unloaded {
                return Ok(());
            }
            inner.state = RuntimeState::Unloading;
            true
        };

        if was_loaded {
            let res = self.backend.unload_model().await;
            let mut inner = self.inner.write().await;
            inner.state = RuntimeState::Unloaded;
            inner.loaded_model_id = None;
            inner.loaded_model_version = None;
            inner.loaded_at = None;
            inner.last_activity_at = None;
            info!("model unloaded from runtime");
            return res;
        }
        Ok(())
    }

    pub async fn loaded_model_id(&self) -> Option<String> {
        self.inner.read().await.loaded_model_id.clone()
    }

    fn normalize_request(&self, req: InferenceRequest) -> ServiceResult<NormalizedInferenceRequest> {
        let model_id = req
            .model_id
            .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
        let canonical = self.models.registry().normalize_id(&model_id)?;

        if req.prompt.trim().is_empty() {
            return Err(ServiceError::ValidationError(
                "prompt must not be empty".into(),
            ));
        }
        if req.prompt.chars().count() > self.cfg.max_prompt_chars {
            return Err(ServiceError::ValidationError(format!(
                "prompt exceeds maximum allowed length of {} characters",
                self.cfg.max_prompt_chars
            )));
        }

        let max_tokens = req.max_tokens.unwrap_or(self.cfg.default_max_tokens);
        if max_tokens == 0 || max_tokens > self.cfg.max_tokens_limit {
            return Err(ServiceError::ValidationError(format!(
                "max_tokens must be between 1 and {}",
                self.cfg.max_tokens_limit
            )));
        }

        let temperature = req.temperature.unwrap_or(0.7);
        if !(0.0..=2.0).contains(&temperature) {
            return Err(ServiceError::ValidationError(
                "temperature must be between 0.0 and 2.0".into(),
            ));
        }

        let top_p = req.top_p.unwrap_or(0.9);
        if !(0.0..=1.0).contains(&top_p) {
            return Err(ServiceError::ValidationError(
                "top_p must be between 0.0 and 1.0".into(),
            ));
        }

        Ok(NormalizedInferenceRequest {
            model_id: canonical,
            prompt: req.prompt,
            system_prompt: req.system_prompt,
            max_tokens,
            temperature,
            top_p,
            stop: req.stop,
        })
    }

    /// Runs a synchronous (non-streaming) inference request, lazily loading the model if needed.
    pub async fn infer(&self, req: InferenceRequest) -> ServiceResult<InferenceResponse> {
        let norm = self.normalize_request(req)?;
        let warnings = self.load_model(&norm.model_id).await?;

        // Guard against system memory dropping below safety reserve while already loaded
        let hw_check = self.hardware.assess_for_model(
            0,
            self.cfg.recommended_ram_mb,
            self.cfg.reserve_system_ram_mb,
        );
        if hw_check.feasibility == MemoryFeasibility::Insufficient {
            return Err(ServiceError::InsufficientMemory {
                message: "system available RAM dropped below safety reserve; aborting inference to protect desktop responsiveness".into(),
                details: Some(json!({
                    "available_ram_mb": hw_check.available_ram_mb,
                    "reserve_system_ram_mb": self.cfg.reserve_system_ram_mb,
                })),
            });
        }

        {
            let mut inner = self.inner.write().await;
            inner.active_requests += 1;
            inner.total_requests += 1;
            inner.last_activity_at = Some(Utc::now());
        }

        let timeout = Duration::from_secs(self.cfg.inference_timeout_secs);
        let result = tokio::time::timeout(timeout, self.backend.infer(&norm)).await;

        {
            let mut inner = self.inner.write().await;
            inner.active_requests = inner.active_requests.saturating_sub(1);
            inner.last_activity_at = Some(Utc::now());
        }

        let mut resp = match result {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                return Err(ServiceError::Timeout(format!(
                    "inference timed out after {}s",
                    self.cfg.inference_timeout_secs
                )))
            }
        };

        resp.warnings = warnings;
        Ok(resp)
    }

    /// Runs a streaming inference request, lazily loading the model if needed.
    pub async fn infer_stream(&self, req: InferenceRequest) -> ServiceResult<(TokenStream, Vec<String>)> {
        let norm = self.normalize_request(req)?;
        let warnings = self.load_model(&norm.model_id).await?;

        {
            let mut inner = self.inner.write().await;
            inner.last_activity_at = Some(Utc::now());
        }

        let stream = self.backend.infer_stream(&norm).await?;
        Ok((stream, warnings))
    }

    /// Background task that automatically unloads the model after `idle_unload_secs` of inactivity.
    pub fn spawn_idle_watcher(self: &Arc<Self>, shutdown: CancellationToken) {
        if self.cfg.idle_unload_secs == 0 {
            return;
        }
        let runtime = Arc::clone(self);
        let interval_secs = runtime.cfg.idle_check_interval_secs.max(1);

        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs));
            loop {
                tokio::select! {
                    _ = shutdown.cancelled() => break,
                    _ = ticker.tick() => {
                        let should_unload = {
                            let inner = runtime.inner.read().await;
                            if inner.state == RuntimeState::Loaded && inner.active_requests == 0 {
                                inner.last_activity_at.map(|last| {
                                    let elapsed = (Utc::now() - last).num_seconds().max(0) as u64;
                                    elapsed >= runtime.cfg.idle_unload_secs
                                }).unwrap_or(false)
                            } else {
                                false
                            }
                        };

                        if should_unload {
                            info!(
                                idle_secs = runtime.cfg.idle_unload_secs,
                                "unloading model due to inactivity"
                            );
                            if let Err(e) = runtime.unload_model().await {
                                warn!(error = %e, "failed to auto-unload idle model");
                            }
                        }
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mock::MockBackend;
    use crate::hardware::HardwareProbe;
    use crate::hardware::HardwareInfo;
    use crate::model::ModelRegistry;
    use tempfile::TempDir;

    struct StaticProbe {
        available_mb: u64,
    }
    impl HardwareProbe for StaticProbe {
        fn snapshot(&self) -> HardwareInfo {
            HardwareInfo {
                arch: "x86_64".into(),
                cpu_brand: "Test".into(),
                physical_cores: 8,
                logical_cores: 16,
                recommended_threads: 7,
                total_ram_mb: 16384,
                available_ram_mb: self.available_mb,
                used_ram_mb: 16384 - self.available_mb,
                total_swap_mb: 0,
                used_swap_mb: 0,
            }
        }
    }

    async fn setup_installed_model(dir: &std::path::Path) {
        let model_dir = dir.join("max-1-small").join("1.0.0");
        tokio::fs::create_dir_all(&model_dir).await.unwrap();
        let file_path = model_dir.join("max-1-small-1.0.0-q4_k_m.gguf");
        tokio::fs::write(&file_path, b"GGUFtestweights").await.unwrap();

        let manifest = serde_json::json!({
            "model_id": "max-1-small",
            "version": "1.0.0",
            "filename": "max-1-small-1.0.0-q4_k_m.gguf",
            "sha256": "abc",
            "size_bytes": 15,
            "installed_at": Utc::now(),
            "source_url": "http://localhost/test"
        });
        tokio::fs::write(
            dir.join("max-1-small").join("manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn lazy_loads_on_inference_and_unloads_on_idle() {
        let tmp = TempDir::new().unwrap();
        setup_installed_model(tmp.path()).await;

        let models = Arc::new(ModelManager::new(
            tmp.path().to_path_buf(),
            ModelRegistry::default(),
        ));
        let hw = HardwareMonitor::new(Arc::new(StaticProbe { available_mb: 8192 }));
        let backend = Arc::new(MockBackend::default());
        let mut cfg = RuntimeSection::default();
        cfg.idle_unload_secs = 1;
        cfg.idle_check_interval_secs = 1;

        let runtime = Arc::new(RuntimeManager::new(cfg, models, hw, backend.clone()));
        assert!(!backend.is_loaded());

        let resp = runtime
            .infer(InferenceRequest {
                model_id: None,
                prompt: "Hello ducklingOS".into(),
                system_prompt: None,
                max_tokens: Some(32),
                temperature: None,
                top_p: None,
                stop: vec![],
            })
            .await
            .unwrap();

        assert!(resp.text.contains("Hello ducklingOS"));
        assert!(backend.is_loaded());

        // Start idle watcher and wait for auto-unload
        let cancel = CancellationToken::new();
        runtime.spawn_idle_watcher(cancel.clone());
        tokio::time::sleep(Duration::from_millis(1600)).await;
        assert!(!backend.is_loaded());
        cancel.cancel();
    }

    #[tokio::test]
    async fn blocks_load_when_ram_insufficient() {
        let tmp = TempDir::new().unwrap();
        setup_installed_model(tmp.path()).await;

        let models = Arc::new(ModelManager::new(
            tmp.path().to_path_buf(),
            ModelRegistry::default(),
        ));
        let hw = HardwareMonitor::new(Arc::new(StaticProbe { available_mb: 1500 }));
        let backend = Arc::new(MockBackend::default());

        let runtime = Arc::new(RuntimeManager::new(
            RuntimeSection::default(),
            models,
            hw,
            backend.clone(),
        ));

        let err = runtime.load_model("max-1-small").await.unwrap_err();
        assert!(matches!(err, ServiceError::InsufficientMemory { .. }));
        assert!(!backend.is_loaded());
    }
}
