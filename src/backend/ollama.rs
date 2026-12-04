use std::path::Path;
use std::time::{Duration, Instant};

use async_stream::try_stream;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::RwLock;

use crate::backend::{
    BoxFuture, InferenceBackend, InferenceChunk, InferenceResponse, NormalizedInferenceRequest,
    TokenStream,
};
use crate::config::BackendSection;
use crate::error::{ServiceError, ServiceResult};
use crate::model::ModelDescriptor;

/// Optional adapter for a strictly-local Ollama instance (`127.0.0.1`).
pub struct OllamaBackend {
    cfg: BackendSection,
    http: reqwest::Client,
    active_model: RwLock<Option<String>>,
}

impl OllamaBackend {
    pub fn new(cfg: BackendSection) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            cfg,
            http,
            active_model: RwLock::new(None),
        }
    }

    fn base_url(&self) -> &str {
        self.cfg.ollama_url.trim_end_matches('/')
    }
}

impl InferenceBackend for OllamaBackend {
    fn name(&self) -> &'static str {
        "ollama"
    }

    fn load_model<'a>(
        &'a self,
        model: &'a ModelDescriptor,
        _model_path: &'a Path,
        _threads: u32,
    ) -> BoxFuture<'a, ServiceResult<()>> {
        Box::pin(async move {
            let url = format!("{}/api/generate", self.base_url());
            let resp = self
                .http
                .post(&url)
                .json(&json!({ "model": model.id, "keep_alive": "10m" }))
                .send()
                .await
                .map_err(|e| {
                    ServiceError::BackendUnavailable(format!("local Ollama unreachable: {e}"))
                })?;

            if !resp.status().is_success() {
                return Err(ServiceError::BackendError(format!(
                    "Ollama failed to load model {}: HTTP {}",
                    model.id,
                    resp.status()
                )));
            }
            *self.active_model.write().await = Some(model.id.clone());
            Ok(())
        })
    }

    fn unload_model(&self) -> BoxFuture<'_, ServiceResult<()>> {
        Box::pin(async move {
            let model_opt = self.active_model.write().await.take();
            if let Some(model_id) = model_opt {
                let url = format!("{}/api/generate", self.base_url());
                let _ = self
                    .http
                    .post(&url)
                    .json(&json!({ "model": model_id, "keep_alive": 0 }))
                    .send()
                    .await;
            }
            Ok(())
        })
    }

    fn is_healthy(&self) -> BoxFuture<'_, bool> {
        Box::pin(async move {
            let url = format!("{}/api/tags", self.base_url());
            self.http
                .get(&url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false)
        })
    }

    fn infer<'a>(
        &'a self,
        req: &'a NormalizedInferenceRequest,
    ) -> BoxFuture<'a, ServiceResult<InferenceResponse>> {
        Box::pin(async move {
            let started = Instant::now();
            let url = format!("{}/api/generate", self.base_url());
            let resp = self
                .http
                .post(&url)
                .json(&json!({
                    "model": req.model_id,
                    "prompt": req.prompt,
                    "system": req.system_prompt,
                    "stream": false,
                    "options": {
                        "num_predict": req.max_tokens,
                        "temperature": req.temperature,
                        "top_p": req.top_p,
                        "stop": req.stop,
                    }
                }))
                .send()
                .await
                .map_err(|e| ServiceError::BackendError(format!("Ollama request failed: {e}")))?;

            if !resp.status().is_success() {
                return Err(ServiceError::BackendError(format!(
                    "Ollama returned HTTP {}",
                    resp.status()
                )));
            }

            #[derive(Deserialize)]
            struct OllamaResp {
                response: String,
                eval_count: Option<u32>,
                done_reason: Option<String>,
            }
            let parsed: OllamaResp = resp.json().await.map_err(|e| {
                ServiceError::BackendError(format!("invalid Ollama response: {e}"))
            })?;

            Ok(InferenceResponse {
                model_id: req.model_id.clone(),
                text: parsed.response,
                tokens_generated: parsed.eval_count.unwrap_or(0),
                finish_reason: parsed.done_reason.unwrap_or_else(|| "stop".into()),
                duration_ms: started.elapsed().as_millis() as u64,
                warnings: Vec::new(),
            })
        })
    }

    fn infer_stream<'a>(
        &'a self,
        req: &'a NormalizedInferenceRequest,
    ) -> BoxFuture<'a, ServiceResult<TokenStream>> {
        Box::pin(async move {
            let url = format!("{}/api/generate", self.base_url());
            let resp = self
                .http
                .post(&url)
                .json(&json!({
                    "model": req.model_id,
                    "prompt": req.prompt,
                    "system": req.system_prompt,
                    "stream": true,
                    "options": {
                        "num_predict": req.max_tokens,
                        "temperature": req.temperature,
                        "top_p": req.top_p,
                        "stop": req.stop,
                    }
                }))
                .send()
                .await
                .map_err(|e| ServiceError::BackendError(format!("Ollama stream failed: {e}")))?;

            if !resp.status().is_success() {
                return Err(ServiceError::BackendError(format!(
                    "Ollama returned HTTP {}",
                    resp.status()
                )));
            }

            let mut byte_stream = resp.bytes_stream();
            let stream = try_stream! {
                let mut buffer = String::new();
                while let Some(item) = byte_stream.next().await {
                    let bytes = item.map_err(|e| ServiceError::BackendError(format!("stream error: {e}")))?;
                    buffer.push_str(&String::from_utf8_lossy(&bytes));
                    while let Some(pos) = buffer.find('\n') {
                        let line = buffer[..pos].trim().to_string();
                        buffer.drain(..=pos);
                        if line.is_empty() {
                            continue;
                        }
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                            let token = val["response"].as_str().unwrap_or("").to_string();
                            let done = val["done"].as_bool().unwrap_or(false);
                            yield InferenceChunk {
                                token,
                                done,
                                finish_reason: if done { Some("stop".into()) } else { None },
                            };
                            if done {
                                return;
                            }
                        }
                    }
                }
            };

            Ok(Box::pin(stream) as TokenStream)
        })
    }
}
