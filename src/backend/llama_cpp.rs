use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use async_stream::try_stream;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::json;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::{info, warn};

use crate::backend::{
    BoxFuture, InferenceBackend, InferenceChunk, InferenceResponse, NormalizedInferenceRequest,
    TokenStream,
};
use crate::config::BackendSection;
use crate::error::{ServiceError, ServiceResult};
use crate::model::ModelDescriptor;

/// Local llama.cpp (`llama-server`) process-managed backend.
pub struct LlamaCppBackend {
    cfg: BackendSection,
    http: reqwest::Client,
    child: Mutex<Option<Child>>,
}

impl LlamaCppBackend {
    pub fn new(cfg: BackendSection) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            cfg,
            http,
            child: Mutex::new(None),
        }
    }

    fn base_url(&self) -> String {
        format!(
            "http://{}:{}",
            self.cfg.llama_cpp_host, self.cfg.llama_cpp_port
        )
    }

    async fn kill_child_locked(guard: &mut Option<Child>) {
        if let Some(mut child) = guard.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
}

impl InferenceBackend for LlamaCppBackend {
    fn name(&self) -> &'static str {
        "llama.cpp"
    }

    fn load_model<'a>(
        &'a self,
        model: &'a ModelDescriptor,
        model_path: &'a Path,
        threads: u32,
    ) -> BoxFuture<'a, ServiceResult<()>> {
        Box::pin(async move {
            let mut guard = self.child.lock().await;
            Self::kill_child_locked(&mut guard).await;

            let effective_threads = if self.cfg.llama_cpp_threads > 0 {
                self.cfg.llama_cpp_threads
            } else {
                threads.max(1)
            };

            let mut cmd = Command::new(&self.cfg.llama_cpp_bin);
            cmd.arg("--model")
                .arg(model_path)
                .arg("--host")
                .arg(&self.cfg.llama_cpp_host)
                .arg("--port")
                .arg(self.cfg.llama_cpp_port.to_string())
                .arg("--ctx-size")
                .arg(self.cfg.llama_cpp_ctx_size.to_string())
                .arg("--threads")
                .arg(effective_threads.to_string())
                .arg("--n-gpu-layers")
                .arg(self.cfg.llama_cpp_gpu_layers.to_string())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true);

            let child = cmd.spawn().map_err(|e| {
                ServiceError::BackendUnavailable(format!(
                    "failed to launch '{}' for model {}: {e}",
                    self.cfg.llama_cpp_bin, model.id
                ))
            })?;

            *guard = Some(child);
            drop(guard);

            let deadline =
                Instant::now() + Duration::from_secs(self.cfg.llama_cpp_startup_timeout_secs);
            let health_url = format!("{}/health", self.base_url());

            while Instant::now() < deadline {
                if let Ok(resp) = self.http.get(&health_url).send().await {
                    if resp.status().is_success() {
                        info!(model = %model.id, threads = effective_threads, "llama.cpp backend ready");
                        return Ok(());
                    }
                }
                // Check if child exited prematurely
                let mut guard = self.child.lock().await;
                if let Some(child) = guard.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        *guard = None;
                        return Err(ServiceError::BackendError(format!(
                            "llama-server exited prematurely with status {status}"
                        )));
                    }
                }
                drop(guard);
                tokio::time::sleep(Duration::from_millis(200)).await;
            }

            let mut guard = self.child.lock().await;
            Self::kill_child_locked(&mut guard).await;
            Err(ServiceError::Timeout(
                "llama-server did not become healthy before timeout".into(),
            ))
        })
    }

    fn unload_model(&self) -> BoxFuture<'_, ServiceResult<()>> {
        Box::pin(async move {
            let mut guard = self.child.lock().await;
            if guard.is_some() {
                Self::kill_child_locked(&mut guard).await;
                info!("llama.cpp backend process stopped");
            }
            Ok(())
        })
    }

    fn is_healthy(&self) -> BoxFuture<'_, bool> {
        Box::pin(async move {
            let health_url = format!("{}/health", self.base_url());
            self.http
                .get(&health_url)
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
            let mut messages = Vec::new();
            if let Some(sys) = &req.system_prompt {
                messages.push(json!({ "role": "system", "content": sys }));
            }
            messages.push(json!({ "role": "user", "content": req.prompt }));

            let body = json!({
                "messages": messages,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "top_p": req.top_p,
                "stop": req.stop,
                "stream": false
            });

            let url = format!("{}/v1/chat/completions", self.base_url());
            let resp = self
                .http
                .post(&url)
                .json(&body)
                .send()
                .await
                .map_err(|e| ServiceError::BackendError(format!("llama-server request failed: {e}")))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let txt = resp.text().await.unwrap_or_default();
                return Err(ServiceError::BackendError(format!(
                    "llama-server returned {status}: {txt}"
                )));
            }

            #[derive(Deserialize)]
            struct ChatResp {
                choices: Vec<Choice>,
                usage: Option<Usage>,
            }
            #[derive(Deserialize)]
            struct Choice {
                message: Msg,
                finish_reason: Option<String>,
            }
            #[derive(Deserialize)]
            struct Msg {
                content: String,
            }
            #[derive(Deserialize)]
            struct Usage {
                completion_tokens: Option<u32>,
            }

            let parsed: ChatResp = resp.json().await.map_err(|e| {
                ServiceError::BackendError(format!("invalid llama-server JSON response: {e}"))
            })?;

            let choice = parsed.choices.into_iter().next().ok_or_else(|| {
                ServiceError::InferenceError("llama-server returned no choices".into())
            })?;

            Ok(InferenceResponse {
                model_id: req.model_id.clone(),
                text: choice.message.content,
                tokens_generated: parsed.usage.and_then(|u| u.completion_tokens).unwrap_or(0),
                finish_reason: choice.finish_reason.unwrap_or_else(|| "stop".into()),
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
            let mut messages = Vec::new();
            if let Some(sys) = &req.system_prompt {
                messages.push(json!({ "role": "system", "content": sys }));
            }
            messages.push(json!({ "role": "user", "content": req.prompt }));

            let body = json!({
                "messages": messages,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "top_p": req.top_p,
                "stop": req.stop,
                "stream": true
            });

            let url = format!("{}/v1/chat/completions", self.base_url());
            let resp = self
                .http
                .post(&url)
                .json(&body)
                .send()
                .await
                .map_err(|e| ServiceError::BackendError(format!("llama-server stream failed: {e}")))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let txt = resp.text().await.unwrap_or_default();
                return Err(ServiceError::BackendError(format!(
                    "llama-server returned {status}: {txt}"
                )));
            }

            let mut byte_stream = resp.bytes_stream();
            let stream = try_stream! {
                let mut buffer = String::new();
                while let Some(item) = byte_stream.next().await {
                    let bytes = item.map_err(|e| ServiceError::BackendError(format!("stream read error: {e}")))?;
                    buffer.push_str(&String::from_utf8_lossy(&bytes));

                    while let Some(pos) = buffer.find('\n') {
                        let line = buffer[..pos].trim().to_string();
                        buffer.drain(..=pos);

                        if line.is_empty() || !line.starts_with("data:") {
                            continue;
                        }
                        let data = line.trim_start_matches("data:").trim();
                        if data == "[DONE]" {
                            yield InferenceChunk {
                                token: String::new(),
                                done: true,
                                finish_reason: Some("stop".into()),
                            };
                            return;
                        }
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(data) {
                            let token = val["choices"][0]["delta"]["content"]
                                .as_str()
                                .unwrap_or("")
                                .to_string();
                            let finish_reason = val["choices"][0]["finish_reason"]
                                .as_str()
                                .map(|s| s.to_string());
                            if !token.is_empty() || finish_reason.is_some() {
                                yield InferenceChunk {
                                    token,
                                    done: finish_reason.is_some(),
                                    finish_reason,
                                };
                            }
                        } else {
                            warn!("ignoring malformed SSE line from llama-server");
                        }
                    }
                }
            };

            Ok(Box::pin(stream) as TokenStream)
        })
    }
}
