pub mod llama_cpp;
pub mod mock;
pub mod ollama;

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;

use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::config::{BackendKind, BackendSection};
use crate::error::ServiceResult;
use crate::model::ModelDescriptor;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
pub type TokenStream = Pin<Box<dyn Stream<Item = ServiceResult<InferenceChunk>> + Send>>;

#[derive(Debug, Clone, Deserialize)]
pub struct InferenceRequest {
    pub model_id: Option<String>,
    pub prompt: String,
    pub system_prompt: Option<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stop: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct NormalizedInferenceRequest {
    pub model_id: String,
    pub prompt: String,
    pub system_prompt: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub stop: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InferenceResponse {
    pub model_id: String,
    pub text: String,
    pub tokens_generated: u32,
    pub finish_reason: String,
    pub duration_ms: u64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InferenceChunk {
    pub token: String,
    pub done: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// Abstract local inference backend trait so llama.cpp, Ollama, or future engines
/// can be swapped without changing the runtime or API layers.
pub trait InferenceBackend: Send + Sync {
    fn name(&self) -> &'static str;

    fn load_model<'a>(
        &'a self,
        model: &'a ModelDescriptor,
        model_path: &'a Path,
        threads: u32,
    ) -> BoxFuture<'a, ServiceResult<()>>;

    fn unload_model(&self) -> BoxFuture<'_, ServiceResult<()>>;

    fn is_healthy(&self) -> BoxFuture<'_, bool>;

    fn infer<'a>(
        &'a self,
        req: &'a NormalizedInferenceRequest,
    ) -> BoxFuture<'a, ServiceResult<InferenceResponse>>;

    fn infer_stream<'a>(
        &'a self,
        req: &'a NormalizedInferenceRequest,
    ) -> BoxFuture<'a, ServiceResult<TokenStream>>;
}

pub fn build_backend(cfg: &BackendSection) -> Arc<dyn InferenceBackend> {
    match cfg.kind {
        BackendKind::LlamaCpp => Arc::new(llama_cpp::LlamaCppBackend::new(cfg.clone())),
        BackendKind::Ollama => Arc::new(ollama::OllamaBackend::new(cfg.clone())),
        BackendKind::Mock => Arc::new(mock::MockBackend::default()),
    }
}
