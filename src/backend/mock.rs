use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use async_stream::try_stream;

use crate::backend::{
    BoxFuture, InferenceBackend, InferenceChunk, InferenceResponse, NormalizedInferenceRequest,
    TokenStream,
};
use crate::error::{ServiceError, ServiceResult};
use crate::model::ModelDescriptor;

/// Deterministic local mock backend for unit and integration testing.
#[derive(Debug, Default)]
pub struct MockBackend {
    loaded: AtomicBool,
}

impl MockBackend {
    pub fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::SeqCst)
    }
}

impl InferenceBackend for MockBackend {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn load_model<'a>(
        &'a self,
        _model: &'a ModelDescriptor,
        model_path: &'a Path,
        _threads: u32,
    ) -> BoxFuture<'a, ServiceResult<()>> {
        Box::pin(async move {
            if !model_path.exists() {
                return Err(ServiceError::ModelNotInstalled(
                    model_path.display().to_string(),
                ));
            }
            self.loaded.store(true, Ordering::SeqCst);
            Ok(())
        })
    }

    fn unload_model(&self) -> BoxFuture<'_, ServiceResult<()>> {
        Box::pin(async move {
            self.loaded.store(false, Ordering::SeqCst);
            Ok(())
        })
    }

    fn is_healthy(&self) -> BoxFuture<'_, bool> {
        Box::pin(async move { self.loaded.load(Ordering::SeqCst) })
    }

    fn infer<'a>(
        &'a self,
        req: &'a NormalizedInferenceRequest,
    ) -> BoxFuture<'a, ServiceResult<InferenceResponse>> {
        Box::pin(async move {
            let started = Instant::now();
            let reply = format!("[{}] {}", req.model_id, req.prompt);
            Ok(InferenceResponse {
                model_id: req.model_id.clone(),
                text: reply,
                tokens_generated: 4,
                finish_reason: "stop".to_string(),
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
            let words: Vec<String> = format!("[{}] {}", req.model_id, req.prompt)
                .split_whitespace()
                .map(|w| format!("{w} "))
                .collect();
            let stream = try_stream! {
                for w in words {
                    yield InferenceChunk {
                        token: w,
                        done: false,
                        finish_reason: None,
                    };
                }
                yield InferenceChunk {
                    token: String::new(),
                    done: true,
                    finish_reason: Some("stop".to_string()),
                };
            };
            Ok(Box::pin(stream) as TokenStream)
        })
    }
}
