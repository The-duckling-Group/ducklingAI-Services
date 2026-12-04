use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;
use serde_json::Value;
use thiserror::Error;

/// Structured API error payload returned by all endpoints on failure.
#[derive(Debug, Clone, Serialize)]
pub struct ApiErrorBody {
    pub ok: bool,
    pub error: ApiErrorDetail,
}

#[derive(Debug, Clone, Serialize)]
pub struct ApiErrorDetail {
    pub code: &'static str,
    pub message: String,
    pub retryable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

/// Unified service error type with stable machine-readable error codes.
#[derive(Debug, Error)]
#[allow(dead_code)]
pub enum ServiceError {
    #[error("unauthorized: {0}")]
    Unauthorized(String),

    #[error("forbidden: {0}")]
    Forbidden(String),

    #[error("client application not authorized: {0}")]
    ClientNotAllowed(String),

    #[error("explicit authorization required for sensitive operation: {0}")]
    SensitiveOpConfirmationRequired(String),

    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error("validation error: {0}")]
    ValidationError(String),

    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error("model is not installed: {0}")]
    ModelNotInstalled(String),

    #[error("model is already installed: {0}")]
    ModelAlreadyInstalled(String),

    #[error("model installation is corrupted: {0}")]
    ModelCorrupted(String),

    #[error("model installation is incomplete: {0}")]
    ModelIncomplete(String),

    #[error("download already in progress for model: {0}")]
    DownloadInProgress(String),

    #[error("no active download for model: {0}")]
    DownloadNotActive(String),

    #[error("download cancelled: {0}")]
    DownloadCancelled(String),

    #[error("download failed: {0}")]
    DownloadFailed(String),

    #[error("checksum verification failed: {0}")]
    ChecksumMismatch(String),

    #[error("model is not loaded: {0}")]
    ModelNotLoaded(String),

    #[error("model is currently loading")]
    ModelLoading,

    #[error("insufficient memory: {message}")]
    InsufficientMemory {
        message: String,
        details: Option<Value>,
    },

    #[error("hardware unsupported: {0}")]
    HardwareUnsupported(String),

    #[error("inference backend unavailable: {0}")]
    BackendUnavailable(String),

    #[error("inference backend error: {0}")]
    BackendError(String),

    #[error("inference error: {0}")]
    InferenceError(String),

    #[error("operation timed out: {0}")]
    Timeout(String),

    #[error("internal service error: {0}")]
    Internal(String),
}

impl ServiceError {
    pub fn error_code(&self) -> &'static str {
        match self {
            Self::Unauthorized(_) => "UNAUTHORIZED",
            Self::Forbidden(_) => "FORBIDDEN",
            Self::ClientNotAllowed(_) => "CLIENT_NOT_ALLOWED",
            Self::SensitiveOpConfirmationRequired(_) => "SENSITIVE_OP_CONFIRMATION_REQUIRED",
            Self::InvalidRequest(_) => "INVALID_REQUEST",
            Self::ValidationError(_) => "VALIDATION_ERROR",
            Self::ModelNotFound(_) => "MODEL_NOT_FOUND",
            Self::ModelNotInstalled(_) => "MODEL_NOT_INSTALLED",
            Self::ModelAlreadyInstalled(_) => "MODEL_ALREADY_INSTALLED",
            Self::ModelCorrupted(_) => "MODEL_CORRUPTED",
            Self::ModelIncomplete(_) => "MODEL_INCOMPLETE",
            Self::DownloadInProgress(_) => "DOWNLOAD_IN_PROGRESS",
            Self::DownloadNotActive(_) => "DOWNLOAD_NOT_ACTIVE",
            Self::DownloadCancelled(_) => "DOWNLOAD_CANCELLED",
            Self::DownloadFailed(_) => "DOWNLOAD_FAILED",
            Self::ChecksumMismatch(_) => "CHECKSUM_MISMATCH",
            Self::ModelNotLoaded(_) => "MODEL_NOT_LOADED",
            Self::ModelLoading => "MODEL_LOADING",
            Self::InsufficientMemory { .. } => "INSUFFICIENT_MEMORY",
            Self::HardwareUnsupported(_) => "HARDWARE_UNSUPPORTED",
            Self::BackendUnavailable(_) => "BACKEND_UNAVAILABLE",
            Self::BackendError(_) => "BACKEND_ERROR",
            Self::InferenceError(_) => "INFERENCE_ERROR",
            Self::Timeout(_) => "TIMEOUT",
            Self::Internal(_) => "INTERNAL_ERROR",
        }
    }

    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::Unauthorized(_) => StatusCode::UNAUTHORIZED,
            Self::Forbidden(_)
            | Self::ClientNotAllowed(_)
            | Self::SensitiveOpConfirmationRequired(_) => StatusCode::FORBIDDEN,
            Self::InvalidRequest(_) | Self::ValidationError(_) => StatusCode::BAD_REQUEST,
            Self::ModelNotFound(_) => StatusCode::NOT_FOUND,
            Self::ModelNotInstalled(_)
            | Self::ModelNotLoaded(_)
            | Self::DownloadNotActive(_) => StatusCode::CONFLICT,
            Self::ModelAlreadyInstalled(_)
            | Self::DownloadInProgress(_)
            | Self::ModelLoading => StatusCode::CONFLICT,
            Self::ModelCorrupted(_)
            | Self::ModelIncomplete(_)
            | Self::ChecksumMismatch(_) => StatusCode::UNPROCESSABLE_ENTITY,
            Self::DownloadCancelled(_) => StatusCode::CONFLICT,
            Self::DownloadFailed(_) => StatusCode::BAD_GATEWAY,
            Self::InsufficientMemory { .. } | Self::HardwareUnsupported(_) => {
                StatusCode::INSUFFICIENT_STORAGE
            }
            Self::BackendUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::BackendError(_) | Self::InferenceError(_) => StatusCode::BAD_GATEWAY,
            Self::Timeout(_) => StatusCode::GATEWAY_TIMEOUT,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn retryable(&self) -> bool {
        matches!(
            self,
            Self::ModelLoading
                | Self::DownloadFailed(_)
                | Self::BackendUnavailable(_)
                | Self::Timeout(_)
        )
    }

    pub fn details(&self) -> Option<Value> {
        match self {
            Self::InsufficientMemory { details, .. } => details.clone(),
            _ => None,
        }
    }

    pub fn to_api_body(&self) -> ApiErrorBody {
        ApiErrorBody {
            ok: false,
            error: ApiErrorDetail {
                code: self.error_code(),
                message: self.to_string(),
                retryable: self.retryable(),
                details: self.details(),
            },
        }
    }
}

impl IntoResponse for ServiceError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let body = self.to_api_body();
        (status, Json(body)).into_response()
    }
}

pub type ServiceResult<T> = Result<T, ServiceError>;
