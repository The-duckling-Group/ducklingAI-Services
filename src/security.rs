use std::fs;
use std::path::Path;

use axum::http::HeaderMap;
use rand::RngCore;
use subtle::ConstantTimeEq;

use crate::config::SecuritySection;
use crate::error::{ServiceError, ServiceResult};

/// Handles local application authorization, bearer token management, and input validation.
#[derive(Debug, Clone)]
pub struct AuthManager {
    token: String,
    require_token: bool,
    allowed_clients: Vec<String>,
    enforce_client_allowlist: bool,
    require_explicit_sensitive_auth: bool,
}

impl AuthManager {
    /// Initializes the AuthManager by loading an existing token or generating a new one.
    pub fn initialize(cfg: &SecuritySection) -> ServiceResult<Self> {
        let token = if cfg.require_auth_token {
            load_or_create_token(&cfg.auth_token_path)?
        } else {
            String::new()
        };

        Ok(Self {
            token,
            require_token: cfg.require_auth_token,
            allowed_clients: cfg.allowed_clients.clone(),
            enforce_client_allowlist: cfg.enforce_client_allowlist,
            require_explicit_sensitive_auth: cfg.require_explicit_auth_for_sensitive_ops,
        })
    }

    /// Creates an AuthManager directly from an in-memory token (useful for tests).
    pub fn with_token(token: impl Into<String>, cfg: &SecuritySection) -> Self {
        Self {
            token: token.into(),
            require_token: cfg.require_auth_token,
            allowed_clients: cfg.allowed_clients.clone(),
            enforce_client_allowlist: cfg.enforce_client_allowlist,
            require_explicit_sensitive_auth: cfg.require_explicit_auth_for_sensitive_ops,
        }
    }

    #[allow(dead_code)]
    pub fn token(&self) -> &str {
        &self.token
    }

    /// Verifies that the caller is an authorized local application.
    pub fn authorize_request(&self, headers: &HeaderMap) -> ServiceResult<String> {
        if self.require_token {
            let auth_header = headers
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| ServiceError::Unauthorized("missing Authorization header".into()))?;

            let provided = auth_header.strip_prefix("Bearer ").ok_or_else(|| {
                ServiceError::Unauthorized("Authorization header must use Bearer scheme".into())
            })?;

            if !constant_time_eq(provided.as_bytes(), self.token.as_bytes()) {
                return Err(ServiceError::Unauthorized("invalid bearer token".into()));
            }
        }

        let client_id = headers
            .get("x-duckling-client")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();

        if self.enforce_client_allowlist {
            if client_id.is_empty() {
                return Err(ServiceError::ClientNotAllowed(
                    "missing X-Duckling-Client header".into(),
                ));
            }
            if !self.allowed_clients.iter().any(|c| c == &client_id) {
                return Err(ServiceError::ClientNotAllowed(format!(
                    "client '{client_id}' is not in the local allowlist"
                )));
            }
        }

        Ok(if client_id.is_empty() {
            "anonymous-local".to_string()
        } else {
            client_id
        })
    }

    /// Enforces explicit authorization for sensitive system operations
    /// (e.g., model install, removal, loading, unloading).
    pub fn authorize_sensitive_op(&self, headers: &HeaderMap, op_name: &str) -> ServiceResult<String> {
        let client = self.authorize_request(headers)?;

        if self.require_explicit_sensitive_auth {
            let confirmed = headers
                .get("x-duckling-confirm")
                .and_then(|v| v.to_str().ok())
                .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
                .unwrap_or(false);

            if !confirmed {
                return Err(ServiceError::SensitiveOpConfirmationRequired(format!(
                    "operation '{op_name}' requires header 'X-Duckling-Confirm: true'"
                )));
            }
        }

        Ok(client)
    }
}

/// Validates a model identifier against path traversal and illegal characters.
pub fn validate_model_id(id: &str) -> ServiceResult<()> {
    if id.is_empty() || id.len() > 64 {
        return Err(ServiceError::ValidationError(
            "model id must be between 1 and 64 characters".into(),
        ));
    }
    if id.contains("..") || id.contains('/') || id.contains('\\') {
        return Err(ServiceError::ValidationError(
            "model id contains forbidden path characters".into(),
        ));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    {
        return Err(ServiceError::ValidationError(
            "model id must contain only ASCII alphanumeric, '-', '_', or '.' characters".into(),
        ));
    }
    Ok(())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.ct_eq(b).into()
}

fn load_or_create_token(path: &Path) -> ServiceResult<String> {
    if path.exists() {
        let content = fs::read_to_string(path).map_err(|e| {
            ServiceError::Internal(format!("failed to read auth token at {}: {e}", path.display()))
        })?;
        let trimmed = content.trim().to_string();
        if trimmed.len() >= 32 {
            return Ok(trimmed);
        }
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            ServiceError::Internal(format!(
                "failed to create token directory {}: {e}",
                parent.display()
            ))
        })?;
    }

    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    let token = hex::encode(bytes);

    fs::write(path, format!("{token}\n")).map_err(|e| {
        ServiceError::Internal(format!(
            "failed to write auth token at {}: {e}",
            path.display()
        ))
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o640);
        let _ = fs::set_permissions(path, perms);
    }

    Ok(token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn validates_bearer_token_and_client_allowlist() {
        let cfg = SecuritySection::default();
        let auth = AuthManager::with_token("secret-token-1234567890abcdef1234567890", &cfg);

        let mut headers = HeaderMap::new();
        assert!(auth.authorize_request(&headers).is_err());

        headers.insert(
            axum::http::header::AUTHORIZATION,
            HeaderValue::from_static("Bearer secret-token-1234567890abcdef1234567890"),
        );
        // Missing X-Duckling-Client
        assert!(matches!(
            auth.authorize_request(&headers),
            Err(ServiceError::ClientNotAllowed(_))
        ));

        headers.insert("x-duckling-client", HeaderValue::from_static("unknown-app"));
        assert!(matches!(
            auth.authorize_request(&headers),
            Err(ServiceError::ClientNotAllowed(_))
        ));

        headers.insert(
            "x-duckling-client",
            HeaderValue::from_static("ducklingai-bar"),
        );
        assert_eq!(auth.authorize_request(&headers).unwrap(), "ducklingai-bar");

        // Sensitive op requires X-Duckling-Confirm: true
        assert!(matches!(
            auth.authorize_sensitive_op(&headers, "install"),
            Err(ServiceError::SensitiveOpConfirmationRequired(_))
        ));

        headers.insert("x-duckling-confirm", HeaderValue::from_static("true"));
        assert_eq!(
            auth.authorize_sensitive_op(&headers, "install").unwrap(),
            "ducklingai-bar"
        );
    }

    #[test]
    fn model_id_validation_blocks_traversal() {
        assert!(validate_model_id("max-1-small").is_ok());
        assert!(validate_model_id("Max-1-Small").is_ok());
        assert!(validate_model_id("../etc/passwd").is_err());
        assert!(validate_model_id("foo/bar").is_err());
        assert!(validate_model_id("").is_err());
    }
}
