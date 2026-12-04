use std::fs;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    ReadFailed {
        path: PathBuf,
        source: std::io::Error,
    },

    #[error("failed to parse config file {path}: {source}")]
    ParseFailed {
        path: PathBuf,
        source: toml::de::Error,
    },

    #[error("public network binding is forbidden for security: {0}")]
    PublicBindForbidden(String),

    #[error("remote inference backend URL is forbidden (local inference only): {0}")]
    RemoteBackendForbidden(String),

    #[error("invalid configuration value: {0}")]
    InvalidValue(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    LlamaCpp,
    Ollama,
    Mock,
}

impl Default for BackendKind {
    fn default() -> Self {
        Self::LlamaCpp
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServiceSection {
    pub data_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub models_dir: PathBuf,
    pub log_level: String,
}

impl Default for ServiceSection {
    fn default() -> Self {
        let data_dir = default_data_dir();
        let runtime_dir = default_runtime_dir();
        let models_dir = data_dir.join("models");
        Self {
            data_dir,
            runtime_dir,
            models_dir,
            log_level: "info".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IpcSection {
    pub unix_socket_enabled: bool,
    pub unix_socket_path: PathBuf,
    pub unix_socket_mode: u32,
    pub http_enabled: bool,
    pub http_bind: String,
    pub max_request_body_bytes: usize,
}

impl Default for IpcSection {
    fn default() -> Self {
        let runtime_dir = default_runtime_dir();
        Self {
            unix_socket_enabled: cfg!(unix),
            unix_socket_path: runtime_dir.join("ducklingai.sock"),
            unix_socket_mode: 0o660,
            http_enabled: !cfg!(unix),
            http_bind: "127.0.0.1:41937".to_string(),
            max_request_body_bytes: 1_048_576,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SecuritySection {
    pub require_auth_token: bool,
    pub auth_token_path: PathBuf,
    pub allowed_clients: Vec<String>,
    pub enforce_client_allowlist: bool,
    pub require_explicit_auth_for_sensitive_ops: bool,
}

impl Default for SecuritySection {
    fn default() -> Self {
        let runtime_dir = default_runtime_dir();
        Self {
            require_auth_token: true,
            auth_token_path: runtime_dir.join("auth.token"),
            allowed_clients: vec![
                "ducklingai-bar".to_string(),
                "ducklingos-settings".to_string(),
                "ducklingai-cli".to_string(),
            ],
            enforce_client_allowlist: true,
            require_explicit_auth_for_sensitive_ops: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeSection {
    pub idle_unload_secs: u64,
    pub idle_check_interval_secs: u64,
    pub min_available_ram_mb: u64,
    pub recommended_ram_mb: u64,
    pub reserve_system_ram_mb: u64,
    pub max_prompt_chars: usize,
    pub max_tokens_limit: u32,
    pub default_max_tokens: u32,
    pub inference_timeout_secs: u64,
}

impl Default for RuntimeSection {
    fn default() -> Self {
        Self {
            idle_unload_secs: 300,
            idle_check_interval_secs: 15,
            min_available_ram_mb: 3200,
            recommended_ram_mb: 6144,
            reserve_system_ram_mb: 1024,
            max_prompt_chars: 32_768,
            max_tokens_limit: 4096,
            default_max_tokens: 512,
            inference_timeout_secs: 120,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BackendSection {
    pub kind: BackendKind,
    pub llama_cpp_bin: String,
    pub llama_cpp_host: String,
    pub llama_cpp_port: u16,
    pub llama_cpp_ctx_size: u32,
    pub llama_cpp_threads: u32,
    pub llama_cpp_gpu_layers: u32,
    pub llama_cpp_startup_timeout_secs: u64,
    pub ollama_url: String,
}

impl Default for BackendSection {
    fn default() -> Self {
        Self {
            kind: BackendKind::LlamaCpp,
            llama_cpp_bin: "llama-server".to_string(),
            llama_cpp_host: "127.0.0.1".to_string(),
            llama_cpp_port: 41938,
            llama_cpp_ctx_size: 4096,
            llama_cpp_threads: 0,
            llama_cpp_gpu_layers: 0,
            llama_cpp_startup_timeout_secs: 45,
            ollama_url: "http://127.0.0.1:11434".to_string(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ServiceConfig {
    pub service: ServiceSection,
    pub ipc: IpcSection,
    pub security: SecuritySection,
    pub runtime: RuntimeSection,
    pub backend: BackendSection,
}

impl ServiceConfig {
    pub fn load_from_path(path: &Path) -> Result<Self, ConfigError> {
        let content = fs::read_to_string(path).map_err(|source| ConfigError::ReadFailed {
            path: path.to_path_buf(),
            source,
        })?;
        let mut cfg: Self = toml::from_str(&content).map_err(|source| ConfigError::ParseFailed {
            path: path.to_path_buf(),
            source,
        })?;
        cfg.normalize_paths();
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn load_or_default(path: Option<&Path>) -> Result<Self, ConfigError> {
        match path {
            Some(p) => Self::load_from_path(p),
            None => {
                let system_path = Path::new("/etc/ducklingai/config.toml");
                if system_path.exists() {
                    return Self::load_from_path(system_path);
                }
                let cfg = Self::default();
                cfg.validate()?;
                Ok(cfg)
            }
        }
    }

    fn normalize_paths(&mut self) {
        if self.service.models_dir == PathBuf::new() {
            self.service.models_dir = self.service.data_dir.join("models");
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if !self.ipc.unix_socket_enabled && !self.ipc.http_enabled {
            return Err(ConfigError::InvalidValue(
                "at least one of ipc.unix_socket_enabled or ipc.http_enabled must be true"
                    .to_string(),
            ));
        }

        if self.ipc.http_enabled {
            let addr: SocketAddr = self.ipc.http_bind.parse().map_err(|e| {
                ConfigError::InvalidValue(format!("invalid ipc.http_bind '{}': {}", self.ipc.http_bind, e))
            })?;
            if !addr.ip().is_loopback() {
                return Err(ConfigError::PublicBindForbidden(self.ipc.http_bind.clone()));
            }
        }

        let llama_ip: IpAddr = self.backend.llama_cpp_host.parse().map_err(|e| {
            ConfigError::InvalidValue(format!(
                "invalid backend.llama_cpp_host '{}': {}",
                self.backend.llama_cpp_host, e
            ))
        })?;
        if !llama_ip.is_loopback() {
            return Err(ConfigError::PublicBindForbidden(
                self.backend.llama_cpp_host.clone(),
            ));
        }

        if self.backend.kind == BackendKind::Ollama {
            let parsed = reqwest::Url::parse(&self.backend.ollama_url).map_err(|e| {
                ConfigError::InvalidValue(format!("invalid backend.ollama_url: {}", e))
            })?;
            let host = parsed.host_str().unwrap_or_default();
            let is_local = host == "localhost"
                || host
                    .parse::<IpAddr>()
                    .map(|ip| ip.is_loopback())
                    .unwrap_or(false);
            if !is_local {
                return Err(ConfigError::RemoteBackendForbidden(
                    self.backend.ollama_url.clone(),
                ));
            }
        }

        if self.runtime.default_max_tokens == 0
            || self.runtime.default_max_tokens > self.runtime.max_tokens_limit
        {
            return Err(ConfigError::InvalidValue(
                "runtime.default_max_tokens must be between 1 and runtime.max_tokens_limit"
                    .to_string(),
            ));
        }

        if self.runtime.max_prompt_chars == 0 {
            return Err(ConfigError::InvalidValue(
                "runtime.max_prompt_chars must be > 0".to_string(),
            ));
        }

        Ok(())
    }
}

fn default_data_dir() -> PathBuf {
    #[cfg(unix)]
    {
        if is_running_as_root_or_system() {
            return PathBuf::from("/var/lib/ducklingai");
        }
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("ducklingai")
}

fn default_runtime_dir() -> PathBuf {
    #[cfg(unix)]
    {
        if is_running_as_root_or_system() {
            return PathBuf::from("/run/ducklingai");
        }
        if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
            return PathBuf::from(dir).join("ducklingai");
        }
    }
    std::env::temp_dir().join("ducklingai")
}

#[cfg(unix)]
fn is_running_as_root_or_system() -> bool {
    std::env::var_os("INVOCATION_ID").is_some()
        || std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("Uid:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .map(|uid| uid == "0")
            })
            .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let cfg = ServiceConfig::default();
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn rejects_non_loopback_http_bind() {
        let mut cfg = ServiceConfig::default();
        cfg.ipc.http_enabled = true;
        cfg.ipc.http_bind = "0.0.0.0:41937".to_string();
        let err = cfg.validate().unwrap_err();
        assert!(matches!(err, ConfigError::PublicBindForbidden(_)));
    }

    #[test]
    fn rejects_remote_ollama_url() {
        let mut cfg = ServiceConfig::default();
        cfg.backend.kind = BackendKind::Ollama;
        cfg.backend.ollama_url = "https://api.example.com:11434".to_string();
        let err = cfg.validate().unwrap_err();
        assert!(matches!(err, ConfigError::RemoteBackendForbidden(_)));
    }
}
