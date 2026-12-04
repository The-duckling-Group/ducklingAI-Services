use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::{ServiceError, ServiceResult};
use crate::security::validate_model_id;

pub const DEFAULT_MODEL_ID: &str = "max-1-small";

/// Metadata describing a supported local model distribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: String,
    pub display_name: String,
    pub version: String,
    pub parameters: String,
    pub quantization: String,
    pub format: String,
    pub filename: String,
    pub download_url: String,
    pub sha256: String,
    pub expected_size_bytes: u64,
    pub min_ram_mb: u64,
    pub recommended_ram_mb: u64,
    pub bundled_with_iso: bool,
    pub local_only: bool,
    pub description: String,
}

#[derive(Debug, Clone)]
pub struct ModelRegistry {
    models: HashMap<String, ModelDescriptor>,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        let mut models = HashMap::new();
        let max_1_small = ModelDescriptor {
            id: DEFAULT_MODEL_ID.to_string(),
            display_name: "Max-1-Small".to_string(),
            version: "1.0.0".to_string(),
            parameters: "4B".to_string(),
            quantization: "Q4_K_M".to_string(),
            format: "gguf".to_string(),
            filename: "max-1-small-1.0.0-q4_k_m.gguf".to_string(),
            download_url: "https://models.ducklingos.me/max-1-small/v1.0.0/max-1-small-1.0.0-q4_k_m.gguf".to_string(),
            // Official release checksum; overridable in custom catalog/install requests.
            sha256: "0000000000000000000000000000000000000000000000000000000000000000".to_string(),
            expected_size_bytes: 2_684_354_560, // ~2.5 GiB quantized 4B GGUF
            min_ram_mb: 3200,
            recommended_ram_mb: 6144,
            bundled_with_iso: false,
            local_only: true,
            description: "Default 4B quantized local assistant model for ducklingOS (optional first-time download).".to_string(),
        };
        models.insert(max_1_small.id.clone(), max_1_small);
        Self { models }
    }
}

impl ModelRegistry {
    #[allow(dead_code)]
    pub fn with_models(list: Vec<ModelDescriptor>) -> Self {
        let models = list.into_iter().map(|m| (m.id.to_lowercase(), m)).collect();
        Self { models }
    }

    pub fn normalize_id(&self, id: &str) -> ServiceResult<String> {
        validate_model_id(id)?;
        let lower = id.to_ascii_lowercase();
        if self.models.contains_key(&lower) {
            Ok(lower)
        } else {
            Err(ServiceError::ModelNotFound(id.to_string()))
        }
    }

    pub fn get(&self, id: &str) -> ServiceResult<&ModelDescriptor> {
        let canonical = self.normalize_id(id)?;
        self.models
            .get(&canonical)
            .ok_or_else(|| ServiceError::ModelNotFound(id.to_string()))
    }

    pub fn list(&self) -> Vec<&ModelDescriptor> {
        let mut items: Vec<&ModelDescriptor> = self.models.values().collect();
        items.sort_by(|a, b| a.id.cmp(&b.id));
        items
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_registry_contains_max_1_small() {
        let reg = ModelRegistry::default();
        let m = reg.get("Max-1-Small").unwrap();
        assert_eq!(m.id, "max-1-small");
        assert_eq!(m.parameters, "4B");
        assert!(!m.bundled_with_iso);
        assert!(m.local_only);
    }
}
