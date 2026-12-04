pub mod manager;
pub mod registry;

pub use manager::{DownloadProgress, InstallRequest, ModelManager, ModelStatusReport};
pub use registry::{ModelDescriptor, ModelRegistry};
