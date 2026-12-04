use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use chrono::{DateTime, Utc};
use futures::StreamExt;
use reqwest::header::RANGE;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::fs::{self, File, OpenOptions};
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufWriter};
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::error::{ServiceError, ServiceResult};
use crate::model::registry::{ModelDescriptor, ModelRegistry};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelInstallStatus {
    NotInstalled,
    Downloading,
    Verifying,
    Installed,
    Incomplete,
    Corrupted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadState {
    Idle,
    Downloading,
    Verifying,
    Completed,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub model_id: String,
    pub version: String,
    pub state: DownloadState,
    pub bytes_downloaded: u64,
    pub total_bytes: Option<u64>,
    pub percent: f64,
    pub speed_bytes_per_sec: u64,
    pub eta_secs: Option<u64>,
    pub resumed: bool,
    pub attempt: u32,
    pub error: Option<String>,
    pub updated_at: DateTime<Utc>,
}

impl DownloadProgress {
    fn idle(model_id: &str, version: &str) -> Self {
        Self {
            model_id: model_id.to_string(),
            version: version.to_string(),
            state: DownloadState::Idle,
            bytes_downloaded: 0,
            total_bytes: None,
            percent: 0.0,
            speed_bytes_per_sec: 0,
            eta_secs: None,
            resumed: false,
            attempt: 0,
            error: None,
            updated_at: Utc::now(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstalledManifest {
    pub model_id: String,
    pub version: String,
    pub filename: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub installed_at: DateTime<Utc>,
    pub source_url: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatusReport {
    pub id: String,
    pub display_name: String,
    pub parameters: String,
    pub quantization: String,
    pub available_version: String,
    pub installed_version: Option<String>,
    pub update_available: bool,
    pub status: ModelInstallStatus,
    pub integrity_ok: bool,
    pub integrity_issue: Option<String>,
    pub model_path: Option<PathBuf>,
    pub min_ram_mb: u64,
    pub recommended_ram_mb: u64,
    pub expected_size_bytes: u64,
    pub partial_bytes: u64,
    pub bundled_with_iso: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct InstallRequest {
    /// Optional version override (defaults to registry version).
    pub version: Option<String>,
    /// Optional source URL override (primarily for custom mirrors or local tests).
    pub source_url: Option<String>,
    /// Optional SHA-256 override matching the custom source URL.
    pub sha256: Option<String>,
    /// Optional expected byte size override.
    pub expected_size_bytes: Option<u64>,
    /// Force re-download even if already installed.
    #[serde(default)]
    pub force: bool,
    /// Require GGUF magic header check (default true).
    #[serde(default = "default_true")]
    pub verify_gguf_magic: bool,
}

fn default_true() -> bool {
    true
}

struct ActiveDownload {
    cancel: CancellationToken,
}

/// Manages model installation, integrity verification, version tracking,
/// download progress, cancellation, and resumption.
pub struct ModelManager {
    models_dir: PathBuf,
    registry: ModelRegistry,
    http: reqwest::Client,
    downloads: RwLock<HashMap<String, ActiveDownload>>,
    progress: RwLock<HashMap<String, DownloadProgress>>,
}

impl ModelManager {
    pub fn new(models_dir: PathBuf, registry: ModelRegistry) -> Self {
        let http = reqwest::Client::builder()
            .user_agent("ducklingAI-Services/0.1.0")
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            models_dir,
            registry,
            http,
            downloads: RwLock::new(HashMap::new()),
            progress: RwLock::new(HashMap::new()),
        }
    }

    pub fn registry(&self) -> &ModelRegistry {
        &self.registry
    }

    fn model_root(&self, model_id: &str) -> PathBuf {
        self.models_dir.join(model_id)
    }

    fn version_dir(&self, model_id: &str, version: &str) -> PathBuf {
        self.model_root(model_id).join(version)
    }

    fn manifest_path(&self, model_id: &str) -> PathBuf {
        self.model_root(model_id).join("manifest.json")
    }

    /// Inspects disk state to report installation, version, and integrity status.
    pub async fn status(&self, id: &str) -> ServiceResult<ModelStatusReport> {
        let desc = self.registry.get(id)?;
        let active_download = self.downloads.read().await.contains_key(&desc.id);
        let current_prog = self.progress.read().await.get(&desc.id).cloned();

        let manifest_path = self.manifest_path(&desc.id);
        let version_dir = self.version_dir(&desc.id, &desc.version);
        let part_path = version_dir.join(format!("{}.part", desc.filename));
        let partial_bytes = fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0);

        if active_download {
            let status = match current_prog.as_ref().map(|p| p.state) {
                Some(DownloadState::Verifying) => ModelInstallStatus::Verifying,
                _ => ModelInstallStatus::Downloading,
            };
            return Ok(ModelStatusReport {
                id: desc.id.clone(),
                display_name: desc.display_name.clone(),
                parameters: desc.parameters.clone(),
                quantization: desc.quantization.clone(),
                available_version: desc.version.clone(),
                installed_version: None,
                update_available: false,
                status,
                integrity_ok: false,
                integrity_issue: None,
                model_path: None,
                min_ram_mb: desc.min_ram_mb,
                recommended_ram_mb: desc.recommended_ram_mb,
                expected_size_bytes: desc.expected_size_bytes,
                partial_bytes,
                bundled_with_iso: desc.bundled_with_iso,
            });
        }

        if manifest_path.exists() {
            match fs::read_to_string(&manifest_path).await {
                Ok(raw) => match serde_json::from_str::<InstalledManifest>(&raw) {
                    Ok(manifest) => {
                        let model_file = self
                            .version_dir(&desc.id, &manifest.version)
                            .join(&manifest.filename);
                        if !model_file.exists() {
                            return Ok(ModelStatusReport {
                                id: desc.id.clone(),
                                display_name: desc.display_name.clone(),
                                parameters: desc.parameters.clone(),
                                quantization: desc.quantization.clone(),
                                available_version: desc.version.clone(),
                                installed_version: Some(manifest.version.clone()),
                                update_available: manifest.version != desc.version,
                                status: ModelInstallStatus::Incomplete,
                                integrity_ok: false,
                                integrity_issue: Some("model binary missing on disk".into()),
                                model_path: None,
                                min_ram_mb: desc.min_ram_mb,
                                recommended_ram_mb: desc.recommended_ram_mb,
                                expected_size_bytes: desc.expected_size_bytes,
                                partial_bytes,
                                bundled_with_iso: desc.bundled_with_iso,
                            });
                        }

                        match verify_file_integrity_fast(&model_file, manifest.size_bytes).await {
                            Ok(()) => {
                                return Ok(ModelStatusReport {
                                    id: desc.id.clone(),
                                    display_name: desc.display_name.clone(),
                                    parameters: desc.parameters.clone(),
                                    quantization: desc.quantization.clone(),
                                    available_version: desc.version.clone(),
                                    installed_version: Some(manifest.version.clone()),
                                    update_available: manifest.version != desc.version,
                                    status: ModelInstallStatus::Installed,
                                    integrity_ok: true,
                                    integrity_issue: None,
                                    model_path: Some(model_file),
                                    min_ram_mb: desc.min_ram_mb,
                                    recommended_ram_mb: desc.recommended_ram_mb,
                                    expected_size_bytes: desc.expected_size_bytes,
                                    partial_bytes,
                                    bundled_with_iso: desc.bundled_with_iso,
                                });
                            }
                            Err(issue) => {
                                return Ok(ModelStatusReport {
                                    id: desc.id.clone(),
                                    display_name: desc.display_name.clone(),
                                    parameters: desc.parameters.clone(),
                                    quantization: desc.quantization.clone(),
                                    available_version: desc.version.clone(),
                                    installed_version: Some(manifest.version.clone()),
                                    update_available: manifest.version != desc.version,
                                    status: ModelInstallStatus::Corrupted,
                                    integrity_ok: false,
                                    integrity_issue: Some(issue),
                                    model_path: Some(model_file),
                                    min_ram_mb: desc.min_ram_mb,
                                    recommended_ram_mb: desc.recommended_ram_mb,
                                    expected_size_bytes: desc.expected_size_bytes,
                                    partial_bytes,
                                    bundled_with_iso: desc.bundled_with_iso,
                                });
                            }
                        }
                    }
                    Err(e) => {
                        return Ok(ModelStatusReport {
                            id: desc.id.clone(),
                            display_name: desc.display_name.clone(),
                            parameters: desc.parameters.clone(),
                            quantization: desc.quantization.clone(),
                            available_version: desc.version.clone(),
                            installed_version: None,
                            update_available: false,
                            status: ModelInstallStatus::Corrupted,
                            integrity_ok: false,
                            integrity_issue: Some(format!("corrupted manifest.json: {e}")),
                            model_path: None,
                            min_ram_mb: desc.min_ram_mb,
                            recommended_ram_mb: desc.recommended_ram_mb,
                            expected_size_bytes: desc.expected_size_bytes,
                            partial_bytes,
                            bundled_with_iso: desc.bundled_with_iso,
                        });
                    }
                },
                Err(e) => {
                    return Err(ServiceError::Internal(format!(
                        "failed to read manifest {}: {e}",
                        manifest_path.display()
                    )));
                }
            }
        }

        let status = if partial_bytes > 0 {
            ModelInstallStatus::Incomplete
        } else {
            ModelInstallStatus::NotInstalled
        };

        Ok(ModelStatusReport {
            id: desc.id.clone(),
            display_name: desc.display_name.clone(),
            parameters: desc.parameters.clone(),
            quantization: desc.quantization.clone(),
            available_version: desc.version.clone(),
            installed_version: None,
            update_available: false,
            status,
            integrity_ok: false,
            integrity_issue: if partial_bytes > 0 {
                Some(format!(
                    "interrupted download found ({partial_bytes} bytes partial); call install to resume"
                ))
            } else {
                None
            },
            model_path: None,
            min_ram_mb: desc.min_ram_mb,
            recommended_ram_mb: desc.recommended_ram_mb,
            expected_size_bytes: desc.expected_size_bytes,
            partial_bytes,
            bundled_with_iso: desc.bundled_with_iso,
        })
    }

    pub async fn list_statuses(&self) -> ServiceResult<Vec<ModelStatusReport>> {
        let mut out = Vec::new();
        for desc in self.registry.list() {
            out.push(self.status(&desc.id).await?);
        }
        Ok(out)
    }

    /// Returns the path to a verified installed model binary, or a descriptive error.
    pub async fn resolve_installed_model_path(
        &self,
        id: &str,
    ) -> ServiceResult<(ModelDescriptor, PathBuf)> {
        let desc = self.registry.get(id)?.clone();
        let report = self.status(&desc.id).await?;
        match report.status {
            ModelInstallStatus::Installed => {
                let path = report.model_path.ok_or_else(|| {
                    ServiceError::ModelNotInstalled(desc.id.clone())
                })?;
                Ok((desc, path))
            }
            ModelInstallStatus::NotInstalled => Err(ServiceError::ModelNotInstalled(desc.id)),
            ModelInstallStatus::Incomplete => Err(ServiceError::ModelIncomplete(
                report
                    .integrity_issue
                    .unwrap_or_else(|| "incomplete installation".into()),
            )),
            ModelInstallStatus::Corrupted => Err(ServiceError::ModelCorrupted(
                report
                    .integrity_issue
                    .unwrap_or_else(|| "corrupted installation".into()),
            )),
            ModelInstallStatus::Downloading | ModelInstallStatus::Verifying => {
                Err(ServiceError::DownloadInProgress(desc.id))
            }
        }
    }

    /// Starts an asynchronous model installation (or resumes an interrupted download).
    pub async fn start_install(
        self: &Arc<Self>,
        id: &str,
        req: InstallRequest,
    ) -> ServiceResult<DownloadProgress> {
        let desc = self.registry.get(id)?.clone();
        let current = self.status(&desc.id).await?;

        if current.status == ModelInstallStatus::Installed && !req.force {
            return Err(ServiceError::ModelAlreadyInstalled(desc.id));
        }

        let mut downloads = self.downloads.write().await;
        if downloads.contains_key(&desc.id) {
            return Err(ServiceError::DownloadInProgress(desc.id));
        }

        let version = req.version.clone().unwrap_or_else(|| desc.version.clone());
        let cancel = CancellationToken::new();
        downloads.insert(
            desc.id.clone(),
            ActiveDownload {
                cancel: cancel.clone(),
            },
        );
        drop(downloads);

        let initial_progress = DownloadProgress {
            model_id: desc.id.clone(),
            version: version.clone(),
            state: DownloadState::Downloading,
            bytes_downloaded: current.partial_bytes,
            total_bytes: req.expected_size_bytes.or(Some(desc.expected_size_bytes)),
            percent: 0.0,
            speed_bytes_per_sec: 0,
            eta_secs: None,
            resumed: current.partial_bytes > 0,
            attempt: 1,
            error: None,
            updated_at: Utc::now(),
        };
        self.progress
            .write()
            .await
            .insert(desc.id.clone(), initial_progress.clone());

        let manager = Arc::clone(self);
        tokio::spawn(async move {
            let result = manager.run_install_task(&desc, req, cancel).await;
            manager.downloads.write().await.remove(&desc.id);
            if let Err(err) = result {
                let mut prog_map = manager.progress.write().await;
                if let Some(p) = prog_map.get_mut(&desc.id) {
                    if matches!(err, ServiceError::DownloadCancelled(_)) {
                        p.state = DownloadState::Cancelled;
                    } else {
                        p.state = DownloadState::Failed;
                    }
                    p.error = Some(err.to_string());
                    p.updated_at = Utc::now();
                }
            }
        });

        Ok(initial_progress)
    }

    async fn run_install_task(
        &self,
        desc: &ModelDescriptor,
        req: InstallRequest,
        cancel: CancellationToken,
    ) -> ServiceResult<()> {
        let version = req.version.unwrap_or_else(|| desc.version.clone());
        let source_url = req.source_url.unwrap_or_else(|| desc.download_url.clone());
        let expected_sha256 = req.sha256.unwrap_or_else(|| desc.sha256.clone());
        let expected_size = req.expected_size_bytes.unwrap_or(desc.expected_size_bytes);

        let version_dir = self.version_dir(&desc.id, &version);
        fs::create_dir_all(&version_dir).await.map_err(|e| {
            ServiceError::Internal(format!(
                "failed to create model directory {}: {e}",
                version_dir.display()
            ))
        })?;

        let part_path = version_dir.join(format!("{}.part", desc.filename));
        let final_path = version_dir.join(&desc.filename);

        let mut existing_len = if req.force {
            let _ = fs::remove_file(&part_path).await;
            0
        } else {
            fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0)
        };

        let mut request_builder = self.http.get(&source_url);
        if existing_len > 0 {
            request_builder = request_builder.header(RANGE, format!("bytes={existing_len}-"));
        }

        let response = tokio::select! {
            _ = cancel.cancelled() => {
                return Err(ServiceError::DownloadCancelled(desc.id.clone()));
            }
            res = request_builder.send() => {
                res.map_err(|e| ServiceError::DownloadFailed(format!("HTTP request failed: {e}")))?
            }
        };

        let status = response.status();
        let (resumed, mut file) = if status == reqwest::StatusCode::PARTIAL_CONTENT {
            let f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)
                .await
                .map_err(|e| ServiceError::Internal(format!("failed to open .part file: {e}")))?;
            (true, BufWriter::new(f))
        } else if status.is_success() {
            existing_len = 0;
            let f = File::create(&part_path)
                .await
                .map_err(|e| ServiceError::Internal(format!("failed to create .part file: {e}")))?;
            (false, BufWriter::new(f))
        } else if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
            let f = OpenOptions::new()
                .read(true)
                .open(&part_path)
                .await
                .map_err(|e| ServiceError::Internal(format!("failed to open .part file: {e}")))?;
            (true, BufWriter::new(f))
        } else {
            return Err(ServiceError::DownloadFailed(format!(
                "unexpected HTTP status {status} from {source_url}"
            )));
        };

        let total_bytes = response
            .content_length()
            .map(|len| len + existing_len)
            .or(if expected_size > 0 {
                Some(expected_size)
            } else {
                None
            });

        let mut downloaded = existing_len;
        let start = Instant::now();
        let mut last_report = Instant::now();

        if status != reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            let mut stream = response.bytes_stream();
            loop {
                let next_chunk = tokio::select! {
                    _ = cancel.cancelled() => {
                        let _ = file.flush().await;
                        return Err(ServiceError::DownloadCancelled(desc.id.clone()));
                    }
                    chunk = stream.next() => chunk,
                };

                match next_chunk {
                    Some(Ok(bytes)) => {
                        file.write_all(&bytes).await.map_err(|e| {
                            ServiceError::Internal(format!("failed writing model chunk: {e}"))
                        })?;
                        downloaded += bytes.len() as u64;

                        if last_report.elapsed().as_millis() >= 150 {
                            self.update_progress(
                                &desc.id,
                                &version,
                                DownloadState::Downloading,
                                downloaded,
                                total_bytes,
                                start,
                                resumed,
                                None,
                            )
                            .await;
                            last_report = Instant::now();
                        }
                    }
                    Some(Err(e)) => {
                        let _ = file.flush().await;
                        return Err(ServiceError::DownloadFailed(format!(
                            "stream interrupted: {e}"
                        )));
                    }
                    None => break,
                }
            }
            file.flush().await.map_err(|e| {
                ServiceError::Internal(format!("failed flushing model file: {e}"))
            })?;
        }

        // Verification phase
        self.update_progress(
            &desc.id,
            &version,
            DownloadState::Verifying,
            downloaded,
            total_bytes,
            start,
            resumed,
            None,
        )
        .await;

        let (actual_size, actual_sha256) =
            verify_downloaded_file(&part_path, expected_size, &expected_sha256, req.verify_gguf_magic, &cancel)
                .await?;

        fs::rename(&part_path, &final_path).await.map_err(|e| {
            ServiceError::Internal(format!("failed finalizing model file: {e}"))
        })?;

        let manifest = InstalledManifest {
            model_id: desc.id.clone(),
            version: version.clone(),
            filename: desc.filename.clone(),
            sha256: actual_sha256,
            size_bytes: actual_size,
            installed_at: Utc::now(),
            source_url,
        };
        let manifest_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| ServiceError::Internal(format!("failed serializing manifest: {e}")))?;
        fs::write(self.manifest_path(&desc.id), manifest_json)
            .await
            .map_err(|e| ServiceError::Internal(format!("failed writing manifest: {e}")))?;

        self.update_progress(
            &desc.id,
            &version,
            DownloadState::Completed,
            actual_size,
            Some(actual_size),
            start,
            resumed,
            None,
        )
        .await;

        info!(model = %desc.id, version = %version, bytes = actual_size, "model installed and verified");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn update_progress(
        &self,
        model_id: &str,
        version: &str,
        state: DownloadState,
        bytes_downloaded: u64,
        total_bytes: Option<u64>,
        start: Instant,
        resumed: bool,
        error: Option<String>,
    ) {
        let elapsed = start.elapsed().as_secs_f64().max(0.001);
        let speed = (bytes_downloaded as f64 / elapsed) as u64;
        let percent = match total_bytes {
            Some(t) if t > 0 => ((bytes_downloaded as f64 / t as f64) * 100.0).min(100.0),
            _ => 0.0,
        };
        let eta_secs = match (total_bytes, speed) {
            (Some(t), s) if s > 0 && t > bytes_downloaded => Some((t - bytes_downloaded) / s),
            _ => None,
        };

        let mut map = self.progress.write().await;
        map.insert(
            model_id.to_string(),
            DownloadProgress {
                model_id: model_id.to_string(),
                version: version.to_string(),
                state,
                bytes_downloaded,
                total_bytes,
                percent,
                speed_bytes_per_sec: speed,
                eta_secs,
                resumed,
                attempt: 1,
                error,
                updated_at: Utc::now(),
            },
        );
    }

    pub async fn cancel_install(&self, id: &str) -> ServiceResult<DownloadProgress> {
        let desc = self.registry.get(id)?;
        let downloads = self.downloads.read().await;
        let active = downloads
            .get(&desc.id)
            .ok_or_else(|| ServiceError::DownloadNotActive(desc.id.clone()))?;
        active.cancel.cancel();
        drop(downloads);

        let mut prog_map = self.progress.write().await;
        let entry = prog_map
            .entry(desc.id.clone())
            .or_insert_with(|| DownloadProgress::idle(&desc.id, &desc.version));
        entry.state = DownloadState::Cancelled;
        entry.updated_at = Utc::now();
        Ok(entry.clone())
    }

    pub async fn get_progress(&self, id: &str) -> ServiceResult<DownloadProgress> {
        let desc = self.registry.get(id)?;
        let map = self.progress.read().await;
        Ok(map
            .get(&desc.id)
            .cloned()
            .unwrap_or_else(|| DownloadProgress::idle(&desc.id, &desc.version)))
    }

    pub async fn remove_model(&self, id: &str) -> ServiceResult<()> {
        let desc = self.registry.get(id)?;
        if self.downloads.read().await.contains_key(&desc.id) {
            return Err(ServiceError::DownloadInProgress(desc.id.clone()));
        }

        let root = self.model_root(&desc.id);
        if !root.exists() {
            return Err(ServiceError::ModelNotInstalled(desc.id.clone()));
        }

        fs::remove_dir_all(&root).await.map_err(|e| {
            ServiceError::Internal(format!("failed removing model {}: {e}", root.display()))
        })?;
        self.progress.write().await.remove(&desc.id);
        info!(model = %desc.id, "model removed from disk");
        Ok(())
    }
}

async fn verify_file_integrity_fast(path: &Path, expected_size: u64) -> Result<(), String> {
    let meta = fs::metadata(path)
        .await
        .map_err(|e| format!("cannot stat model file: {e}"))?;
    if expected_size > 0 && meta.len() != expected_size {
        return Err(format!(
            "file size mismatch: expected {expected_size} bytes, found {} bytes",
            meta.len()
        ));
    }
    if meta.len() < 4 {
        return Err("model file is truncated (< 4 bytes)".into());
    }
    Ok(())
}

async fn verify_downloaded_file(
    path: &Path,
    expected_size: u64,
    expected_sha256: &str,
    verify_gguf_magic: bool,
    cancel: &CancellationToken,
) -> ServiceResult<(u64, String)> {
    let mut file = File::open(path).await.map_err(|e| {
        ServiceError::Internal(format!("failed opening downloaded file for verification: {e}"))
    })?;
    let meta = file.metadata().await.map_err(|e| {
        ServiceError::Internal(format!("failed reading file metadata: {e}"))
    })?;
    let actual_size = meta.len();

    if expected_size > 0 && actual_size != expected_size {
        return Err(ServiceError::ModelCorrupted(format!(
            "downloaded size {actual_size} does not match expected {expected_size} bytes"
        )));
    }

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut first_chunk = true;

    loop {
        if cancel.is_cancelled() {
            return Err(ServiceError::DownloadCancelled("verification cancelled".into()));
        }
        let n = file.read(&mut buf).await.map_err(|e| {
            ServiceError::Internal(format!("failed reading file during verification: {e}"))
        })?;
        if n == 0 {
            break;
        }
        if first_chunk {
            first_chunk = false;
            if verify_gguf_magic && (n < 4 || &buf[..4] != GGUF_MAGIC) {
                return Err(ServiceError::ModelCorrupted(
                    "invalid GGUF header magic bytes".into(),
                ));
            }
        }
        hasher.update(&buf[..n]);
    }

    let actual_sha = hex::encode(hasher.finalize());
    let should_check_sha = !expected_sha256.is_empty()
        && expected_sha256 != "SKIP"
        && !expected_sha256.chars().all(|c| c == '0');

    if should_check_sha && !actual_sha.eq_ignore_ascii_case(expected_sha256) {
        warn!(expected = %expected_sha256, actual = %actual_sha, "model SHA-256 mismatch");
        return Err(ServiceError::ChecksumMismatch(format!(
            "expected {expected_sha256}, got {actual_sha}"
        )));
    }

    Ok((actual_size, actual_sha))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::get, Router};
    use tempfile::TempDir;
    use tokio::net::TcpListener;

    fn test_payload() -> Vec<u8> {
        let mut data = b"GGUF".to_vec();
        data.extend_from_slice(b"test-quantized-weights-payload-4B");
        data
    }

    async fn spawn_file_server(payload: Vec<u8>) -> String {
        let payload = Arc::new(payload);
        let app = Router::new().route(
            "/model.gguf",
            get({
                let payload = Arc::clone(&payload);
                move |headers: axum::http::HeaderMap| {
                    let payload = Arc::clone(&payload);
                    async move {
                        if let Some(range) = headers.get(axum::http::header::RANGE) {
                            if let Ok(s) = range.to_str() {
                                if let Some(start_str) =
                                    s.strip_prefix("bytes=").and_then(|r| r.strip_suffix('-'))
                                {
                                    if let Ok(start) = start_str.parse::<usize>() {
                                        if start < payload.len() {
                                            return (
                                                axum::http::StatusCode::PARTIAL_CONTENT,
                                                payload[start..].to_vec(),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        (axum::http::StatusCode::OK, payload.as_ref().clone())
                    }
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}/model.gguf")
    }

    #[tokio::test]
    async fn downloads_verifies_resumes_and_removes_model() {
        let temp = TempDir::new().unwrap();
        let payload = test_payload();
        let sha = hex::encode(Sha256::digest(&payload));
        let url = spawn_file_server(payload.clone()).await;

        let manager = Arc::new(ModelManager::new(
            temp.path().to_path_buf(),
            ModelRegistry::default(),
        ));

        // 1. Initial status is NotInstalled
        let st = manager.status("max-1-small").await.unwrap();
        assert_eq!(st.status, ModelInstallStatus::NotInstalled);

        // 2. Simulate an interrupted partial download on disk
        let part_dir = temp.path().join("max-1-small").join("1.0.0");
        fs::create_dir_all(&part_dir).await.unwrap();
        fs::write(part_dir.join("max-1-small-1.0.0-q4_k_m.gguf.part"), &payload[..8])
            .await
            .unwrap();

        let st_inc = manager.status("max-1-small").await.unwrap();
        assert_eq!(st_inc.status, ModelInstallStatus::Incomplete);
        assert_eq!(st_inc.partial_bytes, 8);

        // 3. Resume & complete install
        manager
            .start_install(
                "max-1-small",
                InstallRequest {
                    source_url: Some(url),
                    sha256: Some(sha),
                    expected_size_bytes: Some(payload.len() as u64),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        for _ in 0..50 {
            let prog = manager.get_progress("max-1-small").await.unwrap();
            if prog.state == DownloadState::Completed {
                assert!(prog.resumed);
                break;
            }
            if prog.state == DownloadState::Failed {
                panic!("download failed: {:?}", prog.error);
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        let st_done = manager.status("max-1-small").await.unwrap();
        assert_eq!(st_done.status, ModelInstallStatus::Installed);
        assert!(st_done.integrity_ok);

        // 4. Remove model
        manager.remove_model("max-1-small").await.unwrap();
        let st_removed = manager.status("max-1-small").await.unwrap();
        assert_eq!(st_removed.status, ModelInstallStatus::NotInstalled);
    }

    #[tokio::test]
    async fn detects_corrupted_checksum() {
        let temp = TempDir::new().unwrap();
        let payload = test_payload();
        let url = spawn_file_server(payload.clone()).await;

        let manager = Arc::new(ModelManager::new(
            temp.path().to_path_buf(),
            ModelRegistry::default(),
        ));

        manager
            .start_install(
                "max-1-small",
                InstallRequest {
                    source_url: Some(url),
                    sha256: Some("deadbeef".repeat(8)),
                    expected_size_bytes: Some(payload.len() as u64),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        for _ in 0..50 {
            let prog = manager.get_progress("max-1-small").await.unwrap();
            if prog.state == DownloadState::Failed {
                assert!(prog.error.unwrap().contains("checksum"));
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        panic!("expected checksum failure");
    }
}
