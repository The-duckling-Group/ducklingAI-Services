mod api;
mod backend;
mod config;
mod error;
mod hardware;
mod model;
mod runtime;
mod security;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use chrono::Utc;
use clap::Parser;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

use crate::api::{build_router, AppState};
use crate::backend::build_backend;
use crate::config::ServiceConfig;
use crate::hardware::HardwareMonitor;
use crate::model::{ModelManager, ModelRegistry};
use crate::runtime::RuntimeManager;
use crate::security::AuthManager;

#[derive(Debug, Parser)]
#[command(
    name = "ducklingai-services",
    version,
    about = "Central local AI management service for ducklingOS"
)]
struct Cli {
    /// Path to TOML configuration file (defaults to /etc/ducklingai/config.toml if present).
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// Validate configuration and exit without starting the daemon.
    #[arg(long)]
    validate_config: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    let cfg = ServiceConfig::load_or_default(cli.config.as_deref())?;
    if cli.validate_config {
        println!("Configuration valid.");
        return Ok(());
    }

    init_logging(&cfg.service.log_level);
    info!(
        version = env!("CARGO_PKG_VERSION"),
        backend = ?cfg.backend.kind,
        "starting ducklingAI Services"
    );

    tokio::fs::create_dir_all(&cfg.service.models_dir).await?;
    tokio::fs::create_dir_all(&cfg.service.runtime_dir).await?;

    let auth = Arc::new(AuthManager::initialize(&cfg.security)?);
    let models = Arc::new(ModelManager::new(
        cfg.service.models_dir.clone(),
        ModelRegistry::default(),
    ));
    let hardware = HardwareMonitor::default();
    let backend = build_backend(&cfg.backend);
    let runtime = Arc::new(RuntimeManager::new(
        cfg.runtime.clone(),
        Arc::clone(&models),
        hardware,
        backend,
    ));

    let shutdown = CancellationToken::new();
    runtime.spawn_idle_watcher(shutdown.clone());

    let state = AppState {
        config: Arc::new(cfg.clone()),
        auth,
        models,
        runtime: Arc::clone(&runtime),
        started_at: Utc::now(),
    };

    let router = build_router(state);
    let mut handles = Vec::new();

    if cfg.ipc.http_enabled {
        let addr: SocketAddr = cfg.ipc.http_bind.parse()?;
        let listener = TcpListener::bind(addr).await?;
        info!(%addr, "listening on local loopback HTTP");
        let app = router.clone();
        let token = shutdown.clone();
        handles.push(tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app)
                .with_graceful_shutdown(token.cancelled_owned())
                .await
            {
                error!(error = %e, "HTTP server error");
            }
        }));
    }

    #[cfg(unix)]
    if cfg.ipc.unix_socket_enabled {
        let sock_path = cfg.ipc.unix_socket_path.clone();
        if let Some(parent) = sock_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        if sock_path.exists() {
            let _ = tokio::fs::remove_file(&sock_path).await;
        }
        let listener = tokio::net::UnixListener::bind(&sock_path)?;
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(cfg.ipc.unix_socket_mode);
            let _ = std::fs::set_permissions(&sock_path, perms);
        }
        info!(path = %sock_path.display(), "listening on local Unix domain socket");
        let app = router;
        let token = shutdown.clone();
        handles.push(tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app)
                .with_graceful_shutdown(token.cancelled_owned())
                .await
            {
                error!(error = %e, "Unix socket server error");
            }
        }));
    }

    #[cfg(not(unix))]
    if cfg.ipc.unix_socket_enabled && !cfg.ipc.http_enabled {
        warn!("Unix domain sockets are unavailable on this OS; enable ipc.http_enabled");
    }

    wait_for_shutdown_signal().await;
    info!("shutdown signal received, unloading active model and stopping");
    shutdown.cancel();

    if let Err(e) = runtime.unload_model().await {
        warn!(error = %e, "error unloading model during shutdown");
    }

    for h in handles {
        let _ = h.await;
    }

    #[cfg(unix)]
    if cfg.ipc.unix_socket_enabled && cfg.ipc.unix_socket_path.exists() {
        let _ = tokio::fs::remove_file(&cfg.ipc.unix_socket_path).await;
    }

    info!("ducklingAI Services stopped cleanly");
    Ok(())
}

fn init_logging(level: &str) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(level));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .compact()
        .init();
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
