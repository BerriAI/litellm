//! Assembly and serving: configuration to a listening mTLS server.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use hyper::service::service_fn;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder;
use litellm_domain::mcp::stdio::Resources;
use litellm_util::envelope::EnvelopeKey;
use litellm_util::jws::KeySet;
use sqlx::postgres::PgPoolOptions;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_rustls::TlsAcceptor;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

use crate::api::{PeerIdentity, RunnerState, router};
use crate::backend::SandboxBackend;
use crate::backend::local::LocalBackend;
use crate::code_exec::CodeExecRuntime;
use crate::config::{BackendKind, RunnerConfig};
use crate::harness::session::HarnessSessions;
use crate::lifecycle::{InstanceManager, LifecycleConfig};
use crate::registry::InstanceRegistry;
use crate::tls::{TlsError, peer_allowed, server_config};
use crate::token::JtiCache;

const DEFAULT_COMMANDS: [&str; 6] = ["npx", "uvx", "python", "python3", "node", "deno"];
const STOP_GRACE: Duration = Duration::from_secs(5);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const REAP_EVERY: Duration = Duration::from_secs(30);

#[derive(Debug, thiserror::Error)]
pub enum StartError {
    #[error("cannot read `{0}`")]
    Read(String),
    #[error("the gateway key set holds no usable key")]
    NoGatewayKeys,
    #[error("the envelope key is not usable")]
    EnvelopeKey,
    #[error("the backend `{0}` is not available in this build")]
    BackendUnavailable(&'static str),
    #[error("backend setup failed: {0}")]
    Backend(String),
    #[error("database: {0}")]
    Database(String),
    #[error("reconciliation failed: {0}")]
    Reconcile(String),
    #[error(transparent)]
    Tls(#[from] TlsError),
    #[error("cannot listen: {0}")]
    Listen(String),
}

pub struct RunnerHandle {
    pub addr: SocketAddr,
    stop: CancellationToken,
    manager: Arc<InstanceManager>,
    harness: Option<Arc<HarnessSessions>>,
    tasks: Vec<JoinHandle<()>>,
}

impl RunnerHandle {
    pub fn manager(&self) -> &Arc<InstanceManager> {
        &self.manager
    }

    pub fn harness(&self) -> Option<&Arc<HarnessSessions>> {
        self.harness.as_ref()
    }

    pub async fn shutdown(self) {
        self.stop.cancel();
        for task in self.tasks {
            if let Err(e) = task.await {
                tracing::warn!(error = %e, "a runner task ended abnormally");
            }
        }
        if let Some(harness) = &self.harness {
            harness.shutdown().await;
        }
        self.manager.shutdown().await;
    }
}

fn read(path: &std::path::Path) -> Result<Vec<u8>, StartError> {
    std::fs::read(path).map_err(|_| StartError::Read(path.display().to_string()))
}

fn max_resources(config: &RunnerConfig) -> Resources {
    Resources {
        cpu_millis: config.limits.max_cpu_millis,
        memory_mib: config.limits.max_memory_mib,
        pids: config.limits.max_pids,
        tmp_disk_mib: config.limits.max_tmp_disk_mib,
        max_lifetime: Duration::from_secs(config.limits.max_lifetime_secs),
        idle_ttl: Duration::from_secs(config.limits.max_idle_ttl_secs),
    }
}

fn backend_for(config: &RunnerConfig) -> Result<Arc<dyn SandboxBackend>, StartError> {
    match config.backend {
        BackendKind::Local => {
            let local = config
                .local
                .as_ref()
                .ok_or_else(|| StartError::Backend("missing [local]".to_owned()))?;
            let backend =
                LocalBackend::new(local).map_err(|e| StartError::Backend(e.to_string()))?;
            Ok(Arc::new(backend))
        }
        BackendKind::Docker => Err(StartError::BackendUnavailable("docker")),
        BackendKind::Kubernetes => Err(StartError::BackendUnavailable("kubernetes")),
    }
}

pub async fn start(config: RunnerConfig) -> Result<RunnerHandle, StartError> {
    config
        .validate()
        .map_err(|e| StartError::Backend(e.to_string()))?;
    let keys = KeySet::parse(&read(&config.gateway_keys_path)?).ok_or(StartError::NoGatewayKeys)?;
    let pem =
        String::from_utf8(read(&config.envelope_key_path)?).map_err(|_| StartError::EnvelopeKey)?;
    let envelope_key = EnvelopeKey::from_pem(&pem).map_err(|_| StartError::EnvelopeKey)?;
    let tls = TlsAcceptor::from(server_config(&config.tls)?);
    let pool = PgPoolOptions::new()
        .max_connections(8)
        .connect(config.database_url.expose())
        .await
        .map_err(|e| StartError::Database(e.to_string()))?;
    let backend = backend_for(&config)?;
    let registry = InstanceRegistry::new(pool, config.holder.clone(), backend.name().to_owned());
    let manager = InstanceManager::new(
        registry,
        backend,
        LifecycleConfig {
            quotas: config.quotas(),
            max_frame: config.max_frame_bytes,
            stop_grace: STOP_GRACE,
        },
    );
    manager
        .reconcile()
        .await
        .map_err(|e| StartError::Reconcile(e.to_string()))?;
    let mut allowed_commands: Vec<String> =
        DEFAULT_COMMANDS.iter().map(|c| (*c).to_owned()).collect();
    allowed_commands.extend(config.allowed_commands.iter().cloned());
    let harness = match &config.harness {
        Some(harness) => Some(Arc::new(
            HarnessSessions::new(harness.clone(), max_resources(&config))
                .map_err(|e| StartError::Backend(e.to_string()))?,
        )),
        None => None,
    };
    let code_exec = match &config.code_exec {
        Some(code_exec) => Some(Arc::new(
            CodeExecRuntime::new(code_exec.clone(), max_resources(&config))
                .map_err(|e| StartError::Backend(e.to_string()))?,
        )),
        None => None,
    };
    let state = Arc::new(RunnerState {
        keys,
        jti: JtiCache::new(),
        envelope_key,
        envelope_replay: JtiCache::new(),
        manager: Arc::clone(&manager),
        allowed_commands,
        allowed_registries: config.allowed_registries.clone(),
        max_resources: max_resources(&config),
        max_frame: config.max_frame_bytes,
        harness: harness.clone(),
        code_exec,
    });
    let listener = TcpListener::bind(config.listen)
        .await
        .map_err(|e| StartError::Listen(e.to_string()))?;
    let addr = listener
        .local_addr()
        .map_err(|e| StartError::Listen(e.to_string()))?;
    let stop = CancellationToken::new();
    let serve = tokio::spawn(accept_loop(
        listener,
        tls,
        router(state),
        config.tls.allowed_client_sans.clone(),
        stop.clone(),
    ));
    let maintenance = tokio::spawn(Arc::clone(&manager).run_maintenance(stop.clone()));
    let mut tasks = vec![serve, maintenance];
    if let Some(harness) = &harness {
        tasks.push(tokio::spawn(harness_reaper(
            Arc::clone(harness),
            stop.clone(),
        )));
    }
    Ok(RunnerHandle {
        addr,
        stop,
        manager,
        harness,
        tasks,
    })
}

async fn harness_reaper(harness: Arc<HarnessSessions>, stop: CancellationToken) {
    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            () = tokio::time::sleep(REAP_EVERY) => {}
        }
        let reaped = harness.reap_expired().await;
        if reaped > 0 {
            tracing::info!(reaped, "reclaimed expired harness session volumes");
        }
    }
}

async fn accept_loop(
    listener: TcpListener,
    tls: TlsAcceptor,
    app: axum::Router,
    allowed_sans: Vec<String>,
    stop: CancellationToken,
) {
    let allowed = Arc::new(allowed_sans);
    loop {
        let accepted = tokio::select! {
            () = stop.cancelled() => return,
            accepted = listener.accept() => accepted,
        };
        let Ok((tcp, _)) = accepted else {
            continue;
        };
        tokio::spawn(serve_connection(
            tcp,
            tls.clone(),
            app.clone(),
            Arc::clone(&allowed),
            stop.clone(),
        ));
    }
}

async fn serve_connection(
    tcp: tokio::net::TcpStream,
    tls: TlsAcceptor,
    app: axum::Router,
    allowed: Arc<Vec<String>>,
    stop: CancellationToken,
) {
    let Ok(Ok(stream)) = tokio::time::timeout(HANDSHAKE_TIMEOUT, tls.accept(tcp)).await else {
        return;
    };
    if !peer_allowed(stream.get_ref().1.peer_certificates(), &allowed) {
        tracing::warn!("refused a client certificate that is not on the allowed SAN list");
        return;
    }
    let service = service_fn(move |mut request: hyper::Request<hyper::body::Incoming>| {
        request.extensions_mut().insert(PeerIdentity);
        let app = app.clone();
        async move { app.oneshot(request.map(axum::body::Body::new)).await }
    });
    let builder = Builder::new(TokioExecutor::new());
    let connection = builder.serve_connection(TokioIo::new(stream), service);
    tokio::select! {
        () = stop.cancelled() => {}
        result = connection => {
            if let Err(e) = result {
                tracing::debug!(error = %e, "connection ended with an error");
            }
        }
    }
}
