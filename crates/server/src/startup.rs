//! Composition root: startup in the order of design §8.12 (plan D30, D40), the background tasks
//! every role runs, the HTTP listener and graceful shutdown.
//!
//! Each completed step logs INFO `startup_step = <name>`; a failed one logs ERROR
//! `startup_failed` with `step` and `error_kind` and maps to the exit code of D30.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use litellm_api_http::inbound::{self, Plane};
use litellm_api_http::ops;
use litellm_app::SystemClock;
use litellm_app::catalog::CatalogRefreshJob;
use litellm_app::config::{ReloadError, Reloader, SnapshotHandle};
use litellm_app::jobs::JobScheduler;
use litellm_app::ops::readiness::run_publisher;
use litellm_app::ops::{
    HeartbeatCleanupJob, HeartbeatLoop, PostgresHealth, Readiness, ReadinessConfig,
    ReadinessHandle, ReadinessWriter, RedisHealth,
};
use litellm_app::secrets::kek::{KekRewrapJob, check_loaded};
use litellm_domain::cost::catalog::IntegrityLimits;
use litellm_domain::ids::InstanceId;
use litellm_infra_catalog::embedded::{self, EMBEDDED_PRICE_CATALOG};
use litellm_infra_catalog::remote::RemoteCatalogSource;
use litellm_infra_http::HttpClients;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::durability::{self, Durability, DurabilityStatus};
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::jobs::{PgJobLock, PgJobRunRepo};
use litellm_infra_postgres::kek::{PgKekStore, PgWrappedDekRepo};
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::schema::{SCHEMA_SHA256, SchemaError, verify_schema};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_redis::{RedisClient, RedisMode, RedisStatus};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_infra_telemetry::{LogConfig, LogHandle, init_global};
use litellm_ports::catalog::{CatalogStore, CatalogStoreError, DocKind};
use litellm_ports::clock::Clock;
use litellm_ports::config::SnapshotError;
use litellm_ports::ops::{InstanceHeartbeat, InstanceRegistry, Role};
use litellm_ports::secrets::{KekStore, WrappedDekRepo};
use litellm_util::secret::SecretValue;
use tokio::net::TcpListener;
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;

use crate::config::{self, BootstrapConfig, LoadedConfig, RedisTopology};
use crate::hot_reload::ConfigWatcher;
use crate::signals::ShutdownSignals;

const BOOTSTRAP_CONFIG: &str = "bootstrap_config";
const SECRETS_KEK: &str = "secrets_kek";
const POSTGRES: &str = "postgres";
const REDIS: &str = "redis";
const LISTEN: &str = "listen";
const SNAPSHOT_LOAD: &str = "snapshot_load";
const BACKLOG_DRAIN: &str = "backlog_drain";
const SCHEDULER: &str = "scheduler";
const HTTP_LISTEN: &str = "http_listen";
const READY: &str = "ready";

/// How often unled jobs try their lock (and the election `lock_timeout`).
const ELECTION_INTERVAL: Duration = Duration::from_secs(5);
/// Period of the readiness publisher that feeds the heartbeat's `ready` (PF9).
const PUBLISH_INTERVAL: Duration = Duration::from_secs(1);
/// Wrapped data keys rewrapped per fenced batch.
const REWRAP_BATCH: u32 = 100;
/// Pause after a failed `accept` (e.g. out of file descriptors).
const ACCEPT_BACKOFF: Duration = Duration::from_millis(100);

/// Process exit codes (plan D30).
#[derive(Debug, Clone, Copy)]
enum Exit {
    Other,
    Config,
    Schema,
    Dependency,
}

impl Exit {
    fn code(self) -> ExitCode {
        ExitCode::from(match self {
            Exit::Other => 1,
            Exit::Config => 2,
            Exit::Schema => 3,
            Exit::Dependency => 4,
        })
    }
}

/// A failed startup step. `error` is the rendering of an error type that carries no secret.
struct StartupError {
    step: &'static str,
    kind: &'static str,
    exit: Exit,
    error: String,
}

impl StartupError {
    fn report(&self) -> ExitCode {
        tracing::error!(
            step = self.step,
            error_kind = self.kind,
            error = %self.error,
            "startup_failed"
        );
        self.exit.code()
    }
}

/// `map_err` adapter for one step, failure class and exit code.
fn fail<E: std::fmt::Display>(
    step: &'static str,
    exit: Exit,
    kind: &'static str,
) -> impl FnOnce(E) -> StartupError {
    move |error| StartupError {
        step,
        kind,
        exit,
        error: error.to_string(),
    }
}

/// `check-config <file>`: the same checks as startup, without any connection.
pub(crate) fn check_config(path: &Path) -> ExitCode {
    match config::check(path) {
        Ok(()) => {
            println!("configuration ok");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            Exit::Config.code()
        }
    }
}

/// Starts the gateway, serves until SIGTERM/SIGINT and shuts down gracefully.
pub(crate) async fn run(path: &Path, role: Role) -> ExitCode {
    // The default level until the file is read; it then sets the configured one.
    let log = match init_global(&LogConfig::default()) {
        Ok(log) => log,
        Err(error) => {
            eprintln!("cannot initialize logging: {error}");
            return Exit::Other.code();
        }
    };
    let mut signals = match ShutdownSignals::install() {
        Ok(signals) => signals,
        Err(error) => {
            return fail(BOOTSTRAP_CONFIG, Exit::Other, "signal_handler_failed")(error).report();
        }
    };
    let instance = InstanceId::new(ulid::Ulid::new());
    let running = match start(path, role, instance, log).await {
        Ok(running) => running,
        Err(error) => return error.report(),
    };
    let signal = signals.recv().await;
    tracing::info!(signal, "shutdown_started");
    running.shutdown().await
}

fn step(name: &'static str, instance: InstanceId) {
    tracing::info!(startup_step = name, instance_id = %instance, "startup step completed");
}

/// What a fully started instance must stop on shutdown.
struct Running {
    readiness: Arc<ReadinessWriter>,
    http_stop: CancellationToken,
    http: JoinHandle<()>,
    background_stop: CancellationToken,
    background: JoinSet<()>,
    lock: PgJobLock,
    pools: PgPools,
}

/// Values resolved in the `secrets_kek` step.
struct Secrets {
    keyring: KeyRing,
    pg_url: SecretValue,
    listen_url: SecretValue,
    read_replica_url: Option<SecretValue>,
    redis: RedisMode,
}

/// Products of the `bootstrap_config` step.
struct Bootstrap {
    loaded: LoadedConfig,
    http: HttpClients,
    catalog_source: Option<RemoteCatalogSource>,
}

async fn start(
    path: &Path,
    role: Role,
    instance: InstanceId,
    log: LogHandle,
) -> Result<Running, StartupError> {
    let boot = bootstrap(path, &log)?;
    let cfg = &boot.loaded.config;
    tracing::info!(
        startup_step = BOOTSTRAP_CONFIG,
        instance_id = %instance,
        role = role.name(),
        public_base_url = cfg.server.public_base_url().map(|url| url.as_str()),
        "startup step completed"
    );
    let secrets = secrets_kek(cfg, &boot.http).await?;
    step(SECRETS_KEK, instance);
    let heartbeat = InstanceHeartbeat {
        instance,
        role,
        binary_version: env!("CARGO_PKG_VERSION").to_owned(),
        schema_sha256: SCHEMA_SHA256.to_owned(),
        kek_ids: secrets.keyring.kek_ids(),
        applied_revisions: Default::default(),
        ready: false,
        started_at: SystemClock.now(),
        last_seen_at: SystemClock.now(),
    };
    let pools = postgres(cfg, &secrets, &heartbeat).await?;
    step(POSTGRES, instance);
    let redis = RedisClient::connect_lazy(cfg.redis.redis_config(secrets.redis.clone()));
    step(REDIS, instance);
    let background_stop = CancellationToken::new();
    let mut background = JoinSet::new();
    let snapshot = load_config(
        cfg,
        &pools,
        &secrets,
        instance,
        &mut background,
        &background_stop,
    )
    .await?;
    let tasks = Tasks {
        stop: &background_stop,
        set: &mut background,
    };
    let (readiness, handle, lock) = scheduler(
        &boot, &pools, secrets, heartbeat, snapshot, redis, log, tasks, path,
    )
    .await?;
    step(SCHEDULER, instance);
    let (http_stop, http) = http_listen(cfg, role, handle).await?;
    step(HTTP_LISTEN, instance);
    // Logged first so that no `/health/ready` 200 precedes the `ready` step.
    step(READY, instance);
    readiness.set_started();
    Ok(Running {
        readiness,
        http_stop,
        http,
        background_stop,
        background,
        lock,
        pools,
    })
}

/// Reads and checks the file, applies its log level and builds the outbound clients.
fn bootstrap(path: &Path, log: &LogHandle) -> Result<Bootstrap, StartupError> {
    let config_error = fail(BOOTSTRAP_CONFIG, Exit::Config, "config_invalid");
    let loaded = config::load(path).map_err(config_error)?;
    log.set_level(&loaded.config.log.config().level)
        .map_err(fail(BOOTSTRAP_CONFIG, Exit::Config, "config_invalid"))?;
    let http = loaded.config.http_clients().map_err(fail(
        BOOTSTRAP_CONFIG,
        Exit::Config,
        "config_invalid",
    ))?;
    let catalog_source = loaded.config.catalog_source(&http).map_err(fail(
        BOOTSTRAP_CONFIG,
        Exit::Config,
        "config_invalid",
    ))?;
    Ok(Bootstrap {
        loaded,
        http,
        catalog_source,
    })
}

/// Builds the secret resolver, loads the KEK ring and resolves the connection URLs.
async fn secrets_kek(cfg: &BootstrapConfig, http: &HttpClients) -> Result<Secrets, StartupError> {
    let resolver = Resolver::new(cfg.secrets.secrets_config(), http.clone()).map_err(fail(
        SECRETS_KEK,
        Exit::Config,
        "secrets_config_invalid",
    ))?;
    let keyring = KeyRing::load(cfg.kek.configs(), &resolver)
        .await
        .map_err(fail(SECRETS_KEK, Exit::Dependency, "kek_load_failed"))?;
    let unresolved = fail(SECRETS_KEK, Exit::Dependency, "secret_resolve_failed");
    let pg_url = cfg
        .postgres
        .url
        .resolve(&resolver)
        .await
        .map_err(unresolved)?;
    let unresolved = fail(SECRETS_KEK, Exit::Dependency, "secret_resolve_failed");
    let listen_url = cfg
        .postgres
        .listen_url
        .resolve(&resolver)
        .await
        .map_err(unresolved)?;
    let read_replica_url = match &cfg.postgres.read_replica_url {
        Some(source) => Some(source.resolve(&resolver).await.map_err(fail(
            SECRETS_KEK,
            Exit::Dependency,
            "secret_resolve_failed",
        ))?),
        None => None,
    };
    let redis = match &cfg.redis.topology {
        RedisTopology::Single(source) => RedisMode::Single {
            url: source.resolve(&resolver).await.map_err(fail(
                SECRETS_KEK,
                Exit::Dependency,
                "secret_resolve_failed",
            ))?,
        },
        RedisTopology::Cluster(sources) => {
            let mut urls = Vec::with_capacity(sources.len());
            for source in sources {
                urls.push(source.resolve(&resolver).await.map_err(fail(
                    SECRETS_KEK,
                    Exit::Dependency,
                    "secret_resolve_failed",
                ))?);
            }
            RedisMode::Cluster { urls }
        }
    };
    Ok(Secrets {
        keyring,
        pg_url,
        listen_url,
        read_replica_url,
        redis,
    })
}

/// Connects the pools, verifies the schema and durability, activates the embedded catalog when
/// none is active, checks the loaded KEKs and registers the instance.
async fn postgres(
    cfg: &BootstrapConfig,
    secrets: &Secrets,
    heartbeat: &InstanceHeartbeat,
) -> Result<PgPools, StartupError> {
    let pools = PgPools::connect(&cfg.postgres.pools_config(
        secrets.pg_url.clone(),
        secrets.read_replica_url.clone(),
        format!("litellm_{}", instance_suffix(heartbeat.instance)),
    ))
    .await
    .map_err(fail(POSTGRES, Exit::Dependency, "postgres_unreachable"))?;
    verify_schema(pools.admin()).await.map_err(|error| {
        let (exit, kind) = match &error {
            SchemaError::Mismatch { .. } => (Exit::Schema, "schema_mismatch"),
            SchemaError::Missing => (Exit::Schema, "schema_missing"),
            SchemaError::Db(_) => (Exit::Dependency, "postgres_error"),
        };
        fail(POSTGRES, exit, kind)(error)
    })?;
    check_durability(&pools, cfg.postgres.durability).await?;
    let document = embedded::document().map_err(fail(POSTGRES, Exit::Other, "catalog_invalid"))?;
    let catalog = PgCatalogStore::new(&pools)
        .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &document)
        .await
        .map_err(|error| catalog_failure(POSTGRES, error))?;
    tracing::info!(version = %catalog.id, activated = catalog.activated, "embedded_catalog_stored");
    let state = PgKekStore::new(&pools)
        .initialize(cfg.kek.first())
        .await
        .map_err(fail(POSTGRES, Exit::Dependency, "postgres_error"))?;
    let in_use = PgWrappedDekRepo::new(&pools)
        .kek_ids_in_use()
        .await
        .map_err(fail(POSTGRES, Exit::Dependency, "postgres_error"))?;
    check_loaded(&heartbeat.kek_ids, &state, &in_use).map_err(fail(
        POSTGRES,
        Exit::Dependency,
        "kek_not_loaded",
    ))?;
    PgInstanceRegistry::new(&pools)
        .register(heartbeat)
        .await
        .map_err(fail(POSTGRES, Exit::Dependency, "postgres_error"))?;
    Ok(pools)
}

fn instance_suffix(instance: InstanceId) -> String {
    instance.ulid().to_string().to_lowercase()
}

/// The configured durability at startup: a single node is accepted with a warning; missing
/// synchronous replication only keeps the instance unready (the probe loop reports it).
async fn check_durability(pools: &PgPools, required: Durability) -> Result<(), StartupError> {
    match durability::check(pools.admin(), required)
        .await
        .map_err(fail(POSTGRES, Exit::Dependency, "postgres_error"))?
    {
        DurabilityStatus::Ok => {}
        DurabilityStatus::SingleNodeDev => tracing::warn!(
            "postgres_single_node_dev: durability is not replicated; for functional testing only"
        ),
        DurabilityStatus::SyncReplicationUnavailable { reason } => {
            tracing::warn!(%reason, "postgres_sync_replication_unavailable");
        }
    }
    Ok(())
}

fn catalog_failure(step: &'static str, error: CatalogStoreError) -> StartupError {
    let (exit, kind) = match error {
        CatalogStoreError::Db(_) => (Exit::Dependency, "postgres_error"),
        _ => (Exit::Other, "catalog_invalid"),
    };
    fail(step, exit, kind)(error)
}

fn reload_failure(step: &'static str, error: ReloadError) -> StartupError {
    let (exit, kind) = match &error {
        ReloadError::Snapshot(SnapshotError::Db(_) | SnapshotError::Subscribe(_))
        | ReloadError::Catalog(CatalogStoreError::Db(_)) => (Exit::Dependency, "postgres_error"),
        _ => (Exit::Other, "config_load_failed"),
    };
    fail(step, exit, kind)(error)
}

/// The `listen`, `snapshot_load` and `backlog_drain` steps (D40), then the reloader runs in the
/// background.
async fn load_config(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    secrets: &Secrets,
    instance: InstanceId,
    background: &mut JoinSet<()>,
    stop: &CancellationToken,
) -> Result<SnapshotHandle, StartupError> {
    let source = PgSnapshotSource::new(
        pools,
        secrets.listen_url.clone(),
        format!("litellm_listen_{}", instance_suffix(instance)),
    );
    let (mut reloader, snapshot) = Reloader::new(
        source,
        PgCatalogStore::new(pools),
        SystemClock,
        cfg.config_sync.reload_config(),
    );
    reloader
        .subscribe()
        .await
        .map_err(|error| reload_failure(LISTEN, error))?;
    step(LISTEN, instance);
    reloader
        .load_initial()
        .await
        .map_err(|error| reload_failure(SNAPSHOT_LOAD, error))?;
    step(SNAPSHOT_LOAD, instance);
    reloader
        .drain_backlog()
        .await
        .map_err(|error| reload_failure(BACKLOG_DRAIN, error))?;
    step(BACKLOG_DRAIN, instance);
    background.spawn(reloader.run(stop.clone()));
    Ok(snapshot)
}

/// Background tasks stopped together on shutdown.
struct Tasks<'a> {
    stop: &'a CancellationToken,
    set: &'a mut JoinSet<()>,
}

/// Readiness, the leader-elected jobs and the loops every role runs.
#[allow(clippy::too_many_arguments)] // one call site; each value is consumed by a different task
async fn scheduler(
    boot: &Bootstrap,
    pools: &PgPools,
    secrets: Secrets,
    heartbeat: InstanceHeartbeat,
    snapshot: SnapshotHandle,
    redis: RedisClient,
    log: LogHandle,
    tasks: Tasks<'_>,
    path: &Path,
) -> Result<(Arc<ReadinessWriter>, ReadinessHandle, PgJobLock), StartupError> {
    let cfg = &boot.loaded.config;
    let (writer, handle) = Readiness::new(
        ReadinessConfig {
            config_deadline: cfg.config_sync.deadline,
            probe_max_age: cfg.readiness.probe_max_age,
            loaded_keks: heartbeat.kek_ids.clone(),
        },
        Arc::new(SystemClock),
        snapshot.clone(),
    );
    let writer = Arc::new(writer);
    let lock = PgJobLock::connect(
        &secrets.listen_url,
        heartbeat.instance,
        pools,
        ELECTION_INTERVAL,
    )
    .await
    .map_err(fail(SCHEDULER, Exit::Dependency, "postgres_error"))?;
    let registry = PgInstanceRegistry::new(pools);
    let mut jobs = JobScheduler::new(
        lock.clone(),
        PgJobRunRepo::new(pools),
        SystemClock,
        heartbeat.role,
        ELECTION_INTERVAL,
    );
    jobs.register(Box::new(HeartbeatCleanupJob {
        registry: registry.clone(),
        ttl: cfg.heartbeat.ttl,
    }));
    jobs.register(Box::new(KekRewrapJob {
        store: PgKekStore::new(pools),
        deks: PgWrappedDekRepo::new(pools),
        registry: registry.clone(),
        envelope: secrets.keyring,
        ttl: cfg.heartbeat.ttl,
        batch: REWRAP_BATCH,
    }));
    if let (Some(source), Some(refresh)) = (boot.catalog_source.clone(), &cfg.catalog.refresh) {
        jobs.register(Box::new(CatalogRefreshJob {
            source,
            store: PgCatalogStore::new(pools),
            limits: IntegrityLimits::default(),
            interval: refresh.interval,
        }));
    }
    let stop = tasks.stop;
    let set = tasks.set;
    set.spawn(jobs.run(stop.clone()));
    set.spawn(HeartbeatLoop::run(
        registry,
        heartbeat,
        snapshot,
        handle.watch(),
        cfg.heartbeat.interval,
        stop.clone(),
    ));
    set.spawn(probe_loop(
        Arc::clone(&writer),
        pools.clone(),
        cfg.postgres.durability,
        redis,
        cfg.readiness.probe_interval,
        cfg.readiness.probe_timeout,
        stop.clone(),
    ));
    set.spawn(run_publisher(
        handle.clone(),
        PUBLISH_INTERVAL,
        stop.clone(),
    ));
    let watcher = ConfigWatcher::new(path.to_owned(), &boot.loaded, log);
    set.spawn(watcher.run(stop.clone()));
    Ok((writer, handle, lock))
}

/// Feeds readiness: the durability check and persistence probe of PostgreSQL, and the Redis
/// connection state.
async fn probe_loop(
    writer: Arc<ReadinessWriter>,
    pools: PgPools,
    required: Durability,
    redis: RedisClient,
    interval: Duration,
    timeout: Duration,
    stop: CancellationToken,
) {
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            _ = ticker.tick() => {}
        }
        let postgres = probe_postgres(&pools, required, timeout).await;
        let redis_health = match redis.status() {
            RedisStatus::Up => RedisHealth::Up,
            RedisStatus::Down { .. } => RedisHealth::Down,
        };
        tracing::debug!(?postgres, ?redis_health, "readiness_probe");
        writer.set_postgres(postgres, SystemClock.now());
        writer.set_redis(redis_health);
    }
}

async fn probe_postgres(
    pools: &PgPools,
    required: Durability,
    timeout: Duration,
) -> PostgresHealth {
    let pool = pools.admission();
    match tokio::time::timeout(timeout, durability::check(pool, required)).await {
        Err(_) => PostgresHealth::ProbeFailed("durability check timed out".to_owned()),
        Ok(Err(error)) => PostgresHealth::ProbeFailed(error.to_string()),
        Ok(Ok(DurabilityStatus::SyncReplicationUnavailable { reason })) => {
            PostgresHealth::SyncReplicationUnavailable(reason)
        }
        Ok(Ok(DurabilityStatus::Ok | DurabilityStatus::SingleNodeDev)) => {
            match durability::persist_probe(pool, timeout).await {
                Ok(_) => PostgresHealth::Ok,
                Err(error) => PostgresHealth::ProbeFailed(error.to_string()),
            }
        }
    }
}

/// Binds the listener and serves the health routes through the inbound protection of the
/// role's plane (`all` serves the data plane's in P1).
async fn http_listen(
    cfg: &BootstrapConfig,
    role: Role,
    readiness: ReadinessHandle,
) -> Result<(CancellationToken, JoinHandle<()>), StartupError> {
    let listener = TcpListener::bind(cfg.server.listen).await.map_err(fail(
        HTTP_LISTEN,
        Exit::Other,
        "bind_failed",
    ))?;
    let plane = match role {
        Role::All | Role::DataPlane => Plane::DataPlane,
        Role::Admin => Plane::Admin,
    };
    let router = inbound::apply(
        Router::new(),
        ops::router(readiness),
        &cfg.server.inbound.inbound_config(),
        plane,
    );
    let stop = CancellationToken::new();
    let task = tokio::spawn(serve(
        listener,
        router,
        cfg.server.header_read_timeout,
        cfg.server.shutdown_grace,
        stop.clone(),
    ));
    Ok((stop, task))
}

/// Accepts HTTP/1.1 connections until `stop`, then closes the listener and waits up to `grace`
/// for in-flight requests.
async fn serve(
    listener: TcpListener,
    router: Router,
    header_read_timeout: Duration,
    grace: Duration,
    stop: CancellationToken,
) {
    let graceful = GracefulShutdown::new();
    let mut http1 = hyper::server::conn::http1::Builder::new();
    http1
        .timer(TokioTimer::new())
        .header_read_timeout(header_read_timeout);
    loop {
        let accepted = tokio::select! {
            () = stop.cancelled() => break,
            accepted = listener.accept() => accepted,
        };
        match accepted {
            Ok((stream, _)) => {
                let service = TowerToHyperService::new(router.clone());
                let connection =
                    graceful.watch(http1.serve_connection(TokioIo::new(stream), service));
                tokio::spawn(async move {
                    if let Err(error) = connection.await {
                        tracing::debug!(%error, "http connection closed with an error");
                    }
                });
            }
            Err(error) => {
                tracing::warn!(%error, "http accept failed");
                tokio::time::sleep(ACCEPT_BACKOFF).await;
            }
        }
    }
    drop(listener);
    if tokio::time::timeout(grace, graceful.shutdown())
        .await
        .is_err()
    {
        tracing::warn!(
            ?grace,
            "http_drain_timeout: in-flight requests were cut off"
        );
    }
}

impl Running {
    /// Unready first, then: stop accepting and drain HTTP, stop every background task (the
    /// scheduler releases its locks), close the lock session and the pools.
    async fn shutdown(mut self) -> ExitCode {
        self.readiness.set_shutting_down();
        self.http_stop.cancel();
        if let Err(error) = self.http.await {
            tracing::error!(%error, "http server task failed");
        }
        self.background_stop.cancel();
        while let Some(done) = self.background.join_next().await {
            if let Err(error) = done {
                tracing::error!(%error, "background task failed");
            }
        }
        self.lock.close().await;
        match self.pools.close().await {
            Ok(()) => {
                tracing::info!("shutdown_complete");
                ExitCode::SUCCESS
            }
            Err(error) => {
                tracing::error!(%error, "shutdown_incomplete");
                Exit::Other.code()
            }
        }
    }
}
