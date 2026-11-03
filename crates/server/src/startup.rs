//! Composition root: startup in the order of design §8.12 (plan D30, D40), the background tasks
//! every role runs, the HTTP listener and graceful shutdown.
//!
//! Each completed step logs INFO `startup_step = <name>`; a failed one logs ERROR
//! `startup_failed` with `step` and `error_kind` and maps to the exit code of D30.

use std::num::{NonZeroU32, NonZeroU64};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use hyper::body::Incoming;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto::Builder as AutoBuilder;
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use litellm_api_http::inbound::{self, Plane};
use litellm_api_http::ops;
use litellm_app::admission::backlog::BacklogGuard;
use litellm_app::auth::Authenticator;
use litellm_app::billing::RecoveryLoop;
use litellm_app::catalog::CatalogRefreshJob;
use litellm_app::config::seed::{SeedError, SeedImporter};
use litellm_app::config::{ReloadError, Reloader, SnapshotHandle};
use litellm_app::end_users::EndUserCache;
use litellm_app::jobs::{
    BillingArchive, DEFAULT_AHEAD_MONTHS, DEFAULT_ARCHIVE_BATCH, IdempotencyCleanup, JobScheduler,
    KeyLifecycle, PartitionMaintenance, PriceBackfill, PtuAccrual,
};
use litellm_app::ops::readiness::run_publisher;
use litellm_app::ops::{
    HeartbeatCleanupJob, HeartbeatLoop, PgHealthFeed, PgHealthReceiver, PgHealthSender,
    PostgresHealth, Readiness, ReadinessConfig, ReadinessHandle, ReadinessWriter, RedisHealth,
};
use litellm_app::secrets::kek::KekRewrapJob;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::cost::catalog::IntegrityLimits;
use litellm_domain::ids::InstanceId;
use litellm_domain::secret_ref::SecretField;
use litellm_infra_catalog::embedded::{self, EMBEDDED_PRICE_CATALOG};
use litellm_infra_catalog::remote::RemoteCatalogSource;
use litellm_infra_http::HttpClients;
use litellm_infra_postgres::auth::PgPrincipalRepo;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::durability::{self, Durability, DurabilityStatus};
use litellm_infra_postgres::end_users::PgEndUserRepo;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::jobs::{PgJobLock, PgJobRunRepo};
use litellm_infra_postgres::kek::{PgKekStore, PgWrappedDekRepo};
use litellm_infra_postgres::keys::PgKeyRepo;
use litellm_infra_postgres::partitions::{PartitionedTable, PgPartitionMaintenance};
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::pricing::PgPricingRepo;
use litellm_infra_postgres::schema::{SCHEMA_SHA256, SchemaError, verify_schema};
use litellm_infra_postgres::seed::PgSeedRepo;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_redis::{KeySpace, RedisClient, RedisLimiter, RedisMode, RedisStatus};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_infra_telemetry::{LogConfig, LogHandle, init_global};
use litellm_ports::catalog::{CatalogStore, CatalogStoreError, DocKind, StoredSpec};
use litellm_ports::clock::Clock;
use litellm_ports::config::{SeedRepoError, SnapshotError};
use litellm_ports::ops::{InstanceHeartbeat, InstanceRegistry, RegistryError, Role};
use litellm_ports::secrets::{KekStore, SecretResolver};
use litellm_util::secret::SecretValue;
use tokio::net::TcpListener;
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

use crate::config::{
    self, BootstrapConfig, LoadedConfig, POSTGRES_LISTEN_URL, POSTGRES_READ_REPLICA_URL,
    POSTGRES_URL, REDIS_URL, RedisTopology, ServerSection, UrlKind, check_master_key,
    redis_node_key,
};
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
const REWRAP_BATCH: u32 = 500;
/// Pause after a failed `accept` (e.g. out of file descriptors).
const ACCEPT_BACKOFF: Duration = Duration::from_millis(100);
/// Lifetime of a Redis concurrency permit (design default; holders renew every third of it).
const PERMIT_TTL: Duration = Duration::from_secs(30);
/// Staleness bound of a cached end user whose change notification was missed (design §6.1).
const END_USER_CACHE_TTL: Duration = Duration::from_secs(60);
/// End users cached per instance.
const END_USER_CACHE_CAPACITY: u64 = 100_000;
/// Due keys the key lifecycle job reads per page.
const KEY_LIFECYCLE_BATCH: NonZeroU32 = match NonZeroU32::new(500) {
    Some(batch) => batch,
    None => NonZeroU32::MIN,
};
/// Spend events the price backfill job reads and adjusts per transaction.
const PRICE_BACKFILL_BATCH: NonZeroU32 = match NonZeroU32::new(500) {
    Some(batch) => batch,
    None => NonZeroU32::MIN,
};
/// Upper bound of a month, so the price backfill window covers every spend-event partition that
/// retention keeps: a partition is dropped only after its whole month passed the retention.
const MONTH_BOUND: Duration = Duration::from_secs(31 * 86_400);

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

/// `check-config <file> [--seed <file>]`: the same checks as startup, without any connection.
pub(crate) fn check_config(path: &Path, seed: Option<&Path>) -> ExitCode {
    match config::check(path).and_then(|()| seed.map(config::load_seed).transpose().map(|_| ())) {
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
    let mut life = Lifecycle::new(InstanceId::new(ulid::Ulid::new()));
    // A signal during startup abandons the remaining steps; what already runs is stopped as on
    // a normal shutdown and the exit code is 0 (a requested stop).
    let outcome = tokio::select! {
        started = start(path, role, log, &mut life) => Startup::Finished(started),
        signal = signals.recv() => Startup::Interrupted(signal),
    };
    match outcome {
        Startup::Finished(Err(error)) => return error.report(),
        Startup::Finished(Ok(())) => {
            let signal = signals.recv().await;
            tracing::info!(signal, "shutdown_started");
        }
        Startup::Interrupted(signal) => tracing::info!(
            signal,
            during_startup = true,
            step = life.last_step.unwrap_or("none"),
            "shutdown_started"
        ),
    }
    tokio::select! {
        code = life.shutdown() => code,
        signal = signals.recv() => {
            tracing::error!(signal, "shutdown_forced");
            Exit::Other.code()
        }
    }
}

/// How the startup phase ended.
enum Startup {
    Finished(Result<(), StartupError>),
    Interrupted(&'static str),
}

/// What has been started so far: startup fills it step by step, shutdown stops whatever is set.
struct Lifecycle {
    instance: InstanceId,
    /// The last completed startup step.
    last_step: Option<&'static str>,
    /// `server.shutdown_grace` once the configuration is loaded.
    grace: Duration,
    readiness: Option<Arc<ReadinessWriter>>,
    http: Option<(CancellationToken, JoinHandle<()>)>,
    background_stop: CancellationToken,
    background: JoinSet<()>,
    lock: Option<PgJobLock>,
    pools: Option<PgPools>,
}

impl Lifecycle {
    fn new(instance: InstanceId) -> Lifecycle {
        Lifecycle {
            instance,
            last_step: None,
            grace: Duration::ZERO,
            readiness: None,
            http: None,
            background_stop: CancellationToken::new(),
            background: JoinSet::new(),
            lock: None,
            pools: None,
        }
    }

    fn completed(&mut self, name: &'static str) {
        tracing::info!(startup_step = name, instance_id = %self.instance, "startup step completed");
        self.last_step = Some(name);
    }

    /// The background task set with its stop token.
    fn tasks(&mut self) -> Tasks<'_> {
        Tasks {
            stop: &self.background_stop,
            set: &mut self.background,
        }
    }
}

/// Values resolved in the `secrets_kek` step.
struct Secrets {
    keyring: KeyRing,
    pg_url: SecretValue,
    listen_url: SecretValue,
    read_replica_url: Option<SecretValue>,
    redis: RedisMode,
    /// `auth.master_key`, length-checked.
    master_key: Option<SecretValue>,
}

/// Products of the `bootstrap_config` step.
struct Bootstrap {
    loaded: LoadedConfig,
    /// The checked text of the seed file, when `[seed] path` is set.
    seed: Option<String>,
    http: HttpClients,
    catalog_source: Option<RemoteCatalogSource>,
    /// The built-in provider specs pinned with each activated price catalog version (D28).
    specs: Arc<[StoredSpec]>,
}

async fn start(
    path: &Path,
    role: Role,
    log: LogHandle,
    life: &mut Lifecycle,
) -> Result<(), StartupError> {
    let instance = life.instance;
    let boot = bootstrap(path, &log)?;
    let cfg = &boot.loaded.config;
    life.grace = cfg.server.shutdown_grace;
    let proxies = cfg.server.trusted_proxies();
    tracing::info!(
        role = role.name(),
        public_base_url = cfg.server.public_base_url().map(|url| url.as_str()),
        trusted_proxy_cidrs = proxies.cidrs.len(),
        xff_hops = proxies.xff_hops,
        "bootstrap configuration loaded"
    );
    life.completed(BOOTSTRAP_CONFIG);
    let secrets = secrets_kek(cfg, &boot.http).await?;
    life.completed(SECRETS_KEK);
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
    let pools = postgres(cfg, &secrets, &heartbeat, boot.seed.as_deref(), &boot.specs).await?;
    life.pools = Some(pools.clone());
    life.completed(POSTGRES);
    let redis_config = cfg.redis.redis_config(secrets.redis.clone());
    let keys = KeySpace::new(&redis_config.key_prefix);
    let redis = RedisClient::connect_lazy(redis_config);
    life.completed(REDIS);
    let (reloader, snapshot) = load_config(cfg, &pools, &secrets, life).await?;
    let limiter = RedisLimiter::new(redis.clone(), keys, PERMIT_TTL);
    let auth = authenticator(cfg, &pools, limiter, &snapshot, secrets.master_key)?;
    follow_invalidations(auth, &pools, &reloader, life.tasks());
    let stop = life.background_stop.clone();
    life.background.spawn(reloader.run(stop));
    let readiness = readiness(cfg, &heartbeat, &snapshot);
    life.readiness = Some(Arc::clone(&readiness.writer));
    let lock = PgJobLock::connect(&secrets.listen_url, instance, &pools, ELECTION_INTERVAL)
        .await
        .map_err(fail(SCHEDULER, Exit::Dependency, "postgres_error"))?;
    life.lock = Some(lock.clone());
    let billing = PgBillingRepo::new(&pools, cfg.billing.billing_config(), Arc::new(UlidGen));
    let jobs = scheduler(&boot, &pools, &billing, lock, secrets.keyring, role)?;
    let (pg_health, pg_health_feed) = PgHealthFeed::channel();
    billing_loops(cfg, billing, instance, role, pg_health_feed, life.tasks());
    let loops = Loops {
        heartbeat,
        snapshot,
        redis,
        pg_health,
        log,
        path,
    };
    spawn_tasks(&boot, &pools, jobs, loops, &readiness, life.tasks());
    life.completed(SCHEDULER);
    life.http = Some(http_listen(cfg, role, readiness.handle.clone()).await?);
    life.completed(HTTP_LISTEN);
    // Logged first so that no `/health/ready` 200 precedes the `ready` step.
    life.completed(READY);
    readiness.writer.set_started();
    Ok(())
}

/// Both sides of the instance's readiness.
struct ReadinessPair {
    writer: Arc<ReadinessWriter>,
    handle: ReadinessHandle,
}

fn readiness(
    cfg: &BootstrapConfig,
    heartbeat: &InstanceHeartbeat,
    snapshot: &SnapshotHandle,
) -> ReadinessPair {
    let (writer, handle) = Readiness::new(
        ReadinessConfig {
            config_deadline: cfg.config_sync.deadline,
            probe_max_age: cfg.readiness.probe_max_age,
            loaded_keks: heartbeat.kek_ids.clone(),
        },
        Arc::new(SystemClock),
        snapshot.clone(),
    );
    ReadinessPair {
        writer: Arc::new(writer),
        handle,
    }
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
    let seed = loaded
        .config
        .seed
        .path
        .as_deref()
        .map(config::load_seed)
        .transpose()
        .map_err(fail(BOOTSTRAP_CONFIG, Exit::Config, "config_invalid"))?;
    let specs = SpecSet::builtin(&[])
        .map_err(fail(BOOTSTRAP_CONFIG, Exit::Other, "builtin_specs_invalid"))?
        .stored()
        .into();
    Ok(Bootstrap {
        loaded,
        seed,
        http,
        catalog_source,
        specs,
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
    let postgres = &cfg.postgres;
    let pg = UrlKind::Postgres;
    let pg_url = resolve_url(POSTGRES_URL, &postgres.url, pg, &resolver).await?;
    let listen_url = resolve_url(POSTGRES_LISTEN_URL, &postgres.listen_url, pg, &resolver).await?;
    let read_replica_url = match &postgres.read_replica_url {
        Some(source) => Some(resolve_url(POSTGRES_READ_REPLICA_URL, source, pg, &resolver).await?),
        None => None,
    };
    let redis = match &cfg.redis.topology {
        RedisTopology::Single(source) => RedisMode::Single {
            url: resolve_url(REDIS_URL, source, UrlKind::Redis, &resolver).await?,
        },
        RedisTopology::Cluster(sources) => {
            let mut urls = Vec::with_capacity(sources.len());
            for (index, source) in sources.iter().enumerate() {
                let key = redis_node_key(index);
                urls.push(resolve_url(&key, source, UrlKind::Redis, &resolver).await?);
            }
            RedisMode::Cluster { urls }
        }
    };
    let master_key = match &cfg.auth.master_key {
        Some(source) => Some(resolve_master_key(source, &resolver).await?),
        None => None,
    };
    Ok(Secrets {
        keyring,
        pg_url,
        listen_url,
        read_replica_url,
        redis,
        master_key,
    })
}

/// Resolves `auth.master_key`; a resolved reference must meet the length rule (exit 2), an inline
/// value was checked when the file was loaded. Errors never carry the value.
async fn resolve_master_key(
    source: &SecretField,
    resolver: &Resolver,
) -> Result<SecretValue, StartupError> {
    let reference = match source {
        SecretField::Inline(value) => return Ok(value.clone()),
        SecretField::Reference(reference) => reference,
    };
    let value = resolver.resolve(reference).await.map_err(fail(
        SECRETS_KEK,
        Exit::Dependency,
        "secret_resolve_failed",
    ))?;
    check_master_key(&value).map_err(fail(SECRETS_KEK, Exit::Config, "master_key_invalid"))?;
    Ok(value)
}

/// Resolves the connection URL at `key`. A resolved reference must have the URL syntax of its
/// client (exit 2); an inline value was checked when the file was loaded. Errors never carry
/// the value.
async fn resolve_url(
    key: &str,
    source: &SecretField,
    kind: UrlKind,
    resolver: &Resolver,
) -> Result<SecretValue, StartupError> {
    let reference = match source {
        SecretField::Inline(value) => return Ok(value.clone()),
        SecretField::Reference(reference) => reference,
    };
    let value = resolver.resolve(reference).await.map_err(fail(
        SECRETS_KEK,
        Exit::Dependency,
        "secret_resolve_failed",
    ))?;
    kind.check(&value).map_err(|reason| {
        fail(SECRETS_KEK, Exit::Config, "secret_url_invalid")(format!("`{key}`: {reason}"))
    })?;
    Ok(value)
}

/// Connects the pools, verifies the schema and durability, activates the embedded catalog when
/// none is active, registers the instance (refused unless it holds the active and in-use KEKs)
/// and imports the seed once.
async fn postgres(
    cfg: &BootstrapConfig,
    secrets: &Secrets,
    heartbeat: &InstanceHeartbeat,
    seed: Option<&str>,
    specs: &[StoredSpec],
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
    ensure_partitions(&pools, cfg.billing.partition_lock_timeout).await?;
    let document = embedded::document().map_err(fail(POSTGRES, Exit::Other, "catalog_invalid"))?;
    let catalog = PgCatalogStore::new(&pools, Arc::new(UlidGen))
        .upsert_embedded(
            DocKind::PriceCatalog,
            EMBEDDED_PRICE_CATALOG,
            &document,
            specs,
        )
        .await
        .map_err(|error| catalog_failure(POSTGRES, error))?;
    tracing::info!(version = %catalog.id, activated = catalog.activated, "embedded_catalog_stored");
    let state = PgKekStore::new(&pools)
        .initialize(cfg.kek.first())
        .await
        .map_err(fail(POSTGRES, Exit::Dependency, "postgres_error"))?;
    // Registration checks the loaded KEKs against the active and in-use ones under the
    // `kek_state` lock, atomically with the row write (D16, D42).
    PgInstanceRegistry::new(&pools)
        .register(heartbeat)
        .await
        .map_err(|error| {
            let kind = match error {
                RegistryError::KekNotLoaded(_) => "kek_not_loaded",
                _ => "postgres_error",
            };
            fail(POSTGRES, Exit::Dependency, kind)(error)
        })?;
    if let Some(text) = seed {
        SeedImporter::new(PgSeedRepo::new(&pools), &secrets.keyring)
            .import(text, &state.active, heartbeat.instance)
            .await
            .map_err(seed_failure)?;
    }
    Ok(pools)
}

/// Creates the ledger partitions of this UTC month and the months ahead before the instance takes
/// traffic (E-T12-1): until an admin instance's `partition_maintenance` runs, a settlement would
/// otherwise land in a DEFAULT partition, which makes that month's creation fail for good.
async fn ensure_partitions(pools: &PgPools, lock_timeout: Duration) -> Result<(), StartupError> {
    let partitions = PgPartitionMaintenance::new(pools, lock_timeout, Arc::new(UlidGen));
    for t in PartitionedTable::ALL {
        let created = partitions
            .ensure_unfenced(t, DEFAULT_AHEAD_MONTHS)
            .await
            .map_err(fail(POSTGRES, Exit::Dependency, "partition_ensure_failed"))?;
        tracing::info!(event = "partitions_ensured", table = t.name(), created);
    }
    Ok(())
}

fn seed_failure(error: SeedError) -> StartupError {
    let (exit, kind) = match &error {
        SeedError::Repo(SeedRepoError::NameConflict { .. }) => (Exit::Config, "seed_conflict"),
        SeedError::Repo(SeedRepoError::StaleKek) => (Exit::Dependency, "seed_stale_kek"),
        SeedError::Repo(SeedRepoError::Db(_)) => (Exit::Dependency, "postgres_error"),
        SeedError::Envelope(_) => (Exit::Other, "seed_seal_failed"),
        _ => (Exit::Config, "seed_invalid"),
    };
    fail(POSTGRES, exit, kind)(error)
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

/// The reloader of this instance's configuration snapshot.
type PgReloader = Reloader<PgSnapshotSource, PgCatalogStore, SystemClock>;

/// The authenticator of this instance (its callers, the HTTP entry points, arrive with P10).
type PgAuthenticator = Authenticator<PgPrincipalRepo, RedisLimiter, SystemClock, UlidGen>;

/// The `listen`, `snapshot_load` and `backlog_drain` steps (D40); the caller starts the reloader
/// once its followers are subscribed.
async fn load_config(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    secrets: &Secrets,
    life: &mut Lifecycle,
) -> Result<(PgReloader, SnapshotHandle), StartupError> {
    let source = PgSnapshotSource::new(
        pools,
        secrets.listen_url.clone(),
        format!("litellm_listen_{}", instance_suffix(life.instance)),
    );
    let (mut reloader, snapshot) = Reloader::new(
        source,
        PgCatalogStore::new(pools, Arc::new(UlidGen)),
        SystemClock,
        cfg.config_sync.reload_config(),
    );
    reloader
        .subscribe()
        .await
        .map_err(|error| reload_failure(LISTEN, error))?;
    life.completed(LISTEN);
    reloader
        .load_initial()
        .await
        .map_err(|error| reload_failure(SNAPSHOT_LOAD, error))?;
    life.completed(SNAPSHOT_LOAD);
    reloader
        .drain_backlog()
        .await
        .map_err(|error| reload_failure(BACKLOG_DRAIN, error))?;
    life.completed(BACKLOG_DRAIN);
    Ok((reloader, snapshot))
}

/// The authenticator over `[auth]`; its failure counters live in Redis, with the per-instance
/// fallback of E-T19-4 inside the authenticator. `Authenticator::new` only refuses a master key
/// shorter than `MASTER_KEY_MIN_CHARS`, the check `secrets_kek` already made on the key it
/// resolved; its error is mapped to that step and kind (review N1), not to the step in progress.
fn authenticator(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    limiter: RedisLimiter,
    snapshot: &SnapshotHandle,
    master_key: Option<SecretValue>,
) -> Result<PgAuthenticator, StartupError> {
    Authenticator::new(
        PgPrincipalRepo::new(pools),
        limiter,
        snapshot.clone(),
        SystemClock,
        UlidGen,
        cfg.auth.auth_config(master_key, cfg.config_sync.deadline),
    )
    .map_err(fail(SECRETS_KEK, Exit::Config, "master_key_invalid"))
}

/// Applies the reloader's invalidations to the principal cache and the end-user cache. Started
/// before the reloader runs (E-T19-7, E-T20-5): the end-user feed is subscribed here, so no
/// change the reloader announces is missed.
fn follow_invalidations(
    auth: PgAuthenticator,
    pools: &PgPools,
    reloader: &PgReloader,
    tasks: Tasks<'_>,
) {
    let Tasks { stop, set } = tasks;
    let auth_stop = stop.clone();
    set.spawn(async move { auth.run_invalidation(auth_stop).await });
    let end_users = EndUserCache::new(
        PgEndUserRepo::new(pools, Arc::new(UlidGen)),
        END_USER_CACHE_TTL,
        END_USER_CACHE_CAPACITY,
    );
    let feed = reloader.end_user_invalidations();
    let end_user_stop = stop.clone();
    set.spawn(async move { end_users.follow(feed, end_user_stop).await });
}

/// Background tasks stopped together on shutdown.
struct Tasks<'a> {
    stop: &'a CancellationToken,
    set: &'a mut JoinSet<()>,
}

/// The leader-elected jobs, registered on every role; the scheduler elects only those `role`
/// runs (admin jobs are admin only).
fn scheduler(
    boot: &Bootstrap,
    pools: &PgPools,
    billing: &PgBillingRepo,
    lock: PgJobLock,
    keyring: KeyRing,
    role: Role,
) -> Result<JobScheduler<PgJobLock, PgJobRunRepo, SystemClock>, StartupError> {
    let cfg = &boot.loaded.config;
    let registry = PgInstanceRegistry::new(pools);
    let mut jobs = JobScheduler::new(
        lock,
        PgJobRunRepo::new(pools),
        SystemClock,
        role,
        ELECTION_INTERVAL,
    );
    jobs.register(Box::new(HeartbeatCleanupJob {
        registry: registry.clone(),
        ttl: cfg.heartbeat.ttl,
    }));
    jobs.register(Box::new(IdempotencyCleanup {
        repo: PgIdempotencyRepo::new(pools),
    }));
    jobs.register(Box::new(KekRewrapJob {
        store: PgKekStore::new(pools),
        deks: PgWrappedDekRepo::new(pools),
        registry,
        envelope: keyring,
        ttl: cfg.heartbeat.ttl,
        batch: REWRAP_BATCH,
    }));
    if let (Some(source), Some(refresh)) = (boot.catalog_source.clone(), &cfg.catalog.refresh) {
        jobs.register(Box::new(CatalogRefreshJob {
            source,
            store: PgCatalogStore::new(pools, Arc::new(UlidGen)),
            limits: IntegrityLimits::default(),
            interval: refresh.interval,
            specs: Arc::clone(&boot.specs),
        }));
    }
    let retention = &cfg.billing.retention;
    jobs.register(Box::new(PartitionMaintenance {
        repo: PgPartitionMaintenance::new(
            pools,
            cfg.billing.partition_lock_timeout,
            Arc::new(UlidGen),
        ),
        clock: SystemClock,
        ahead_months: DEFAULT_AHEAD_MONTHS,
        retention_months: retention.spend_events,
        max_bytes: retention.spend_events_max_bytes.map(NonZeroU64::get),
        month_margin: retention.month_margin,
    }));
    // `archive_age` and `PtuAccrual::new` repeat checks `bootstrap_config` already passed; their
    // errors cannot occur here and are mapped only because the types are fallible.
    let older_than =
        cfg.billing
            .archive_age()
            .map_err(fail(SCHEDULER, Exit::Config, "config_invalid"))?;
    jobs.register(Box::new(BillingArchive {
        repo: billing.clone(),
        older_than,
        batch: DEFAULT_ARCHIVE_BATCH,
    }));
    jobs.register(Box::new(KeyLifecycle {
        repo: PgKeyRepo::new(pools),
        clock: SystemClock,
        ids: UlidGen,
        policy: cfg.keys.rotation_policy(),
        batch: KEY_LIFECYCLE_BATCH,
    }));
    let ptu = PtuAccrual::new(
        billing.clone(),
        SystemClock,
        UlidGen,
        cfg.billing.accrual_lookback_days,
        older_than,
    )
    .map_err(fail(SCHEDULER, Exit::Config, "config_invalid"))?;
    jobs.register(Box::new(ptu));
    jobs.register(Box::new(PriceBackfill {
        repo: PgPricingRepo::new(pools),
        ids: UlidGen,
        retention: MONTH_BOUND.saturating_mul(retention.spend_events.saturating_add(1)),
        batch: PRICE_BACKFILL_BATCH,
    }));
    Ok(jobs)
}

/// Billing recovery (a local loop, D8) and the uncertain-backlog guard (D9) on the roles that
/// admit requests. The guard's admission check is consumed by the P3 request path; until then
/// the guard handle is dropped and only its refresh runs, recording the `uncertain_backlog`
/// alerts. The recovery loop and the refresh (which owns its alert writes) are background tasks:
/// joined on shutdown within the grace period, aborted after it.
fn billing_loops(
    cfg: &BootstrapConfig,
    billing: PgBillingRepo,
    instance: InstanceId,
    role: Role,
    pg_health: PgHealthReceiver,
    tasks: Tasks<'_>,
) {
    if !matches!(role, Role::All | Role::DataPlane) {
        return;
    }
    let Tasks { stop, set } = tasks;
    let (_guard, refresh) =
        BacklogGuard::new(billing.clone(), cfg.billing.backlog_config(), stop.clone());
    set.spawn(refresh);
    set.spawn(RecoveryLoop::run(
        billing,
        instance,
        pg_health,
        cfg.billing.recovery_config(),
        stop.clone(),
    ));
}

/// Inputs of the per-instance loops.
struct Loops<'a> {
    heartbeat: InstanceHeartbeat,
    snapshot: SnapshotHandle,
    redis: RedisClient,
    /// Where every PostgreSQL probe result also goes (billing recovery, R6).
    pg_health: PgHealthSender,
    log: LogHandle,
    path: &'a Path,
}

/// Starts the scheduler and the loops every role runs: heartbeat, readiness probes and
/// publisher, configuration hot reload.
fn spawn_tasks(
    boot: &Bootstrap,
    pools: &PgPools,
    jobs: JobScheduler<PgJobLock, PgJobRunRepo, SystemClock>,
    loops: Loops<'_>,
    readiness: &ReadinessPair,
    tasks: Tasks<'_>,
) {
    let cfg = &boot.loaded.config;
    let Tasks { stop, set } = tasks;
    set.spawn(jobs.run(stop.clone()));
    set.spawn(HeartbeatLoop::run(
        PgInstanceRegistry::new(pools),
        loops.heartbeat,
        loops.snapshot,
        readiness.handle.watch(),
        Arc::clone(&readiness.writer),
        cfg.heartbeat.interval,
        stop.clone(),
    ));
    set.spawn(probe_loop(
        Probes {
            writer: Arc::clone(&readiness.writer),
            pg_health: loops.pg_health,
            pools: pools.clone(),
            required: cfg.postgres.durability,
            redis: loops.redis,
            interval: cfg.readiness.probe_interval,
            timeout: cfg.readiness.probe_timeout,
        },
        stop.clone(),
    ));
    set.spawn(run_publisher(
        readiness.handle.clone(),
        PUBLISH_INTERVAL,
        stop.clone(),
    ));
    let watcher = ConfigWatcher::new(loops.path.to_owned(), &boot.loaded, loops.log);
    set.spawn(watcher.run(stop.clone()));
}

/// What the readiness probe loop probes and where it reports.
struct Probes {
    writer: Arc<ReadinessWriter>,
    pg_health: PgHealthSender,
    pools: PgPools,
    required: Durability,
    redis: RedisClient,
    interval: Duration,
    timeout: Duration,
}

/// Feeds readiness: the durability check and persistence probe of PostgreSQL, and the Redis
/// connection state. Each PostgreSQL result is also sent to the billing recovery feed (R6).
async fn probe_loop(probes: Probes, stop: CancellationToken) {
    let Probes {
        writer,
        pg_health,
        pools,
        required,
        redis,
        interval,
        timeout,
    } = probes;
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
        pg_health.send(postgres.clone());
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
        connection_builder(&cfg.server),
        cfg.server.header_read_timeout,
        cfg.server.shutdown_grace,
        stop.clone(),
    ));
    Ok((stop, task))
}

/// HTTP/1.1 and HTTP/2 (h2c, prior knowledge) with the configured per-connection limits.
fn connection_builder(server: &ServerSection) -> AutoBuilder<TokioExecutor> {
    let mut builder = AutoBuilder::new(TokioExecutor::new());
    builder
        .http1()
        .timer(TokioTimer::new())
        .header_read_timeout(server.header_read_timeout)
        .max_buf_size(server.http1.max_buf_size);
    let http2 = &server.http2;
    builder
        .http2()
        .timer(TokioTimer::new())
        .keep_alive_interval(http2.keep_alive_interval)
        .keep_alive_timeout(http2.keep_alive_timeout)
        .max_concurrent_streams(http2.max_concurrent_streams.get())
        .max_header_list_size(http2.max_header_list_size.get());
    builder
}

/// Accepts connections until `stop`, then closes the listener and waits up to `grace` for
/// in-flight requests. A connection whose first request head (either protocol, protocol
/// detection included) has not reached the router within `first_request_timeout` is dropped.
async fn serve(
    listener: TcpListener,
    router: Router,
    builder: AutoBuilder<TokioExecutor>,
    first_request_timeout: Duration,
    grace: Duration,
    stop: CancellationToken,
) {
    let graceful = GracefulShutdown::new();
    let builder = Arc::new(builder);
    loop {
        let accepted = tokio::select! {
            () = stop.cancelled() => break,
            accepted = listener.accept() => accepted,
        };
        match accepted {
            Ok((stream, _)) => {
                let builder = Arc::clone(&builder);
                let router = router.clone();
                let watcher = graceful.watcher();
                tokio::spawn(async move {
                    let first_request = CancellationToken::new();
                    let seen = first_request.clone();
                    let service = TowerToHyperService::new(router.map_request(
                        move |request: http::Request<Incoming>| {
                            seen.cancel();
                            request
                        },
                    ));
                    let connection =
                        watcher.watch(builder.serve_connection(TokioIo::new(stream), service));
                    // Dropping the connection future closes the socket and leaves the drain set.
                    tokio::select! {
                        result = connection => {
                            if let Err(error) = result {
                                tracing::debug!(%error, "http connection closed with an error");
                            }
                        }
                        () = first_request_deadline(&first_request, first_request_timeout) => {
                            tracing::debug!("http connection sent no request in time; closed");
                        }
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

impl Lifecycle {
    /// Unready first, then: stop accepting and drain HTTP, stop every background task (the
    /// scheduler releases its locks; tasks still running after `grace` are aborted), close the
    /// lock session and the pools. Only what was started is stopped.
    async fn shutdown(mut self) -> ExitCode {
        if let Some(readiness) = &self.readiness {
            readiness.set_shutting_down();
        }
        if let Some((stop, task)) = self.http.take() {
            stop.cancel();
            if let Err(error) = task.await {
                tracing::error!(%error, "http server task failed");
            }
        }
        self.background_stop.cancel();
        let background = &mut self.background;
        if tokio::time::timeout(self.grace, join_all(background))
            .await
            .is_err()
        {
            tracing::warn!(grace = ?self.grace, "background_stop_timeout: aborting remaining tasks");
            self.background.abort_all();
            join_all(&mut self.background).await;
        }
        if let Some(lock) = &self.lock {
            lock.close().await;
        }
        let closed = match &self.pools {
            Some(pools) => pools.close().await,
            None => Ok(()),
        };
        match closed {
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

async fn join_all(tasks: &mut JoinSet<()>) {
    while let Some(done) = tasks.join_next().await {
        if let Err(error) = done
            && !error.is_cancelled()
        {
            tracing::error!(%error, "background task failed");
        }
    }
}

/// Completes `timeout` after it is called unless `first_request` is cancelled first, in which
/// case it never completes.
async fn first_request_deadline(first_request: &CancellationToken, timeout: Duration) {
    tokio::select! {
        () = first_request.cancelled() => std::future::pending().await,
        () = tokio::time::sleep(timeout) => {}
    }
}
