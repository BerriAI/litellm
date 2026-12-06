//! Composition root: startup in the order of design §8.12 (plan D30, D40), the background tasks
//! every role runs, the HTTP listener and graceful shutdown.
//!
//! Each completed step logs INFO `startup_step = <name>`; a failed one logs ERROR
//! `startup_failed` with `step` and `error_kind` and maps to the exit code of D30.

use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU32, NonZeroU64};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::ConnectInfo;
use futures_util::FutureExt;
use futures_util::future::BoxFuture;
use hyper::body::Incoming;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto::Builder as AutoBuilder;
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use litellm_api_http::claude_code_gateway;
use litellm_api_http::inbound::{self, Plane};
use litellm_api_http::inference::{self as inference_http, AuthHeaderNames, Edge};
use litellm_api_http::metrics as metrics_http;
use litellm_api_http::ops::{self, DrainState};
use litellm_api_http::skills_local;
use litellm_app::admin::billing_import::{BillingImport, ImportItemStatus, ImportedOperation};
use litellm_app::admin::exports::{SpendExportCleanup, SpendExportJob};
use litellm_app::admission::backlog::BacklogGuard;
use litellm_app::admission::degrade::LocalLimiter;
use litellm_app::admission::{AdmissionConfig, AdmissionParts, AdmissionService};
use litellm_app::agents::{AgentReach, SystemTeamSealer};
use litellm_app::alerting::{AlertSidecar, DbFailure};
use litellm_app::auth::Authenticator;
use litellm_app::billing::{ExpiredOpHook, RecoveryLoop};
use litellm_app::cache::ResponseCache;
use litellm_app::cache::retention::{RetentionDefaults, SnapshotRetention};
use litellm_app::catalog::CatalogRefreshJob;
use litellm_app::catalog::{SnapshotBetaPlacements, SnapshotPrices};
use litellm_app::config::seed::{SeedError, SeedImporter};
use litellm_app::config::{ConfigSnapshotSource, ReloadError, Reloader, SnapshotHandle};
use litellm_app::end_users::EndUserCache;
use litellm_app::guardrails::billing::GuardrailAttached;
use litellm_app::guardrails::binder::GuardrailTranscriptionCheck;
use litellm_app::inference::models::Models;
use litellm_app::inference::{
    AttachedRuntime, BoundedCache, CredentialResolver, PipelineServices, RbacCapabilities,
    Tokenizers,
};
use litellm_app::integrations::{
    ContentRecorder, PayloadStore, PolicyEventControls, SnapshotPolicies,
};
use litellm_app::jobs::{
    ActiveProbe, BillingArchive, DEFAULT_AHEAD_MONTHS, DEFAULT_ARCHIVE_BATCH, IdempotencyCleanup,
    JobScheduler, KeyLifecycle, MODEL_INFO_PERIOD, ModelDiscovery, ModelInfoCache,
    ModelInfoRefresh, PartitionMaintenance, PlatformRetention, PlatformRetentionDays,
    PriceBackfill, ProbeServices, PtuAccrual, partitions_ahead,
};
use litellm_app::license::{GateCounters, LicenseHandle, RuntimeGate};
use litellm_app::mcp::semantic_filter::{
    FilterLimits, Late, LogAlerts, McpToolSource, SemanticFilterAttached, ToolEmbedder,
    UnbookedEmbedder,
};
use litellm_app::mcp::settings::SettingsService;
use litellm_app::ops::edge::{EventLogGate, EventLogThrottle, SharedStatus};
use litellm_app::ops::readiness::run_publisher;
use litellm_app::ops::{
    HeartbeatCleanupJob, HeartbeatLoop, PgHealthFeed, PgHealthReceiver, PgHealthSender,
    PostgresHealth, Readiness, ReadinessConfig, ReadinessHandle, ReadinessWriter, RedisHealth,
};
use litellm_app::platform::beta_headers::{
    BetaHeaderLimits, BetaHeadersRefreshJob, summary_of as beta_headers_summary,
};
use litellm_app::platform::skills::SkillEdge;
use litellm_app::providers::aliases::{AliasTable, AliasedSource, CapabilitySwitches};
use litellm_app::providers::attestation::{ProviderSpecReview, ServedSpecs};
use litellm_app::resources::BindingSealer;
use litellm_app::responses::ResponseStore;
use litellm_app::responses::background::BackgroundRegistry;
use litellm_app::responses::{ResponsesService, StoredResponses};
use litellm_app::router::Router as CallRouter;
use litellm_app::router::budget_window::BudgetWindows;
use litellm_app::router::deployment_metrics::{DeploymentCapacitySource, DeploymentStateSource};
use litellm_app::router::health::HealthView;
use litellm_app::router::queue::QueueRuntime;
use litellm_app::router::smart::adaptive::{AdaptiveAccumulator, AdaptiveFlusher, FLUSH_PERIOD};
use litellm_app::router::smart::embeddings_job::RouterEmbeddingsJob;
use litellm_app::sandbox::HarnessReaper;
use litellm_app::secrets::kek::KekRewrapJob;
use litellm_app::secrets::{CredentialService, PlaintextCache, TeamSealer};
use litellm_app::session_summary::SessionSummaries;
use litellm_app::uploads::BodyLimits;
use litellm_app::{OsRandom, SystemClock, UlidGen};
use litellm_domain::cost::catalog::IntegrityLimits;
use litellm_domain::ids::{
    AgentId, ApiKeyId, CredentialId, DeploymentId, EventId, GrantId, InstanceId, McpServerId,
    MembershipId, ModelGroupId, OrgId, ProjectId, PromptId, SearchToolId, TeamId,
};
use litellm_domain::secret_ref::{SecretField, SecretRef};
use litellm_infra_cache_memory::MemoryCache;
use litellm_infra_catalog::embedded::{self, EMBEDDED_BETA_HEADERS, EMBEDDED_PRICE_CATALOG};
use litellm_infra_catalog::remote::RemoteCatalogSource;
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_infra_cloud_auth::rds::RdsTokenIssuer;
use litellm_infra_http::k8s::K8sObserver;
use litellm_infra_http::ws::HttpSocketDialer;
use litellm_infra_http::{HttpClients, SystemResolver};
use litellm_infra_integrations_finops::spend_export::SpendExportEncoders;
use litellm_infra_postgres::adaptive::PgAdaptiveStore;
use litellm_infra_postgres::admin_models::PgModelAdminRepo;
use litellm_infra_postgres::agents::{PgAgentGrants, PgAgentRepo};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::auth::PgPrincipalRepo;
use litellm_infra_postgres::autorouter_baseline::PgAutorouterBaselineStore;
use litellm_infra_postgres::beta_headers::PgBetaHeaderRepo;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::durability::{self, Durability, DurabilityStatus};
use litellm_infra_postgres::end_users::PgEndUserRepo;
use litellm_infra_postgres::error::PoolError;
use litellm_infra_postgres::event_log::PgEventPayloads;
use litellm_infra_postgres::health_checks::PgHealthChecks;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::jobs::{PgJobLock, PgJobRunRepo};
use litellm_infra_postgres::kek::{PgKekStore, PgWrappedDekRepo};
use litellm_infra_postgres::keys::PgKeyRepo;
use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
use litellm_infra_postgres::mcp_settings::PgMcpSettingsRepo;
use litellm_infra_postgres::models::PgDiscoveryRepo;
use litellm_infra_postgres::partitions::{PartitionedTable, PgPartitionMaintenance};
use litellm_infra_postgres::platform_stats::PgPlatformStats;
use litellm_infra_postgres::pool_auth::{
    DbEndpoint, DbToken, DbTokenSource, PgCredential, RdsIamConfig,
};
use litellm_infra_postgres::pool_watchdog::{PoolWatchdog, RebuildReason, WatchdogConfig};
use litellm_infra_postgres::pools::{self, PgPools, failure_class};
use litellm_infra_postgres::pricing::PgPricingRepo;
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_infra_postgres::provider_budgets::PgProviderBudgetRepo;
use litellm_infra_postgres::provider_connections::PgPersonalConnections;
use litellm_infra_postgres::responses::PgResponseRepo;
use litellm_infra_postgres::restore_gate::{Applied, PgRestoreGate, Resource, ResourceState};
use litellm_infra_postgres::router_embeddings::PgRouterEmbeddings;
use litellm_infra_postgres::schema::{
    InitError, InitOutcome, SCHEMA_SHA256, SchemaError, init_empty, verify_schema,
};
use litellm_infra_postgres::scrape_stats::{PgJobRunStats, PgLedgerStats};
use litellm_infra_postgres::search_tools::PgSearchToolRepo;
use litellm_infra_postgres::seed::PgSeedRepo;
use litellm_infra_postgres::smart_rollups::PgSmartRollupStore;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_postgres::spec_attestations::PgSpecAttestationRepo;
use litellm_infra_postgres::spend_exports::PgSpendExports;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_postgres::telemetry_reports::PgTelemetryReportStore;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_providers_anthropic::{BetaPolicy, SkillsDeps};
use litellm_infra_providers_compat::adapter::CompatDeps;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_providers_google::GoogleNativeDeps;
use litellm_infra_providers_media::riva::RivaDeps;
use litellm_infra_providers_native::ollama::OllamaDeps;
use litellm_infra_providers_openai::OpenAiDeps;
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisEmbeddingIndex, RedisEventWake, RedisHealthStore, RedisLimiter,
    RedisMode, RedisSessionSummaries, RedisStatus,
};
use litellm_infra_redis::{RedisBudgetWindow, RedisPersonalTokens, RedisPriorityQueue};
use litellm_infra_secrets::provenance::KeyRingSealer;
use litellm_infra_secrets::{BootstrapSecrets, KeyRing, Resolver};
use litellm_infra_telemetry::budget_sources::{COUNTS_TTL, OrgBudgetSource, PlatformCountsSource};
use litellm_infra_telemetry::export::{ExportSource, ExportStats};
use litellm_infra_telemetry::ledger_sources::{LEDGER_TTL, LedgerSource};
use litellm_infra_telemetry::listener::{MetricsTls, ServeConfig, serve as serve_metrics};
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_infra_telemetry::otlp::{
    LegacyOtel, OtlpConfig, OtlpExporter, OtlpHeaders, legacy_otel,
};
use litellm_infra_telemetry::sentry::{SentryClient, SentryConfig, install_panic_hook};
use litellm_infra_telemetry::{LogConfig, LogHandle, init_global};
use litellm_infra_tokenizer::{builtin_names, load_builtin};
use litellm_ports::admin::ModelAdminRepo;
use litellm_ports::alerting::{DbFailureClass, OpsAlertWriter};
use litellm_ports::billing_import::BillingImportRepo;
use litellm_ports::blob::SealFailure;
use litellm_ports::catalog::{CatalogStore, CatalogStoreError, DocKind, StoredSpec};
use litellm_ports::clock::Clock;
use litellm_ports::clock::{IdGen, RandomDraw};
use litellm_ports::config::{SeedRepoError, SnapshotError};
use litellm_ports::health::HealthStore;
use litellm_ports::idempotency::IdempotencyLedger;
use litellm_ports::keys::{KeyRepo, KeyWrite};
use litellm_ports::mcp::McpServerRepo;
use litellm_ports::ops::{InstanceHeartbeat, InstanceRegistry, RegistryError, Role};
use litellm_ports::passthrough::PassthroughCredentials;
use litellm_ports::platform::{AgentRepo, AgentSealer, PromptRepo, SearchToolRepo};
use litellm_ports::provider::{PriceLookup, ProviderId, ProviderRegistry};
use litellm_ports::secrets::KekId;
use litellm_ports::secrets::{KekStore, SecretResolver};
use litellm_ports::session::SocketDialer;
use litellm_ports::spec_attestation::SpecAttestationRepo;
use litellm_ports::telemetry::{PlatformMetrics, PlatformStats, ServiceMetrics};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_ports::tenancy::{CascadeMode, TenancyRepo};
use litellm_util::secret::SecretValue;
use rand::RngCore as _;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tower::ServiceExt;

use crate::config::{
    self, BillingSection, BootstrapConfig, LoadedConfig, MetricsSection, OtlpSection,
    POSTGRES_LISTEN_URL, POSTGRES_READ_REPLICA_URL, POSTGRES_URL, REDIS_URL, RdsIamSection,
    RedisTopology, SentrySection, ServerSection, TASK_CONFIG_RELOADER, TASK_CONFIG_WATCHER,
    TASK_HEARTBEAT, TASK_READINESS_PROBE, TASK_READINESS_PUBLISHER, TASK_SCHEDULER, UrlKind,
    check_drain_token, check_master_key, check_metrics_token, redis_node_key,
};
use crate::console_assets;
use crate::hot_reload::ConfigWatcher;
use crate::identity_wiring::{self, Api, Identity, IdentityParts, PgAdminAuth, PgGate};
use crate::mcp_gateway;
use crate::mcp_wiring;
use crate::models_wiring;
use crate::ops_wiring::{self, OpsParts};
use crate::p4_wiring::{self, Draining, Families, Surface, SurfaceParts};
use crate::p8_wiring::{self, CoreParts, P8, P8Parts};
use crate::p9_wiring;
use crate::pricing_wiring;
use crate::providers::{self, NativeDeps, ProductionCredentials};
use crate::signals::ShutdownSignals;
use litellm_infra_providers_compat::appended::AppendedSpecs;

const BOOTSTRAP_CONFIG: &str = "bootstrap_config";
const SECRETS_KEK: &str = "secrets_kek";
const POSTGRES: &str = "postgres";
const REDIS: &str = "redis";
const LISTEN: &str = "listen";
const SNAPSHOT_LOAD: &str = "snapshot_load";
const BACKLOG_DRAIN: &str = "backlog_drain";
pub(crate) const LICENSE_EVALUATION: &str = "license_evaluation";
pub(crate) const SCHEDULER: &str = "scheduler";
const HTTP_LISTEN: &str = "http_listen";
const READY: &str = "ready";
const PLATFORM_EXPORT: &str = "platform_export";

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
pub(crate) enum Exit {
    Other,
    Config,
    Schema,
    Dependency,
}

impl Exit {
    pub(crate) fn code(self) -> ExitCode {
        ExitCode::from(match self {
            Exit::Other => 1,
            Exit::Config => 2,
            Exit::Schema => 3,
            Exit::Dependency => 4,
        })
    }
}

/// A failed startup step. `error` is the rendering of an error type that carries no secret.
pub(crate) struct StartupError {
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
pub(crate) fn fail<E: std::fmt::Display>(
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

/// `db init`: installs the schema into an empty database (design §8.27.4). The same full
/// configuration load and secret resolution as startup; no other startup step runs. A database
/// that already holds this binary's schema is left untouched and succeeds (nothing is executed);
/// any other non-empty database is refused (exit 2), because upgrades never run DDL (§9).
pub(crate) async fn db_init(path: &Path) -> ExitCode {
    let log = match init_global(&LogConfig::default()) {
        Ok(log) => log,
        Err(error) => {
            eprintln!("cannot initialize logging: {error}");
            return Exit::Other.code();
        }
    };
    match run_db_init(path, &log).await {
        Ok(code) => code,
        Err(error) => error.report(),
    }
}

async fn run_db_init(path: &Path, log: &LogHandle) -> Result<ExitCode, StartupError> {
    let boot = bootstrap(path, log)?;
    let cfg = &boot.loaded.config;
    let secrets = secrets_kek(cfg, &boot.http).await?;
    let pools = PgPools::connect_with(
        &cfg.postgres.pools_config(
            secrets.pg_url.clone(),
            secrets.read_replica_url.clone(),
            "litellm_db_init".to_owned(),
        ),
        secrets.pg_credential.clone(),
    )
    .await
    .map_err(fail(POSTGRES, Exit::Dependency, "postgres_unreachable"))?;
    let initialized = init_empty(pools.admin()).await;
    if let Err(error) = pools.close().await {
        tracing::warn!(%error, "postgres_pools_close_failed");
    }
    match initialized {
        Ok(InitOutcome::Created) => {
            tracing::info!(schema_sha256 = SCHEMA_SHA256, "schema_created");
            println!("schema created");
            Ok(ExitCode::SUCCESS)
        }
        Ok(InitOutcome::AlreadyInitialized) => {
            tracing::info!(schema_sha256 = SCHEMA_SHA256, "schema_already_initialized");
            println!("schema already initialized; nothing was executed");
            Ok(ExitCode::SUCCESS)
        }
        Err(error @ InitError::NotEmpty { .. }) => {
            Err(fail(POSTGRES, Exit::Config, "database_not_empty")(format!(
                "{error}; db init only installs into an empty database, rebuild or restore it as described in design section 9"
            )))
        }
        Err(error @ InitError::Db(_)) => {
            Err(fail(POSTGRES, Exit::Dependency, "schema_init_failed")(
                error,
            ))
        }
    }
}

/// `billing-import --file <jsonl> --actor <email>`: the use case of `POST /admin/v1/billing-imports`
/// over a file of ledger records (one JSON object per line). Only with `billing.maintenance = true`;
/// the actor must be an active `platform_admin` of the database. One result line per record goes to
/// stdout; the exit code is 0 only when every record was imported or already imported.
pub(crate) async fn billing_import(path: &Path, file: &Path, actor_email: &str) -> ExitCode {
    let log = match init_global(&LogConfig::default()) {
        Ok(log) => log,
        Err(error) => {
            eprintln!("cannot initialize logging: {error}");
            return Exit::Other.code();
        }
    };
    match run_billing_import(path, file, actor_email, &log).await {
        Ok(code) => code,
        Err(error) => error.report(),
    }
}

async fn run_billing_import(
    path: &Path,
    file: &Path,
    actor_email: &str,
    log: &LogHandle,
) -> Result<ExitCode, StartupError> {
    let boot = bootstrap(path, log)?;
    let cfg = &boot.loaded.config;
    if !cfg.billing.maintenance {
        return Err(
            fail(BOOTSTRAP_CONFIG, Exit::Config, "maintenance_required")(
                "billing imports run only with billing.maintenance = true",
            ),
        );
    }
    let batch = read_import_file(file)?;
    let pools = maintenance_pools(&boot, cfg, "litellm_billing_import").await?;
    // The partitions of this month and the coming ones, so no record lands in the DEFAULT
    // partition; a record of an earlier month needs the partition the restored database has.
    ensure_partitions(&pools, &cfg.billing).await?;
    let import = BillingImport::new(
        PgBillingRepo::new(&pools, cfg.billing.billing_config(), Arc::new(UlidGen)),
        PgIdempotencyRepo::new(&pools),
        UlidGen,
        true,
        cfg.admin.limits.bulk_max_items,
    );
    let outcome = import_in_chunks(
        &import,
        actor_email,
        &batch,
        cfg.admin.limits.bulk_max_items,
    )
    .await;
    if let Err(error) = pools.close().await {
        tracing::warn!(%error, "postgres_pools_close_failed");
    }
    outcome
}

/// The records of `file`, one JSON object per non-empty line.
fn read_import_file(file: &Path) -> Result<Vec<ImportedOperation>, StartupError> {
    let invalid = fail(BOOTSTRAP_CONFIG, Exit::Config, "import_file_invalid");
    let text = std::fs::read_to_string(file)
        .map_err(|error| invalid(format!("{}: {error}", file.display())))?;
    let mut batch = Vec::new();
    for (number, line) in text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
    {
        let item = serde_json::from_str(line).map_err(|error| {
            fail(BOOTSTRAP_CONFIG, Exit::Config, "import_file_invalid")(format!(
                "line {}: {error}",
                number + 1
            ))
        })?;
        batch.push(item);
    }
    if batch.is_empty() {
        return Err(fail(BOOTSTRAP_CONFIG, Exit::Config, "import_file_invalid")(
            format!("{}: no records", file.display()),
        ));
    }
    Ok(batch)
}

/// Imports `batch` in chunks of at most `max_items`, printing one result line per record.
async fn import_in_chunks<R, I, G>(
    import: &BillingImport<R, I, G>,
    actor_email: &str,
    batch: &[ImportedOperation],
    max_items: usize,
) -> Result<ExitCode, StartupError>
where
    R: BillingImportRepo,
    I: IdempotencyLedger,
    G: IdGen,
{
    let actor = import
        .platform_admin_actor(actor_email)
        .await
        .map_err(fail(POSTGRES, Exit::Other, "import_refused"))?;
    let mut clean = true;
    for chunk in batch.chunks(max_items) {
        let results = import.import(&actor, chunk).await.map_err(fail(
            POSTGRES,
            Exit::Other,
            "import_refused",
        ))?;
        for result in &results {
            clean &= matches!(
                result.status,
                ImportItemStatus::Imported | ImportItemStatus::AlreadyImported
            );
            println!("{}", result.to_json());
        }
    }
    Ok(if clean {
        ExitCode::SUCCESS
    } else {
        Exit::Other.code()
    })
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
            let signal = tokio::select! {
                signal = signals.recv() => signal,
                never = life.supervise() => match never {},
            };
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

/// How often the notice that provider exchanges are recorded repeats.
const EXCHANGE_RECORDING_NOTICE_EVERY: Duration = Duration::from_secs(3600);

/// Reported name of a background task that panicked and is not one of the supervised loops.
const UNNAMED_TASK: &str = "background_task";

/// What has been started so far: startup fills it step by step, shutdown stops whatever is set.
struct Lifecycle {
    instance: InstanceId,
    /// The last completed startup step.
    last_step: Option<&'static str>,
    /// `server.shutdown_grace` once the configuration is loaded.
    grace: Duration,
    readiness: Option<Arc<ReadinessWriter>>,
    http: Option<(CancellationToken, JoinHandle<()>)>,
    /// Cancelled first at shutdown: the MCP streams this instance holds end and new ones are refused.
    mcp_drain: Option<CancellationToken>,
    metrics: Option<(CancellationToken, JoinHandle<()>)>,
    exports: Option<PlatformExport>,
    inference: Option<InferenceHandles>,
    background_stop: CancellationToken,
    background: JoinSet<()>,
    /// The supervised loops of `background` by task id; other tasks are not in it.
    task_names: BTreeMap<tokio::task::Id, &'static str>,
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
            mcp_drain: None,
            metrics: None,
            exports: None,
            inference: None,
            background_stop: CancellationToken::new(),
            background: JoinSet::new(),
            task_names: BTreeMap::new(),
            lock: None,
            pools: None,
        }
    }

    fn completed(&mut self, name: &'static str) {
        tracing::info!(startup_step = name, instance_id = %self.instance, "startup step completed");
        self.last_step = Some(name);
    }

    /// Polls the background set while the gateway serves; never resolves. A supervised loop that
    /// ends or panics before shutdown logs ERROR with its name and turns readiness off for good
    /// (fail closed): none of them is restarted, because each consumes state it owns once (the
    /// scheduler its leader locks, the heartbeat its registration, the reloader its feed), so a
    /// replacement instance is the only safe recovery. Any other task is reported only when it
    /// panics, since some legitimately return early.
    async fn supervise(&mut self) -> std::convert::Infallible {
        loop {
            match self.background.join_next_with_id().await {
                None => return std::future::pending().await,
                Some(done) => self.background_ended(done),
            }
        }
    }

    fn background_ended(&mut self, done: Result<(tokio::task::Id, ()), tokio::task::JoinError>) {
        let (id, outcome) = match done {
            Ok((id, ())) => (id, "ended"),
            Err(error) if error.is_panic() => (error.id(), "panicked"),
            Err(error) => (error.id(), "cancelled"),
        };
        let task = match self.task_names.remove(&id) {
            Some(name) => name,
            None if outcome == "panicked" => UNNAMED_TASK,
            None => return,
        };
        tracing::error!(
            task,
            outcome,
            "background_task_ended: the instance stops reporting ready"
        );
        if let Some(readiness) = &self.readiness {
            readiness.set_task_ended(task);
        }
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
    keyring: Arc<KeyRing>,
    resolver: Arc<Resolver>,
    pg_url: SecretValue,
    listen_url: SecretValue,
    read_replica_url: Option<SecretValue>,
    /// How every PostgreSQL connection authenticates: the URLs' own credential, or RDS IAM tokens
    /// (`[postgres.rds_iam]`).
    pg_credential: PgCredential,
    redis: RedisMode,
    /// `auth.master_key`, length-checked.
    master_key: Option<SecretValue>,
    /// `server.drain_token`, length-checked.
    drain_token: Option<SecretValue>,
    /// `telemetry.metrics.bearer_token_ref`, length-checked.
    metrics_bearer: Option<SecretValue>,
    /// The certificate and key of `telemetry.metrics.tls_cert_ref` and `tls_key_ref`.
    metrics_tls: Option<MetricsTls>,
    /// `[telemetry.otlp]` with its header values resolved, when an endpoint is set.
    otlp: Option<OtlpConfig>,
    /// `[telemetry.sentry]` with its DSN resolved, when one is set.
    sentry: Option<SentryConfig>,
    /// `alerting.spend_capture.openai.admin_key`, when the provider is configured.
    openai_bill_key: Option<SecretValue>,
}

/// Products of the `bootstrap_config` step.
struct Bootstrap {
    loaded: LoadedConfig,
    /// The checked text of the seed file, when `[seed] path` is set.
    seed: Option<String>,
    http: HttpClients,
    catalog_source: Option<RemoteCatalogSource>,
    /// The remote source of the beta header catalog; none runs on the embedded document only.
    beta_headers_source: Option<RemoteCatalogSource>,
    /// The built-in provider specs pinned with each activated price catalog version (D28).
    specs: Arc<[StoredSpec]>,
    /// The specs appended from `providers.spec_dirs` (design §7.4.6), pinned and served with them.
    appended: Arc<AppendedSpecs>,
    /// The built-in specs, validated, for the adapters.
    spec_set: SpecSet,
    /// The names the adapters answer to besides their ids.
    aliases: AliasTable,
    /// The body limit table of the routes that accept file bytes.
    limits: BodyLimits,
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
    tracing::info!(
        pdf_isolation = cfg.rag.isolation(),
        pdf_buffer_limit_bytes = cfg.rag.pdf_buffer_limit,
        pdf_max_concurrent = cfg.rag.pdf_max_concurrent,
        pdf_max_concurrent_per_org = cfg.rag.pdf_max_concurrent_per_org,
        pdf_worker_memory_mib = cfg.rag.pdf_worker_memory_mib,
        pdf_worker_cpu_seconds = cfg.rag.pdf_worker_cpu_seconds,
        pdf_worker_sandbox = cfg.rag.pdf_worker_sandbox().flag(),
        "pdf_extraction_configured"
    );
    if cfg.rag.pdf_worker_path.is_some() && !cfg!(target_os = "linux") {
        tracing::warn!(platform = std::env::consts::OS, "pdf_worker_unsandboxed");
    }
    tracing::info!(
        allowed_hosts = cfg.mcp.allowed_hosts.len(),
        allowed_origins = cfg.mcp.allowed_origins.len(),
        protocol_versions = cfg.mcp.protocol_versions.len(),
        session_idle_timeout_secs = cfg.mcp.session_idle_timeout.as_secs(),
        per_owner_session_cap = cfg.mcp.per_owner_session_cap,
        replay_window_secs = cfg.mcp.replay_window_secs,
        replay_max_events = cfg.mcp.replay_max_events,
        internal_cidrs = cfg.mcp.internal_cidrs.len(),
        allowed_clients = cfg.mcp.allowed_clients.len(),
        user_management_mode = cfg.mcp.user_management_mode,
        public_registry = cfg.mcp.public_registry.enabled,
        tool_prefix_separator = cfg.mcp.tool_prefix_separator,
        use_short_prefix = cfg.mcp.use_short_prefix,
        max_message_bytes = cfg.mcp.max_message_bytes,
        max_sse_event_bytes = cfg.mcp.max_sse_event_bytes,
        page_cap = cfg.mcp.page_cap,
        bridge_max_rounds = cfg.mcp.bridge_max_rounds,
        "mcp_configured"
    );
    tracing::info!(
        rate_limit_per_window = cfg.public_catalog.rate_limit_per_window,
        rate_limit_window_secs = cfg.public_catalog.rate_limit_window.as_secs(),
        tracked_addresses = cfg.public_catalog.tracked_addresses,
        offline = cfg.public_catalog.offline,
        blog_posts_remote = !cfg.public_catalog.blog_posts_url.is_empty(),
        autorouter_presets_remote = !cfg.public_catalog.autorouter_presets_url.is_empty(),
        release_check_remote = !cfg.public_catalog.release_feed_url.is_empty()
            && !cfg.public_catalog.release_notes_url.is_empty(),
        "public_catalog_configured"
    );
    report_legacy_otel_variables();
    life.completed(BOOTSTRAP_CONFIG);
    let secrets = secrets_kek(cfg, &boot.http).await?;
    life.completed(SECRETS_KEK);
    life.exports = Some(platform_export(&secrets, &boot, &log)?);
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
    let (pools, active_kek) =
        postgres(cfg, &secrets, &heartbeat, boot.seed.as_deref(), &boot.specs).await?;
    life.pools = Some(pools.clone());
    life.completed(POSTGRES);
    let attestations = PgSpecAttestationRepo::new(&pools);
    let attested = attestations.attested_hashes().await.map_err(fail(
        POSTGRES,
        Exit::Dependency,
        "spec_attestations_unreadable",
    ))?;
    boot.appended.refresh(&attested);
    let redis_config = cfg.redis.redis_config(secrets.redis.clone());
    let keys = KeySpace::new(&redis_config.key_prefix);
    let redis = RedisClient::connect_lazy(redis_config);
    let mcp_redis = redis.clone();
    let mcp_keys = keys.clone();
    life.completed(REDIS);
    let metrics = metrics_registry(cfg)?;
    if let Some(exports) = &life.exports {
        exports.register(&metrics);
    }
    let (reloader, snapshot) =
        load_config(cfg, &pools, &secrets, &metrics, boot.aliases.clone(), life).await?;
    let limiter = RedisLimiter::new(redis.clone(), keys.clone(), PERMIT_TTL);
    let auth = authenticator(cfg, &pools, limiter, &snapshot, secrets.master_key.clone())?;
    let credential_service = Arc::new(CredentialService::new(
        PgCredentialRepo::new(&pools),
        Arc::clone(&secrets.keyring),
        Arc::new(PlaintextCache::new(
            CREDENTIAL_PLAINTEXT_TTL,
            CREDENTIAL_PLAINTEXT_CAPACITY,
        )),
    ));
    let (license, license_writer) = LicenseHandle::new();
    let p8_core = p8_wiring::core(CoreParts {
        cfg,
        http: &boot.http,
        pools: &pools,
        credentials: &credential_service,
        resolver: &secrets.resolver,
        snapshot: &snapshot,
    });
    let mcp_credentials = mcp_gateway::credentials(mcp_gateway::CredentialParts {
        cfg,
        http: &boot.http,
        pools: &pools,
        keyring: &secrets.keyring,
        resolver: &secrets.resolver,
        snapshot: &snapshot,
        redis: &redis,
        keys: &keys,
        credentials: &credential_service,
    });
    let identity = identity_wiring::build(
        IdentityParts {
            cfg,
            http: &boot.http,
            pools: &pools,
            keyring: &secrets.keyring,
            resolver: &secrets.resolver,
            snapshot: &snapshot,
            redis: &redis,
            keys: &keys,
            credentials: &credential_service,
            authenticator: &auth,
            license,
            counters: Arc::new(GateCounters::default()),
            login_capture: Some(mcp_credentials.capture()),
            instance,
            logout_hook: mcp_credentials.logout_hook(),
        },
        license_writer,
        |gate| p8_core.invitation_delivery(gate),
    )
    .await?;
    mcp_credentials.attach(&identity);
    mcp_gateway::attach_admin_tokens(cfg, &pools, &secrets.resolver, &identity).await?;
    let end_users = Arc::new(EndUserCache::new(
        PgEndUserRepo::new(&pools, Arc::new(UlidGen)),
        END_USER_CACHE_TTL,
        END_USER_CACHE_CAPACITY,
    ));
    follow_invalidations(
        Arc::clone(&auth),
        Arc::clone(&end_users),
        &reloader,
        life.tasks(),
    );
    identity.follow(&snapshot, life.tasks());
    let stop = life.background_stop.clone();
    life.task_names.extend([spawn_supervised(
        &mut life.background,
        TASK_CONFIG_RELOADER,
        cfg.server.fault_end_task.as_deref(),
        reloader.run(stop),
    )]);
    identity.license_evaluation(cfg, &secrets.resolver).await;
    life.completed(LICENSE_EVALUATION);
    record_maintenance_trail(cfg, &pools, instance).await?;
    let readiness = readiness(cfg, &heartbeat, &snapshot);
    life.readiness = Some(Arc::clone(&readiness.writer));
    let lock = PgJobLock::connect(&secrets.listen_url, instance, &pools, ELECTION_INTERVAL)
        .await
        .map_err(fail(SCHEDULER, Exit::Dependency, "postgres_error"))?;
    life.lock = Some(lock.clone());
    let billing = PgBillingRepo::new(&pools, cfg.billing.billing_config(), Arc::new(UlidGen))
        .with_metrics(Arc::clone(&metrics) as Arc<dyn PlatformMetrics>);
    let health_store = Arc::new(RedisHealthStore::new(redis.clone(), keys.clone()));
    register_scrape_sources(&metrics, cfg, &pools, &snapshot, &health_store);
    let team_sealer = Arc::new(TeamSealer::new(
        Arc::clone(&secrets.keyring),
        PgTeamDekRepo::new(&pools),
        snapshot.clone(),
        TEAM_DEK_TTL,
        TEAM_DEK_CAPACITY,
    ));
    let delegated = providers::LateDelegated::default();
    let callers = caller_tokens(CallerParts {
        cfg,
        boot: &boot,
        pools: &pools,
        snapshot: &snapshot,
        redis: &redis,
        keys: &keys,
        credential_service: &credential_service,
        team_sealer: &team_sealer,
        delegated: delegated.clone(),
    })?;
    let providers = provider_services(
        &boot,
        &secrets,
        &snapshot,
        &metrics,
        &credential_service,
        callers,
    )?;
    check_disabled_providers(cfg, &providers.registry, &boot.aliases)?;
    let search_providers = p9_wiring::search_providers(&providers.registry);
    spec_reload_loop(&boot, attestations, p8_core.ops(), life.tasks());
    exchange_recording_notice(&boot, life.tasks());
    model_info_loop(
        cfg,
        role,
        &snapshot,
        &providers,
        Arc::clone(&metrics),
        life.tasks(),
    );
    let adaptive = Arc::new(AdaptiveAccumulator::default());
    adaptive_flush_loop(&pools, Arc::clone(&adaptive), life.tasks());
    let responses_store: Arc<dyn ResponseStore> = Arc::new(StoredResponses::new(
        PgResponseRepo::new(&pools),
        Arc::clone(&team_sealer),
    ));
    let mut jobs = scheduler(
        &boot,
        &pools,
        &billing,
        lock,
        Arc::clone(&secrets.keyring),
        role,
        UpstreamJobs {
            snapshot: snapshot.clone(),
            providers: &providers,
            health: Arc::clone(&health_store) as Arc<dyn HealthStore>,
            instance,
            ops: p8_core.ops(),
        },
    )?;
    for job in identity.jobs(&pools)? {
        jobs.register(job);
    }
    jobs.register(p9_wiring::prompt_sync_job(p9_wiring::PromptSyncParts {
        cfg,
        pools: &pools,
        http: &boot.http,
        credentials: &credential_service,
        resolver: &secrets.resolver,
        snapshot: &snapshot,
    }));
    let request_log = request_log_services(
        cfg,
        &pools,
        &team_sealer,
        Arc::clone(&metrics) as Arc<dyn ServiceMetrics>,
        p8_core.ops(),
        instance,
        role,
        &mut jobs,
        life.tasks(),
    )
    .await;
    let request_log_routes = request_log_routes(cfg, &pools, &identity, &team_sealer);
    let harness = p9_wiring::harness_service(p9_wiring::HarnessParts {
        cfg,
        pools: &pools,
        billing: &billing,
        snapshot: &snapshot,
        resolver: &secrets.resolver,
    })
    .await?;
    if let Some(service) = &harness {
        jobs.register(Box::new(HarnessReaper {
            service: Arc::clone(service),
        }));
        metrics.register_source(
            "harness_sessions",
            Arc::new(litellm_app::sandbox::HarnessSessionSource::new(
                litellm_infra_postgres::harness_sessions::PgHarnessSessionRepo::new(&pools),
            )),
        );
    }
    // The leader embeds through the inference pipeline, so only roles that serve one register it.
    let router_embedder = PipelineEmbedder::default();
    if matches!(role, Role::All | Role::DataPlane) {
        jobs.register(Box::new(RouterEmbeddingsJob {
            snapshot: snapshot.clone(),
            store: PgRouterEmbeddings::new(&pools),
            embedder: router_embedder.clone(),
        }));
    }
    let logged_content: Arc<dyn litellm_app::guardrails::logging::LoggedContent> =
        Arc::new(litellm_app::guardrails::logging::StoredContent::new(
            PayloadStore::new(
                Arc::clone(&team_sealer),
                PgEventPayloads::new(&pools),
                Arc::new(litellm_app::UlidGen),
                Arc::new(litellm_app::SystemClock),
            ),
            Arc::new(PgEventPayloads::new(&pools)),
        ));
    let shadow = p9_wiring::shadow_eval(
        p9_wiring::ShadowEvalParts {
            cfg,
            pools: &pools,
            redis: redis.clone(),
            keys: keys.clone(),
            snapshot: snapshot.clone(),
            sealer: Arc::clone(&team_sealer) as Arc<dyn litellm_ports::blob::ChunkSealer>,
            scopes: Arc::new(billing.clone()),
        },
        life.tasks(),
    );
    let rerun: litellm_app::plugins::runtime::Late<dyn litellm_app::plugins::rerun::RerunModel> =
        litellm_app::plugins::runtime::Late::default();
    let p8 = p8_wiring::build(
        P8Parts {
            logged_content,
            shadow_consumer: shadow.consumer.clone(),
            cfg,
            pools: &pools,
            redis: &redis,
            keys: &keys,
            snapshot: &snapshot,
            gate: identity.gate.clone(),
            admin_auth: identity.admin_auth(),
            metrics: Arc::clone(&metrics),
            instance,
            openai_bill_key: secrets.openai_bill_key.clone(),
            sealer: Arc::clone(&team_sealer) as Arc<dyn litellm_ports::blob::ChunkSealer>,
            rerun: rerun.clone(),
        },
        p8_core,
    )
    .await?;
    for job in p8.jobs() {
        jobs.register(job);
    }
    let mcp_admin = mcp_gateway::admin(
        mcp_gateway::AdminParts {
            cfg,
            http: &boot.http,
            pools: &pools,
            snapshot: &snapshot,
            redis: &mcp_redis,
            keys: &mcp_keys,
            instance,
            identity: &identity,
            credentials: mcp_credentials.clone(),
            credential_service: &credential_service,
            resolver: &secrets.resolver,
        },
        life.tasks(),
    )
    .await?;
    for job in mcp_admin.jobs {
        jobs.register(job);
    }
    metrics.register_source(
        "sandbox_instances",
        Arc::new(
            litellm_app::mcp::sandbox_instances::SandboxInstanceSource::new(
                litellm_infra_postgres::sandbox_view::SandboxInstancesView::new(&pools),
            ),
        ),
    );
    metrics.register_source(
        "jobs",
        Arc::new(jobs.metrics_source(Arc::new(PgJobRunStats::new(&pools)))),
    );
    let (pg_health, pg_health_feed) = PgHealthFeed::channel();
    let recovery_hooks = p4_wiring::recovery_hooks(&responses_store, cfg);
    let recovery_hooks_registered = recovery_hooks.len();
    let backlog = billing_loops(
        cfg,
        billing.clone(),
        instance,
        role,
        pg_health_feed,
        recovery_hooks,
        life.tasks(),
    );
    let probe_providers = Arc::clone(&providers.registry);
    let probe_credentials = Arc::clone(&providers.credentials) as Arc<dyn CredentialResolver>;
    let ops_providers = Arc::clone(&probe_providers);
    let ops_credentials = Arc::clone(&probe_credentials);
    let ops_health = Arc::clone(&health_store) as Arc<dyn HealthStore>;
    let ops_billing = billing.clone();
    let ops_keys = keys.clone();
    let ops_sealer = Arc::clone(&team_sealer);
    let model_registry = Arc::clone(&providers.registry);
    let agents_sealer = Arc::clone(&team_sealer);
    let cache_backends = p9_wiring::cache_backends(p9_wiring::CacheParts {
        cfg,
        http: &boot.http,
        resolver: &secrets.resolver,
        redis: &redis,
        keys: &keys,
    })
    .await?;
    if let Some(flusher) = cache_backends.write_flusher(cfg) {
        let tasks = life.tasks();
        let stop = tasks.stop.clone();
        tasks
            .set
            .spawn(async move { flusher.flush_periodically(stop.cancelled()).await });
    }
    let cache_layers = cache_backends.flush_layers();
    let cache_l2 = Arc::clone(&cache_backends.l2) as Arc<dyn litellm_ports::cache_admin::KeyDelete>;

    let plane_sealer = Arc::clone(&team_sealer);
    let plane_limiter = Arc::new(RedisLimiter::new(redis.clone(), keys.clone(), PERMIT_TTL));

    let vector_store_resources = p9_wiring::VectorStoreResourceParts {
        sealer: Arc::clone(&team_sealer) as Arc<dyn BindingSealer>,
        deleters: providers.families.deleters.clone(),
        cfg: cfg.resources.resources_config(),
    };
    let serving = match backlog {
        Some(backlog) => {
            let live = live_instances(&pools, cfg, life.tasks()).await;
            let code_runner = p9_wiring::code_exec_runner(cfg, &secrets.resolver).await?;
            let mut inference = inference(InferenceParts {
                boot: &boot,
                pools: &pools,
                secrets: &secrets,
                active_kek,
                snapshot: snapshot.clone(),
                api: Arc::clone(&identity.api),
                gate: identity.gate.clone(),
                auth_headers: identity.auth_headers(),
                redis: redis.clone(),
                keys,
                health_store,
                providers,
                team_sealer,
                responses_store,
                billing,
                end_users,
                backlog,
                instance,
                live,
                readiness: readiness.handle.clone(),
                metrics: Arc::clone(&metrics),
                router_embedder,
                shadow_staging: Arc::clone(&shadow.staging),
                shadow_calls: shadow.calls.clone(),
                harness,
                code_runner,
                p8: &p8,
                request_log: request_log.clone(),
                identity: &identity,
                credential_service: &credential_service,
                cache_backends,
                adaptive: Arc::clone(&adaptive),
                seats: Arc::clone(&auth) as Arc<dyn litellm_app::auth::OwnerSeats>,
                rerun: rerun.clone(),
            })?;
            life.inference = Some(inference.shutdown_handles());
            inference.surface.load_routes().await.map_err(fail(
                SCHEDULER,
                Exit::Dependency,
                "postgres_error",
            ))?;
            let Tasks { stop, set } = life.tasks();
            inference.surface.spawn(stop, set);
            let mcp = mcp_gateway::gateway(
                mcp_gateway::GatewayParts {
                    cfg,
                    http: &boot.http,
                    pools: &pools,
                    snapshot: &snapshot,
                    redis: &mcp_redis,
                    keys: &mcp_keys,
                    instance,
                    identity: &identity,
                    credentials: mcp_credentials,
                    credential_service: &credential_service,
                    resolver: &secrets.resolver,
                    admission: Arc::clone(&inference.mcp_admission),
                    filter_source: Arc::clone(&inference.filter_source),
                    guardrails: litellm_app::guardrails::mcp_hooks::GuardrailMcpHooks::new(
                        p8.guardrails(),
                        snapshot.clone(),
                    ),
                    auth_headers: identity.auth_headers(),
                    request_log: request_log.clone(),

                    metrics: Arc::clone(&metrics) as Arc<dyn litellm_ports::telemetry::McpMetrics>,
                    chat: Arc::new(litellm_app::subcall::SubCallRunner::new(Arc::clone(
                        &inference.services,
                    ))),
                    models: Arc::clone(&inference.edge.models),
                    delegated,
                },
                life.tasks(),
            )
            .await?;
            life.mcp_drain = Some(mcp.drain);
            // The chat route serves requests that name MCP tools of this gateway with the model and
            // tool loop; its round limit is `[mcp] bridge_max_rounds`.
            inference
                .edge
                .tool_loop
                .set(Arc::new(litellm_app::mcp::round::ToolLoopService::new(
                    Arc::clone(&inference.services),
                    mcp.bridge,
                    cfg.server
                        .public_base_url()
                        .map(|url| url.to_string())
                        .unwrap_or_default(),
                    litellm_app::mcp::bridge::LoopConfig {
                        max_rounds: cfg.mcp.bridge_max_rounds,
                    },
                )));
            inference.mcp = Some(mcp.router);
            tracing::info!(
                recovery_hooks = recovery_hooks_registered,
                max_background_executions = cfg.responses.responses_config().background.max_executions,
                realtime_max_turns = ?cfg.realtime.session_limits().max_turns,
                builtin_routes_first = cfg.passthrough.builtin_routes_first(),
                "p4_services_ready"
            );
            Some(inference)
        }
        None => None,
    };
    p8.start(role, life.tasks()).await;
    // An instance without a data plane serves the agent routes with the search by meaning refused.
    let agents_admin = serving.is_none().then(|| {
        p9_wiring::agents_admin_without_pipeline(p9_wiring::AgentsAdminParts {
            pools: &pools,
            http: &boot.http,
            cfg,
            identity: &identity,
            snapshot: &snapshot,
            sealer: Arc::clone(&agents_sealer),
            credentials: &credential_service,
            resolver: &secrets.resolver,
        })
    });
    // The policy previews and template helpers are management routes: roles `all` and `admin`.
    let policy_assist = matches!(role, Role::All | Role::Admin).then(|| {
        let parts = p9_wiring::PolicyAssistParts {
            pools: &pools,
            http: &boot.http,
            cfg,
            identity: &identity,
            snapshot: &snapshot,
            gate: Arc::new(identity.gate.clone()),
            runner: p8.runner(),
            guardrail_timeout: p8.default_timeout(),
        };
        match &serving {
            Some(serving) => p9_wiring::policy_assist_with_pipeline(
                parts,
                Arc::clone(&serving.services),
                life.tasks(),
            ),
            None => p9_wiring::policy_assist_without_pipeline(parts, life.tasks()),
        }
    });
    let admin_routes = p9_wiring::admin_routes(p9_wiring::AdminParts {
        identity: &identity,
        pools: &pools,
        credentials: &credential_service,
        resolver: &secrets.resolver,
        snapshot: &snapshot,
        prompt_limits: cfg.prompts.engine_limits(),
        search_providers: search_providers.clone(),
        search_max_fallbacks: cfg.search.max_fallbacks(),
        providers: probe_providers,
        provider_credentials: probe_credentials,
        team_sealer: Arc::clone(&agents_sealer),
        vector_store_resources,
        adaptive,
        seats: Arc::clone(&auth),
        smart: serving.as_ref().map_or_else(
            || {
                Arc::new(litellm_app::router::smart::hook::NoSmartRouting)
                    as Arc<dyn litellm_app::router::smart::hook::SmartRouting>
            },
            |serving| Arc::clone(&serving.services.smart),
        ),
        test_routing_timeout: cfg.smart_routing.test_routing_timeout,
        harness_session_ttl: p9_wiring::harness_session_ttl(cfg),
        beta_headers: p9_wiring::BetaHeadersParts {
            source: boot.beta_headers_source.clone(),
            limits: BetaHeaderLimits {
                min_retained_permille: cfg.catalog.beta_headers.min_retained_permille,
            },
        },
    });
    let ops_routes = ops_wiring::routes(OpsParts {
        identity: &identity,
        cfg,
        pools: &pools,
        http: boot.http.clone(),
        redis: redis.clone(),
        keys: ops_keys,
        readiness: readiness.handle.clone(),
        health: ops_health,
        billing: ops_billing,
        instance,
        snapshot: snapshot.clone(),
        providers: ops_providers,
        credentials: ops_credentials,
        kek_ids: secrets.keyring.kek_ids(),
        credential_service: Arc::clone(&credential_service),
        team_sealer: ops_sealer,
        metrics: Arc::clone(&metrics) as Arc<dyn ServiceMetrics>,
        cache_layers,
        cache_l2,

        secrets: Arc::clone(&secrets.resolver),
    })?;
    let model_routes = models_wiring::routes(models_wiring::ModelsParts {
        cfg,
        identity: &identity,
        pools: &pools,
        http: &boot.http,
        credentials: &credential_service,
        snapshot: &snapshot,
        registry: &model_registry,
        aliases: &boot.aliases,
    })?;
    let search_routes = serving.as_ref().map(|inference| {
        let plane = p9_wiring::platform_plane(p9_wiring::PlatformPlaneParts {
            pools: &pools,
            services: Arc::clone(&inference.services),
            edge: &inference.edge,
            identity: &identity,
            sealer: plane_sealer,
            limiter: plane_limiter,
            skills_per_minute: cfg.passthrough.anonymous_per_minute(),
        });
        let routes = p9_wiring::search_routes(
            &pools,
            &inference.services,
            &inference.edge,
            search_providers,
            cfg.search.retry(),
            cfg.search.max_fallbacks(),
        )
        .merge(plane.routes)
        .merge(p9_wiring::trace_routes(
            &pools,
            &inference.services,
            &inference.edge,
            litellm_app::platform::traces::TraceConfig {
                retention_days: cfg.retention.request_log_days,
                max_spans: cfg.request_log.trace_max_spans,
            },
            cfg.request_log.query_statement_timeout,
        ))
        .merge(p9_wiring::workflow_routes(
            &pools,
            &inference.services,
            &inference.edge,
        ))
        .merge(p9_wiring::compliance_routes(
            &inference.services,
            &inference.edge,
        ))
        .merge(p9_wiring::telemetry_routes(
            &inference.services,
            &inference.edge,
            cfg.inference.claude_code_telemetry_max_bytes(),
        ));
        (routes, plane.skills)
    });
    let loops = Loops {
        heartbeat,
        snapshot,
        redis,
        sidecar: p8.sidecar(),
        pg_health,
        metrics: Arc::clone(&metrics) as Arc<dyn ServiceMetrics>,
        log,
        path,
    };
    let supervised = spawn_tasks(&boot, &pools, jobs, loops, &readiness, life.tasks());
    life.task_names.extend(supervised);
    life.completed(SCHEDULER);
    let admin_mcp = cfg.admin_mcp.enabled.then(|| AdminMcpMount {
        auth: identity.admin_auth(),
        gate: Arc::new(identity.gate.clone()),
    });
    life.http = Some(
        http_listen(
            cfg,
            role,
            readiness.handle.clone(),
            serving,
            search_routes,
            admin_mcp,
            identity
                .surfaces()
                .merge(p8.surfaces())
                .merge(admin_routes)
                .merge(mcp_admin.router)
                .merge(mcp_wiring::admin_routes(mcp_wiring::McpAdminParts {
                    cfg: &cfg.mcp,
                    identity: &identity,
                    pools: &pools,
                    redis: &mcp_redis,
                    keys: &mcp_keys,
                }))
                .merge(ops_routes)
                .merge(request_log_routes)
                .merge(model_routes)
                .merge(agents_admin.unwrap_or_default())
                .merge(policy_assist.unwrap_or_default()),
        )
        .await?,
    );
    life.metrics = Some(metrics_listen(cfg, &secrets, metrics, readiness.handle.clone()).await?);
    life.completed(HTTP_LISTEN);
    // Logged first so that no `/health/ready` 200 precedes the `ready` step.
    life.completed(READY);
    readiness.writer.set_started();
    Ok(())
}

/// The authentication of the inference routes over the PostgreSQL key store.
type PgApi = Arc<Api>;

/// Tokenizers the gateway counts input tokens with, by `Capabilities::tokenizer` name.
const ESTIMATE_TOKENIZER: &str = "o200k_base";
/// Version of the plugin policy that is part of every cache key; no plugin source exists before
/// P5, so it never changes.
const PLUGIN_POLICY_VERSION: u64 = 1;
/// Lifetime and capacity of the team data keys the cache opens entries with.
const TEAM_DEK_TTL: Duration = Duration::from_secs(300);
const TEAM_DEK_CAPACITY: u64 = 10_000;
/// Lifetime and capacity of decrypted provider credentials (keyed by credential version).
const CREDENTIAL_PLAINTEXT_TTL: Duration = Duration::from_secs(300);
const CREDENTIAL_PLAINTEXT_CAPACITY: u64 = 10_000;
/// How long calls cancelled at the end of the grace period get to write their settlement.
const CANCELLED_CALLS_SETTLE: Duration = Duration::from_secs(5);

/// The services and edge of the inference routes.
struct Inference {
    services: Arc<PipelineServices<PgApi>>,
    /// The admission service the MCP tool calls share with the inference pipeline.
    mcp_admission: Arc<mcp_gateway::PgAdmission>,
    /// The MCP routes of the data plane, set once the inference side exists.
    mcp: Option<Router>,
    /// Where the semantic tool filter learns which tools of a request are MCP tools, set when the
    /// MCP gateway exists.
    filter_source: Arc<Late<dyn McpToolSource>>,
    edge: Edge,
    drain: Arc<DrainState>,
    surface: Surface,
    a2a: Option<Router>,
    harness: Option<Router>,
    /// The agent management routes; the search by meaning embeds through this pipeline.
    agents_admin: Router,
    /// `POST /v1/guardrails/{name}/apply`.
    apply: axum::Router,
}

/// What shutdown needs of the inference side.
struct InferenceHandles {
    drain: Arc<DrainState>,
    tasks: TaskTracker,
    shutdown: CancellationToken,
    draining: Draining,
}

impl Inference {
    fn shutdown_handles(&self) -> InferenceHandles {
        InferenceHandles {
            drain: Arc::clone(&self.drain),
            tasks: self.services.tasks.clone(),
            shutdown: self.edge.shutdown.clone(),
            draining: self.surface.draining(),
        }
    }
}

/// What the inference services are assembled from.
struct InferenceParts<'a> {
    boot: &'a Bootstrap,
    pools: &'a PgPools,
    secrets: &'a Secrets,
    active_kek: KekId,
    snapshot: SnapshotHandle,
    api: Arc<Api>,
    gate: PgGate,
    auth_headers: Arc<dyn AuthHeaderNames>,
    redis: RedisClient,
    keys: KeySpace,
    health_store: Arc<RedisHealthStore>,
    providers: ProviderServices,
    team_sealer: Arc<PgTeamSealer>,
    responses_store: Arc<dyn ResponseStore>,
    billing: PgBillingRepo,
    end_users: Arc<EndUserCache<PgEndUserRepo>>,
    backlog: BacklogGuard,
    instance: InstanceId,
    live: watch::Receiver<u32>,
    readiness: ReadinessHandle,
    metrics: Arc<MetricsRegistry>,
    /// Bound to the pipeline once it exists; the router embeddings job embeds through it.
    router_embedder: PipelineEmbedder,
    /// Stages the replay body of the calls of a shadowed target.
    shadow_staging: Arc<dyn litellm_app::router::smart::shadow_stage::ShadowStaging>,
    /// Bound to the pipeline once it exists; the shadow evaluation replays through it.
    shadow_calls: litellm_app::plugins::runtime::Late<
        dyn litellm_app::router::smart::shadow_runner::ReplayCalls,
    >,
    harness: Option<Arc<p9_wiring::PgSessionService>>,
    code_runner: Option<Arc<litellm_infra_sandbox_client::client::SandboxClient>>,
    p8: &'a P8,
    request_log: Option<Arc<litellm_app::request_log::RequestLogHook>>,
    identity: &'a Identity,
    credential_service: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    cache_backends: p9_wiring::CacheBackends,
    /// The adaptive router updates of this instance: the feedback of the calls it routed is added to them.
    adaptive: Arc<AdaptiveAccumulator>,
    /// Where the management calls that run as a store's owner take the owner's seat.
    seats: Arc<dyn litellm_app::auth::OwnerSeats>,
    /// The model the plugins ask through, shared with the guardrail retrieve tool of `p8`; bound
    /// once the pipeline services exist.
    rerun: litellm_app::plugins::runtime::Late<dyn litellm_app::plugins::rerun::RerunModel>,
}

/// The embedder of the router profile utterances: bound to the pipeline once it exists.
type PipelineEmbedder =
    litellm_app::plugins::runtime::Late<dyn litellm_app::router::smart::Embedder>;

/// The sealer of team data keys over the PostgreSQL key store.
type PgTeamSealer = TeamSealer<Arc<KeyRing>, PgTeamDekRepo>;

/// The adapters, their registry and the credential resolver: the pipeline and the jobs that call
/// upstream use the same ones.
struct ProviderServices {
    registry: Arc<ProviderRegistry>,
    credentials: Arc<ProductionCredentials>,
    /// How many providers the resolver formats credentials for.
    served: usize,
    /// The deleters of the managed resource kinds and the files endpoint.
    families: Families,
}

/// The registry of the process, built before anything that reports into it.
fn metrics_registry(cfg: &BootstrapConfig) -> Result<Arc<MetricsRegistry>, StartupError> {
    let org_whitelist: BTreeSet<OrgId> = cfg
        .telemetry
        .metrics
        .org_whitelist
        .iter()
        .copied()
        .collect();
    let prometheus = cfg.telemetry.prometheus.build().map_err(fail(
        SCHEDULER,
        Exit::Config,
        "metrics_invalid",
    ))?;
    let metrics = MetricsRegistry::with_prometheus(org_whitelist, &prometheus)
        .map_err(fail(SCHEDULER, Exit::Other, "metrics_invalid"))?
        .with_scrape_timeout(cfg.telemetry.metrics.scrape_timeout);
    Ok(Arc::new(metrics))
}

/// The gauges read at scrape time from the ledger, the tenancy tables, the route health and the
/// published snapshot. The job gauges are registered with the scheduler, once every job is.
fn register_scrape_sources(
    metrics: &MetricsRegistry,
    cfg: &BootstrapConfig,
    pools: &PgPools,
    snapshot: &SnapshotHandle,
    health: &Arc<RedisHealthStore>,
) {
    let org_whitelist: BTreeSet<OrgId> = cfg
        .telemetry
        .metrics
        .org_whitelist
        .iter()
        .copied()
        .collect();
    let stats: Arc<dyn PlatformStats> = Arc::new(PgPlatformStats::new(pools));
    metrics.register_source(
        "platform_counts",
        Arc::new(PlatformCountsSource::new(Arc::clone(&stats), COUNTS_TTL)),
    );
    metrics.register_source(
        "org_budget",
        Arc::new(OrgBudgetSource::new(stats, &org_whitelist)),
    );
    let store: Arc<dyn HealthStore> = Arc::clone(health) as Arc<dyn HealthStore>;
    metrics.register_source(
        "deployment_state",
        Arc::new(DeploymentStateSource::new(
            Arc::clone(&store),
            snapshot.clone(),
            org_whitelist.clone(),
        )),
    );
    metrics.register_source(
        "deployment_capacity",
        Arc::new(DeploymentCapacitySource::new(
            store,
            snapshot.clone(),
            org_whitelist,
        )),
    );
    metrics.register_source(
        "ledger",
        Arc::new(LedgerSource::new(
            Arc::new(PgLedgerStats::new(pools)),
            LEDGER_TTL,
        )),
    );
    metrics.register_source(
        "config_snapshot",
        Arc::new(ConfigSnapshotSource::new(
            snapshot.clone(),
            Arc::new(SystemClock),
        )),
    );
}

/// Feeds the results of K8s pod discovery into the registry.
struct K8sMetrics(Arc<dyn ServiceMetrics>);

impl K8sObserver for K8sMetrics {
    fn pods(&self, deployment: &str, n: u32) {
        self.0.k8s_pods(deployment, n);
    }

    fn dns_error(&self) {
        self.0.k8s_dns_error();
    }
}

/// What the calling users' own tokens of the call path are built from (design §7.3.5, user ruling
/// 28 of 2026-12-04).
struct CallerParts<'a> {
    cfg: &'a BootstrapConfig,
    boot: &'a Bootstrap,
    pools: &'a PgPools,
    snapshot: &'a SnapshotHandle,
    redis: &'a RedisClient,
    keys: &'a KeySpace,
    credential_service: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    team_sealer: &'a Arc<PgTeamSealer>,
    delegated: providers::LateDelegated,
}

/// Personal connections are read from the same table, sealed under the same team keys and cached
/// under the same key space the `/me/provider-connections` routes write and evict.
fn caller_tokens(
    parts: CallerParts<'_>,
) -> Result<Arc<dyn litellm_app::providers::CallerTokens>, StartupError> {
    let exchange = ops_wiring::ConnectionFlows {
        snapshot: parts.snapshot.clone(),
        credentials: Arc::clone(parts.credential_service),
        connector: ops_wiring::personal_connector(parts.cfg, parts.boot.http.clone(), SCHEDULER)?,
    };
    let personal = litellm_app::admin::provider_connections::PersonalTokens::new(
        PgPersonalConnections::new(parts.pools),
        ops_wiring::SharedSealer(Arc::clone(parts.team_sealer)),
        RedisPersonalTokens::new(parts.redis.clone(), parts.keys.clone()),
        exchange,
        SystemClock,
    );
    Ok(Arc::new(providers::ServerCallerTokens {
        personal,
        delegated: parts.delegated,
    }))
}

fn provider_services(
    boot: &Bootstrap,
    secrets: &Secrets,
    snapshot: &SnapshotHandle,
    metrics: &Arc<MetricsRegistry>,
    service: &Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    callers: Arc<dyn litellm_app::providers::CallerTokens>,
) -> Result<ProviderServices, StartupError> {
    let cfg = &boot.loaded.config;
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let prices: Arc<dyn PriceLookup> = Arc::new(SnapshotPrices::new(snapshot.clone()));
    let service_metrics: Arc<dyn ServiceMetrics> = Arc::clone(metrics) as Arc<dyn ServiceMetrics>;
    let http = boot
        .http
        .clone()
        .with_k8s_observer(Arc::new(K8sMetrics(service_metrics)));
    let deps = CompatDeps {
        http: http.clone(),
        global_policy: cfg.http.global_url_policy(),
        quirks: builtin_registry(),
        prices: Arc::clone(&prices),
        clock: Arc::clone(&clock),
        estimate_margin_permille: cfg.cost_bound.estimate_margin_permille,
        ids: Arc::new(UlidGen),
    };
    let sockets: Arc<dyn SocketDialer> = Arc::new(
        HttpSocketDialer::new(
            Arc::new(SystemResolver),
            cfg.http.global_url_policy(),
            cfg.http.connect_timeout(),
            cfg.http.proxy_required(),
        )
        .map_err(fail(SCHEDULER, Exit::Other, "providers_invalid"))?,
    );
    let native = NativeDeps {
        ollama: OllamaDeps {
            http: http.clone(),
            global_policy: cfg.http.global_url_policy(),
            prices: Arc::clone(&prices),
            clock: Arc::clone(&clock),
            ids: Arc::new(UlidGen),
        },
        openai: OpenAiDeps {
            http: http.clone(),
            global_policy: cfg.http.global_url_policy(),
            sockets: Arc::clone(&sockets),
            prices: Arc::clone(&prices),
            clock: Arc::clone(&clock),
            ids: Arc::new(UlidGen),
        },
        sockets: Arc::clone(&sockets),
        media: RivaDeps {
            resolver: Arc::new(SystemResolver),
            global_policy: cfg.http.global_url_policy(),
            proxy_required: cfg.http.proxy_required(),
            prices: Arc::clone(&prices),
            clock: Arc::clone(&clock),
        },
        google: GoogleNativeDeps {
            http: http.clone(),
            global_policy: cfg.http.global_url_policy(),
            sockets,
            prices,
            clock: Arc::clone(&clock),
        },
        anthropic: SkillsDeps {
            http: http.clone(),
            global_policy: cfg.http.global_url_policy(),
            clock,
            ids: Arc::new(UlidGen),
        },
    };
    let built = providers::build(
        &boot.spec_set,
        &boot.appended,
        &boot.aliases,
        &deps,
        native,
        BetaPolicy::new(cfg.providers.anthropic.betas.iter().cloned())
            .with_catalog(Arc::new(SnapshotBetaPlacements::new(snapshot.clone()))),
        Arc::new(SnapshotBetaPlacements::new(snapshot.clone())),
    )
    .map_err(fail(SCHEDULER, Exit::Other, "providers_invalid"))?;
    let registry = Arc::clone(&built.registry);
    boot.appended.built(&registry);
    let credentials = built.credentials(
        snapshot.clone(),
        Arc::clone(service),
        Arc::clone(&secrets.resolver),
        callers,
    );
    let served = credentials.provider_count();
    let credentials = Arc::new(credentials);
    let families = p4_wiring::families(
        &boot.limits,
        &registry,
        &(Arc::clone(&credentials) as Arc<dyn CredentialResolver>),
    );
    Ok(ProviderServices {
        registry,
        credentials,
        served,
        families,
    })
}

/// What the jobs that call upstream (model discovery, active probing) run on.
struct UpstreamJobs<'a> {
    snapshot: SnapshotHandle,
    providers: &'a ProviderServices,
    health: Arc<dyn HealthStore>,
    instance: InstanceId,
    ops: Arc<dyn OpsAlertWriter>,
}

fn tokenizers(cfg: &BootstrapConfig) -> Result<Tokenizers, StartupError> {
    let loaded = load_builtin(cfg.tokenizers.dir.as_deref()).map_err(fail(
        SCHEDULER,
        Exit::Other,
        "tokenizer_load_failed",
    ))?;
    for (name, error) in &loaded.unavailable {
        tracing::error!(tokenizer = name, %error, "tokenizer_unavailable");
    }
    Ok(loaded.tokenizers)
}

/// The pipeline services and the HTTP edge of an instance that admits requests (§4.1, §8.18.1).
fn inference(parts: InferenceParts<'_>) -> Result<Inference, StartupError> {
    let InferenceParts {
        boot,
        pools,
        secrets,
        active_kek,
        snapshot,
        api,
        gate,
        auth_headers,
        redis,
        keys,
        health_store: store,
        providers,
        team_sealer,
        responses_store,
        billing,
        end_users,
        backlog,
        instance,
        live,
        readiness,
        metrics,
        router_embedder,
        shadow_staging,
        shadow_calls,
        harness,
        code_runner,
        p8,
        request_log,
        identity,
        credential_service,
        cache_backends,
        adaptive,
        seats,
        rerun,
    } = parts;
    let cfg = &boot.loaded.config;
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let ids: Arc<dyn IdGen> = Arc::new(UlidGen);
    let rng: Arc<dyn RandomDraw> = Arc::new(OsRandom);
    let limiter = Arc::new(RedisLimiter::new(redis.clone(), keys.clone(), PERMIT_TTL));
    let service_metrics: Arc<dyn ServiceMetrics> = Arc::clone(&metrics) as Arc<dyn ServiceMetrics>;
    let health_view = HealthView::new(store.clone(), Arc::clone(&clock))
        .with_cooldown_metrics(snapshot.clone(), Arc::clone(&service_metrics))
        .with_cooldown_alerts(p8.ops())
        .with_alert_windows(p8.windows(), snapshot.clone(), p8.slow_after())
        .with_health_history(Arc::new(PgHealthChecks::new(pools)), instance);
    let health = Arc::new(if cfg.alerting.notify_recovery {
        health_view.with_recovery_alerts()
    } else {
        health_view
    });
    let ProviderServices {
        registry,
        credentials,
        served: providers_served,
        families,
    } = providers;
    let passthrough_credentials = Arc::clone(&credentials) as Arc<dyn PassthroughCredentials>;
    let budget_windows = BudgetWindows::new(
        Arc::new(RedisBudgetWindow::new(redis.clone(), keys.clone())),
        snapshot.clone(),
        Arc::clone(&clock),
    );
    budget_windows.spawn_sync(
        PgProviderBudgetRepo::new(pools),
        cfg.router.budget_refresh(),
    );
    let router = Arc::new(
        CallRouter::new(
            snapshot.clone(),
            Arc::clone(&registry),
            Arc::clone(&health),
            store,
            Arc::clone(&clock),
            Arc::clone(&rng),
        )
        .with_tag_routing(cfg.router.tag_routing())
        .with_budget_windows(budget_windows.clone())
        .with_priority_queue(QueueRuntime::new(
            Arc::new(RedisPriorityQueue::new(redis.clone(), keys.clone())),
            cfg.router.queue_limits(),
            instance.to_string(),
        )),
    );
    let responses_config = cfg.responses.responses_config();
    let responses = ResponsesService {
        store: responses_store,
        cfg: responses_config,
        registry: BackgroundRegistry::new(responses_config.background.max_executions),
        wake: Arc::new(RedisEventWake::new(redis.clone(), keys.clone())),
    };
    let resources = Arc::new(litellm_app::resources::ManagedResourceService::new(
        Arc::new(litellm_infra_postgres::resources::PgResourceRepo::new(
            pools,
        )),
        Arc::clone(&team_sealer) as Arc<dyn BindingSealer>,
        snapshot.clone(),
        Arc::clone(&clock),
        Arc::clone(&ids),
        families.deleters,
        cfg.resources.resources_config(),
    ));
    let cache = BoundedCache::new(
        ResponseCache::new(
            Arc::new(MemoryCache::new(cfg.cache.l1_capacity_bytes.get())),
            Arc::clone(&cache_backends.l2),
            Arc::clone(&team_sealer),
            snapshot.clone(),
            Arc::clone(&clock),
            Arc::new(SnapshotRetention::new(
                snapshot.clone(),
                RetentionDefaults {
                    request_log_days: cfg.retention.request_log_days,
                    body_days: cfg.retention.body_days,
                },
            )),
        ),
        cfg.cache.lookup_timeout,
    );
    let semantic: Arc<dyn litellm_app::cache::semantic::SemanticLayer> = match cache_backends
        .semantic
    {
        Some((store, semantic_cfg)) => Arc::new(litellm_app::cache::semantic::SemanticCache::new(
            store,
            Arc::clone(&team_sealer),
            snapshot.clone(),
            Arc::clone(&clock),
            Arc::new(SnapshotRetention::new(
                snapshot.clone(),
                RetentionDefaults {
                    request_log_days: cfg.retention.request_log_days,
                    body_days: cfg.retention.body_days,
                },
            )),
            semantic_cfg,
        )),
        None => Arc::new(litellm_app::cache::semantic::NoSemantic),
    };
    let gate: Arc<dyn RuntimeGate> = Arc::new(gate);
    let admission = AdmissionService::new(
        AdmissionParts {
            repo: billing.clone(),
            instance,
            limiter: Arc::clone(&limiter),
            local: Arc::new(LocalLimiter::new(live)),
            end_users,
            backlog,
            snapshot: snapshot.clone(),
            clock: SystemClock,
            ids: UlidGen,
            gate: Arc::clone(&gate),
        },
        AdmissionConfig {
            config_deadline: cfg.config_sync.deadline,
            fail_open: cfg.ratelimit.fail_open,
            per_scope_headers: cfg.ratelimit.per_scope_headers,
            maintenance: cfg.billing.maintenance,
        },
    )
    .with_settlement_observer(p8.settlements())
    .with_settled_spend(Arc::new(budget_windows))
    .with_refusal_metrics(Arc::clone(&service_metrics));
    let sealer = KeyRingSealer::new(&secrets.keyring, active_kek).map_err(fail(
        SCHEDULER,
        Exit::Other,
        "provenance_sealer_invalid",
    ))?;
    let capabilities = RbacCapabilities::new(cfg.inference.capabilities());
    tracing::info!(
        call_resolver = true,
        capability_source = true,
        providers = providers_served,
        fail_open = cfg.ratelimit.fail_open,
        "pipeline_services_ready"
    );
    let content = Arc::new(ContentRecorder::new(
        Arc::new(SnapshotPolicies::new(snapshot.clone())),
        PayloadStore::new(
            Arc::clone(&team_sealer),
            PgEventPayloads::new(pools),
            Arc::clone(&ids),
            Arc::clone(&clock),
        ),
        Arc::clone(&clock),
    ));
    let event_controls = Arc::new(PolicyEventControls::from_logging(
        Arc::new(SnapshotPolicies::new(snapshot.clone())),
        Arc::clone(&gate),
        &cfg.logging,
    ));
    let tasks = TaskTracker::new();
    let sessions = Arc::new(SessionSummaries::new(
        Arc::new(RedisSessionSummaries::new(redis.clone(), keys.clone())),
        Arc::new(litellm_infra_postgres::request_log::PgSessionFallback::new(
            pools,
        )),
        Arc::clone(&service_metrics),
        tasks.clone(),
    ));
    let mcp_admission = Arc::new(admission);
    let admission: Arc<dyn litellm_app::inference::CallAdmission> = mcp_admission.clone();
    p8.bill_logging_checks(
        Arc::clone(&admission),
        Arc::new(billing.clone()),
        cfg.inference
            .inference_config(ESTIMATE_TOKENIZER, PLUGIN_POLICY_VERSION)
            .settle_retries,
    );
    let jobs = Arc::new(litellm_app::jobs::async_jobs::AsyncJobService::new(
        litellm_app::jobs::async_jobs::JobServices {
            repo: Arc::new(litellm_infra_postgres::async_jobs::PgAsyncJobRepo::new(
                pools,
            )),
            resources: Arc::clone(&resources),
            admission: Arc::clone(&admission),
            credentials: Arc::clone(&credentials)
                as Arc<dyn litellm_app::inference::CredentialResolver>,
            sealer: Arc::clone(&team_sealer) as Arc<dyn BindingSealer>,
            snapshot: snapshot.clone(),
            clock: Arc::clone(&clock),
            ids: Arc::clone(&ids),
        },
        cfg.jobs.jobs_config(),
    ));
    let apply = litellm_api_http::apply_guardrail::router(
        litellm_api_http::apply_guardrail::ApplyGuardrailApi {
            auth: Arc::clone(&api),
            apply: p8.applier(
                Arc::clone(&admission),
                Arc::clone(&ids),
                cfg.inference
                    .inference_config(ESTIMATE_TOKENIZER, PLUGIN_POLICY_VERSION)
                    .settle_retries,
            ),
            trusted_proxies: cfg.server.trusted_proxies(),
            identity_header_names: auth_headers.identity(),
            webhook_header_names: auth_headers.webhook(),
        },
    );
    let filter_source = Arc::new(Late::<dyn McpToolSource>::default());
    let filter_embedder = Arc::new(Late::<dyn ToolEmbedder>::default());
    let attached: Arc<dyn AttachedRuntime> = Arc::new(SemanticFilterAttached::new(
        (
            Arc::new(GuardrailAttached::new(
                cfg.guardrails.output_chars_per_token,
            )),
            Arc::new(SettingsService::new(PgMcpSettingsRepo::new(pools), UlidGen)),
            Arc::clone(&filter_source) as Arc<dyn McpToolSource>,
            Arc::clone(&filter_embedder) as Arc<dyn ToolEmbedder>,
            Arc::new(LogAlerts),
        ),
        RedisEmbeddingIndex::new(
            redis.clone(),
            keys.clone(),
            cfg.mcp.semantic_filter_index_ttl,
        ),
        FilterLimits {
            fetch_limit: cfg.mcp.semantic_filter_fetch_limit,
            tools_header_max: cfg.mcp.semantic_filter_tools_header_max,
        },
    ));
    let rag_attached = Arc::new(litellm_app::inference::rag::RagAttached::over(
        attached,
        cfg.rag.query_limits(),
    ));
    let precall_attached = Arc::new(litellm_app::inference::rag::VectorStorePreCall::over(
        Arc::clone(&rag_attached) as Arc<dyn AttachedRuntime>,
        cfg.rag.query_limits(),
    ));
    let loaded_tokenizers = Arc::new(tokenizers(cfg)?);
    let gateway_plugins = p9_wiring::gateway_plugins(p9_wiring::PluginParts {
        cfg,
        redis: &redis,
        keys: &keys,
        snapshot: &snapshot,
        sealer: Arc::clone(&team_sealer) as Arc<dyn litellm_ports::blob::ChunkSealer>,
        tokenizers: &loaded_tokenizers,
        estimate_tokenizer: ESTIMATE_TOKENIZER,
        billing: &billing,
        runner: code_runner,
        rerun: rerun.clone(),
    })?;
    let classifier_caller: litellm_app::plugins::runtime::Late<
        dyn litellm_app::router::smart::complexity::classifier::ClassifierCaller,
    > = litellm_app::plugins::runtime::Late::default();
    let baseline_counter = Arc::new(
        litellm_app::router::smart::baseline_recorder::ProviderCounter::new(
            Arc::clone(&registry),
            Arc::clone(&credentials) as Arc<dyn CredentialResolver>,
        ),
    );
    let prompt_cache =
        pricing_wiring::prompt_cache_observations(&redis, &keys, &*identity.subkeys());
    let services = Arc::new(PipelineServices {
        auth: api,
        admission,
        router,
        cache: Arc::new(cache),
        semantic,
        plugins: gateway_plugins.bindings(),
        guardrails: p8.guardrails(),
        attached: Arc::clone(&precall_attached) as Arc<dyn AttachedRuntime>,
        prompts: p9_wiring::prompt_expander(p9_wiring::PromptExpanderParts {
            pools,
            http: &boot.http,
            cfg,
            gate: Arc::clone(&gate),
            snapshot: &snapshot,
            credentials: credential_service,
            resolver: &secrets.resolver,
        }),
        providers: registry,
        snapshot: snapshot.clone(),
        tokenizers: Arc::clone(&loaded_tokenizers),
        sealer: Arc::new(sealer),
        metrics: Arc::clone(&metrics) as Arc<dyn litellm_ports::telemetry::Metrics>,
        service_metrics,
        request_end: Arc::new(litellm_infra_postgres::integrations::PgRequestEndWriter::new(pools)),
        clock: Arc::clone(&clock),
        ids,
        rng,
        capabilities: Arc::new(capabilities),
        content,
        event_controls,
        credentials,
        effort: Arc::new(cfg.bridge.effort_table()),
        responses,
        resources,
        jobs,
        cfg: cfg
            .inference
            .inference_config(ESTIMATE_TOKENIZER, PLUGIN_POLICY_VERSION),
        tasks,
        sessions,
        prompt_cache: prompt_cache.clone(),
        smart: p9_wiring::smart_routing(p9_wiring::SmartRoutingParts {
            cfg,
            pools,
            redis: redis.clone(),
            keys: keys.clone(),
            embedder: router_embedder.clone(),
            classifier: classifier_caller.clone(),
            health: Arc::clone(&health),
            tokenizer: loaded_tokenizers.get(ESTIMATE_TOKENIZER).cloned(),
            sealer: Arc::clone(&team_sealer) as Arc<dyn litellm_ports::blob::ChunkSealer>,
            snapshot: snapshot.clone(),
            retention: RetentionDefaults {
                request_log_days: cfg.retention.request_log_days,
                body_days: cfg.retention.body_days,
            },
            adaptive,
            baseline_counter,
            fingerprint_key: pricing_wiring::baseline_fingerprint_key(&*identity.subkeys()),
            prompt_cache,
        }),
        shadow: shadow_staging,
        agents: Arc::new(AgentReach {
            repo: Arc::new(PgAgentRepo::new(
                pools,
                SystemTeamSealer::new(Arc::clone(&team_sealer), snapshot.clone()),
            )),
            grants: Arc::new(PgAgentGrants::new(pools)),
        }),
    });
    p8.models().connect(&services);
    rag_attached.connect(&services);
    precall_attached.connect(&services);
    // The embedder runs through the services the filter sits in, so it exists only now. The services
    // and the filter then hold each other for the life of the process.
    filter_embedder.set(Arc::new(UnbookedEmbedder::new(Arc::clone(&services))));
    gateway_plugins.bind(
        &services,
        pools,
        Arc::clone(&team_sealer) as Arc<dyn litellm_ports::blob::ChunkSealer>,
    );
    router_embedder.bind(Arc::new(litellm_app::subcall::SubCallRunner::new(
        Arc::clone(&services),
    )));
    classifier_caller.bind(Arc::new(litellm_app::subcall::SubCallRunner::new(
        Arc::clone(&services),
    )));
    shadow_calls.bind(Arc::new(litellm_app::subcall::SubCallRunner::new(
        Arc::clone(&services),
    )));
    let drain = DrainState::new();
    let event_log: Arc<dyn EventLogGate> = Arc::new(EventLogThrottle::new(
        Arc::clone(&limiter),
        u64::from(cfg.server.event_logging_per_minute.get()),
    ));
    let shared_status = Arc::new(SharedStatus::new(snapshot.clone(), health, readiness, true));
    let mut edge = Edge {
        models: Arc::new(Models::new(
            snapshot,
            Arc::new(PgDiscoveryRepo::new(pools)),
            clock,
        )),
        event_log,
        shared_status,
        drain: Arc::clone(&drain),
        trusted_proxies: cfg.server.trusted_proxies(),
        auth_headers,
        max_body_bytes: cfg.server.inbound.max_body_bytes(),
        body_idle_timeout: cfg.server.inbound.body_idle_timeout,
        body_read_timeout: cfg.server.inbound.body_read_timeout,
        event_logging_body_timeout: cfg.server.inbound.event_logging_body_timeout,
        drain_token: secrets.drain_token.clone(),
        drain_timeout: cfg.server.drain_timeout,
        shutdown: CancellationToken::new(),
        realtime: p4_wiring::realtime_edge(
            cfg,
            &boot.limits,
            Arc::new(PgAuditSink::new(pools)),
            Arc::new(GuardrailTranscriptionCheck::new(p8.guardrails())),
        ),
        agents: None,
        tool_loop: Default::default(),
        request_log,
        rag_limits: cfg.rag.query_limits(),
    };
    let a2a = p9_wiring::a2a_routes(p9_wiring::A2aParts {
        cfg,
        pools,
        http: &boot.http,
        services: &services,
        edge: &edge,
        sealer: Arc::clone(&team_sealer),
        credentials: Arc::clone(&passthrough_credentials),
        runner: p8.runner(),
        guardrail_timeout: p8.default_timeout(),
    })
    .map(|(router, chat)| {
        edge.agents = Some(chat);
        router
    });
    let harness = harness.map(|service| p9_wiring::harness_routes(service, &services, &edge));
    let agents_admin = p9_wiring::agents_admin_with_pipeline(
        p9_wiring::AgentsAdminParts {
            pools,
            http: &boot.http,
            cfg,
            identity,
            snapshot: &services.snapshot,
            sealer: Arc::clone(&team_sealer),
            credentials: credential_service,
            resolver: &secrets.resolver,
        },
        Arc::clone(&services),
    );
    let surface = p4_wiring::surface(
        &services,
        SurfaceParts {
            cfg,
            limits: boot.limits.clone(),
            pools,
            http: &boot.http,
            billing,
            limiter,
            sealer: Arc::clone(&team_sealer) as Arc<dyn BindingSealer>,
            credentials: passthrough_credentials,
            files: families.files,
            metrics,
            instance,
            listen_url: secrets.listen_url.clone(),
        },
    )
    .map_err(fail(SCHEDULER, Exit::Other, "p4_wiring_invalid"))?;
    // Ingest and search of a store run the data plane's use cases as the owner, so they are
    // served only by an instance that has both planes, like the agent routes.
    let agents_admin = agents_admin.merge(surface.vector_store_owner_routes(
        p4_wiring::OwnerRouteParts {
            identity,
            pools,
            seats,
        },
    ));
    Ok(Inference {
        services,
        mcp_admission,
        mcp: None,
        filter_source,
        edge,
        drain,
        surface,
        a2a,
        harness,
        agents_admin,
        apply,
    })
}

/// The number of instances that admit requests, in a channel the local rate limiter reads
/// (D8). The first value is read before the instance takes traffic; a loop refreshes it with
/// the heartbeat's period. A failed read keeps the last value.
async fn live_instances(
    pools: &PgPools,
    cfg: &BootstrapConfig,
    tasks: Tasks<'_>,
) -> watch::Receiver<u32> {
    let registry = PgInstanceRegistry::new(pools);
    let ttl = cfg.heartbeat.ttl;
    let (tx, rx) = watch::channel(1);
    refresh_live_instances(&registry, ttl, &tx).await;
    let Tasks { stop, set } = tasks;
    let stop = stop.clone();
    let interval = cfg.heartbeat.interval;
    set.spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;
        loop {
            tokio::select! {
                () = stop.cancelled() => return,
                _ = ticker.tick() => {}
            }
            refresh_live_instances(&registry, ttl, &tx).await;
        }
    });
    rx
}

async fn refresh_live_instances(
    registry: &PgInstanceRegistry,
    ttl: Duration,
    tx: &watch::Sender<u32>,
) {
    match registry.live_instances(ttl).await {
        Ok(live) => {
            let serving = live
                .iter()
                .filter(|beat| matches!(beat.role, Role::All | Role::DataPlane))
                .count();
            let serving = u32::try_from(serving).unwrap_or(u32::MAX).max(1);
            tx.send_replace(serving);
            tracing::debug!(live_instances = serving, "live_instances_refreshed");
        }
        Err(error) => {
            tracing::warn!(%error, last = *tx.borrow(), "live_instances_unavailable");
        }
    }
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
    writer.set_maintenance(cfg.billing.maintenance);
    if cfg.billing.maintenance {
        tracing::warn!(event = "maintenance_mode_on");
    }
    ReadinessPair {
        writer: Arc::new(writer),
        handle,
    }
}

/// Reads and checks the file, applies its log level and builds the outbound clients.
fn bootstrap(path: &Path, log: &LogHandle) -> Result<Bootstrap, StartupError> {
    let loaded = config::load(path).map_err(|error| {
        let kind = error.kind();
        fail(BOOTSTRAP_CONFIG, Exit::Config, kind)(error)
    })?;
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
    let beta_headers_source = loaded.config.beta_headers_source(&http).map_err(fail(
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
    let spec_set = SpecSet::builtin(&builtin_names(), &litellm_infra_providers_openai::QUIRKS)
        .map_err(fail(BOOTSTRAP_CONFIG, Exit::Other, "builtin_specs_invalid"))?;
    let appended = AppendedSpecs::load(
        &loaded.config.providers.spec_dirs,
        &spec_set,
        builtin_names(),
    );
    let aliases = providers::alias_table(&spec_set, &appended).map_err(fail(
        BOOTSTRAP_CONFIG,
        Exit::Other,
        "provider_aliases_invalid",
    ))?;
    let specs = spec_set
        .stored()
        .into_iter()
        .chain(appended.stored())
        .collect::<Vec<_>>()
        .into();
    let limits = loaded.config.uploads.body_limits().map_err(fail(
        BOOTSTRAP_CONFIG,
        Exit::Config,
        "config_invalid",
    ))?;
    Ok(Bootstrap {
        loaded,
        seed,
        http,
        catalog_source,
        beta_headers_source,
        specs,
        spec_set,
        appended,
        aliases,
        limits,
    })
}

/// Builds the secret resolver, loads the KEK ring and resolves the connection URLs.
async fn secrets_kek(cfg: &BootstrapConfig, http: &HttpClients) -> Result<Secrets, StartupError> {
    let resolver = Resolver::new(cfg.secrets.secrets_config(), http.clone()).map_err(fail(
        SECRETS_KEK,
        Exit::Config,
        "secrets_config_invalid",
    ))?;
    // The bootstrap and platform configuration may name `secret://file/` references; the
    // runtime resolver kept in `Secrets` refuses them (design §8.13, ruling 54).
    let bootstrap = resolver.bootstrap();
    let keyring = Arc::new(
        KeyRing::load(cfg.kek.configs(), &bootstrap)
            .await
            .map_err(fail(SECRETS_KEK, Exit::Dependency, "kek_load_failed"))?,
    );
    let postgres = &cfg.postgres;
    let pg = UrlKind::Postgres;
    let pg_url = resolve_url(POSTGRES_URL, &postgres.url, pg, &bootstrap).await?;
    let listen_url = resolve_url(POSTGRES_LISTEN_URL, &postgres.listen_url, pg, &bootstrap).await?;
    let read_replica_url = match &postgres.read_replica_url {
        Some(source) => Some(resolve_url(POSTGRES_READ_REPLICA_URL, source, pg, &bootstrap).await?),
        None => None,
    };
    let pg_credential = pg_credential(
        postgres.rds_iam.as_ref(),
        [
            (POSTGRES_URL, Some(&pg_url)),
            (POSTGRES_LISTEN_URL, Some(&listen_url)),
            (POSTGRES_READ_REPLICA_URL, read_replica_url.as_ref()),
        ],
    )?;
    let redis = match &cfg.redis.topology {
        RedisTopology::Single(source) => RedisMode::Single {
            url: resolve_url(REDIS_URL, source, UrlKind::Redis, &bootstrap).await?,
        },
        RedisTopology::Cluster(sources) => {
            let mut urls = Vec::with_capacity(sources.len());
            for (index, source) in sources.iter().enumerate() {
                let key = redis_node_key(index);
                urls.push(resolve_url(&key, source, UrlKind::Redis, &bootstrap).await?);
            }
            RedisMode::Cluster { urls }
        }
    };
    let master_key = match &cfg.auth.master_key {
        Some(source) => Some(resolve_master_key(source, &bootstrap).await?),
        None => None,
    };
    let drain_token = match &cfg.server.drain_token {
        Some(source) => Some(resolve_drain_token(source, &bootstrap).await?),
        None => None,
    };
    let metrics_bearer = match &cfg.telemetry.metrics.bearer_token_ref {
        Some(reference) => Some(resolve_metrics_token(reference, &bootstrap).await?),
        None => None,
    };
    let metrics_tls = resolve_metrics_tls(&cfg.telemetry.metrics, &bootstrap).await?;
    let otlp = resolve_otlp(&cfg.telemetry.otlp, &bootstrap).await?;
    let sentry = resolve_sentry(&cfg.telemetry.sentry, &bootstrap).await?;
    let openai_bill_key = match &cfg.alerting.spend_capture.openai {
        Some(section) => Some(resolve_field(&section.admin_key, &bootstrap).await?),
        None => None,
    };
    Ok(Secrets {
        keyring,
        resolver: Arc::new(resolver),
        pg_url,
        listen_url,
        read_replica_url,
        pg_credential,
        redis,
        master_key,
        drain_token,
        metrics_bearer,
        metrics_tls,
        otlp,
        sentry,
        openai_bill_key,
    })
}

/// Resolves `telemetry.metrics.bearer_token_ref`; the resolved token must meet the length rule
/// (exit 2). Errors never carry the value.
async fn resolve_metrics_token(
    reference: &SecretRef,
    resolver: &BootstrapSecrets<'_>,
) -> Result<SecretValue, StartupError> {
    let value = resolve_reference(reference, resolver).await?;
    check_metrics_token(&value).map_err(fail(
        SECRETS_KEK,
        Exit::Config,
        "metrics_token_invalid",
    ))?;
    Ok(value)
}

async fn resolve_reference(
    reference: &SecretRef,
    resolver: &BootstrapSecrets<'_>,
) -> Result<SecretValue, StartupError> {
    resolver.resolve(reference).await.map_err(fail(
        SECRETS_KEK,
        Exit::Dependency,
        "secret_resolve_failed",
    ))
}

/// Resolves the PEM certificate chain and private key of the metrics port, when both are
/// configured, and builds the TLS acceptor from them (exit 2 when they are unusable).
async fn resolve_metrics_tls(
    metrics: &MetricsSection,
    resolver: &BootstrapSecrets<'_>,
) -> Result<Option<MetricsTls>, StartupError> {
    let (Some(cert), Some(key)) = (&metrics.tls_cert_ref, &metrics.tls_key_ref) else {
        return Ok(None);
    };
    let cert = resolve_reference(cert, resolver).await?;
    let key = resolve_reference(key, resolver).await?;
    MetricsTls::from_pem(&cert, &key).map(Some).map_err(fail(
        SECRETS_KEK,
        Exit::Config,
        "metrics_tls_invalid",
    ))
}

/// Resolves `server.drain_token`; a resolved reference must meet the length rule (exit 2), an
/// inline value was checked when the file was loaded. Errors never carry the value.
async fn resolve_drain_token(
    source: &SecretField,
    resolver: &BootstrapSecrets<'_>,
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
    check_drain_token(&value).map_err(fail(SECRETS_KEK, Exit::Config, "drain_token_invalid"))?;
    Ok(value)
}

/// Resolves `auth.master_key`; a resolved reference must meet the length rule (exit 2), an inline
/// value was checked when the file was loaded. Errors never carry the value.
async fn resolve_master_key(
    source: &SecretField,
    resolver: &BootstrapSecrets<'_>,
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

/// How the PostgreSQL connections authenticate ([用户裁定 2026-12-06：ruling 92]): with RDS IAM
/// tokens when `[postgres.rds_iam]` is set, after every resolved URL passed
/// `pools::check_iam_url` (no password, TLS required); otherwise with what the URLs carry.
/// Every refusal is a PostgreSQL configuration error: it is reported under step `postgres`,
/// not under the secret step that resolved the URLs.
fn pg_credential(
    iam: Option<&RdsIamSection>,
    urls: [(&str, Option<&SecretValue>); 3],
) -> Result<PgCredential, StartupError> {
    let Some(iam) = iam else {
        return Ok(PgCredential::Url);
    };
    for (key, url) in urls {
        if let Some(url) = url {
            pools::check_iam_url(url).map_err(|reason| {
                fail(POSTGRES, Exit::Config, "postgres_rds_iam_invalid")(format!(
                    "`{key}`: {reason}"
                ))
            })?;
        }
    }
    let auth = AwsAuth::new(AwsAuthConfig {
        region: iam.region.clone(),
        static_keys: None,
        role_arn: iam.role_arn.clone(),
        external_id: iam.external_id.clone(),
    })
    .map_err(fail(POSTGRES, Exit::Config, "postgres_rds_iam_invalid"))?;
    let issuer = RdsTokenIssuer::new(Arc::new(auth), &iam.region).map_err(fail(
        POSTGRES,
        Exit::Config,
        "postgres_rds_iam_invalid",
    ))?;
    PgCredential::rds_iam(
        Arc::new(RdsTokens(issuer)),
        RdsIamConfig {
            refresh_before: iam.refresh_before,
            retry_interval: iam.retry_interval,
        },
    )
    .map_err(fail(POSTGRES, Exit::Config, "postgres_rds_iam_invalid"))
}

/// The RDS signer of `infra-cloud-auth` as the token source of the pools.
struct RdsTokens(RdsTokenIssuer);

impl DbTokenSource for RdsTokens {
    fn issue<'a>(&'a self, endpoint: &'a DbEndpoint) -> BoxFuture<'a, Result<DbToken, String>> {
        Box::pin(async move {
            let (password, expires_at) = self
                .0
                .issue(&endpoint.host, endpoint.port, &endpoint.user)
                .await
                .map_err(|error| error.to_string())?;
            Ok(DbToken {
                password,
                expires_at,
            })
        })
    }
}

/// Resolves the connection URL at `key`. A resolved reference must have the URL syntax of its
/// client (exit 2); an inline value was checked when the file was loaded. Errors never carry
/// the value.
async fn resolve_url(
    key: &str,
    source: &SecretField,
    kind: UrlKind,
    resolver: &BootstrapSecrets<'_>,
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
) -> Result<(PgPools, KekId), StartupError> {
    let pools = PgPools::connect_with(
        &cfg.postgres.pools_config(
            secrets.pg_url.clone(),
            secrets.read_replica_url.clone(),
            format!("litellm_{}", instance_suffix(heartbeat.instance)),
        ),
        secrets.pg_credential.clone(),
    )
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
    ensure_partitions(&pools, &cfg.billing).await?;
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
    let beta_headers = embedded::beta_headers_document().map_err(fail(
        POSTGRES,
        Exit::Other,
        "beta_headers_catalog_invalid",
    ))?;
    let beta_headers = PgCatalogStore::new(&pools, Arc::new(UlidGen))
        .upsert_embedded_raw(
            DocKind::BetaHeaders,
            EMBEDDED_BETA_HEADERS,
            &beta_headers_summary(&beta_headers),
        )
        .await
        .map_err(|error| catalog_failure(POSTGRES, error))?;
    tracing::info!(
        version = %beta_headers.id,
        activated = beta_headers.activated,
        "embedded_beta_headers_catalog_stored"
    );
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
    Ok((pools, state.active))
}

/// Creates the ledger partitions of this UTC month and the months (days for the daily event log
/// tables) ahead before the instance takes traffic (E-T12-1): until an admin instance's
/// `partition_maintenance` runs, a settlement would otherwise land in a DEFAULT partition, which
/// makes that month's creation fail for good.
async fn ensure_partitions(pools: &PgPools, billing: &BillingSection) -> Result<(), StartupError> {
    let partitions =
        PgPartitionMaintenance::new(pools, billing.partition_lock_timeout, Arc::new(UlidGen));
    for t in PartitionedTable::ALL {
        ensure_table(
            &partitions,
            billing,
            t,
            partitions_ahead(t, DEFAULT_AHEAD_MONTHS),
        )
        .await?;
    }
    // The request log tables too: a row written before the first daily job run would sit in a DEFAULT
    // partition and make the creation of its day fail.
    for t in PartitionedTable::REQUEST_LOG {
        let ahead = litellm_app::request_log::jobs::partitions_ahead(t);
        ensure_table(&partitions, billing, t, ahead).await?;
    }
    Ok(())
}

/// The start-up `ensure` of one table ([协调方按推荐裁定 2026-12-06：ruling 133]). Instances that
/// start together serialize on the table's advisory lock, so one may wait past `lock_timeout`
/// while another creates its partitions: only that lock timeout is retried, after a doubling,
/// jittered delay, up to `billing.partition_startup_attempts` attempts. Any other error, and the
/// last timeout, fail the start-up (fail closed).
async fn ensure_table(
    partitions: &PgPartitionMaintenance,
    billing: &BillingSection,
    t: PartitionedTable,
    ahead: i32,
) -> Result<(), StartupError> {
    let attempts = billing.partition_startup_attempts.get();
    let mut attempt = 1;
    loop {
        match partitions.ensure_unfenced(t, ahead).await {
            Ok(created) => {
                tracing::info!(event = "partitions_ensured", table = t.name(), created);
                return Ok(());
            }
            Err(error) if error.is_lock_timeout() && attempt < attempts => {
                let delay = startup_retry_delay(billing.partition_startup_backoff, attempt);
                tracing::warn!(
                    event = "partition_ensure_retry",
                    table = t.name(),
                    attempt,
                    attempts,
                    delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
                );
                tokio::time::sleep(delay).await;
                attempt += 1;
            }
            Err(error) => {
                return Err(fail(POSTGRES, Exit::Dependency, "partition_ensure_failed")(
                    error,
                ));
            }
        }
    }
}

/// `backoff × 2^(attempt − 1)`, times a random factor from 0.5 to 1.5 so that instances that
/// started together do not retry together (ruling 133).
fn startup_retry_delay(backoff: Duration, attempt: u32) -> Duration {
    let doubled =
        backoff.saturating_mul(1 << attempt.saturating_sub(1).min(STARTUP_RETRY_DOUBLINGS));
    let permille = STARTUP_RETRY_JITTER_MIN_PERMILLE
        + rand::rngs::OsRng.next_u32() % (STARTUP_RETRY_JITTER_SPAN_PERMILLE + 1);
    doubled.mul_f64(f64::from(permille) / f64::from(PERMILLE))
}

/// Most doublings of the start-up retry delay: 20 attempts double it at most 19 times.
const STARTUP_RETRY_DOUBLINGS: u32 = 19;
/// The jitter factor of the start-up retry delay, in thousandths: 500 to 1500.
const STARTUP_RETRY_JITTER_MIN_PERMILLE: u32 = 500;
const STARTUP_RETRY_JITTER_SPAN_PERMILLE: u32 = 1000;
/// Thousandths in one.
const PERMILLE: u32 = 1000;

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
type PgReloader = Reloader<AliasedSource<PgSnapshotSource>, PgCatalogStore, SystemClock>;

/// The authenticator of this instance (its callers, the HTTP entry points, arrive with P10).
pub(crate) type PgAuthenticator =
    Authenticator<PgPrincipalRepo, RedisLimiter, SystemClock, UlidGen>;

/// The `listen`, `snapshot_load` and `backlog_drain` steps (D40); the caller starts the reloader
/// once its followers are subscribed.
async fn load_config(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    secrets: &Secrets,
    metrics: &Arc<MetricsRegistry>,
    aliases: AliasTable,
    life: &mut Lifecycle,
) -> Result<(PgReloader, SnapshotHandle), StartupError> {
    let platform = Arc::clone(metrics) as Arc<dyn PlatformMetrics>;
    let source = AliasedSource::new(
        PgSnapshotSource::new(
            pools,
            secrets.listen_url.clone(),
            format!("litellm_listen_{}", instance_suffix(life.instance)),
        )
        .with_metrics(Arc::clone(&platform)),
        aliases.clone(),
    )
    .with_switches(CapabilitySwitches::new(
        cfg.providers.disabled.iter().cloned(),
        &aliases,
        cfg.guardrails.enabled,
        cfg.routing.smart_enabled,
    ));
    let (reloader, snapshot) = Reloader::new(
        source,
        PgCatalogStore::new(pools, Arc::new(UlidGen)),
        SystemClock,
        cfg.config_sync.reload_config(),
    );
    let mut reloader = reloader.with_metrics(platform);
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
) -> Result<Arc<PgAuthenticator>, StartupError> {
    Authenticator::new(
        PgPrincipalRepo::new(pools),
        limiter,
        snapshot.clone(),
        SystemClock,
        UlidGen,
        cfg.auth.auth_config(master_key, cfg.config_sync.deadline),
    )
    .map(Arc::new)
    .map_err(fail(SECRETS_KEK, Exit::Config, "master_key_invalid"))
}

/// Applies the reloader's invalidations to the principal cache and the end-user cache. Started
/// before the reloader runs (E-T19-7, E-T20-5): the end-user feed is subscribed here, so no
/// change the reloader announces is missed.
fn follow_invalidations(
    auth: Arc<PgAuthenticator>,
    end_users: Arc<EndUserCache<PgEndUserRepo>>,
    reloader: &PgReloader,
    tasks: Tasks<'_>,
) {
    let Tasks { stop, set } = tasks;
    let auth_stop = stop.clone();
    set.spawn(async move { auth.run_invalidation(auth_stop).await });
    let feed = reloader.end_user_invalidations();
    let end_user_stop = stop.clone();
    set.spawn(async move { end_users.follow(feed, end_user_stop).await });
}

/// Background tasks stopped together on shutdown.
pub(crate) struct Tasks<'a> {
    pub(crate) stop: &'a CancellationToken,
    pub(crate) set: &'a mut JoinSet<()>,
}

/// The leader-elected jobs, registered on every role; the scheduler elects only those `role`
/// runs (admin jobs are admin only).
fn scheduler(
    boot: &Bootstrap,
    pools: &PgPools,
    billing: &PgBillingRepo,
    lock: PgJobLock,
    keyring: Arc<KeyRing>,
    role: Role,
    upstream: UpstreamJobs<'_>,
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
        envelope: Arc::clone(&keyring),
        ttl: cfg.heartbeat.ttl,
        batch: REWRAP_BATCH,
        blocked_alerts: Some(Arc::clone(&upstream.ops)),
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
    if let Some(source) = boot.beta_headers_source.clone() {
        jobs.register(Box::new(BetaHeadersRefreshJob {
            source,
            store: PgCatalogStore::new(pools, Arc::new(UlidGen)),
            repo: PgBetaHeaderRepo::new(pools, Arc::new(UlidGen)),
            clock: SystemClock,
            poll: cfg.catalog.beta_headers.poll_interval,
            limits: BetaHeaderLimits {
                min_retained_permille: cfg.catalog.beta_headers.min_retained_permille,
            },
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
        guardrail_results_retention_days: cfg.guardrails.results_retention_days,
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
    jobs.register(Box::new(SpendExportJob {
        repo: PgSpendExports::new(pools),
        encoders: SpendExportEncoders,
        max_rows: cfg.admin.limits.export_max_rows,
    }));
    jobs.register(Box::new(SpendExportCleanup {
        repo: PgSpendExports::new(pools),
    }));
    jobs.register(Box::new(PlatformRetention {
        baseline: PgAutorouterBaselineStore::new(pools),
        rollups: PgSmartRollupStore::new(pools),
        telemetry: PgTelemetryReportStore::new(pools),
        clock: SystemClock,
        days: PlatformRetentionDays {
            autorouter_baseline: cfg.retention.autorouter_baseline_days,
            smart_rollup_events: cfg.retention.smart_rollup_event_days,
            telemetry_reports: cfg.retention.telemetry_report_days,
        },
    }));
    jobs.register(Box::new(litellm_app::jobs::ShadowEvalCloseJob {
        repo: litellm_infra_postgres::shadow_evals::PgShadowEvalRunRepo::new(pools),
    }));
    jobs.register(Box::new(
        litellm_app::agents::session::SessionBudgetReclaimJob {
            repo: billing.clone(),
            idle: cfg.a2a.session_ttl(),
        },
    ));
    for job in p4_wiring::leader_jobs(cfg, pools, billing, &upstream.snapshot) {
        jobs.register(job);
    }
    let UpstreamJobs {
        snapshot,
        providers,
        health,
        instance,
        ops: _,
    } = upstream;
    jobs.register(Box::new(ProviderSpecReview {
        attestations: PgSpecAttestationRepo::new(pools),
        billing: billing.clone(),
        snapshot: snapshot.clone(),
        specs: Arc::clone(&boot.appended) as Arc<dyn ServedSpecs>,
    }));
    jobs.register(Box::new(ModelDiscovery {
        snapshot: snapshot.clone(),
        providers: Arc::clone(&providers.registry),
        credentials: Arc::clone(&providers.credentials) as Arc<dyn CredentialResolver>,
        repo: PgDiscoveryRepo::new(pools),
    }));
    jobs.register(Box::new(
        ActiveProbe::new(ProbeServices {
            snapshot,
            providers: Arc::clone(&providers.registry),
            credentials: Arc::clone(&providers.credentials) as Arc<dyn CredentialResolver>,
            health,
            billing: billing.clone(),
            teams: billing.clone(),
            clock: Arc::new(SystemClock),
            ids: Arc::new(UlidGen),
            instance,
        })
        .with_health_log(Arc::new(PgHealthChecks::new(pools))),
    ));
    Ok(jobs)
}

/// Billing recovery (a local loop, D8) and the uncertain-backlog guard (D9) on the roles that
/// admit requests; the guard is returned for the admission service. The recovery loop and the
/// refresh (which owns its alert writes) are background tasks: joined on shutdown within the
/// grace period, aborted after it.
fn billing_loops(
    cfg: &BootstrapConfig,
    billing: PgBillingRepo,
    instance: InstanceId,
    role: Role,
    pg_health: PgHealthReceiver,
    hooks: Vec<Arc<dyn ExpiredOpHook>>,
    tasks: Tasks<'_>,
) -> Option<BacklogGuard> {
    if !matches!(role, Role::All | Role::DataPlane) {
        return None;
    }
    let Tasks { stop, set } = tasks;
    let (guard, refresh) =
        BacklogGuard::new(billing.clone(), cfg.billing.backlog_config(), stop.clone());
    set.spawn(refresh);
    set.spawn(RecoveryLoop::run(
        billing,
        instance,
        pg_health,
        cfg.billing.recovery_config(),
        Arc::from(hooks),
        stop.clone(),
    ));
    Some(guard)
}

/// The re-read of `providers.spec_dirs` and the attestations (a local loop of every instance, so
/// each serves the same view of the appended specs).
fn spec_reload_loop(
    boot: &Bootstrap,
    attestations: PgSpecAttestationRepo,
    ops: Arc<dyn OpsAlertWriter>,
    tasks: Tasks<'_>,
) {
    if boot.loaded.config.providers.spec_dirs.is_empty() {
        return;
    }
    let Tasks { stop, set } = tasks;
    set.spawn(providers::reload_appended_specs(
        Arc::clone(&boot.appended),
        attestations,
        ops,
        stop.clone(),
    ));
}

/// While `[http.record]` is on, a WARN at start and every hour after it: the recorded files hold
/// request and response bodies, so an instance left recording is not quiet (design D22).
fn exchange_recording_notice(boot: &Bootstrap, tasks: Tasks<'_>) {
    let Some(dir) = boot.loaded.config.http.record_dir() else {
        return;
    };
    let dir = dir.to_path_buf();
    let Tasks { stop, set } = tasks;
    let stop = stop.clone();
    set.spawn(async move {
        let mut ticker = tokio::time::interval(EXCHANGE_RECORDING_NOTICE_EVERY);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = stop.cancelled() => return,
                _ = ticker.tick() => {}
            }
            tracing::warn!(
                event = "exchange_recording_on",
                dir = %dir.display(),
                "provider exchanges are being recorded: request and response bodies are written to disk"
            );
        }
    });
}

/// The upstream model info refresh (a local loop of every instance that serves requests, D35).
fn model_info_loop(
    cfg: &BootstrapConfig,
    role: Role,
    snapshot: &SnapshotHandle,
    providers: &ProviderServices,
    metrics: Arc<MetricsRegistry>,
    tasks: Tasks<'_>,
) {
    if !cfg.providers.model_info_refresh || !matches!(role, Role::All | Role::DataPlane) {
        return;
    }
    let Tasks { stop, set } = tasks;
    let refresh = ModelInfoRefresh {
        snapshot: snapshot.clone(),
        providers: Arc::clone(&providers.registry),
        credentials: Arc::clone(&providers.credentials) as Arc<dyn CredentialResolver>,
        cache: Arc::new(ModelInfoCache::default()),
        metrics,
    };
    set.spawn(refresh.run(MODEL_INFO_PERIOD, stop.clone()));
}

/// The loop that adds this instance's adaptive router updates to the persisted cells; every
/// instance flushes its own, the add is commutative (design 8.24.4).
fn adaptive_flush_loop(pools: &PgPools, accumulator: Arc<AdaptiveAccumulator>, tasks: Tasks<'_>) {
    let Tasks { stop, set } = tasks;
    let flusher = AdaptiveFlusher::new(accumulator, PgAdaptiveStore::new(pools));
    set.spawn(flusher.run(FLUSH_PERIOD, stop.clone()));
}

/// Inputs of the per-instance loops.
struct Loops<'a> {
    heartbeat: InstanceHeartbeat,
    snapshot: SnapshotHandle,
    redis: RedisClient,
    sidecar: Arc<AlertSidecar>,
    /// Where every PostgreSQL probe result also goes (billing recovery, R6).
    pg_health: PgHealthSender,
    metrics: Arc<dyn ServiceMetrics>,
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
) -> Vec<(tokio::task::Id, &'static str)> {
    let cfg = &boot.loaded.config;
    let fault = cfg.server.fault_end_task.as_deref();
    let Tasks { stop, set } = tasks;
    let watcher = ConfigWatcher::new(loops.path.to_owned(), &boot.loaded, loops.log);
    let watchdog = if cfg.postgres.watchdog.enabled {
        Some(spawn_supervised(
            set,
            TASK_DB_WATCHDOG,
            fault,
            db_watchdog_loop(
                pools.clone(),
                cfg.postgres.watchdog.watchdog_config(),
                Arc::clone(&loops.sidecar),
                stop.clone(),
            ),
        ))
    } else {
        None
    };
    let mut supervised = vec![
        spawn_supervised(set, TASK_SCHEDULER, fault, jobs.run(stop.clone())),
        spawn_supervised(
            set,
            TASK_HEARTBEAT,
            fault,
            HeartbeatLoop::run(
                PgInstanceRegistry::new(pools),
                loops.heartbeat,
                loops.snapshot,
                readiness.handle.watch(),
                Arc::clone(&readiness.writer),
                cfg.heartbeat.interval,
                stop.clone(),
            ),
        ),
        spawn_supervised(
            set,
            TASK_READINESS_PROBE,
            fault,
            probe_loop(
                Probes {
                    writer: Arc::clone(&readiness.writer),
                    pg_health: loops.pg_health,
                    metrics: loops.metrics,
                    pools: pools.clone(),
                    required: cfg.postgres.durability,
                    redis: loops.redis,
                    sidecar: loops.sidecar,
                    interval: cfg.readiness.probe_interval,
                    timeout: cfg.readiness.probe_timeout,
                },
                stop.clone(),
            ),
        ),
        spawn_supervised(
            set,
            TASK_READINESS_PUBLISHER,
            fault,
            run_publisher(readiness.handle.clone(), PUBLISH_INTERVAL, stop.clone()),
        ),
        spawn_supervised(set, TASK_CONFIG_WATCHER, fault, watcher.run(stop.clone())),
    ];
    supervised.extend(watchdog);
    supervised
}

/// The DB health watchdog's supervised loop.
const TASK_DB_WATCHDOG: &str = "db_watchdog";

/// The DB health watchdog (A.3.10, [用户裁定 2026-12-06：ruling 92]): one round per interval, the
/// first after one interval as in the reference; every pool it rebuilds is an ERROR line and an
/// ops alert through the DB failure sidecar.
async fn db_watchdog_loop(
    pools: PgPools,
    cfg: WatchdogConfig,
    sidecar: Arc<AlertSidecar>,
    stop: CancellationToken,
) {
    let mut watchdog = match PoolWatchdog::new(pools, cfg) {
        Ok(watchdog) => watchdog,
        Err(error) => {
            tracing::error!(event = "db_watchdog_not_started", %error);
            return;
        }
    };
    let mut ticker = tokio::time::interval(watchdog.interval());
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await;
    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            _ = ticker.tick() => {}
        }
        for rebuilt in watchdog.check().await {
            let class = match rebuilt.reason {
                RebuildReason::Unreachable(class) => class,
                RebuildReason::ReadOnly => DbFailureClass::Connection,
            };
            tracing::error!(
                event = "db_watchdog_pool_rebuilt",
                pool = rebuilt.pool.as_str(),
                reason = ?rebuilt.reason,
                detail = %rebuilt.detail,
            );
            sidecar.observe(DbFailure {
                operation: "db_watchdog",
                class,
                message: format!("pool {} rebuilt: {}", rebuilt.pool.as_str(), rebuilt.detail),
                at: SystemClock.now(),
            });
        }
    }
}

/// Spawns one supervised loop and returns its id with its name. The `server.fault_end_task`
/// test hook replaces the named loop by one that ends at once.
fn spawn_supervised(
    set: &mut JoinSet<()>,
    name: &'static str,
    fault: Option<&str>,
    task: impl Future<Output = ()> + Send + 'static,
) -> (tokio::task::Id, &'static str) {
    let handle = if fault == Some(name) {
        tracing::warn!(
            task = name,
            "fault_end_task: the loop is replaced by one that ends at once"
        );
        set.spawn(async {})
    } else {
        set.spawn(task)
    };
    (handle.id(), name)
}

/// What the readiness probe loop probes and where it reports.
struct Probes {
    writer: Arc<ReadinessWriter>,
    pg_health: PgHealthSender,
    metrics: Arc<dyn ServiceMetrics>,
    pools: PgPools,
    required: Durability,
    redis: RedisClient,
    sidecar: Arc<AlertSidecar>,
    interval: Duration,
    timeout: Duration,
}

/// Feeds readiness: the durability check and persistence probe of PostgreSQL, and the Redis
/// connection state. Each PostgreSQL result is also sent to the billing recovery feed (R6).
async fn probe_loop(probes: Probes, stop: CancellationToken) {
    let Probes {
        writer,
        pg_health,
        metrics,
        pools,
        required,
        redis,
        sidecar,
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
        let probed = Instant::now();
        let (postgres, failure) = probe_postgres(&pools, required, timeout).await;
        if let (Some(class), PostgresHealth::ProbeFailed(message)) = (failure, &postgres) {
            sidecar.observe(DbFailure {
                operation: "readiness_probe",
                class,
                message: message.clone(),
                at: SystemClock.now(),
            });
        }
        if postgres == PostgresHealth::Ok {
            metrics.dependency_latency("postgres", probed.elapsed());
        }
        if let Ok(Ok(took)) = tokio::time::timeout(timeout, redis.ping()).await {
            metrics.dependency_latency("redis", took);
        }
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

/// The class a failed probe is reported to the sidecar under, `None` for one that says nothing
/// about the database being unwell.
fn pool_failure_class(error: &PoolError) -> Option<DbFailureClass> {
    match error {
        PoolError::ProbeTimeout => Some(DbFailureClass::Timeout),
        PoolError::Connect(error) | PoolError::Acquire(error) | PoolError::Db(error) => {
            failure_class(error)
        }
        PoolError::InvalidUrl
        | PoolError::Config(_)
        | PoolError::CloseTimeout { .. }
        | PoolError::IamToken(_) => None,
    }
}

async fn probe_postgres(
    pools: &PgPools,
    required: Durability,
    timeout: Duration,
) -> (PostgresHealth, Option<DbFailureClass>) {
    let pool = pools.admission();
    match tokio::time::timeout(timeout, durability::check(pool, required)).await {
        Err(_) => (
            PostgresHealth::ProbeFailed("durability check timed out".to_owned()),
            Some(DbFailureClass::Timeout),
        ),
        Ok(Err(error)) => (
            PostgresHealth::ProbeFailed(error.to_string()),
            pool_failure_class(&error),
        ),
        Ok(Ok(DurabilityStatus::SyncReplicationUnavailable { reason })) => {
            (PostgresHealth::SyncReplicationUnavailable(reason), None)
        }
        Ok(Ok(DurabilityStatus::Ok | DurabilityStatus::SingleNodeDev)) => {
            match durability::persist_probe(pool, timeout).await {
                Ok(_) => (PostgresHealth::Ok, None),
                Err(error) => (
                    PostgresHealth::ProbeFailed(error.to_string()),
                    pool_failure_class(&error),
                ),
            }
        }
    }
}

/// Binds the listener and serves the health routes, and on the roles that admit requests the
/// inference routes, through the inbound protection of the role's plane (`all` serves the data
/// plane's).
async fn http_listen(
    cfg: &BootstrapConfig,
    role: Role,
    readiness: ReadinessHandle,
    inference: Option<Inference>,
    search: Option<(Router, Arc<dyn SkillEdge>)>,
    admin_mcp: Option<AdminMcpMount>,
    identity: Router,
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
    let mut inbound_config = cfg.server.inbound.inbound_config();
    let serves_inference = inference.is_some();
    let (routes, agents_admin) = match inference {
        Some(Inference {
            services,
            edge,
            surface,
            a2a,
            harness,
            agents_admin,
            apply,
            mcp,
            ..
        }) => {
            inbound_config.body_limit_exemption = surface.exemption();
            let inference = inference_http::router(services, edge);
            let inference = match a2a {
                Some(a2a) => a2a.merge(inference),
                None => inference,
            };
            let inference = match harness {
                Some(harness) => harness.merge(inference),
                None => inference,
            };
            let inference = match mcp {
                Some(mcp) => mcp.merge(inference),
                None => inference,
            };
            let (search, skills) = match search {
                Some((search, skills)) => (Some(search), Some(skills)),
                None => (None, None),
            };
            let routes = apply.merge(surface.attach(match search {
                Some(search) => search.merge(inference),
                None => inference,
            }));
            let routes = match skills {
                Some(edge) => skills_local::attach(routes, edge),
                None => routes,
            };
            let routes = if cfg.endpoints.disabled.is_empty() {
                routes
            } else {
                routes.layer(axum::middleware::from_fn_with_state(
                    Arc::new(cfg.endpoints.disabled.clone()),
                    litellm_api_http::capability_switch::gate,
                ))
            };
            (routes, Some(agents_admin))
        }
        None => (Router::new(), None),
    };
    // `identity` goes first: of two default fallbacks the merge keeps the second, and the one of
    // `routes` carries the passthrough interception. The agent management routes belong to the
    // admin side, so they join `identity`, and only on an instance that has both planes.
    let routes = match role {
        Role::All => identity
            .merge(agents_admin.unwrap_or_default())
            .merge(console_assets::routes(&cfg.console, &cfg.session.cookies()))
            .merge(routes),
        Role::Admin => identity
            .merge(console_assets::routes(&cfg.console, &cfg.session.cookies()))
            .merge(routes),
        Role::DataPlane => routes,
    };
    let stop = CancellationToken::new();
    let routes = match (role, admin_mcp) {
        (Role::All | Role::Admin, Some(mount)) => mount.attach(cfg, routes, &stop)?,
        _ => routes,
    };
    // The Claude Code gateway aliases hand their requests to this whole router, so the canonical
    // authentication, admission and billing run; only an instance that serves inference has them.
    let routes = if serves_inference {
        claude_code_gateway::alias_router(&routes).merge(routes)
    } else {
        routes
    };
    let router = inbound::apply(routes, ops::router(readiness), &inbound_config, plane);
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

/// What the hosted admin MCP takes from the identity side (design §8.17.4, ruling 53); present
/// only when `[admin_mcp] enabled`.
struct AdminMcpMount {
    auth: PgAdminAuth,
    gate: Arc<dyn RuntimeGate>,
}

impl AdminMcpMount {
    /// Mounts `POST /admin/v1/mcp` over `routes`, the whole router of the instance: a tool call
    /// reaches the same management route a direct request does. Host, origin, protocol and
    /// message size follow `[mcp]`. An `allowed_tools` name the catalog lacks stops the start.
    fn attach(
        self,
        cfg: &BootstrapConfig,
        routes: Router,
        stop: &CancellationToken,
    ) -> Result<Router, StartupError> {
        let section = &cfg.admin_mcp;
        let mounted = litellm_api_http::admin_mcp::router(
            self.auth,
            self.gate,
            routes.clone(),
            litellm_api_http::admin_mcp::AdminMcpConfig {
                read_only: section.read_only,
                allowed_tools: section.allowed_tools.clone(),
                max_result_bytes: section.max_result_bytes,
                host_origin: litellm_api_http::mcp::HostOriginPolicy {
                    allowed_hosts: cfg.mcp.allowed_hosts.clone(),
                    allowed_origins: cfg.mcp.allowed_origins.clone(),
                },
                protocol: mcp_gateway::protocol_policy(cfg),
                max_message_bytes: cfg.mcp.max_message_bytes,
                shutdown: stop.clone(),
            },
        )
        .map_err(fail(HTTP_LISTEN, Exit::Config, "admin_mcp_invalid"))?;
        tracing::info!(
            read_only = section.read_only,
            allowed_tools = section.allowed_tools.len(),
            "admin_mcp_mounted"
        );
        Ok(mounted.merge(routes))
    }
}

/// Binds the dedicated metrics port and serves `/metrics`, `/health/live` and `/health/ready`
/// on it (plan D2): over TLS when a certificate is configured, behind the bearer token when one
/// is. On every role, since every instance has its own metrics and its own readiness.
async fn metrics_listen(
    cfg: &BootstrapConfig,
    secrets: &Secrets,
    registry: Arc<MetricsRegistry>,
    readiness: ReadinessHandle,
) -> Result<(CancellationToken, JoinHandle<()>), StartupError> {
    let section = &cfg.telemetry.metrics;
    let listener = TcpListener::bind(section.listen).await.map_err(fail(
        HTTP_LISTEN,
        Exit::Other,
        "metrics_bind_failed",
    ))?;
    let transport = match (&secrets.metrics_tls, section.listen.ip().is_loopback()) {
        (Some(_), _) => "tls",
        (None, true) => "plaintext_loopback",
        (None, false) => {
            tracing::warn!(listen = %section.listen, "metrics_plaintext");
            "plaintext"
        }
    };
    tracing::info!(
        listen = %section.listen,
        transport,
        authenticated = secrets.metrics_bearer.is_some(),
        org_whitelist = section.org_whitelist.len(),
        "metrics_listening"
    );
    let scrape: metrics_http::Scrape = Arc::new(move || {
        let registry = Arc::clone(&registry);
        async move { registry.scrape().await }.boxed()
    });
    let router = metrics_http::router(readiness, scrape, secrets.metrics_bearer.clone());
    let stop = CancellationToken::new();
    let task = tokio::spawn(serve_metrics(
        listener,
        router,
        secrets.metrics_tls.clone(),
        ServeConfig {
            header_read_timeout: cfg.server.header_read_timeout,
            grace: cfg.server.shutdown_grace,
        },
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
            Ok((stream, peer)) => {
                let builder = Arc::clone(&builder);
                let router = router.clone();
                let watcher = graceful.watcher();
                tokio::spawn(async move {
                    let first_request = CancellationToken::new();
                    let seen = first_request.clone();
                    let service = TowerToHyperService::new(router.map_request(
                        move |mut request: http::Request<Incoming>| {
                            seen.cancel();
                            request.extensions_mut().insert(ConnectInfo(peer));
                            request
                        },
                    ));
                    // With upgrades: a WebSocket route answers 101 and takes the connection over; a
                    // connection served without them sends the 101 and then drops the socket.
                    let connection = watcher.watch(
                        builder.serve_connection_with_upgrades(TokioIo::new(stream), service),
                    );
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
        if let Some(drain) = &self.mcp_drain {
            tracing::info!("mcp_drain_started");
            drain.cancel();
        }
        if let Some(inference) = &self.inference {
            inference.drain.begin();
            inference.draining.registry.close();
        }
        let draining = tokio::time::Instant::now();
        if let Some((stop, task)) = self.http.take() {
            stop.cancel();
            if let Err(error) = task.await {
                tracing::error!(%error, "http server task failed");
            }
        }
        if let Some((stop, task)) = self.metrics.take() {
            stop.cancel();
            if let Err(error) = task.await {
                tracing::error!(%error, "metrics server task failed");
            }
        }
        if let Some(inference) = self.inference.take() {
            finish_calls(inference, self.grace.saturating_sub(draining.elapsed())).await;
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
        if let Some(exports) = self.exports.take() {
            exports.shutdown().await;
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

/// Waits up to `remaining` for the calls the instance still runs (streams being delivered, calls
/// whose client left, background Responses, gateway-executed batches) and their settlement.
/// Background Responses still running at the end of the grace are stopped and settle what they
/// got; so are the calls still running then, which are cancelled; those that do not finish by
/// then are left to the lease recovery of the billing ledger (§4.1).
async fn finish_calls(inference: InferenceHandles, remaining: Duration) {
    let Draining {
        registry,
        batch_runs,
    } = &inference.draining;
    inference.tasks.close();
    batch_runs.close();
    let (_, calls, runs) = tokio::join!(
        registry.drain(remaining),
        tokio::time::timeout(remaining, inference.tasks.wait()),
        tokio::time::timeout(remaining, batch_runs.wait()),
    );
    if calls.is_ok() && runs.is_ok() {
        tracing::info!(
            in_flight = inference.drain.in_flight(),
            "calls_drained: every call settled"
        );
        return;
    }
    tracing::warn!(
        in_flight = inference.drain.in_flight(),
        tasks = inference.tasks.len(),
        batch_runs = batch_runs.len(),
        "call_drain_timeout: cancelling the calls still running"
    );
    inference.shutdown.cancel();
    let (calls, runs) = tokio::join!(
        tokio::time::timeout(CANCELLED_CALLS_SETTLE, inference.tasks.wait()),
        tokio::time::timeout(CANCELLED_CALLS_SETTLE, batch_runs.wait()),
    );
    if calls.is_err() || runs.is_err() {
        tracing::error!(
            tasks = inference.tasks.len(),
            batch_runs = batch_runs.len(),
            "calls_left_to_recovery: their leases expire and billing recovery settles them"
        );
    }
}

/// Names the old OpenTelemetry environment variables that are set. The gateway reads none of
/// them: each one is reported with the `[telemetry.otlp]` key that replaces it, or as
/// unsupported. Values are never read.
/// Design §8.19.7: the old `OTEL_*` variables map to `[telemetry.otlp]` keys and are not read;
/// only their names are, to say so. Listed in the strict scan's `CRATE_ENV_READS`.
fn report_legacy_otel_variables() {
    for name in std::env::vars_os().filter_map(|(name, _)| name.into_string().ok()) {
        match legacy_otel(&name) {
            Some(LegacyOtel::Key(key)) => tracing::warn!(
                variable = %name,
                replacement = key,
                "legacy_otel_variable_ignored: set the telemetry.otlp key instead"
            ),
            Some(LegacyOtel::Unsupported) => {
                tracing::warn!(variable = %name, "legacy_otel_variable_unsupported");
            }
            None => {}
        }
    }
}

/// Resolves one secret that is given inline or as a reference.
async fn resolve_field(
    source: &SecretField,
    resolver: &BootstrapSecrets<'_>,
) -> Result<SecretValue, StartupError> {
    match source {
        SecretField::Inline(value) => Ok(value.clone()),
        SecretField::Reference(reference) => resolve_reference(reference, resolver).await,
    }
}

/// `[telemetry.otlp]` with the header values resolved (exit 2 when it is unusable). Errors never
/// carry a header value.
async fn resolve_otlp(
    section: &OtlpSection,
    resolver: &BootstrapSecrets<'_>,
) -> Result<Option<OtlpConfig>, StartupError> {
    let mut pairs = Vec::with_capacity(section.headers().len());
    for (name, source) in section.headers() {
        pairs.push((name.clone(), resolve_field(source, resolver).await?));
    }
    let headers =
        OtlpHeaders::new(pairs).map_err(fail(SECRETS_KEK, Exit::Config, "otlp_headers_invalid"))?;
    section
        .config(headers)
        .map_err(fail(SECRETS_KEK, Exit::Config, "otlp_invalid"))
}

/// `[telemetry.sentry]` with the DSN resolved (exit 2 when it is unusable). Errors never carry
/// the DSN.
async fn resolve_sentry(
    section: &SentrySection,
    resolver: &BootstrapSecrets<'_>,
) -> Result<Option<SentryConfig>, StartupError> {
    let Some(source) = section.dsn() else {
        return Ok(None);
    };
    let dsn = resolve_field(source, resolver).await?;
    section
        .config(&dsn)
        .map(Some)
        .map_err(fail(SECRETS_KEK, Exit::Config, "sentry_dsn_invalid"))
}

/// The platform exporters that run: OTLP traces and Sentry reports.
struct PlatformExport {
    otlp: Option<OtlpExporter>,
    sentry: Option<SentryClient>,
}

/// Starts the exporters of the resolved configuration. Their queues are bounded and their
/// delivery runs in background tasks, so a collector that is down never reaches a request.
fn platform_export(
    secrets: &Secrets,
    boot: &Bootstrap,
    log: &LogHandle,
) -> Result<PlatformExport, StartupError> {
    let policy = boot.loaded.config.http.global_url_policy();
    let otlp = secrets
        .otlp
        .as_ref()
        .map(|config| OtlpExporter::start(config, &boot.http, policy.clone(), log.otlp_slot()))
        .transpose()
        .map_err(fail(PLATFORM_EXPORT, Exit::Config, "otlp_start_failed"))?;
    let sentry = secrets
        .sentry
        .as_ref()
        .map(|config| SentryClient::start(config, &boot.http, policy, log.sentry_slot()))
        .transpose()
        .map_err(fail(PLATFORM_EXPORT, Exit::Config, "sentry_start_failed"))?;
    if sentry.is_some() {
        install_panic_hook(log.sentry_slot());
    }
    tracing::info!(
        otlp = otlp.is_some(),
        sentry = sentry.is_some(),
        "platform_export_started"
    );
    Ok(PlatformExport { otlp, sentry })
}

impl PlatformExport {
    fn stats(&self) -> Vec<Arc<ExportStats>> {
        let otlp = self
            .otlp
            .iter()
            .map(|exporter| Arc::clone(exporter.stats()));
        let sentry = self.sentry.iter().map(|client| Arc::clone(client.stats()));
        otlp.chain(sentry).collect()
    }

    /// Publishes the export counters on `/metrics` when any exporter runs.
    fn register(&self, metrics: &MetricsRegistry) {
        let stats = self.stats();
        if !stats.is_empty() {
            metrics.register_source("platform_export", Arc::new(ExportSource::new(stats)));
        }
    }

    async fn shutdown(self) {
        if let Some(otlp) = self.otlp {
            otlp.shutdown().await;
        }
        if let Some(sentry) = self.sentry {
            sentry.shutdown().await;
        }
    }
}

/// The request log (design §8.26.3): on the roles that admit requests the queue and its single
/// writer task, the policy refresh and the hook the edge opens a context with; on every role the
/// four leader-elected jobs. `None` when `[request_log] enabled` is false or the role admits no
/// request. A policy that cannot be read at start is logged and the platform default (no body
/// kept) applies until a refresh succeeds.
#[allow(clippy::too_many_arguments)] // the pieces the log is wired from
async fn request_log_services(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    sealer: &Arc<PgTeamSealer>,
    metrics: Arc<dyn ServiceMetrics>,
    ops: Arc<dyn OpsAlertWriter>,
    instance: InstanceId,
    role: Role,
    jobs: &mut JobScheduler<PgJobLock, PgJobRunRepo, SystemClock>,
    tasks: Tasks<'_>,
) -> Option<Arc<litellm_app::request_log::RequestLogHook>> {
    use litellm_app::request_log::jobs::{
        RequestLogErasure, RequestLogPartitions, RequestLogRetention, RequestLogRetentionJob,
        RequestLogShortRetention,
    };
    use litellm_infra_postgres::request_log::PgRequestLogMaintenance;
    let section = &cfg.request_log;
    if !section.enabled {
        tracing::info!(event = "request_log_disabled");
        return None;
    }
    let retention = RequestLogRetention {
        details_days: cfg.retention.request_log_days,
        bodies_days: cfg.retention.body_retention_cap_days,
        rollup_days: section.rollup_days,
        health_days: section.health_check_days,
    };
    let lock_timeout = cfg.billing.partition_lock_timeout;
    jobs.register(Box::new(RequestLogPartitions {
        repo: PgPartitionMaintenance::new(pools, lock_timeout, Arc::new(UlidGen)),
    }));
    jobs.register(Box::new(RequestLogRetentionJob {
        repo: PgPartitionMaintenance::new(pools, lock_timeout, Arc::new(UlidGen)),
        clock: SystemClock,
        retention,
    }));
    jobs.register(Box::new(RequestLogShortRetention {
        repo: PgRequestLogMaintenance::new(pools),
        clock: SystemClock,
        retention,
    }));
    jobs.register(Box::new(RequestLogErasure {
        repo: PgRequestLogMaintenance::new(pools),
        ids: UlidGen,
    }));
    if !matches!(role, Role::All | Role::DataPlane) {
        return None;
    }
    request_log_hook(cfg, pools, sealer, metrics, ops, instance, tasks).await
}

/// The queue, the writer task, the policy refresh and the hook of an instance that admits
/// requests; `None` when the redaction of the log cannot be built.
async fn request_log_hook(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    sealer: &Arc<PgTeamSealer>,
    metrics: Arc<dyn ServiceMetrics>,
    ops: Arc<dyn OpsAlertWriter>,
    instance: InstanceId,
    tasks: Tasks<'_>,
) -> Option<Arc<litellm_app::request_log::RequestLogHook>> {
    use litellm_app::request_log::{
        PolicyCache, RequestLogHook, RequestLogQueue, ServiceLogMetrics,
    };
    use litellm_infra_postgres::request_log::{PgRequestLogPolicyRepo, RequestLogWriter};
    let section = &cfg.request_log;
    let log_metrics: Arc<dyn litellm_ports::request_log::RequestLogMetrics> =
        Arc::new(ServiceLogMetrics(metrics));
    let rollups = Arc::new(litellm_domain::request_log::RollupAccumulator::new());
    let (sink, receiver) = RequestLogQueue::channel(
        section.queue_capacity,
        Arc::clone(&log_metrics),
        Arc::clone(&rollups),
    );
    let writer = RequestLogWriter::new(
        pools.logging().clone(),
        Arc::clone(sealer) as Arc<dyn litellm_ports::blob::ChunkSealer>,
        log_metrics,
        rollups,
        ops,
    );
    let Tasks { stop, set } = tasks;
    set.spawn(writer.run(receiver, section.writer(), stop.clone()));
    tracing::info!(event = "request_log_writer_started");
    let policy = PolicyCache::new();
    let policy_repo = PgRequestLogPolicyRepo::new(pools);
    if let Err(error) = policy.refresh(&policy_repo).await {
        tracing::warn!(event = "request_log_policy_load_failed", %error);
    }
    set.spawn(
        policy
            .clone()
            .run(policy_repo, section.policy_refresh, stop.clone()),
    );
    let redactor = match litellm_util::redaction::SecretRedactor::new(
        litellm_util::redaction::DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH,
    ) {
        Ok(redactor) => redactor,
        Err(error) => {
            tracing::error!(event = "request_log_redactor_failed", %error);
            return None;
        }
    };
    Some(RequestLogHook::new(
        Arc::new(sink),
        Arc::new(policy),
        redactor,
        litellm_domain::request_log::AuthFailureDetailLimiter::new(
            section.auth_failure_per_second,
            section.auth_failure_per_ip_per_minute,
        ),
        Arc::new(OsRandom),
        Arc::new(SystemClock),
        litellm_infra_postgres::ids::to_uuid(instance.ulid()),
    ))
}

/// The management routes of the request log and the analytics (design §8.26.5): behind the same
/// authentication as every `/admin/v1` route, over the replica when one is configured.
fn request_log_routes(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    identity: &crate::identity_wiring::Identity,
    sealer: &Arc<PgTeamSealer>,
) -> Router {
    use litellm_app::admin::analytics::AnalyticsAdmin;
    use litellm_app::admin::request_logs::RequestLogAdmin;
    use litellm_infra_postgres::request_log::{PgAnalytics, PgRequestLogQuery};
    let timeout = cfg.request_log.query_statement_timeout;
    let admin = Arc::new(RequestLogAdmin::new(
        PgRequestLogQuery::new(pools, timeout),
        Arc::clone(sealer) as Arc<dyn litellm_ports::blob::ChunkSealer>,
        UlidGen,
        SystemClock,
    ));
    let tools = Arc::new(litellm_app::mcp::tool_registry::ToolRegistryService::new(
        litellm_infra_postgres::mcp_catalog::PgMcpCatalogRepo::new(pools),
        litellm_infra_postgres::mcp_catalog::PgMcpCatalogRepo::new(pools),
        UlidGen,
    ));
    let analytics = Arc::new(AnalyticsAdmin::new(PgAnalytics::new(pools, timeout)));
    litellm_api_http::admin::tools::logs_router(
        identity.admin_auth(),
        tools,
        Arc::clone(&admin),
        identity.edge(),
    )
    .merge(litellm_api_http::admin::request_logs::router(
        identity.admin_auth(),
        admin,
        identity.edge(),
    ))
    .merge(litellm_api_http::admin::analytics::router(
        identity.admin_auth(),
        analytics,
        identity.edge(),
    ))
}

/// Connects the admin pools of a maintenance command and checks the schema hash.
async fn maintenance_pools(
    boot: &Bootstrap,
    cfg: &BootstrapConfig,
    application: &str,
) -> Result<PgPools, StartupError> {
    let secrets = secrets_kek(cfg, &boot.http).await?;
    let pools = PgPools::connect_with(
        &cfg.postgres.pools_config(
            secrets.pg_url.clone(),
            secrets.read_replica_url.clone(),
            application.to_owned(),
        ),
        secrets.pg_credential.clone(),
    )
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
    Ok(pools)
}

/// One fact the isolated original timeline recorded after the restore point (design 13.1).
#[derive(Debug, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum GateRecord {
    /// `audit_log` action `key.revoke` of the original timeline.
    KeyRevoked { key_id: ApiKeyId },
    /// A response the original timeline deleted (`responses.deleted_at`).
    ResponseDeleted { response_id: String },
    /// A team the original timeline deleted (its keys are revoked, `CascadeMode::Revoke`).
    TeamDeleted { team_id: TeamId },
    /// A project the original timeline deleted.
    ProjectDeleted { project_id: ProjectId },
    /// A credential the original timeline deleted.
    CredentialDeleted { credential_id: CredentialId },
    /// An MCP server the original timeline deleted.
    McpServerDeleted { server_id: McpServerId },
    /// A prompt the original timeline deleted.
    PromptDeleted { prompt_id: PromptId },
    /// A grant the original timeline revoked (narrowing of access).
    GrantRevoked { grant_id: GrantId },
    /// A membership the original timeline removed (narrowing of a role).
    MembershipRemoved { membership_id: MembershipId },
    /// A model group the original timeline deleted (its deployments are deleted with it).
    ModelGroupDeleted { group_id: ModelGroupId },
    /// A deployment the original timeline deleted.
    DeploymentDeleted { deployment_id: DeploymentId },
    /// A search tool the original timeline deleted (its grants are deleted with it).
    SearchToolDeleted { search_tool_id: SearchToolId },
    /// An agent the original timeline deleted (its grants and identity are removed with it).
    AgentDeleted { agent_id: AgentId },
}

/// `restore-gate --file <jsonl> --actor <email>`: re-applies the revocations and deletions the
/// original timeline recorded after the restore point, so a restore does not bring old keys or
/// deleted bodies back (design 13.1, "恢复门禁"). Only with `billing.maintenance = true`; the actor
/// must be an active `platform_admin`, as for `billing-import`. Idempotent. One result line per
/// record; on success the `restore_gate.verified` audit row is written, which the lift of the
/// maintenance mode refers to. The exit code is 0 only when every record is in force.
pub(crate) async fn restore_gate(path: &Path, file: &Path, actor_email: &str) -> ExitCode {
    let log = match init_global(&LogConfig::default()) {
        Ok(log) => log,
        Err(error) => {
            eprintln!("cannot initialize logging: {error}");
            return Exit::Other.code();
        }
    };
    match run_restore_gate(path, file, actor_email, &log).await {
        Ok(code) => code,
        Err(error) => error.report(),
    }
}

async fn run_restore_gate(
    path: &Path,
    file: &Path,
    actor_email: &str,
    log: &LogHandle,
) -> Result<ExitCode, StartupError> {
    let boot = bootstrap(path, log)?;
    let cfg = &boot.loaded.config;
    if !cfg.billing.maintenance {
        return Err(
            fail(BOOTSTRAP_CONFIG, Exit::Config, "maintenance_required")(
                "the restore gate runs only with billing.maintenance = true",
            ),
        );
    }
    let records = read_gate_file(file)?;
    let pools = maintenance_pools(&boot, cfg, "litellm_restore_gate").await?;
    let outcome = apply_gate(cfg, &pools, actor_email, &records).await;
    if let Err(error) = pools.close().await {
        tracing::warn!(%error, "postgres_pools_close_failed");
    }
    outcome
}

fn read_gate_file(file: &Path) -> Result<Vec<GateRecord>, StartupError> {
    let invalid =
        |detail: String| fail(BOOTSTRAP_CONFIG, Exit::Config, "gate_file_invalid")(detail);
    let text = std::fs::read_to_string(file)
        .map_err(|error| invalid(format!("{}: {error}", file.display())))?;
    let records = text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(number, line)| {
            serde_json::from_str(line)
                .map_err(|error| invalid(format!("line {}: {error}", number + 1)))
        })
        .collect::<Result<Vec<GateRecord>, _>>()?;
    if records.is_empty() {
        return Err(invalid(format!("{}: no records", file.display())));
    }
    Ok(records)
}

async fn apply_gate(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    actor_email: &str,
    records: &[GateRecord],
) -> Result<ExitCode, StartupError> {
    let billing = PgBillingRepo::new(pools, cfg.billing.billing_config(), Arc::new(UlidGen));
    let admin = billing
        .active_platform_admin(actor_email)
        .await
        .map_err(|error| fail(POSTGRES, Exit::Other, "restore_gate_refused")(error))?
        .ok_or_else(|| {
            fail(POSTGRES, Exit::Other, "restore_gate_refused")(
                "the actor is not an active platform administrator",
            )
        })?;
    let actor_id = admin.to_string();
    let gate = PgRestoreGate::new(pools);
    let keys = PgKeyRepo::new(pools);
    let (mut reapplied, mut already, mut absent) = (0u32, 0u32, 0u32);
    for record in records {
        let (applied, line) = match record {
            GateRecord::KeyRevoked { key_id } => {
                let applied = revoke_key(&gate, &keys, &actor_id, *key_id)
                    .await
                    .map_err(gate_failed)?;
                (
                    applied,
                    format!(
                        r#"{{"kind":"key_revoked","key_id":"{key_id}","status":"{applied:?}"}}"#
                    ),
                )
            }
            GateRecord::ResponseDeleted { response_id } => {
                let applied = gate
                    .delete_response(response_id, &actor_id)
                    .await
                    .map_err(gate_failed)?;
                (
                    applied,
                    format!(
                        r#"{{"kind":"response_deleted","response_id":"{response_id}","status":"{applied:?}"}}"#
                    ),
                )
            }
            other => {
                let (kind, id, applied) = remove_resource(&gate, pools, &actor_id, other)
                    .await
                    .map_err(gate_failed)?;
                (
                    applied,
                    format!(r#"{{"kind":"{kind}","id":"{id}","status":"{applied:?}"}}"#),
                )
            }
        };
        match applied {
            Applied::Reapplied => reapplied += 1,
            Applied::AlreadyApplied => already += 1,
            Applied::Absent => absent += 1,
        }
        println!("{line}");
    }
    let details = serde_json::json!({
        "records": records.len(),
        "reapplied": reapplied,
        "already_in_force": already,
        "absent": absent,
    });
    gate.record_verified(&actor_id, &details, jiff::Timestamp::now())
        .await
        .map_err(gate_failed)?;
    println!("{details}");
    Ok(ExitCode::SUCCESS)
}

fn gate_failed<E: std::fmt::Display>(error: E) -> StartupError {
    fail(POSTGRES, Exit::Other, "restore_gate_failed")(error)
}

/// Revokes `key` unless the restored database already refuses it (revoked, expired or deleted).
async fn revoke_key(
    gate: &PgRestoreGate,
    keys: &PgKeyRepo,
    actor_id: &str,
    key: ApiKeyId,
) -> Result<Applied, String> {
    let state = gate
        .key_state(key)
        .await
        .map_err(|error| error.to_string())?;
    match state {
        None => Ok(Applied::Absent),
        Some((_, true)) => Ok(Applied::AlreadyApplied),
        Some((state, false)) if state == "revoked" || state == "expired" => {
            Ok(Applied::AlreadyApplied)
        }
        Some(_) => {
            let write = KeyWrite {
                audit: AuditEntry {
                    id: EventId::new(ulid::Ulid::new()),
                    actor_kind: AuditActorKind::User,
                    actor_id: actor_id.to_owned(),
                },
                event: EventId::new(ulid::Ulid::new()),
                now: jiff::Timestamp::now(),
            };
            keys.revoke(&write, key)
                .await
                .map_err(|error| error.to_string())?;
            Ok(Applied::Reapplied)
        }
    }
}

/// Writes the maintenance transition of this start (design 13.1: lifting the mode is audited).
/// Without the row a lift could not be traced, so a failed write stops the start.
async fn record_maintenance_trail(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    instance: InstanceId,
) -> Result<(), StartupError> {
    let transition = PgRestoreGate::new(pools)
        .record_maintenance(cfg.billing.maintenance, &instance.to_string())
        .await
        .map_err(fail(POSTGRES, Exit::Dependency, "maintenance_audit_failed"))?;
    if let Some(change) = transition {
        tracing::warn!(
            event = "maintenance_transition",
            previous_on = change.previous_on,
            now_on = change.now_on,
            restore_gate_verified = change.restore_gate_verified
        );
        if !change.now_on && !change.restore_gate_verified {
            tracing::warn!(event = "maintenance_lifted_without_restore_gate");
        }
    }
    Ok(())
}

/// Every provider named in `providers.disabled` must exist in this build (by id or alias), so a
/// typo does not leave the provider on while the operator believes it is off.
fn check_disabled_providers(
    cfg: &BootstrapConfig,
    registry: &ProviderRegistry,
    aliases: &AliasTable,
) -> Result<(), StartupError> {
    for name in &cfg.providers.disabled {
        let known =
            aliases.target(name).is_some() || registry.get(&ProviderId(name.clone())).is_some();
        if !known {
            return Err(fail(
                BOOTSTRAP_CONFIG,
                Exit::Config,
                "providers_disabled_unknown",
            )(format!(
                "providers.disabled names `{name}`, which is not a provider of this build"
            )));
        }
    }
    Ok(())
}

/// The audit entry a repository takes the actor and event id from when it audits a gate removal.
fn gate_audit(actor_id: &str) -> AuditEntry {
    AuditEntry {
        id: EventId::new(ulid::Ulid::new()),
        actor_kind: AuditActorKind::User,
        actor_id: actor_id.to_owned(),
    }
}

/// The sealer the gate hands the agent repository. Deleting an agent seals and opens nothing, so a
/// call here is a bug and answers `Failed`.
struct NoSealer;

impl AgentSealer for NoSealer {
    fn seal<'a>(
        &'a self,
        _owner: Option<OrgId>,
        _aad: &'a [u8],
        _plain: &'a [u8],
    ) -> BoxFuture<'a, Result<(TeamId, Vec<u8>), SealFailure>> {
        Box::pin(std::future::ready(Err(SealFailure::Failed)))
    }

    fn open<'a>(
        &'a self,
        _team: TeamId,
        _aad: &'a [u8],
        _sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(std::future::ready(Err(SealFailure::Failed)))
    }
}

/// The kind name, table and id of the resource a record names; `None` for the records of keys and
/// responses, which have their own handlers.
fn resource_of(record: &GateRecord) -> Option<(&'static str, Resource, ulid::Ulid)> {
    Some(match record {
        GateRecord::TeamDeleted { team_id } => ("team_deleted", Resource::Team, team_id.ulid()),
        GateRecord::ProjectDeleted { project_id } => {
            ("project_deleted", Resource::Project, project_id.ulid())
        }
        GateRecord::CredentialDeleted { credential_id } => (
            "credential_deleted",
            Resource::Credential,
            credential_id.ulid(),
        ),
        GateRecord::McpServerDeleted { server_id } => {
            ("mcp_server_deleted", Resource::McpServer, server_id.ulid())
        }
        GateRecord::PromptDeleted { prompt_id } => {
            ("prompt_deleted", Resource::Prompt, prompt_id.ulid())
        }
        GateRecord::GrantRevoked { grant_id } => {
            ("grant_revoked", Resource::Grant, grant_id.ulid())
        }
        GateRecord::MembershipRemoved { membership_id } => (
            "membership_removed",
            Resource::Membership,
            membership_id.ulid(),
        ),
        GateRecord::ModelGroupDeleted { group_id } => {
            ("model_group_deleted", Resource::ModelGroup, group_id.ulid())
        }
        GateRecord::DeploymentDeleted { deployment_id } => (
            "deployment_deleted",
            Resource::Deployment,
            deployment_id.ulid(),
        ),
        GateRecord::SearchToolDeleted { search_tool_id } => (
            "search_tool_deleted",
            Resource::SearchTool,
            search_tool_id.ulid(),
        ),
        GateRecord::AgentDeleted { agent_id } => {
            ("agent_deleted", Resource::Agent, agent_id.ulid())
        }
        GateRecord::KeyRevoked { .. } | GateRecord::ResponseDeleted { .. } => return None,
    })
}

/// Removes the resource a record names through the resource's own repository (its cascade, its
/// revision bump and its audit row), unless the restored database no longer has it alive. A
/// credential, grant or membership is deleted for good, so a missing row is `Absent`.
async fn remove_resource(
    gate: &PgRestoreGate,
    pools: &PgPools,
    actor_id: &str,
    record: &GateRecord,
) -> Result<(&'static str, String, Applied), String> {
    let (kind, resource, id) = resource_of(record).ok_or("not a resource record")?;
    let state = gate
        .resource_state(resource, to_uuid(id))
        .await
        .map_err(|error| error.to_string())?;
    match state {
        ResourceState::Gone => return Ok((kind, id.to_string(), Applied::Absent)),
        ResourceState::Deleted => return Ok((kind, id.to_string(), Applied::AlreadyApplied)),
        ResourceState::Alive => {}
    }
    let audit = gate_audit(actor_id);
    delete_through_repo(gate, pools, &audit, record).await?;
    Ok((kind, id.to_string(), Applied::Reapplied))
}

/// The delete or narrowing call of the repository that owns the resource `record` names.
async fn delete_through_repo(
    gate: &PgRestoreGate,
    pools: &PgPools,
    audit: &AuditEntry,
    record: &GateRecord,
) -> Result<(), String> {
    let tenancy = PgTenancyRepo::new(pools);
    match record {
        GateRecord::TeamDeleted { team_id } => tenancy
            .delete_team(audit, *team_id, CascadeMode::Revoke, None)
            .await
            .map(drop)
            .map_err(|error| error.to_string()),
        GateRecord::ProjectDeleted { project_id } => tenancy
            .delete_project(audit, *project_id)
            .await
            .map(drop)
            .map_err(|error| error.to_string()),
        GateRecord::CredentialDeleted { credential_id } => tenancy
            .delete_credential(audit, *credential_id)
            .await
            .map(drop)
            .map_err(|error| error.to_string()),
        GateRecord::GrantRevoked { grant_id } => tenancy
            .revoke_grant(audit, *grant_id)
            .await
            .map_err(|error| error.to_string()),
        GateRecord::MembershipRemoved { membership_id } => tenancy
            .remove_member(audit, *membership_id)
            .await
            .map(drop)
            .map_err(|error| error.to_string()),
        GateRecord::ModelGroupDeleted { group_id } => tenancy
            .delete_model_group(audit, *group_id)
            .await
            .map(drop)
            .map_err(|error| error.to_string()),
        GateRecord::DeploymentDeleted { deployment_id } => {
            let version = gate
                .deployment_version(to_uuid(deployment_id.ulid()))
                .await
                .map_err(|error| error.to_string())?
                .ok_or("the deployment vanished between the state read and the delete")?;
            let version = u64::try_from(version).map_err(|error| error.to_string())?;
            PgModelAdminRepo::new(pools)
                .delete_deployment(audit, *deployment_id, version)
                .await
                .map_err(|error| error.to_string())
        }
        GateRecord::McpServerDeleted { server_id } => PgMcpServerRepo::new(pools)
            .delete(audit, *server_id)
            .await
            .map_err(|error| error.to_string()),
        GateRecord::PromptDeleted { prompt_id } => PgPromptRepo::new(pools)
            .soft_delete(audit, *prompt_id)
            .await
            .map_err(|error| error.to_string()),
        GateRecord::SearchToolDeleted { search_tool_id } => PgSearchToolRepo::new(pools)
            .delete(audit, *search_tool_id)
            .await
            .map_err(|error| error.to_string()),
        GateRecord::AgentDeleted { agent_id } => PgAgentRepo::new(pools, NoSealer)
            .delete(audit, *agent_id)
            .await
            .map_err(|error| error.to_string()),
        GateRecord::KeyRevoked { .. } | GateRecord::ResponseDeleted { .. } => {
            Err("not a resource record".to_owned())
        }
    }
}
