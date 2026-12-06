//! The P8 half of the composition root (plan Task 70; design §8.12, §8.16, §8.19.3, §8.20, §8.22):
//! the integration drivers and their delivery loops, the guardrail binder, the alert router, the
//! sidecar that survives a PostgreSQL outage, the leader-elected jobs and the management routes.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use futures_util::future::BoxFuture;
use litellm_api_http::alerting::{self as alerting_http, AlertingApi};
use litellm_api_http::guardrail_lists::{self as guardrail_lists_http, GuardrailListsApi};
use litellm_api_http::guardrails::{self as guardrails_http, GuardrailsApi};
use litellm_api_http::integrations::{self as integrations_http, IntegrationsApi};
use litellm_app::alerting::{
    AlertAdmin, AlertAdminParts, AlertPipelineWatchdog, AlertRouter, AlertSidecar, ChannelEnv,
    ChannelSender, DailyReport, DeprecationDetector, DetectorSettings, EgressChannelEnv,
    EmailInvitationDelivery, FallbackReport, HangingDetector, JobFailureWatch, OutageDetector,
    ProjectedLimitDetector, ProviderBill, ROUTER_NAME, RetryPolicy, SettlementFailureCounter,
    SidecarTargets, SlowDetector, SpendCaptureCheck, SpendReports, SpendSettings,
    StateAlertSweeper, TrackingDetector, UserSpendDetector,
};
use litellm_app::cache::retention::{RetentionDefaults, SnapshotRetention};
use litellm_app::config::SnapshotHandle;
use litellm_app::guardrails::admin::{
    AdminServices as GuardrailAdminServices, GuardrailAdmin, GuardrailWriteGate,
};
use litellm_app::guardrails::apply::{ApplyParts, GuardrailApplier};
use litellm_app::guardrails::binder::RefusingModels;
use litellm_app::guardrails::binder::{RequestModelsFactory, SnapshotGuardrailBinder};
use litellm_app::guardrails::content_lists::ContentFilterLists;
use litellm_app::guardrails::logging::{
    LedgerPrincipals, LoggedContent, LoggingBilling, LoggingOnlyChecks, LoggingOnlyServices,
};
use litellm_app::guardrails::model_caller::PipelineModels;
use litellm_app::guardrails::resolver::{GuardrailResolver, ManifestDrivers};
use litellm_app::guardrails::retrieval::RetrievalBackend;
use litellm_app::guardrails::runner::RequestModels;
use litellm_app::guardrails::runner::{BoundInstanceSecrets, GuardrailRunner};
use litellm_app::guardrails::stream::StreamLimits;
use litellm_app::guardrails::usage::GuardrailUsage;
use litellm_app::guardrails::verdicts::{GuardrailLogging, VerdictSink};
use litellm_app::integrations::{
    AdminServices, ConfigValidator, DeadLetterReplay, DeliveryConfig, DeliveryServices,
    DeliveryWorker, EntitlementSweeper, EventLogRetention, ExportJob, ExportServices,
    IntegrationAdmin, IntegrationSecrets, InternalConsumer, OutboxSequencer, QueuedExportRunner,
    SecretOpener, TestSendServices, ensure_internal_consumer,
};
use litellm_app::jobs::{DynJob, Job, Schedule};
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_app::plugins::rerun::RerunModel;
use litellm_app::plugins::runtime::Late;
use litellm_app::policy::{PolicyResolver, SnapshotPolicySource};
use litellm_app::router::smart::rollup::SmartRollupConsumer;
use litellm_app::secrets::CredentialService;
use litellm_app::{OsRandom, SystemClock, UlidGen};
use litellm_domain::ids::InstanceId;
use litellm_domain::integrations::IntegrationKind;
use litellm_domain::license::feature::FeatureId;
use litellm_infra_alerting::{
    OpenAiCosts, PagerDutyChannel, ResendChannel, SendGridChannel, SlackChannel, SmtpChannel,
    SmtpSender, SmtpSettings, TeamsChannel, WebhookChannel, smtp::SmtpConfig,
};
use litellm_infra_guardrails_local::cel::PolicyCelRunner;
use litellm_infra_guardrails_local::content_filter::data::BuiltinCatalog;
use litellm_infra_http::HttpClients;
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_core::{DriverDeps, EgressConfig, EgressFactory};
use litellm_infra_postgres::alerting::PgAlerts;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::event_log::{PgEventLog, PgEventLogRetention};
use litellm_infra_postgres::export_runs::PgExports;
use litellm_infra_postgres::guardrail_lists::{
    PgContentFilterLists, PgGuardrailResults, PgGuardrailUsage, PgGuardrailVerdictWriter,
};
use litellm_infra_postgres::guardrails_admin::PgGuardrailAdmin;
use litellm_infra_postgres::integrations::{
    PgDeferredBacklog, PgIntegrations, PgOpsAlertWriter, PgSidecarLedger,
};
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::smart_rollups::PgSmartRollupStore;
use litellm_infra_postgres::spend_alerts::PgSpendAlerts;
use litellm_infra_redis::{
    KeySpace, RedisAlertWindows, RedisClient, RedisOriginals, RedisRoutePins, RedisSidecarClaims,
};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::alerting::{
    AlertAdminExtraRepo, AlertAdminRepo, AlertChannel, AlertRepo, AlertWindows, BillingSource,
    ChannelKind, ConsumerLag, CoreChannelRepo, EmailError, EmailEventSettings, EmailSender,
    FailedJobs, Mail, OpsAlertWriter, ProblemCursors, RecipientRepo, SettlementObserver,
    SpendAlertSource,
};
use litellm_ports::blob::ChunkSealer;
use litellm_ports::clock::{Clock, IdGen, RandomDraw};
use litellm_ports::egress::{DriverRegistry, EgressProvider, EndpointPolicy, GuardrailRegistry};
use litellm_ports::guardrail::RoutePins;
use litellm_ports::integration::{
    ConfigSchemas, DeferredLimits, DeliveryEntitlement, ExportDriver, ExportRequestStore,
    ExportRowSource, ExportRunStore, IntegrationDriver, IntegrationRepo,
};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::ops::Role;
use litellm_ports::platform::AdminReach;
use litellm_ports::telemetry::ServiceMetrics;
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::config::BootstrapConfig;
use crate::guardrail_registry_gen::guardrail_registry;
use crate::identity_wiring::{Api, PgAdminAuth, PgGate};
use crate::registry_gen::{build_driver, build_export_driver};
use crate::startup::{Exit, StartupError, Tasks, fail};

const STEP: &str = "scheduler";
const SIDECAR_REFRESH: Duration = Duration::from_secs(60);
const SIDECAR_FLUSH: Duration = Duration::from_secs(5);
const WATCHDOG_EVERY: Duration = Duration::from_secs(30);
const WATCHDOG_JOB: JobName = JobName("alert_pipeline_watchdog");
const GUARDRAIL_PIN_TTL: Duration = Duration::from_secs(3600);
const STREAM_HOLD_LIMIT: usize = 1 << 20;
const SPEND_CAPTURE_THRESHOLD: Decimal = Decimal::from_parts(9, 0, 0, false, 1);

/// The provider name the spend rollups carry for OpenAI, which the capture check reads back.
const OPENAI_PROVIDER: &str = "openai";

type PgSecretOpener = SecretOpener<PgCredentialRepo, Arc<KeyRing>, Arc<Resolver>, SnapshotHandle>;
type PgDelivery = DeliveryWorker<PgEventLog, PgIntegrations, PgIntegrations, PgIntegrations>;

/// Invitation links go out through the platform's SMTP channel.
pub(crate) type MailDelivery = EmailInvitationDelivery<PlatformMailer>;

/// The mail sender of the gateway: the platform SMTP channel as it is stored when the mail is sent,
/// so a channel created or changed through the management API is used at once.
pub(crate) struct PlatformMailer {
    channels: Arc<dyn AlertAdminRepo>,
    env: Arc<dyn ChannelEnv>,
}

impl EmailSender for PlatformMailer {
    fn send<'a>(&'a self, mail: Mail) -> BoxFuture<'a, Result<(), EmailError>> {
        Box::pin(async move {
            let rows = self
                .channels
                .channels(&AdminReach::All)
                .await
                .map_err(|_| EmailError::Retryable)?;
            let row = rows
                .into_iter()
                .find(|row| row.kind == ChannelKind::Smtp && row.owner_org.is_none() && row.active)
                .ok_or(EmailError::NotConfigured)?;
            let resources = self.env.open(&row).await.map_err(|error| match error {
                litellm_domain::integrations::DeliveryError::Retryable { .. } => {
                    EmailError::Retryable
                }
                _ => EmailError::NotConfigured,
            })?;
            let config: SmtpConfig =
                serde_json::from_value(row.config).map_err(|_| EmailError::NotConfigured)?;
            let settings = SmtpSettings::from_config(&config, &resources.secrets)?;
            SmtpSender::new(&settings)?.send(mail).await
        })
    }
}

/// The license gate as the delivery side sees it.
struct GateEntitlement(Arc<dyn RuntimeGate>);

impl DeliveryEntitlement for GateEntitlement {
    fn entitled(&self, feature: FeatureId, scope_key: &str) -> bool {
        self.0.runtime(feature, scope_key) == RuntimeDecision::Allowed
    }
}

/// The drivers of every kind that has one, built once so a driver keeps its pools.
struct Drivers {
    integrations: HashMap<IntegrationKind, Arc<dyn IntegrationDriver>>,
    exports: HashMap<IntegrationKind, Arc<dyn ExportDriver>>,
}

impl Drivers {
    fn build(deps: &DriverDeps) -> Drivers {
        Drivers {
            integrations: IntegrationKind::ALL
                .iter()
                .filter_map(|kind| build_driver(*kind, deps).map(|driver| (*kind, driver)))
                .collect(),
            exports: IntegrationKind::ALL
                .iter()
                .filter_map(|kind| build_export_driver(*kind, deps).map(|driver| (*kind, driver)))
                .collect(),
        }
    }
}

impl DriverRegistry for Drivers {
    fn integration(&self, kind: IntegrationKind) -> Option<Arc<dyn IntegrationDriver>> {
        self.integrations.get(&kind).cloned()
    }

    fn export(&self, kind: IntegrationKind) -> Option<Arc<dyn ExportDriver>> {
        self.exports.get(&kind).cloned()
    }
}

/// What counts consecutive settlement failures for the sidecar, without waiting on the settlement.
struct SettlementWatch(Arc<SettlementFailureCounter>);

impl SettlementObserver for SettlementWatch {
    fn succeeded(&self) {
        self.0.succeeded();
    }

    fn failed(&self) {
        let counter = Arc::clone(&self.0);
        tokio::spawn(async move {
            counter.failed().await;
        });
    }
}

struct WatchdogJob(AlertPipelineWatchdog);

impl Job for WatchdogJob {
    fn name(&self) -> JobName {
        WATCHDOG_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(WATCHDOG_EVERY)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.0
            .check()
            .await
            .map_err(|error| JobError::Job(format!("alert_pipeline_watchdog: {error}")))
    }
}

/// What is built before the identity side, because the invitation mail needs it.
pub(crate) struct Core {
    alerts: Arc<PgAlerts>,
    ops: Arc<PgOpsAlertWriter>,
    egress: Arc<EgressFactory>,
    secrets: Arc<dyn IntegrationSecrets>,
    env: Arc<EgressChannelEnv>,
}

pub(crate) struct CoreParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) http: &'a HttpClients,
    pub(crate) pools: &'a PgPools,
    pub(crate) credentials: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) resolver: &'a Arc<Resolver>,
    pub(crate) snapshot: &'a SnapshotHandle,
}

pub(crate) fn core(parts: CoreParts<'_>) -> Core {
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let egress = Arc::new(EgressFactory::new(
        Arc::new(parts.http.clone()),
        EgressConfig {
            allow_private: parts.cfg.http.allow_private_nets(),
            request_timeout: parts.cfg.integrations.request_timeout,
        },
    ));
    let secrets: Arc<dyn IntegrationSecrets> = Arc::new(PgSecretOpener::new(
        Arc::clone(parts.credentials),
        Arc::clone(parts.resolver),
        parts.snapshot.clone(),
    ));
    Core {
        alerts: Arc::new(PgAlerts::new(parts.pools)),
        ops: Arc::new(PgOpsAlertWriter::new(parts.pools, clock)),
        env: Arc::new(EgressChannelEnv::new(
            Arc::clone(&egress) as Arc<dyn EgressProvider>,
            Arc::clone(&secrets),
        )),
        egress,
        secrets,
    }
}

impl Core {
    pub(crate) fn ops(&self) -> Arc<dyn OpsAlertWriter> {
        Arc::clone(&self.ops) as Arc<dyn OpsAlertWriter>
    }

    /// Invitation links reach the invited address through the platform SMTP channel only.
    /// The mail is an event mail: it is sent only while `gate` grants `email_events` (ruling 74).
    pub(crate) fn invitation_delivery(&self, gate: Arc<dyn RuntimeGate>) -> MailDelivery {
        EmailInvitationDelivery::new(
            PlatformMailer {
                channels: Arc::clone(&self.alerts) as Arc<dyn AlertAdminRepo>,
                env: Arc::clone(&self.env) as Arc<dyn ChannelEnv>,
            },
            Arc::clone(&self.alerts) as Arc<dyn EmailEventSettings>,
            gate,
        )
    }
}

pub(crate) struct P8Parts<'a> {
    pub(crate) logged_content: Arc<dyn LoggedContent>,
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) pools: &'a PgPools,
    pub(crate) redis: &'a RedisClient,
    pub(crate) keys: &'a KeySpace,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) gate: PgGate,
    pub(crate) admin_auth: PgAdminAuth,
    pub(crate) metrics: Arc<MetricsRegistry>,
    pub(crate) instance: InstanceId,
    pub(crate) openai_bill_key: Option<SecretValue>,
    /// Samples the settled user turns for shadow evaluations; `None` without smart routing.
    pub(crate) shadow_consumer: Option<Arc<dyn InternalConsumer>>,
    /// Seals the originals behind the retrieve tool a guardrail adds.
    pub(crate) sealer: Arc<dyn ChunkSealer>,
    /// The model the retrieve tool is answered through, bound once the pipeline services exist.
    pub(crate) rerun: Late<dyn RerunModel>,
}

/// The P8 services of one instance.
pub(crate) struct P8 {
    pools: PgPools,
    snapshot: SnapshotHandle,
    slots: u32,
    instance: InstanceId,
    clock: Arc<dyn Clock>,
    metrics: Arc<dyn ServiceMetrics>,
    ops: Arc<PgOpsAlertWriter>,
    alerts: Arc<PgAlerts>,
    entitlement: Arc<dyn DeliveryEntitlement>,
    drivers: Arc<Drivers>,
    secrets: Arc<dyn IntegrationSecrets>,
    egress: Arc<EgressFactory>,
    env: Arc<EgressChannelEnv>,
    channels: Vec<Arc<dyn AlertChannel>>,
    router: Arc<AlertRouter>,
    guardrail_logging: Arc<GuardrailLogging>,
    logging_only: Arc<LoggingOnlyChecks>,
    smart_rollup: Arc<SmartRollupConsumer<PgSmartRollupStore>>,
    shadow_consumer: Option<Arc<dyn InternalConsumer>>,
    worker: Arc<PgDelivery>,
    integrations: PgIntegrations,
    sidecar: Arc<AlertSidecar>,
    targets: Arc<SidecarTargets>,
    settlement: Arc<dyn SettlementObserver>,
    windows: Arc<RedisAlertWindows>,
    detectors: DetectorSettings,
    spend: SpendSettings,
    openai_bill: Option<Arc<dyn BillingSource>>,
    binder: Arc<SnapshotGuardrailBinder>,
    resolver: Arc<GuardrailResolver>,
    runner: Arc<GuardrailRunner>,
    default_timeout: Duration,
    models: Arc<PipelineModels<Arc<Api>>>,
    surfaces: Router,
    event_log_retention: Duration,
    deferred: DeferredLimits,
    lock_timeout: Duration,
}

fn detector_settings(rows: &[litellm_ports::alerting::DetectorSetting]) -> DetectorSettings {
    let mut settings = DetectorSettings::default();
    let seconds = |detector: &str, key: &str| {
        rows.iter()
            .find(|row| row.detector == detector && row.org.is_none())
            .and_then(|row| row.settings.get(key))
            .and_then(serde_json::Value::as_u64)
            .map(Duration::from_secs)
    };
    if let Some(every) = seconds("outage", "every_s") {
        settings.outage_every = every;
    }
    if let Some(every) = seconds("slow", "every_s") {
        settings.slow_every = every;
    }
    if let Some(every) = seconds("hanging", "every_s") {
        settings.hanging_every = every;
    }
    if let Some(after) = seconds("hanging", "after_s") {
        settings.hanging_after = after;
    }
    settings
}

/// The policy resolver of the request path and of the previews: production versions from the
/// snapshot, drafts by id from the repository, conditions decided by the CEL runner.
pub(crate) fn policy_resolver(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    gate: Arc<dyn RuntimeGate>,
) -> PolicyResolver<PgPolicyRepo> {
    PolicyResolver::new(
        PgPolicyRepo::new(pools),
        Arc::new(PolicyCelRunner::new(cfg.policy.cel())),
        gate,
        cfg.policy.draft_cache(),
    )
}

fn startup_failure<E: std::fmt::Display>(kind: &'static str) -> impl FnOnce(E) -> StartupError {
    fail(STEP, Exit::Other, kind)
}

pub(crate) async fn build(parts: P8Parts<'_>, core: Core) -> Result<P8, StartupError> {
    let cfg = parts.cfg;
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let ids: Arc<dyn IdGen> = Arc::new(UlidGen);
    let metrics: Arc<dyn ServiceMetrics> = Arc::clone(&parts.metrics) as Arc<dyn ServiceMetrics>;
    let ops: Arc<dyn OpsAlertWriter> = Arc::clone(&core.ops) as Arc<dyn OpsAlertWriter>;
    let write_gate: Arc<dyn GuardrailWriteGate> = Arc::new(parts.gate.clone());
    let gate: Arc<dyn RuntimeGate> = Arc::new(parts.gate);
    let entitlement: Arc<dyn DeliveryEntitlement> = Arc::new(GateEntitlement(Arc::clone(&gate)));
    let egress_provider: Arc<dyn EgressProvider> =
        Arc::clone(&core.egress) as Arc<dyn EgressProvider>;
    let mut deps = DriverDeps::default();
    deps.egress = Some(Arc::clone(&egress_provider));
    let drivers = Arc::new(Drivers::build(&deps));
    let integrations = PgIntegrations::new(parts.pools);
    let alerts = Arc::clone(&core.alerts);
    let windows = Arc::new(RedisAlertWindows::new(
        parts.redis.clone(),
        parts.keys.clone(),
    ));

    let channels: Vec<Arc<dyn AlertChannel>> = vec![
        Arc::new(SlackChannel),
        Arc::new(TeamsChannel),
        Arc::new(WebhookChannel),
        Arc::new(SmtpChannel::new(
            Arc::clone(&alerts) as Arc<dyn RecipientRepo>,
            Arc::clone(&alerts) as Arc<dyn AlertRepo>,
        )),
        Arc::new(PagerDutyChannel),
        Arc::new(SendGridChannel),
        Arc::new(ResendChannel),
    ];
    let sender = Arc::new(
        ChannelSender::new(
            Arc::clone(&alerts) as Arc<dyn AlertRepo>,
            channels.clone(),
            Arc::clone(&core.env) as Arc<dyn ChannelEnv>,
            Arc::clone(&ops),
            Arc::clone(&clock),
            RetryPolicy::default(),
        )
        .with_license(
            Arc::clone(&gate),
            Arc::clone(&alerts) as Arc<dyn CoreChannelRepo>,
        )
        .with_email_events(Arc::clone(&alerts) as Arc<dyn EmailEventSettings>),
    );
    let filter = Arc::new(litellm_infra_guardrails_local::cel::CelAlertFilter::new());
    let router = Arc::new(
        AlertRouter::new(
            Arc::clone(&alerts) as Arc<dyn AlertRepo>,
            Arc::clone(&sender),
            Arc::clone(&clock),
        )
        .with_filter(Arc::clone(&filter) as Arc<dyn litellm_ports::alerting::AlertFilter>),
    );
    let alert_admin = Arc::new(AlertAdmin::new(AlertAdminParts {
        repo: Arc::clone(&alerts) as Arc<dyn AlertAdminRepo>,
        extra: Arc::clone(&alerts) as Arc<dyn AlertAdminExtraRepo>,
        alerts: Arc::clone(&alerts) as Arc<dyn AlertRepo>,
        filter,
        gate: Arc::clone(&gate),
        tester: Arc::clone(&sender) as Arc<dyn litellm_app::alerting::ChannelTester>,
        clock: Arc::clone(&clock),
        ids: Arc::clone(&ids),
    }));

    let registry: Arc<dyn GuardrailRegistry> =
        Arc::new(guardrail_registry().map_err(startup_failure("guardrail_registry_invalid"))?);
    let runner = Arc::new(
        GuardrailRunner::new(
            Arc::clone(&registry),
            Arc::clone(&egress_provider),
            Arc::clone(&ops),
            Arc::clone(&metrics),
            Arc::clone(&clock),
        )
        .with_secrets(Arc::new(BoundInstanceSecrets::new(Arc::clone(
            &core.secrets,
        )))),
    );
    let models = Arc::new(PipelineModels::default());
    let draw: Arc<dyn RandomDraw> = Arc::new(OsRandom);
    let resolver = Arc::new(GuardrailResolver::new(
        parts.snapshot.clone(),
        Arc::clone(&gate),
        Arc::new(
            SnapshotPolicySource::new(
                parts.snapshot.clone(),
                policy_resolver(cfg, parts.pools, Arc::clone(&gate)),
            )
            .with_metrics(Arc::clone(&metrics)),
        ),
        Arc::new(ManifestDrivers),
        draw,
        Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(parts.pools)),
    ));
    let guardrail_logging = Arc::new(GuardrailLogging::new(Arc::new(PgGuardrailResults::new(
        parts.pools,
    ))));
    let logging_only = Arc::new(LoggingOnlyChecks::new(LoggingOnlyServices {
        resolver: Arc::clone(&resolver),
        runner: Arc::clone(&runner),
        drivers: Arc::new(ManifestDrivers),
        content: Arc::clone(&parts.logged_content),
        writer: Arc::new(PgGuardrailVerdictWriter::new(
            parts.pools,
            Arc::clone(&clock),
        )),
        routes: Arc::new(litellm_infra_postgres::request_log::PgRequestLogQuery::new(
            parts.pools,
            cfg.guardrails.default_timeout,
        )),
        default_timeout: cfg.guardrails.default_timeout,
    }));
    let smart_rollup = Arc::new(SmartRollupConsumer::new(PgSmartRollupStore::new(
        parts.pools,
    )));
    let worker = Arc::new(DeliveryWorker::new(
        PgEventLog::new(parts.pools, Arc::clone(&clock))
            .with_retention(cfg.integrations.event_log_retention),
        integrations.clone(),
        integrations.clone(),
        integrations.clone(),
        DeliveryServices {
            drivers: Arc::clone(&drivers) as Arc<dyn DriverRegistry>,
            internal: vec![
                Arc::clone(&router) as Arc<dyn InternalConsumer>,
                Arc::clone(&guardrail_logging) as Arc<dyn InternalConsumer>,
                Arc::clone(&logging_only) as Arc<dyn InternalConsumer>,
                Arc::clone(&smart_rollup) as Arc<dyn InternalConsumer>,
            ]
            .into_iter()
            .chain(parts.shadow_consumer.clone())
            .collect(),
            egress: Arc::clone(&egress_provider),
            secrets: Arc::clone(&core.secrets),
            entitlement: Arc::clone(&entitlement),
            ops: Arc::clone(&ops),
            metrics: Arc::clone(&metrics),
            clock: Arc::clone(&clock),
        },
        DeliveryConfig {
            slots: cfg.integrations.delivery_slots.get(),
            ..DeliveryConfig::new(parts.instance)
        },
    ));
    let schemas: Arc<dyn ConfigSchemas> =
        Arc::new(ManifestSchemas::load().map_err(startup_failure("integration_schemas_invalid"))?);
    let validator = ConfigValidator::new(
        Arc::clone(&schemas),
        Arc::clone(&core.egress) as Arc<dyn EndpointPolicy>,
        cfg.integrations
            .kind_hosts()
            .map_err(fail(STEP, Exit::Config, "config_invalid"))?,
    );
    let redactor = || {
        SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH)
            .map_err(startup_failure("redactor_invalid"))
    };
    let admin = Arc::new(IntegrationAdmin::new(
        integrations.clone(),
        AdminServices {
            validator,
            schemas,
            secrets: Arc::clone(&core.secrets),
            entitlement: Arc::clone(&entitlement),
            replay: Arc::clone(&worker) as Arc<dyn DeadLetterReplay>,
            exports: Arc::new(QueuedExportRunner::new(
                Arc::new(integrations.clone()) as Arc<dyn IntegrationRepo>,
                Arc::new(PgExports::new(parts.pools)),
                Arc::clone(&clock),
            )),
            clock: Arc::clone(&clock),
            ids: Arc::clone(&ids),
        },
        TestSendServices {
            drivers: Arc::clone(&drivers) as Arc<dyn DriverRegistry>,
            egress: Arc::clone(&egress_provider),
            secrets: Arc::clone(&core.secrets),
            entitlement: Arc::clone(&entitlement),
            clock: Arc::clone(&clock),
            ids: Arc::clone(&ids),
            redactor: redactor()?,
        },
    ));
    let surfaces = integrations_http::router(IntegrationsApi {
        auth: parts.admin_auth.clone(),
        admin,
    })
    .merge(alerting_http::router(AlertingApi {
        auth: parts.admin_auth.clone(),
        admin: alert_admin,
    }));

    let targets = Arc::new(SidecarTargets::new());
    let sidecar = Arc::new(AlertSidecar::new(
        parts.instance.to_string(),
        Arc::new(RedisSidecarClaims::new(
            parts.redis.clone(),
            parts.keys.clone(),
        )),
        Arc::clone(&targets),
        Arc::clone(&clock),
        redactor()?,
        cfg.alerting.sidecar_queue.get(),
    ));
    let settlement: Arc<dyn SettlementObserver> = Arc::new(SettlementWatch(Arc::new(
        SettlementFailureCounter::new(Arc::clone(&sidecar), Arc::clone(&clock)),
    )));

    let binder = Arc::new(
        SnapshotGuardrailBinder::new(
            Arc::clone(&resolver),
            Arc::clone(&runner),
            Arc::new(RedisRoutePins::new(parts.redis.clone(), parts.keys.clone()))
                as Arc<dyn RoutePins>,
            GUARDRAIL_PIN_TTL,
            Arc::clone(&models) as Arc<dyn RequestModelsFactory>,
            StreamLimits {
                max_buffer: STREAM_HOLD_LIMIT,
            },
        )
        .with_default_timeout(cfg.guardrails.default_timeout)
        .with_retrieval(Arc::new(RetrievalBackend::new(
            (
                Arc::new(RedisOriginals::new(parts.redis.clone(), parts.keys.clone())),
                Arc::clone(&parts.sealer),
            ),
            Arc::new(SnapshotRetention::new(
                parts.snapshot.clone(),
                RetentionDefaults {
                    request_log_days: cfg.retention.request_log_days,
                    body_days: cfg.retention.body_days,
                },
            )),
            (Arc::clone(&ids), Arc::new(parts.rerun.clone())),
            cfg.guardrails.retrieval_settings(),
        )))
        .with_verdict_sink(VerdictSink {
            writer: Arc::new(PgGuardrailVerdictWriter::new(
                parts.pools,
                Arc::clone(&clock),
            )),
            metrics: Arc::clone(&metrics),
        }),
    );
    let surfaces = surfaces.merge(guardrails_http::router(GuardrailsApi {
        auth: parts.admin_auth.clone(),
        admin: Arc::new(GuardrailAdmin::new(
            PgGuardrailAdmin::new(parts.pools),
            GuardrailAdminServices {
                registry,
                drivers: Arc::new(ManifestDrivers),
                secrets: Arc::clone(&core.secrets),
                gate: write_gate,
                runner: Arc::clone(&runner),
                models: RequestModels(Arc::new(RefusingModels)),
                ids: Arc::clone(&ids),
                default_timeout: cfg.guardrails.default_timeout,
            },
        )),
    }));
    let surfaces = surfaces.merge(guardrail_lists_http::router(GuardrailListsApi {
        auth: parts.admin_auth.clone(),
        lists: Arc::new(ContentFilterLists::new(
            PgContentFilterLists::new(parts.pools),
            Arc::new(BuiltinCatalog),
            Arc::clone(&ids),
        )),
        usage: Arc::new(GuardrailUsage::new(PgGuardrailUsage::new(parts.pools))),
    }));

    let detectors = match alerts.detector_settings(&AdminReach::All).await {
        Ok(rows) => detector_settings(&rows),
        Err(error) => {
            tracing::warn!(%error, "detector_settings_unavailable: the designed defaults are used");
            DetectorSettings::default()
        }
    };
    let openai_bill = match (&cfg.alerting.spend_capture.openai, parts.openai_bill_key) {
        (Some(section), Some(key)) => {
            let endpoint = section.endpoint().map_err(fail(
                STEP,
                Exit::Config,
                "spend_capture_endpoint_invalid",
            ))?;
            let source = OpenAiCosts::open(egress_provider.as_ref(), endpoint, key)
                .map_err(fail(STEP, Exit::Config, "spend_capture_source_refused"))?;
            Some(Arc::new(source) as Arc<dyn BillingSource>)
        }
        _ => None,
    };
    tracing::info!(
        drivers = drivers.integrations.len(),
        export_drivers = drivers.exports.len(),
        "p8_services_ready"
    );
    Ok(P8 {
        pools: parts.pools.clone(),
        snapshot: parts.snapshot.clone(),
        slots: cfg.integrations.delivery_slots.get(),
        instance: parts.instance,
        clock,
        metrics,
        ops: core.ops,
        alerts,
        entitlement,
        drivers,
        secrets: core.secrets,
        egress: core.egress,
        env: core.env,
        channels,
        router,
        guardrail_logging,
        logging_only,
        smart_rollup,
        shadow_consumer: parts.shadow_consumer,
        worker,
        integrations,
        sidecar,
        targets,
        settlement,
        windows,
        detectors,
        spend: SpendSettings::default(),
        openai_bill,
        binder,
        resolver,
        runner,
        default_timeout: cfg.guardrails.default_timeout,
        models,
        surfaces,
        event_log_retention: cfg.integrations.event_log_retention,
        deferred: DeferredLimits {
            retention: cfg.integrations.deferred_retention,
            capacity_bytes: cfg.integrations.deferred_capacity,
        },
        lock_timeout: cfg.billing.partition_lock_timeout,
    })
}

impl P8 {
    /// The runner the request path runs guardrails with.
    pub(crate) fn runner(&self) -> Arc<GuardrailRunner> {
        Arc::clone(&self.runner)
    }

    pub(crate) fn default_timeout(&self) -> Duration {
        self.default_timeout
    }

    pub(crate) fn guardrails(&self) -> Arc<SnapshotGuardrailBinder> {
        Arc::clone(&self.binder)
    }

    /// The apply use case of `POST /v1/guardrails/{name}/apply`, over the request-path services.
    pub(crate) fn applier(
        &self,
        admission: Arc<dyn litellm_app::inference::CallAdmission>,
        ids: Arc<dyn IdGen>,
        settle_retries: u32,
    ) -> Arc<GuardrailApplier> {
        Arc::new(GuardrailApplier::new(ApplyParts {
            resolver: Arc::clone(&self.resolver),
            runner: Arc::clone(&self.runner),
            models: Arc::clone(&self.models) as Arc<dyn RequestModelsFactory>,
            admission,
            snapshot: self.snapshot.clone(),
            clock: Arc::clone(&self.clock),
            ids,
            default_timeout: self.default_timeout,
            settle_retries,
        }))
    }

    /// Bills the checks of `logging_only` guardrails that cost money to the scope their request's
    /// main operation recorded in the ledger, through the same admission as every call.
    pub(crate) fn bill_logging_checks(
        &self,
        admission: Arc<dyn litellm_app::inference::CallAdmission>,
        scopes: Arc<dyn litellm_ports::billing::BillingScopes>,
        settle_retries: u32,
    ) {
        self.logging_only.enable_billing(LoggingBilling {
            admission,
            principals: Arc::new(LedgerPrincipals::new(scopes, self.snapshot.clone())),
            snapshot: self.snapshot.clone(),
            clock: Arc::clone(&self.clock),
            ops: self.ops() as Arc<dyn OpsAlertWriter>,
            settle_retries,
        });
    }

    pub(crate) fn models(&self) -> Arc<PipelineModels<Arc<Api>>> {
        Arc::clone(&self.models)
    }

    pub(crate) fn ops(&self) -> Arc<dyn OpsAlertWriter> {
        Arc::clone(&self.ops) as Arc<dyn OpsAlertWriter>
    }

    pub(crate) fn windows(&self) -> Arc<dyn AlertWindows> {
        Arc::clone(&self.windows) as Arc<dyn AlertWindows>
    }

    pub(crate) fn slow_after(&self) -> Duration {
        self.detectors.hanging_after
    }

    pub(crate) fn settlements(&self) -> Arc<dyn SettlementObserver> {
        Arc::clone(&self.settlement)
    }

    pub(crate) fn sidecar(&self) -> Arc<AlertSidecar> {
        Arc::clone(&self.sidecar)
    }

    /// The management routes of integrations and alerting.
    pub(crate) fn surfaces(&self) -> Router {
        self.surfaces.clone()
    }

    /// The leader-elected jobs, registered on every role (the scheduler elects the ones the role
    /// runs).
    pub(crate) fn jobs(&self) -> Vec<Box<dyn DynJob>> {
        let ops = || Arc::clone(&self.ops) as Arc<dyn OpsAlertWriter>;
        let clock = || Arc::clone(&self.clock);
        let spend = || Arc::new(PgSpendAlerts::new(&self.pools)) as Arc<dyn SpendAlertSource>;
        let exports = Arc::new(PgExports::new(&self.pools));
        let detectors = &self.detectors;
        let spend_settings = &self.spend;
        let mut jobs: Vec<Box<dyn DynJob>> = vec![
            Box::new(OutboxSequencer::new(
                PgEventLog::new(&self.pools, clock()).with_retention(self.event_log_retention),
                Arc::clone(&self.metrics),
            )),
            Box::new(EventLogRetention::new(
                PgEventLogRetention::new(&self.pools, self.lock_timeout),
                ops(),
                clock(),
                self.event_log_retention,
            )),
            Box::new(EntitlementSweeper::new(
                PgDeferredBacklog::new(&self.pools),
                ops(),
                Arc::clone(&self.metrics),
                clock(),
                self.deferred,
            )),
            Box::new(OutageDetector::new(
                self.windows(),
                self.snapshot.clone(),
                ops(),
                clock(),
                detectors,
            )),
            Box::new(SlowDetector::new(
                self.windows(),
                self.snapshot.clone(),
                ops(),
                clock(),
                detectors,
            )),
            Box::new(HangingDetector::new(
                PgAlerts::new(&self.pools),
                ops(),
                clock(),
                detectors,
            )),
            Box::new(UserSpendDetector::new(
                spend(),
                ops(),
                clock(),
                spend_settings.clone(),
            )),
            Box::new(SpendReports::new(
                spend(),
                ops(),
                clock(),
                spend_settings.clone(),
            )),
            Box::new(DailyReport::new(spend(), ops(), clock(), spend_settings)),
            Box::new(FallbackReport::new(spend(), ops(), clock(), spend_settings)),
            Box::new(DeprecationDetector::new(
                self.snapshot.clone(),
                ops(),
                clock(),
                spend_settings,
            )),
            Box::new(ProjectedLimitDetector::new(
                spend(),
                ops(),
                clock(),
                spend_settings,
            )),
            Box::new(TrackingDetector::new(
                spend(),
                ops(),
                clock(),
                spend_settings,
            )),
            Box::new(
                ExportJob::new(
                    Arc::new(self.integrations.clone()) as Arc<dyn IntegrationRepo>,
                    Arc::clone(&exports) as Arc<dyn ExportRunStore>,
                    Arc::clone(&exports) as Arc<dyn ExportRowSource>,
                    ExportServices {
                        drivers: Arc::clone(&self.drivers) as Arc<dyn DriverRegistry>,
                        egress: Arc::clone(&self.egress) as Arc<dyn EgressProvider>,
                        secrets: Arc::clone(&self.secrets),
                        entitlement: Arc::clone(&self.entitlement),
                        clock: clock(),
                    },
                )
                .with_requests(Arc::clone(&exports) as Arc<dyn ExportRequestStore>),
            ),
            Box::new(StateAlertSweeper::new(
                Arc::clone(&self.alerts) as Arc<dyn ProblemCursors>,
                ops(),
            )),
            Box::new(JobFailureWatch::new(
                Arc::clone(&self.alerts) as Arc<dyn FailedJobs>,
                ops(),
            )),
            Box::new(WatchdogJob(AlertPipelineWatchdog::new(
                Arc::clone(&self.alerts) as Arc<dyn ConsumerLag>,
                Arc::clone(&self.sidecar),
                clock(),
                ROUTER_NAME,
            ))),
        ];
        // Only a configured provider bill gives the capture check something to compare.
        if let Some(source) = &self.openai_bill {
            jobs.push(Box::new(SpendCaptureCheck::new(
                spend(),
                vec![ProviderBill {
                    provider: OPENAI_PROVIDER.to_owned(),
                    source: Some(Arc::clone(source)),
                }],
                ops(),
                Arc::clone(&self.metrics),
                clock(),
                SPEND_CAPTURE_THRESHOLD,
            )));
        }
        jobs
    }

    /// Starts the per-instance loops: the sidecar's snapshot refresh and flush on every role, the
    /// delivery worker and the internal consumers on the roles that admit requests.
    pub(crate) async fn start(&self, role: Role, tasks: Tasks<'_>) {
        self.refresher().run().await;
        let Tasks { stop, set } = tasks;
        self.spawn_sidecar(stop, set);
        if !matches!(role, Role::All | Role::DataPlane) {
            return;
        }
        let consumers: Vec<&dyn InternalConsumer> = [
            &*self.router as &dyn InternalConsumer,
            &*self.guardrail_logging,
            &*self.logging_only,
            &*self.smart_rollup,
        ]
        .into_iter()
        .chain(self.shadow_consumer.as_deref())
        .collect();
        for consumer in consumers {
            if let Err(error) = ensure_internal_consumer(&self.integrations, consumer).await {
                tracing::error!(%error, "internal_consumer_not_registered");
            }
        }
        set.spawn(Arc::clone(&self.worker).run(stop.clone()));
        tracing::info!(
            slots = self.slots,
            instance = %self.instance,
            "delivery_loops_started"
        );
    }

    fn refresher(&self) -> SidecarRefresh {
        SidecarRefresh {
            targets: Arc::clone(&self.targets),
            alerts: Arc::clone(&self.alerts),
            env: Arc::clone(&self.env),
            channels: self.channels.clone(),
        }
    }

    fn spawn_sidecar(&self, stop: &CancellationToken, set: &mut JoinSet<()>) {
        let refresher = self.refresher();
        let refresh_stop = stop.clone();
        set.spawn(async move {
            let mut ticker = tokio::time::interval(SIDECAR_REFRESH);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker.tick().await;
            loop {
                tokio::select! {
                    () = refresh_stop.cancelled() => return,
                    _ = ticker.tick() => {}
                }
                refresher.run().await;
            }
        });
        let sidecar = Arc::clone(&self.sidecar);
        let ledger = PgSidecarLedger::new(&self.pools);
        let flush_stop = stop.clone();
        set.spawn(async move {
            let mut ticker = tokio::time::interval(SIDECAR_FLUSH);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    () = flush_stop.cancelled() => return,
                    _ = ticker.tick() => {}
                }
                sidecar.flush().await;
                sidecar.backfill(&ledger).await;
            }
        });
    }
}

struct SidecarRefresh {
    targets: Arc<SidecarTargets>,
    alerts: Arc<PgAlerts>,
    env: Arc<EgressChannelEnv>,
    channels: Vec<Arc<dyn AlertChannel>>,
}

impl SidecarRefresh {
    async fn run(&self) {
        let core: &dyn CoreChannelRepo = &*self.alerts;
        let repo: &dyn AlertRepo = &*self.alerts;
        let env: &dyn ChannelEnv = &*self.env;
        if let Err(error) = self.targets.refresh(core, repo, env, &self.channels).await {
            tracing::warn!(%error, "sidecar_targets_unavailable");
        }
    }
}
