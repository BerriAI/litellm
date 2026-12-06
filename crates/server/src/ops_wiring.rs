//! The operations half of the management routes (plan P10 Tasks 21 to 23; design §8.11.4, §8.11.8,
//! §8.26.6): deployment health, the system resources and the cache administration, behind the
//! authentication of the identity side.

use std::collections::BTreeSet;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_api_http::admin::{cache, health, provider_connections, system};
use litellm_app::admin::cache::{CacheAdminService, LayeredCacheAdmin};
use litellm_app::admin::health::{HealthAdmin, HealthParts, PodLookup};
use litellm_app::admin::provider_connections::ProviderConnections;
use litellm_app::admin::system::{
    DropWindow, SecretBackendTarget, SystemService, probe_secret_backends,
};
use litellm_app::config::SnapshotHandle;
use litellm_app::inference::CredentialResolver;
use litellm_app::jobs::{ActiveProbe, ProbeServices};
use litellm_app::license::LicenseHandle;
use litellm_app::ops::ReadinessHandle;
use litellm_app::secrets::CredentialService;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::credential::{CredentialPayload, OauthDevicePayload};
use litellm_domain::ids::{DeploymentId, InstanceId};
use litellm_domain::router::policy::K8sEndpoint;
use litellm_infra_cloud_auth::device_flow::{
    COPILOT_TOKEN_URL, PersonalConnector, PersonalOrigins, PersonalSettings,
};
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_http::{Egress, HttpClients};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::health_checks::PgHealthChecks;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::provider_connections::PgPersonalConnections;
use litellm_infra_postgres::system_admin::PgSystemRepo;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_redis::RedisPersonalTokens;
use litellm_infra_redis::{KeySpace, RedisCacheAdmin, RedisClient, RedisManualCheckGate};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::health::HealthStore;
use litellm_ports::provider::ProviderRegistry;
use litellm_ports::provider_connections::{
    AccessGrant, ExchangeError, FlowError, PersonalCredential, PersonalFlow, PersonalFlows,
    PersonalTokenExchange,
};
use litellm_ports::secrets::KekId;
use litellm_ports::system_admin::{DependencyStatus, SystemProbe};
use litellm_ports::telemetry::ServiceMetrics;
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use litellm_util::secret::SecretValue;

use crate::config::BootstrapConfig;
use crate::identity_wiring::Identity;
use crate::startup::{Exit, StartupError, fail};

const OPS_ROUTES: &str = "ops_routes";

/// What the operations routes are assembled from.
pub(crate) struct OpsParts<'a> {
    pub(crate) identity: &'a Identity,
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) pools: &'a PgPools,
    pub(crate) http: HttpClients,
    pub(crate) redis: RedisClient,
    pub(crate) keys: KeySpace,
    pub(crate) readiness: ReadinessHandle,
    pub(crate) health: Arc<dyn HealthStore>,
    pub(crate) billing: PgBillingRepo,
    pub(crate) instance: InstanceId,
    pub(crate) snapshot: SnapshotHandle,
    pub(crate) providers: Arc<ProviderRegistry>,
    pub(crate) credentials: Arc<dyn CredentialResolver>,
    pub(crate) kek_ids: BTreeSet<KekId>,
    pub(crate) credential_service: Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) team_sealer: Arc<PgTeamSealer>,
    /// The service metrics whose request log drop counter the system warning reads.
    pub(crate) metrics: Arc<dyn ServiceMetrics>,
    /// The cache layers behind Redis that a namespace flush must clear too.
    pub(crate) cache_layers: Vec<Arc<dyn litellm_ports::cache_admin::TeamFlush>>,
    /// The configured L2, so that deleting one key reaches it as well as Redis.
    pub(crate) cache_l2: Arc<dyn litellm_ports::cache_admin::KeyDelete>,

    /// The secret resolver whose backends the connection test asks for their canary.
    pub(crate) secrets: Arc<Resolver>,
}

/// K8s pod discovery of the outbound clients, asked afresh.
struct K8sPods(HttpClients);

impl PodLookup for K8sPods {
    fn fresh_pods(
        &self,
        deployment: DeploymentId,
        endpoint: &K8sEndpoint,
    ) -> BoxFuture<'_, Result<Vec<IpAddr>, String>> {
        let endpoint = endpoint.clone();
        Box::pin(async move {
            self.0
                .k8s()
                .fresh_pods(deployment, &endpoint)
                .await
                .map_err(|error| error.to_string())
        })
    }
}

/// The in-process facts of this instance, from the bootstrap configuration and its handles.
struct ServerProbe {
    license: LicenseHandle,
    readiness: ReadinessHandle,
    repo: PgSystemRepo,
    redis: RedisClient,
    break_glass: bool,
    kek_ids: Vec<KekId>,
    egress_ips: Vec<String>,
    otlp_configured: bool,
    secret_backends: Vec<SecretBackendTarget>,
    secrets: Arc<Resolver>,
    heartbeat_ttl: Duration,
    metrics: Arc<dyn ServiceMetrics>,
    drops: Mutex<DropWindow>,
}

fn millis(elapsed: Duration) -> Option<u64> {
    u64::try_from(elapsed.as_millis()).ok()
}

impl SystemProbe for ServerProbe {
    fn license_expires_at(&self) -> Option<Timestamp> {
        self.license.load().expires_at
    }

    fn redis_degraded(&self) -> bool {
        self.readiness.report().checks.get("redis") == Some(&"degraded")
    }

    fn break_glass_enabled(&self) -> bool {
        self.break_glass
    }

    fn dropped_request_logs(&self) -> Option<u64> {
        let total = self.metrics.request_log_dropped_total();
        let mut drops = self.drops.lock().unwrap_or_else(PoisonError::into_inner);
        Some(drops.observe(Instant::now(), total))
    }

    fn loaded_keks(&self) -> Vec<KekId> {
        self.kek_ids.clone()
    }

    fn egress_ips(&self) -> Vec<String> {
        self.egress_ips.clone()
    }

    fn dependencies(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>> {
        Box::pin(async move {
            let checks = self.readiness.report().checks;
            let observed = |name: &str| checks.get(name).map(|state| *state == "ok");
            let (postgres, postgres_ms) = if test {
                match self.repo.ping().await {
                    Ok(took) => (Some(true), millis(took)),
                    Err(_) => (Some(false), None),
                }
            } else {
                (observed("postgres"), None)
            };
            let (redis, redis_ms) = if test {
                match self.redis.ping().await {
                    Ok(took) => (Some(true), millis(took)),
                    Err(_) => (Some(false), None),
                }
            } else {
                (observed("redis"), None)
            };
            vec![
                DependencyStatus {
                    name: "postgres",
                    configured: true,
                    reachable: postgres,
                    latency_ms: postgres_ms,
                    error_class: None,
                    basis: "live",
                },
                DependencyStatus {
                    name: "redis",
                    configured: true,
                    reachable: redis,
                    latency_ms: redis_ms,
                    error_class: None,
                    basis: "live",
                },
                DependencyStatus {
                    name: "otel",
                    configured: self.otlp_configured,
                    reachable: None,
                    latency_ms: None,
                    error_class: None,
                    basis: "configuration_only",
                },
            ]
        })
    }

    fn secret_backends(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>> {
        // The only reference a test resolves is the canary the operator named in the backend's
        // own section; a backend without one reports its configuration and says so.
        Box::pin(probe_secret_backends(
            &*self.secrets,
            &self.secret_backends,
            test,
        ))
    }

    fn heartbeat_ttl(&self) -> Duration {
        self.heartbeat_ttl
    }
}

pub(crate) fn routes(parts: OpsParts<'_>) -> Result<Router, StartupError> {
    let OpsParts {
        identity,
        cfg,
        pools,
        http,
        redis,
        keys,
        readiness,
        health: health_store,
        billing,
        instance,
        snapshot,
        providers,
        credentials,
        kek_ids,
        credential_service,
        team_sealer,
        metrics,
        cache_layers,
        cache_l2,

        secrets,
    } = parts;
    let redactor = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).map_err(fail(
        OPS_ROUTES,
        Exit::Config,
        "redactor_invalid",
    ))?;
    let connection_snapshot = snapshot.clone();
    let connection_http = http.clone();
    let connection_redis = redis.clone();
    let connection_keys = keys.clone();
    let checks = Arc::new(PgHealthChecks::new(pools));
    let probe = ActiveProbe::new(ProbeServices {
        snapshot,
        providers,
        credentials,
        health: Arc::clone(&health_store),
        billing: billing.clone(),
        teams: billing.clone(),
        clock: Arc::new(SystemClock),
        ids: Arc::new(UlidGen),
        instance,
    })
    .with_health_log(Arc::clone(&checks) as Arc<dyn litellm_ports::health_log::HealthCheckLog>);
    let health_routes = health::router(
        identity.admin_auth(),
        Arc::new(HealthAdmin::new(HealthParts {
            reads: (*checks).clone(),
            probe,
            store: health_store,
            billing,
            idempotency: PgIdempotencyRepo::new(pools),
            pods: K8sPods(http),
            limiter: RedisManualCheckGate::new(redis.clone(), keys.clone()),
            redactor,
            audit: Arc::new(PgAuditSink::new(pools)),
        })),
        identity.edge(),
    );
    let system_routes = system::router(
        identity.admin_auth(),
        Arc::new(SystemService::new(
            PgSystemRepo::new(pools),
            PgKekStore::new(pools),
            PgInstanceRegistry::new(pools),
            ServerProbe {
                license: identity.license(),
                readiness,
                repo: PgSystemRepo::new(pools),
                redis: redis.clone(),
                break_glass: cfg.auth.break_glass_enabled(),
                kek_ids: kek_ids.into_iter().collect(),
                egress_ips: cfg.system.egress_ips.clone(),
                otlp_configured: cfg.telemetry.otlp.configured(),
                secret_backends: cfg.secrets.backend_targets(),
                secrets,
                heartbeat_ttl: cfg.heartbeat.ttl,
                drops: Mutex::new(DropWindow::new(
                    cfg.request_log.drop_warning_window,
                    cfg.request_log.drop_warning_threshold,
                    Instant::now(),
                    metrics.request_log_dropped_total(),
                )),
                metrics,
            },
            PgAuditSink::new(pools),
            SystemClock,
            UlidGen,
        )),
        identity.edge(),
    );
    let cache_routes = cache::router(
        identity.admin_auth(),
        Arc::new(CacheAdminService::new(
            LayeredCacheAdmin::new(
                match cfg.cache.write_batch() {
                    Some(batch) => RedisCacheAdmin::new(redis, keys).with_write_fence(batch),
                    None => RedisCacheAdmin::new(redis, keys),
                },
                cache_layers,
            )
            .with_key_delete(cache_l2),
            PgIdempotencyRepo::new(pools),
            PgAuditSink::new(pools),
            UlidGen,
        )),
        identity.edge(),
    );
    let connector = personal_connector(cfg, connection_http, OPS_ROUTES)?;
    let connection_routes = provider_connections::router(
        identity.admin_auth(),
        Arc::new(ProviderConnections::new(
            PgPersonalConnections::new(pools),
            ConnectionFlows {
                snapshot: connection_snapshot,
                credentials: credential_service,
                connector,
            },
            SharedSealer(team_sealer),
            RedisPersonalTokens::new(connection_redis, connection_keys),
            SystemClock,
            UlidGen,
        )),
        identity.edge(),
    );
    Ok(health_routes
        .merge(system_routes)
        .merge(cache_routes)
        .merge(connection_routes))
}

/// Delegates sealing to the shared team sealer.
pub(crate) struct SharedSealer(pub(crate) Arc<PgTeamSealer>);

pub(crate) type PgTeamSealer =
    litellm_app::secrets::TeamSealer<Arc<litellm_infra_secrets::KeyRing>, PgTeamDekRepo>;

impl litellm_ports::blob::ChunkSealer for SharedSealer {
    fn seal<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>> {
        litellm_ports::blob::ChunkSealer::seal(self.0.as_ref(), team, aad, plain)
    }

    fn open<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>> {
        litellm_ports::blob::ChunkSealer::open(self.0.as_ref(), team, aad, sealed)
    }
}

/// The device flow and the call-time token exchange of a `per_user_oauth` credential, built from
/// its sealed settings (client id, token endpoint, scopes) by the credential's provider (design
/// §7.3.5, [用户裁定 2026-12-04：ruling 28]). Every endpoint is checked against the provider's
/// pinned origin by [`PersonalConnector`] before any request.
pub(crate) struct ConnectionFlows {
    pub(crate) snapshot: SnapshotHandle,
    pub(crate) credentials: Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) connector: PersonalConnector,
}

impl ConnectionFlows {
    /// The sealed settings of a personal credential still in the configuration snapshot.
    async fn settings(&self, credential: &PersonalCredential) -> Option<OauthDevicePayload> {
        let snapshot = self.snapshot.load();
        let row = snapshot
            .global
            .credentials
            .iter()
            .chain(snapshot.orgs.values().flat_map(|org| &org.credentials))
            .find(|row| row.id == credential.id)?;
        match self.credentials.open(row).await.ok()? {
            CredentialPayload::OauthDevice(settings) => Some(settings),
            _ => None,
        }
    }
}

fn personal_settings(settings: &OauthDevicePayload) -> PersonalSettings<'_> {
    PersonalSettings {
        token_endpoint: &settings.token_endpoint,
        client_id: &settings.client_id,
        scopes: &settings.scopes,
    }
}

/// The pinned connector of personal connections ([用户裁定 2026-12-04：ruling 28]):
/// `oauth.github_enterprise_hosts` and `oauth.copilot_token_url` must be on GitHub's own origins,
/// otherwise startup stops with a configuration error.
pub(crate) fn personal_connector(
    cfg: &BootstrapConfig,
    http: HttpClients,
    step: &'static str,
) -> Result<PersonalConnector, StartupError> {
    let copilot_url = match &cfg.oauth.copilot_token_url {
        Some(url) => url.clone(),
        None => COPILOT_TOKEN_URL
            .parse()
            .map_err(fail(step, Exit::Config, "config_invalid"))?,
    };
    let origins = PersonalOrigins::new(&cfg.oauth.github_enterprise_hosts, copilot_url)
        .map_err(fail(step, Exit::Config, "config_invalid"))?;
    Ok(PersonalConnector::new(
        TokenEgress::new(http, cfg.http.global_url_policy(), Egress::Direct),
        origins,
    ))
}

impl PersonalFlows for ConnectionFlows {
    fn flow<'a>(
        &'a self,
        credential: &'a PersonalCredential,
    ) -> BoxFuture<'a, Result<Arc<dyn PersonalFlow>, FlowError>> {
        Box::pin(async move {
            let settings = self
                .settings(credential)
                .await
                .ok_or(FlowError::NotConfigured)?;
            self.connector
                .flow(&credential.provider, personal_settings(&settings))
        })
    }
}

impl PersonalTokenExchange for ConnectionFlows {
    /// GitHub Copilot: the stored GitHub token for a Copilot token; ChatGPT: the stored refresh
    /// token through the refresh grant at the credential's token endpoint.
    fn exchange<'a>(
        &'a self,
        credential: &'a PersonalCredential,
        bound_host: &'a str,
        token: &'a SecretValue,
    ) -> BoxFuture<'a, Result<AccessGrant, ExchangeError>> {
        Box::pin(async move {
            let settings = self
                .settings(credential)
                .await
                .ok_or(ExchangeError::NotConfigured)?;
            self.connector
                .exchange(
                    &credential.provider,
                    personal_settings(&settings),
                    bound_host,
                    token,
                )
                .await
        })
    }
}
