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
use litellm_app::admin::system::{DropWindow, SystemService};
use litellm_app::config::SnapshotHandle;
use litellm_app::inference::CredentialResolver;
use litellm_app::jobs::{ActiveProbe, ProbeServices};
use litellm_app::license::LicenseHandle;
use litellm_app::ops::ReadinessHandle;
use litellm_app::secrets::CredentialService;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::credential::CredentialPayload;
use litellm_domain::ids::{DeploymentId, InstanceId};
use litellm_domain::router::policy::K8sEndpoint;
use litellm_infra_cloud_auth::device_flow::{
    COPILOT_TOKEN_URL, CopilotTokenExchange, DeviceFlow, GithubIdentity, GithubPersonalFlow,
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
use litellm_infra_secrets::KeyRing;
use litellm_ports::health::HealthStore;
use litellm_ports::provider::ProviderRegistry;
use litellm_ports::provider_connections::{
    FlowError, PersonalCredential, PersonalFlow, PersonalFlows,
};
use litellm_ports::secrets::KekId;
use litellm_ports::system_admin::{DependencyStatus, SystemProbe};
use litellm_ports::telemetry::ServiceMetrics;
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};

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
    secret_backends: Vec<&'static str>,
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
                },
                DependencyStatus {
                    name: "redis",
                    configured: true,
                    reachable: redis,
                    latency_ms: redis_ms,
                },
                DependencyStatus {
                    name: "otel",
                    configured: self.otlp_configured,
                    reachable: None,
                    latency_ms: None,
                },
            ]
        })
    }

    fn secret_backends(&self, _test: bool) -> BoxFuture<'_, Vec<DependencyStatus>> {
        // No backend offers a connectivity probe without resolving a reference, and a reference
        // is never taken from a request; the status reports what is configured.
        Box::pin(async move {
            self.secret_backends
                .iter()
                .map(|name| DependencyStatus {
                    name,
                    configured: true,
                    reachable: None,
                    latency_ms: None,
                })
                .collect()
        })
    }

    fn heartbeat_ttl(&self) -> Duration {
        self.heartbeat_ttl
    }
}

/// The names of the secret backends the bootstrap configuration sets up.
fn configured_backends(cfg: &BootstrapConfig) -> Vec<&'static str> {
    let secrets = cfg.secrets.secrets_config();
    [
        ("aws", secrets.aws.is_some()),
        ("gcp", secrets.gcp.is_some()),
        ("azure", secrets.azure.is_some()),
        ("vault", secrets.vault.is_some()),
        ("cyberark", secrets.cyberark.is_some()),
    ]
    .into_iter()
    .filter_map(|(name, configured)| configured.then_some(name))
    .collect()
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
                secret_backends: configured_backends(cfg),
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
            LayeredCacheAdmin::new(RedisCacheAdmin::new(redis, keys), cache_layers)
                .with_key_delete(cache_l2),
            PgIdempotencyRepo::new(pools),
            PgAuditSink::new(pools),
            UlidGen,
        )),
        identity.edge(),
    );
    let copilot_url = match &cfg.oauth.copilot_token_url {
        Some(url) => url.clone(),
        None => {
            COPILOT_TOKEN_URL
                .parse()
                .map_err(fail(OPS_ROUTES, Exit::Config, "config_invalid"))?
        }
    };
    let connection_routes = provider_connections::router(
        identity.admin_auth(),
        Arc::new(ProviderConnections::new(
            PgPersonalConnections::new(pools),
            GithubFlows {
                snapshot: connection_snapshot,
                credentials: credential_service,
                egress: TokenEgress::new(
                    connection_http,
                    cfg.http.global_url_policy(),
                    Egress::Direct,
                ),
                copilot_url,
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

/// The GitHub device flow of a `per_user_oauth` credential, built from its sealed settings
/// (client id, token endpoint, scopes). The device endpoint is the token endpoint's origin with
/// GitHub's device path, so a settings change of the token endpoint moves both.
struct GithubFlows {
    snapshot: SnapshotHandle,
    credentials: Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    egress: TokenEgress,
    copilot_url: url::Url,
}

const GITHUB_TOKEN_PATH: &str = "/login/oauth/access_token";
const GITHUB_DEVICE_PATH: &str = "/login/device/code";
const GITHUB_HOST: &str = "github.com";

impl PersonalFlows for GithubFlows {
    fn flow<'a>(
        &'a self,
        credential: &'a PersonalCredential,
    ) -> BoxFuture<'a, Result<Arc<dyn PersonalFlow>, FlowError>> {
        Box::pin(async move {
            let snapshot = self.snapshot.load();
            let row = snapshot
                .global
                .credentials
                .iter()
                .chain(snapshot.orgs.values().flat_map(|org| &org.credentials))
                .find(|row| row.id == credential.id)
                .ok_or(FlowError::NotConfigured)?;
            let CredentialPayload::OauthDevice(settings) = self
                .credentials
                .open(row)
                .await
                .map_err(|_| FlowError::NotConfigured)?
            else {
                return Err(FlowError::NotConfigured);
            };
            if settings.token_endpoint.path() != GITHUB_TOKEN_PATH {
                return Err(FlowError::NotConfigured);
            }
            let mut device_endpoint = settings.token_endpoint.clone();
            device_endpoint.set_path(GITHUB_DEVICE_PATH);
            let host = settings
                .token_endpoint
                .host_str()
                .ok_or(FlowError::NotConfigured)?
                .to_owned();
            let device = DeviceFlow::new(
                self.egress.clone(),
                device_endpoint,
                settings.token_endpoint.clone(),
                settings.client_id.clone(),
                settings.scopes.clone(),
            )
            .map_err(|_| FlowError::NotConfigured)?;
            let seat = CopilotTokenExchange::new(self.egress.clone(), self.copilot_url.clone())
                .map_err(|_| FlowError::NotConfigured)?;
            let identity = if host == GITHUB_HOST {
                GithubIdentity::github_url()
                    .and_then(|url| GithubIdentity::new(self.egress.clone(), url))
                    .ok()
            } else {
                None
            };
            Ok(
                Arc::new(GithubPersonalFlow::new(device, seat, identity, host))
                    as Arc<dyn PersonalFlow>,
            )
        })
    }
}
