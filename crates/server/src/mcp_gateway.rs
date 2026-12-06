//! The MCP data plane of the server (design §8.10, §8.12, plan P7 Task 40, closing E-21b-1): the
//! credential stack, the catalog and call pipeline over the inference admission service, the
//! session manager with the ownership layer, the instance channel, and the drain on SIGTERM.
//!
//! Assembled in two steps because the identity side needs the login capture sink before it exists
//! and the credential stack needs the identity side's license gate: [`credentials`] builds what
//! the login capture shares, [`gateway`] the rest.

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::middleware::{self, Next};
use axum::response::Response;
use futures_util::StreamExt;
use http::header::RETRY_AFTER;
use http::{HeaderValue, Method, Request, StatusCode};
use ipnet::IpNet;
use litellm_api_http::admin::{mcp_me, mcp_server_ops, mcp_servers, mcp_stdio, oauth_clients};
use litellm_api_http::inference::AuthHeaderNames;
use litellm_api_http::mcp::legacy::LegacySessions;
use litellm_api_http::mcp::public::{self as mcp_public, IpLimiter, PublicRateLimit};
use litellm_api_http::mcp::{
    HostOriginPolicy, McpHttpConfig, McpLimits, ProtocolPolicy, policy::KNOWN_VERSIONS,
};
use litellm_api_http::session::PublicEdge;
use litellm_app::admission::AdmissionService;
use litellm_app::config::SnapshotHandle;
use litellm_app::guardrails::mcp_hooks::GuardrailMcpHooks;
use litellm_app::identity::api_auth::ProviderSecrets;
use litellm_app::identity::sessions::LogoutHook;
use litellm_app::inference::models::ModelListing;
use litellm_app::jobs::DynJob;
use litellm_app::mcp::authz::{ManagementMode, McpAuthorizer, McpAuthzConfig};
use litellm_app::mcp::call::ToolCallPipeline;
use litellm_app::mcp::catalog::{CatalogConfig, CatalogService};
use litellm_app::mcp::continuation::ContinuationSealer;
use litellm_app::mcp::credentials::{
    AssertionConfig, CredentialConfig, LoginAssertionCapture, SetupLinks, SsoAssertions,
    SubjectService,
};
use litellm_app::mcp::credentials::{UserCredentialService, UserDelegatedTokens};
use litellm_app::mcp::draft_oauth::{DraftCallbacks, DraftOAuth, DraftOAuthConfig, OpsDrafts};
use litellm_app::mcp::embedded_catalog::EmbeddedCatalogs;
use litellm_app::mcp::features::{
    CallServices, ElicitationRelay, EndHooks, GatewayListenAdmission, ListChangedRouter,
    ListedSamplingModels, LoggingRelay, MemorySubscriptions, NoticeRouter, PeerRegistry,
    PortSubscriptions, ProxyIds, ResourceUpdates, RootsRelay, SamplingChat, SamplingService,
    SessionCleanup, SessionFlows, SessionNotices, SessionServices, SubscriptionManager, ToolSearch,
    UpstreamOps,
};
use litellm_app::mcp::jobs::{
    McpDiscoveryRetry, McpHealthCheck, McpServerSource, OauthRecordCleanup, OpenApiSpecRefresh,
};
use litellm_app::mcp::me::CredentialAdminService;
use litellm_app::mcp::openapi_specs::OpenApiSpecService;
use litellm_app::mcp::public_registry::PublicRegistryService;
use litellm_app::mcp::round::{BridgeMcp, McpBridge};
use litellm_app::mcp::sandbox_instances::SandboxInstanceService;
use litellm_app::mcp::semantic_filter::{CatalogToolSource, Late, McpToolSource};
use litellm_app::mcp::server_credentials::{
    CredentialServerSecrets, ServerCredentialResolver, SignerJwks,
};
use litellm_app::mcp::server_ops::{
    ConnectorProbe, CredentialDraftTokens, ProbeLimits, ServerOps, ServerOpsConfig, ServerOpsFlows,
    ServerProbe,
};
use litellm_app::mcp::servers::SigningKeyService;
use litellm_app::mcp::session::{McpAdmission, McpGateway, ToolSearchPresentation};
use litellm_app::mcp::settings::SettingsService;
use litellm_app::mcp::stdio_inputs::ServerStdioInputs;
use litellm_app::mcp::stdio_specs::StdioSpecService;
use litellm_app::oauth::authorize::SnapshotResources;
use litellm_app::oauth::grants::{GatewayAdmission, OAuthClientAdmin};
use litellm_app::secrets::{CredentialService, OrgSealer};
use litellm_app::{OsSecretRng, SystemClock, UlidGen};
use litellm_domain::ids::{InstanceId, UserId};
use litellm_domain::mcp::cursor::PageCap;
use litellm_domain::mcp::exposure::{AllowedClient, ClientAllowlist};
use litellm_domain::mcp::name::PrefixSep;
use litellm_domain::mcp::openapi::SpecLimits;
use litellm_domain::mcp::session::SessionCaps;
use litellm_infra_http::{Egress, HttpClients, HttpDocumentFetcher, UrlPolicy};
use litellm_infra_identity::{OidcSettings, OpenIdClient};
use litellm_infra_mcp::BackendLimits;
use litellm_infra_mcp::oauth::{
    AuthCodeConfig, AuthorizationCodeClient, DraftRelayClient, IdJagClient, JwksIdTokenVerifier,
    OAuthHttp, OAuthLimits, Sources, TokenConfig, TokenExchangeClient, TokenSource,
};
use litellm_infra_mcp::{
    ConnectorConfig, GatewaySessionConfig, GatewaySessionManager, GatewaySessionStore,
    InstanceChannel, JwtSigner, McpUpstreamConnector, McpUpstreamHeaders, McpUpstreamTokens,
    OpenApiConfig, OpenApiConnector, OwnershipConfig, OwnershipLayer, RedisLegacyRelay,
    RepoSpecSource, RoutedConnector, StdioConnectorConfig, StdioUpstreamConnector, spawn_listener,
};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::end_users::PgEndUserRepo;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::mcp::{McpRepo, McpUsageOutbox};
use litellm_infra_postgres::mcp_catalog::PgMcpCatalogRepo;
use litellm_infra_postgres::mcp_credentials::{
    PgSsoAssertions, PgUpstreamCredentials, PgUserVariables,
};
use litellm_infra_postgres::mcp_directory::PgMcpDirectory;
use litellm_infra_postgres::mcp_jobs::PgMcpJobStore;
use litellm_infra_postgres::mcp_openapi_specs::PgOpenApiSpecRepo;
use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
use litellm_infra_postgres::mcp_settings::PgMcpSettingsRepo;
use litellm_infra_postgres::mcp_stdio_specs::PgStdioSpecRepo;
use litellm_infra_postgres::mcp_user_directory::{PgCredentialUsers, PgUpstreamOAuthClients};
use litellm_infra_postgres::oauth::PgGrants;
use litellm_infra_postgres::org_dek::PgOrgDeks;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::sandbox_view::SandboxInstancesView;
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisCredentialInvalidation, RedisFlowStore, RedisMcpDrafts,
    RedisMcpEvents, RedisMcpSessions, RedisTokenLock,
};
use litellm_infra_secrets::{KeyRing, KeyRingSubkeys, Resolver};
use litellm_ports::mcp::{LoginCaptureSink, LoginIdpKinds, SessionEndHook, UpstreamConnector};
use litellm_ports::secrets::{SecretResolver, SubkeyPurpose, SubkeySource};
use litellm_ports::telemetry::McpMetrics;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

use crate::config::BootstrapConfig;
use crate::identity_wiring::{Identity, PgGate, public_base_url};
use crate::mcp_adapters::{
    DirectoryIdpKinds, InstanceSink, LateDirectory, MetadataDiscovery, OidcAssertionRenewer,
    OptionalRunner, PgTeams, Shared, SnapshotIdJagDirectory, SnapshotServers, StoredSpecs,
    UserOAuthAdapter,
};
use crate::mcp_wiring::redis_config;
use crate::startup::{Exit, SCHEDULER, StartupError, Tasks, fail};
use litellm_app::oauth::adapters::{CredentialByok, UpstreamConnect, UserActors};

/// The admission service the inference pipeline and the MCP tool calls share.
pub(crate) type PgAdmission = AdmissionService<
    PgBillingRepo,
    litellm_infra_redis::RedisLimiter,
    PgEndUserRepo,
    SystemClock,
    UlidGen,
>;

type Sealer = Shared<OrgSealer<Arc<KeyRing>, PgOrgDeks>>;
type ProviderSecretsOf = ProviderSecrets<PgCredentialRepo, Arc<KeyRing>, Arc<Resolver>>;
type Assertions = SsoAssertions<
    PgSsoAssertions<Sealer>,
    OidcAssertionRenewer<ProviderSecretsOf>,
    RedisTokenLock,
    SnapshotIdJagDirectory,
>;

/// How long the DEK of an organization stays cached, and how many are kept.
const ORG_DEK_TTL: Duration = Duration::from_secs(300);
const ORG_DEK_CAPACITY: u64 = 10_000;
/// How long a login assertion is renewed ahead of its expiry, and the renewal lock timings.
const ASSERTION_RENEW_LEAD: Duration = Duration::from_secs(60);
const LOCK_TTL: Duration = Duration::from_secs(30);
const LOCK_POLL: Duration = Duration::from_millis(100);
const LOCK_WAIT: Duration = Duration::from_secs(30);
/// Upstream OAuth state, token lifetimes and cache sizes.
const AUTH_STATE_TTL: Duration = Duration::from_secs(600);
/// How long an ephemeral upstream client of a server draft is reused.
const EPHEMERAL_CLIENT_TTL: Duration = Duration::from_secs(600);
const TOKEN_REFRESH_LEAD: Duration = Duration::from_secs(60);
const TOKEN_MIN_TTL: Duration = Duration::from_secs(30);
const TOKEN_DEFAULT_TTL: Duration = Duration::from_secs(3600);
const TOKEN_CACHE_CAPACITY: u64 = 10_000;
const OAUTH_MAX_BODY_BYTES: usize = 1 << 20;
const VARIABLE_TTL: Duration = Duration::from_secs(60);
const VARIABLE_CAPACITY: u64 = 10_000;
/// The catalog caches and cursor lifetime.
/// How long a sampling request, an elicitation (a person answers) and a roots request may take.
const SAMPLING_TIMEOUT: Duration = Duration::from_secs(120);
const ELICITATION_TIMEOUT: Duration = Duration::from_secs(300);
const ROOTS_TIMEOUT: Duration = Duration::from_secs(10);
const CATALOG_TTL: Duration = Duration::from_secs(60);
const CATALOG_CAPACITY: u64 = 10_000;
const SCAN_CACHE_TTL: Duration = Duration::from_secs(300);
const CURSOR_TTL: Duration = Duration::from_secs(600);
/// Upstream connections.
const UPSTREAM_MAX_RESPONSE_BYTES: usize = 16 << 20;
const UPSTREAM_REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
const UPSTREAM_MAX_POOLED: u64 = 1024;
const UPSTREAM_IDLE_TTL: Duration = Duration::from_secs(300);
/// Session timings.
const WORKER_KEEP_ALIVE: Duration = Duration::from_secs(30 * 60);
const LEASE_TTL: Duration = Duration::from_secs(60);
const PENDING_TTL: Duration = Duration::from_secs(30);
const EPOCH_CHECK_INTERVAL: Duration = Duration::from_secs(2);
const SSE_KEEP_ALIVE: Duration = Duration::from_secs(15);
const SSE_RETRY: Duration = Duration::from_secs(3);
const LISTENER_RETRY: Duration = Duration::from_secs(1);
const INVALIDATION_RETRY: Duration = Duration::from_secs(1);
/// `Retry-After` of a stream refused while the instance drains.
const DRAIN_RETRY_AFTER: &str = "1";

/// What the login capture and the later steps share, built before the identity side.
#[derive(Clone)]
pub(crate) struct McpCredentials {
    sealer: Sealer,
    assertions: Arc<Assertions>,
    directory: LateDirectory,
    capture: Arc<dyn LoginCaptureSink>,
    logout: LateLogout,
}

pub(crate) struct CredentialParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) http: &'a HttpClients,
    pub(crate) pools: &'a PgPools,
    pub(crate) keyring: &'a Arc<KeyRing>,
    pub(crate) resolver: &'a Arc<Resolver>,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) redis: &'a RedisClient,
    pub(crate) keys: &'a KeySpace,
    pub(crate) credentials: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
}

/// The logout hook the identity side holds before the grant service exists. Until the
/// authorization server is built it does nothing, because no grant exists to end.
#[derive(Clone, Default)]
struct LateLogout(Arc<OnceLock<Arc<dyn LogoutHook>>>);

impl LogoutHook for LateLogout {
    fn logged_out(&self, user: UserId) -> futures_util::future::BoxFuture<'_, ()> {
        match self.0.get() {
            Some(hook) => hook.logged_out(user),
            None => Box::pin(async {}),
        }
    }
}

impl McpCredentials {
    /// The hook the identity side calls when a login session ends by logout.
    pub(crate) fn logout_hook(&self) -> Arc<dyn LogoutHook> {
        Arc::new(self.logout.clone())
    }

    /// The sink the identity side tells about completed OIDC logins.
    pub(crate) fn capture(&self) -> Arc<dyn LoginCaptureSink> {
        Arc::clone(&self.capture)
    }

    /// Fills the directory the renewal and the SAML check read from, once the identity side
    /// exists.
    pub(crate) fn attach(&self, identity: &Identity) {
        if self.directory.set(identity.directory()).is_err() {
            tracing::error!("mcp_identity_directory_attached_twice");
        }
    }
}

/// Builds the organization sealer, the login assertion store with its renewer, and the capture
/// sink over them.
pub(crate) fn credentials(parts: CredentialParts<'_>) -> McpCredentials {
    let CredentialParts {
        cfg,
        http,
        pools,
        keyring,
        resolver,
        snapshot,
        redis,
        keys,
        credentials,
    } = parts;
    let sealer = Shared(Arc::new(OrgSealer::new(
        Arc::clone(keyring),
        PgOrgDeks::new(pools),
        snapshot.clone(),
        ORG_DEK_TTL,
        ORG_DEK_CAPACITY,
    )));
    let directory: LateDirectory = Arc::new(OnceLock::new());
    let oidc = OpenIdClient::with_settings(
        http.clone(),
        OidcSettings {
            platform_policy: cfg.http.global_url_policy(),
            ..OidcSettings::default()
        },
    );
    let renewer = OidcAssertionRenewer::new(
        oidc,
        Arc::clone(&directory),
        ProviderSecrets::new(
            Arc::clone(credentials),
            Arc::clone(resolver),
            snapshot.clone(),
        ),
    );
    let assertions = Arc::new(SsoAssertions::new(
        PgSsoAssertions::new(pools, sealer.clone()),
        renewer,
        RedisTokenLock::new(redis.clone(), keys.clone()),
        SnapshotIdJagDirectory(snapshot.clone()),
        Arc::new(SystemClock),
        AssertionConfig {
            renew_lead: ASSERTION_RENEW_LEAD,
            lock_ttl: LOCK_TTL,
            lock_poll: LOCK_POLL,
            wait: LOCK_WAIT,
        },
    ));
    let capture: Arc<dyn LoginCaptureSink> = Arc::new(LoginAssertionCapture::new(
        Arc::clone(&assertions),
        PgCredentialUsers::new(pools),
    ));
    McpCredentials {
        sealer,
        assertions,
        directory,
        capture,
        logout: LateLogout::default(),
    }
}

pub(crate) struct GatewayParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) http: &'a HttpClients,
    pub(crate) pools: &'a PgPools,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) redis: &'a RedisClient,
    pub(crate) keys: &'a KeySpace,
    pub(crate) instance: InstanceId,
    pub(crate) identity: &'a Identity,
    pub(crate) credentials: McpCredentials,
    pub(crate) credential_service: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) resolver: &'a Arc<Resolver>,
    pub(crate) admission: Arc<PgAdmission>,
    /// Told which tools of an inference request are MCP tools the caller sees, once the catalog
    /// and the authorizer exist (the semantic tool filter reads it).
    pub(crate) filter_source: Arc<Late<dyn McpToolSource>>,
    pub(crate) guardrails: GuardrailMcpHooks,
    pub(crate) auth_headers: Arc<dyn AuthHeaderNames>,
    /// Writes one request log record per tool call; `None` while the request log is off.
    pub(crate) request_log: Option<Arc<litellm_app::request_log::RequestLogHook>>,
    pub(crate) metrics: Arc<dyn McpMetrics>,
    /// The inference pipeline a sampling request of an upstream server runs through.
    pub(crate) chat: Arc<dyn SamplingChat>,
    /// The listing of the models a caller may use, for the model a sampling request names.
    pub(crate) models: Arc<dyn ModelListing>,
    /// Filled with the per-user delegated OAuth tokens a provider call carries (design §7.3.5,
    /// user ruling 28 of 2026-12-04), once the per-user credential service exists.
    pub(crate) delegated: crate::providers::LateDelegated,
}

/// The MCP routes and what shutdown needs of them.
pub(crate) struct McpGatewayRuntime {
    pub(crate) router: Router,
    /// Cancelled first when the instance shuts down: held streams end, new streams are refused.
    pub(crate) drain: CancellationToken,
    /// The MCP side of the tool loop of the chat route.
    pub(crate) bridge: Arc<dyn BridgeMcp>,
}

fn startup_failure(reason: &'static str) -> impl Fn(String) -> StartupError {
    move |detail| {
        tracing::error!(reason, %detail, "mcp_gateway_build_failed");
        fail(SCHEDULER, Exit::Other, reason)(detail)
    }
}

fn subkey_ring(
    source: &KeyRingSubkeys,
    purpose: SubkeyPurpose,
    reason: &'static str,
) -> Result<Vec<Zeroizing<[u8; 32]>>, StartupError> {
    source
        .subkeys(purpose)
        .map_err(|error| startup_failure(reason)(error.to_string()))
}

fn authz_config(cfg: &BootstrapConfig) -> McpAuthzConfig {
    let mcp = &cfg.mcp;
    McpAuthzConfig {
        internal_cidrs: mcp
            .internal_cidrs
            .iter()
            .filter_map(|cidr| cidr.parse::<IpNet>().ok())
            .collect(),
        allowlist: ClientAllowlist {
            enabled: !mcp.allowed_clients.is_empty(),
            allowed: mcp
                .allowed_clients
                .iter()
                .map(|client| AllowedClient {
                    alias: client.clone(),
                    value: client.clone(),
                })
                .collect(),
        },
        client_header: http::HeaderName::from_static("x-mcp-client-id"),
        management_mode: if mcp.user_management_mode == "view_all" {
            ManagementMode::ViewAll
        } else {
            ManagementMode::Restricted
        },
    }
}

pub(crate) fn protocol_policy(cfg: &BootstrapConfig) -> ProtocolPolicy {
    let versions: BTreeSet<String> = if cfg.mcp.protocol_versions.is_empty() {
        KNOWN_VERSIONS.iter().map(|v| (*v).to_owned()).collect()
    } else {
        cfg.mcp.protocol_versions.iter().cloned().collect()
    };
    ProtocolPolicy {
        versions,
        ..ProtocolPolicy::default()
    }
}

/// Refuses a new stream while the instance drains; the client reconnects to another instance
/// with its last event id. Everything else, in-flight POSTs included, goes through.
async fn refuse_new_streams(
    State(drain): State<CancellationToken>,
    request: Request<Body>,
    next: Next,
) -> Response {
    if drain.is_cancelled() && request.method() == Method::GET {
        let mut response = Response::new(Body::empty());
        *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
        response
            .headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from_static(DRAIN_RETRY_AFTER));
        return response;
    }
    next.run(request).await
}

/// Builds the upstream credential stack of the MCP side: the token clients, the per-user
/// credential service (with its cross-instance cache follower), the credential resolver and the
/// upstream connector. The gateway and the management routes each build their own over the same
/// stores; a credential written through either announces itself on the instance channel and both
/// stacks drop what they cache. A macro because the stack's type is long and has no use outside
/// the two builders.
macro_rules! user_stack {
    (
        cfg: $cfg:ident, http: $http:ident, pools: $pools:ident, snapshot: $snapshot:ident,
        redis: $redis:ident, keys: $keys:ident, identity: $identity:ident,
        credentials: $credentials:ident, credential_service: $credential_service:ident,
        resolver: $resolver:ident, stop: $stop:ident, set: $set:ident,
        clock: $clock:ident, ids: $ids:ident, stdio: $stdio:ident,
        metrics: $metrics:expr, notices: $notices:expr;
        tokens: $tokens:ident, user_credentials: $user_credentials:ident,
        upstream_credentials: $upstream_credentials:ident, connector: $connector:ident
    ) => {
        let mcp = &$cfg.mcp;
        let flows = || RedisFlowStore::new($redis.clone(), $keys.clone());
        let lock = || RedisTokenLock::new($redis.clone(), $keys.clone());
        let sealer = $credentials.sealer.clone();
        let server_secrets = || {
            CredentialServerSecrets::new(
                Arc::clone($credential_service),
                Arc::clone($resolver),
                $snapshot.clone(),
            )
        };

        let oauth_http = OAuthHttp::new(
            $http.clone(),
            UrlPolicy::public_only(),
            Egress::Direct,
            OAuthLimits {
                timeout: $cfg.http.request_timeout(),
                connect_timeout: $cfg.http.connect_timeout(),
                max_body_bytes: OAUTH_MAX_BODY_BYTES,
            },
        );
        let token_config = TokenConfig {
            refresh_lead: TOKEN_REFRESH_LEAD,
            min_ttl: TOKEN_MIN_TTL,
            default_ttl: TOKEN_DEFAULT_TTL,
            lock_ttl: LOCK_TTL,
            lock_poll: LOCK_POLL,
            capacity: TOKEN_CACHE_CAPACITY,
        };
        let $tokens = Arc::new(McpUpstreamTokens::new(
            TokenSource::new(
                oauth_http.clone(),
                flows(),
                sealer.clone(),
                lock(),
                Arc::clone(&$clock),
                Arc::clone(&$ids),
                token_config,
            )
            .with_metrics(Arc::clone(&$metrics)),
            TokenExchangeClient::new(
                oauth_http.clone(),
                flows(),
                sealer.clone(),
                lock(),
                Arc::clone(&$clock),
                token_config,
            )
            .with_metrics(Arc::clone(&$metrics)),
            IdJagClient::new(
                oauth_http.clone(),
                flows(),
                sealer.clone(),
                lock(),
                Arc::clone(&$clock),
                Arc::clone(&$ids),
                token_config,
            )
            .with_metrics(Arc::clone(&$metrics)),
            JwtSigner::new(Arc::clone(&$clock), Arc::clone(&$ids)),
        ));
        let authorization_code = AuthorizationCodeClient::new(
            oauth_http.clone(),
            flows(),
            JwksIdTokenVerifier::new(oauth_http),
            PgUpstreamCredentials::new($pools, sealer.clone()),
            lock(),
            Sources {
                clock: Arc::clone(&$clock),
                rng: Arc::new(OsSecretRng),
                ids: Arc::clone(&$ids),
            },
            AuthCodeConfig {
                state_ttl: AUTH_STATE_TTL,
                refresh_lead: TOKEN_REFRESH_LEAD,
                default_ttl: TOKEN_DEFAULT_TTL,
                lock_ttl: LOCK_TTL,
                lock_poll: LOCK_POLL,
            },
        );
        let user_oauth = UserOAuthAdapter::new(
            authorization_code,
            PgUpstreamOAuthClients::new($pools),
            server_secrets(),
            $snapshot.clone(),
        );
        let links = SetupLinks::new(public_base_url($cfg)?)
            .map_err(|error| startup_failure("mcp_setup_base_invalid")(error.to_string()))?;
        let $user_credentials = Arc::new(UserCredentialService::new(
            PgUpstreamCredentials::new($pools, sealer.clone()),
            PgUserVariables::new($pools, sealer.clone()),
            user_oauth,
            RedisCredentialInvalidation::new($redis.clone(), $keys.clone()),
            links,
            CredentialConfig {
                variable_ttl: VARIABLE_TTL,
                variable_capacity: VARIABLE_CAPACITY,
            },
        ));
        follow_credential_changes(
            RedisCredentialInvalidation::new($redis.clone(), $keys.clone()),
            Arc::clone(&$user_credentials),
            Arc::clone(&$tokens),
            $stop,
            $set,
        );

        let kinds: Arc<dyn LoginIdpKinds> =
            Arc::new(DirectoryIdpKinds(Arc::clone(&$credentials.directory)));
        let gate: PgGate = $identity.gate.clone();
        let subjects = SubjectService::new(gate, Arc::clone(&$credentials.assertions), kinds);
        let $upstream_credentials = ServerCredentialResolver::new(
            server_secrets(),
            McpUpstreamHeaders::new(),
            Shared(Arc::clone(&$tokens)),
            Shared(Arc::clone(&$user_credentials)),
            subjects,
            PgCredentialUsers::new($pools),
        );
        let remote = McpUpstreamConnector::new(
            $http.clone(),
            ConnectorConfig {
                global_policy: $cfg.http.global_url_policy(),
                org_policy: UrlPolicy::public_only(),
                limits: BackendLimits {
                    max_response_bytes: UPSTREAM_MAX_RESPONSE_BYTES,
                    max_sse_event_bytes: mcp.max_sse_event_bytes,
                    request_timeout: UPSTREAM_REQUEST_TIMEOUT,
                    connect_timeout: $cfg.http.connect_timeout(),
                },
                max_pooled: UPSTREAM_MAX_POOLED,
                idle_ttl: UPSTREAM_IDLE_TTL,
            },
        );
        let remote = match $notices {
            Some(notices) => remote.with_notices(notices),
            None => remote,
        };

        let openapi: Arc<dyn UpstreamConnector> = Arc::new(OpenApiConnector::new(
            $http.clone(),
            Arc::new(RepoSpecSource(PgOpenApiSpecRepo::new($pools))),
            OpenApiConfig {
                global_policy: $cfg.http.global_url_policy(),
                org_policy: UrlPolicy::public_only(),
                spec_limits: SpecLimits {
                    max_bytes: usize::try_from(OPENAPI_MAX_BYTES).unwrap_or(usize::MAX),
                    ..SpecLimits::default()
                },
                max_response_bytes: UPSTREAM_MAX_RESPONSE_BYTES,
                request_timeout: UPSTREAM_REQUEST_TIMEOUT,
                connect_timeout: $cfg.http.connect_timeout(),
                max_redirects: 0,
                spec_ttl: OPENAPI_SPEC_TTL,
                max_cached_specs: OPENAPI_MAX_CACHED,
            },
        ));
        let $connector: Arc<dyn UpstreamConnector> =
            Arc::new(RoutedConnector::new(remote, $stdio.clone()).with_openapi(openapi));
    };
}

/// Builds the MCP routes over the real services and starts the loops they need on `tasks`.
pub(crate) async fn gateway(
    parts: GatewayParts<'_>,
    tasks: Tasks<'_>,
) -> Result<McpGatewayRuntime, StartupError> {
    let GatewayParts {
        cfg,
        http,
        pools,
        snapshot,
        redis,
        keys,
        instance,
        identity,
        credentials,
        credential_service,
        resolver,
        admission,
        filter_source,
        guardrails,
        auth_headers,
        request_log,
        metrics,
        chat,
        models,
        delegated,
    } = parts;
    let mcp = &cfg.mcp;
    let Tasks { stop, set } = tasks;
    let clock: Arc<dyn litellm_ports::clock::Clock> = Arc::new(SystemClock);
    let ids: Arc<dyn litellm_ports::clock::IdGen> = Arc::new(UlidGen);
    let stdio_parts = stdio_connector(StdioParts {
        cfg,
        pools,
        snapshot,
        resolver,
        credential_service,
        credentials: &credentials,
        identity,
    })
    .await?;
    let session_end = stdio_parts.as_ref().map(|(_, hook)| Arc::clone(hook));
    let stdio = stdio_parts.map(|(connector, _)| connector);
    let notices = Arc::new(NoticeRouter::new(snapshot.clone()));
    user_stack! {
        cfg: cfg, http: http, pools: pools, snapshot: snapshot, redis: redis, keys: keys,
        identity: identity, credentials: credentials, credential_service: credential_service,
        resolver: resolver, stop: stop, set: set, clock: clock, ids: ids, stdio: stdio,
        metrics: metrics, notices: Some(Arc::clone(&notices));
        tokens: _tokens, user_credentials: user_credentials,
        upstream_credentials: upstream_credentials, connector: connector
    }
    if delegated
        .0
        .set(Arc::new(UserDelegatedTokens::new(
            user_credentials,
            PgCredentialUsers::new(pools),
        )))
        .is_err()
    {
        tracing::error!(event = "delegated_tokens_set_twice");
    }
    let subkeys = identity.subkeys();
    let separator = mcp
        .tool_prefix_separator
        .chars()
        .next()
        .and_then(PrefixSep::new)
        .unwrap_or(PrefixSep::DEFAULT);
    let catalog = Arc::new(CatalogService::new(
        snapshot.clone(),
        Arc::clone(&connector),
        upstream_credentials,
        Arc::clone(&subkeys),
        guardrails,
        McpRepo::new(pools),
        Arc::clone(&clock),
        Arc::clone(&ids),
        CatalogConfig {
            separator,
            use_short_prefix: mcp.use_short_prefix,
            cache_ttl: CATALOG_TTL,
            cache_capacity: CATALOG_CAPACITY,
            scan_cache_ttl: SCAN_CACHE_TTL,
            page_cap: PageCap(mcp.page_cap),
            cursor_ttl: CURSOR_TTL,
        },
    ));
    let peers = Arc::new(PeerRegistry::default());
    let server_requests = CallServices::new(
        Arc::new(SamplingService::new(
            Arc::new(ListedSamplingModels::new(models, snapshot.clone())),
            Arc::new(chat),
            SAMPLING_TIMEOUT,
        )),
        Arc::new(ElicitationRelay::new(ELICITATION_TIMEOUT)),
        Arc::new(RootsRelay::new(ROOTS_TIMEOUT)),
        Arc::clone(&peers),
    );
    let pipeline = ToolCallPipeline::new(
        Arc::clone(&catalog),
        Arc::clone(&admission),
        connector,
        McpUsageOutbox::new(pools),
        snapshot.clone(),
        Arc::clone(&clock),
        Arc::clone(&ids),
    )
    .with_metrics(Arc::clone(&metrics))
    .with_server_requests(Arc::new(server_requests));
    let pipeline = Arc::new(match request_log {
        Some(hook) => pipeline.with_request_log(hook),
        None => pipeline,
    });
    let proxy_ids = ProxyIds::from_source(subkeys.as_ref())
        .ok_or_else(|| startup_failure("mcp_proxy_key_unavailable")(String::new()))?;
    let search = Arc::new(ToolSearch::new(
        Arc::clone(&catalog),
        Arc::clone(&pipeline),
        Arc::new(proxy_ids),
    ));
    let authorizer = Arc::new(McpAuthorizer::new(
        snapshot.clone(),
        McpRepo::new(pools),
        authz_config(cfg),
    ));
    filter_source.set(Arc::new(CatalogToolSource::new(
        Arc::clone(&catalog),
        Arc::clone(&authorizer),
    )));
    let bridge: Arc<dyn BridgeMcp> = Arc::new(McpBridge::new(
        Arc::clone(&catalog),
        Arc::clone(&pipeline),
        Arc::clone(&authorizer),
    ));
    let flows_gateway = McpGateway::new(
        Arc::clone(&identity.api),
        Arc::clone(&authorizer),
        Arc::clone(&catalog),
        pipeline,
        search,
        ToolSearchPresentation::default(),
        ContinuationSealer::new(Arc::clone(&subkeys)),
    );
    let flows_gateway = Arc::new(
        match gateway_admission(cfg, pools, resolver, identity).await? {
            Some(admission) => flows_gateway.with_admission(admission as Arc<dyn McpAdmission>),
            None => flows_gateway,
        },
    );

    let tag_key = subkey_ring(
        &subkeys,
        SubkeyPurpose::McpEventTag,
        "mcp_event_key_unavailable",
    )?
    .first()
    .map(|key| **key)
    .ok_or_else(|| startup_failure("mcp_event_key_unavailable")(String::new()))?;
    let session_config = redis_config(mcp);
    let sessions = Arc::new(RedisMcpSessions::new(
        redis.clone(),
        keys.clone(),
        session_config,
    ));
    let upstream_ops = Arc::new(UpstreamOps::new(Arc::clone(&catalog)));
    let subscriptions = Arc::new(SubscriptionManager::new(
        Arc::new(PortSubscriptions(Arc::clone(&sessions))),
        Arc::new(GatewayListenAdmission::new(Arc::clone(&admission))),
        Arc::clone(&upstream_ops),
    ));
    let changes = Arc::new(ListChangedRouter::new(Arc::clone(&catalog)));
    let listens = Arc::new(SubscriptionManager::new(
        Arc::new(MemorySubscriptions::default()),
        Arc::new(GatewayListenAdmission::new(Arc::clone(&admission))),
        Arc::clone(&upstream_ops),
    ));
    let logging = Arc::new(LoggingRelay::new(upstream_ops));
    let updates: Vec<Arc<dyn ResourceUpdates>> = vec![
        Arc::clone(&subscriptions) as Arc<dyn ResourceUpdates>,
        Arc::clone(&listens) as Arc<dyn ResourceUpdates>,
    ];
    notices.bind(Arc::new(SessionNotices::new(
        updates,
        Arc::clone(&changes),
        Arc::clone(&logging),
    )));
    let cleanup: Arc<dyn litellm_ports::mcp::SessionEndHook> = Arc::new(SessionCleanup::new(
        Arc::clone(&subscriptions),
        Arc::clone(&changes),
    ));
    let session_flows: Arc<dyn SessionFlows> = Arc::new(SessionServices::new(
        authorizer,
        subscriptions,
        logging,
        changes,
        Arc::clone(&catalog),
        listens,
    ));
    let events = Arc::new(
        RedisMcpEvents::new(redis.clone(), keys.clone(), session_config, tag_key)
            .with_metrics(Arc::clone(&metrics)),
    );
    let channel = InstanceChannel::new(instance);
    let manager = GatewaySessionManager::new(
        Arc::clone(&sessions),
        Arc::clone(&events),
        Arc::clone(&channel),
        GatewaySessionConfig {
            idle_timeout: mcp.session_idle_timeout,
            worker_keep_alive: WORKER_KEEP_ALIVE,
            lease_ttl: LEASE_TTL,
            pending_ttl: PENDING_TTL,
            epoch_check_interval: EPOCH_CHECK_INTERVAL,
            caps: SessionCaps {
                per_owner: mcp.per_owner_session_cap,
            },
        },
    );
    let manager = manager.with_metrics(Arc::clone(&metrics));
    let end_hooks: Vec<Arc<dyn litellm_ports::mcp::SessionEndHook>> =
        session_end.into_iter().chain([cleanup]).collect();
    let manager = Arc::new(manager.with_session_end(Arc::new(EndHooks(end_hooks))));
    let legacy = Arc::new(LegacySessions::default());
    let relay = Arc::new(RedisLegacyRelay::new(
        Arc::clone(&sessions),
        Arc::clone(&events),
        instance,
        mcp.session_idle_timeout,
    ));
    let sink: Arc<dyn litellm_infra_mcp::ClientResponseSink> = Arc::new(InstanceSink {
        manager: Arc::clone(&manager),
        legacy: Arc::clone(&legacy),
    });
    let listener_stop = stop.clone();
    // Redis down at startup is a degraded start, not a failed one (§8.9): no session of this
    // instance exists yet, so no message can be waiting for it, and every session operation fails
    // closed on the unavailable store until the subscription is opened.
    match spawn_listener(
        Arc::clone(&channel),
        Arc::clone(&events),
        Arc::clone(&sink),
        LISTENER_RETRY,
    )
    .await
    {
        Ok(listener) => {
            set.spawn(async move {
                listener_stop.cancelled().await;
                listener.abort();
            });
        }
        Err(error) => {
            tracing::error!(%error, event = "mcp_instance_channel_unavailable", "the instance channel is not subscribed yet; retrying");
            let (channel, events) = (Arc::clone(&channel), Arc::clone(&events));
            set.spawn(async move {
                loop {
                    tokio::select! {
                        () = listener_stop.cancelled() => return,
                        () = tokio::time::sleep(LISTENER_RETRY) => {}
                    }
                    match spawn_listener(
                        Arc::clone(&channel),
                        Arc::clone(&events),
                        Arc::clone(&sink),
                        LISTENER_RETRY,
                    )
                    .await
                    {
                        Ok(listener) => {
                            tracing::info!(event = "mcp_instance_channel_subscribed");
                            listener_stop.cancelled().await;
                            listener.abort();
                            return;
                        }
                        Err(error) => {
                            tracing::warn!(%error, event = "mcp_instance_channel_unavailable", "still not subscribed");
                        }
                    }
                }
            });
        }
    }
    let layer = OwnershipLayer::new(
        Arc::clone(&manager),
        OwnershipConfig {
            max_body_bytes: mcp.max_message_bytes,
            sse_keep_alive: Some(SSE_KEEP_ALIVE),
        },
    );
    let drain = CancellationToken::new();
    let router = litellm_api_http::mcp::router(
        flows_gateway,
        manager,
        layer,
        McpHttpConfig {
            host_origin: HostOriginPolicy {
                allowed_hosts: mcp.allowed_hosts.clone(),
                allowed_origins: mcp.allowed_origins.clone(),
            },
            protocol: protocol_policy(cfg),
            limits: McpLimits {
                max_message_bytes: mcp.max_message_bytes,
                max_sse_event_bytes: mcp.max_sse_event_bytes,
            },
            public_base_url: cfg.server.public_base_url().map(|url| url.to_string()),
            trusted_proxies: cfg.server.trusted_proxies(),
            identity_header_names: auth_headers.identity(),
            webhook_header_names: auth_headers.webhook(),
            sse_keep_alive: Some(SSE_KEEP_ALIVE),
            sse_retry: Some(SSE_RETRY),
            shutdown: drain.clone(),
            session_store: Some(Arc::new(GatewaySessionStore::new(sessions))),
            legacy,
            relay: Some(relay),
            peers: Some(peers),
            sessions: Some(session_flows),
        },
    );
    let router = router.layer(middleware::from_fn_with_state(
        drain.clone(),
        refuse_new_streams,
    ));
    let router = router.merge(public_registry(cfg, pools, identity.edge())?);
    tracing::info!(
        instance_id = %instance,
        sessions_per_owner = mcp.per_owner_session_cap,
        "mcp_gateway_ready"
    );
    Ok(McpGatewayRuntime {
        router,
        drain,
        bridge,
    })
}

/// Drops what this instance caches for a (user, server) pair whenever any instance announces a
/// change of its credential or variables, until the server stops. A lost subscription is reopened.
fn follow_credential_changes<U, T>(
    changes: RedisCredentialInvalidation,
    users: Arc<U>,
    tokens: Arc<T>,
    stop: &CancellationToken,
    set: &mut tokio::task::JoinSet<()>,
) where
    U: CacheEviction + 'static,
    T: TokenForget + 'static,
{
    let stop = stop.clone();
    set.spawn(async move {
        loop {
            match changes.subscribe().await {
                Ok(mut stream) => loop {
                    let next = tokio::select! {
                        () = stop.cancelled() => return,
                        next = stream.next() => next,
                    };
                    let Some((user, server)) = next else {
                        break;
                    };
                    users.evict(user, server).await;
                    tokens.forget(user, server).await;
                },
                Err(error) => {
                    tracing::warn!(%error, "mcp_credential_change_subscription_failed");
                }
            }
            tokio::select! {
                () = stop.cancelled() => return,
                () = tokio::time::sleep(INVALIDATION_RETRY) => {}
            }
        }
    });
}

/// What the credential change follower drops from the per-user service.
trait CacheEviction: Send + Sync {
    fn evict(
        &self,
        user: litellm_domain::ids::UserId,
        server: litellm_domain::ids::McpServerId,
    ) -> futures_util::future::BoxFuture<'_, ()>;
}

/// What the credential change follower drops from the token clients.
trait TokenForget: Send + Sync {
    fn forget(
        &self,
        user: litellm_domain::ids::UserId,
        server: litellm_domain::ids::McpServerId,
    ) -> futures_util::future::BoxFuture<'_, ()>;
}

impl<S, V, A, I> CacheEviction for UserCredentialService<S, V, A, I>
where
    S: litellm_ports::mcp::UpstreamCredentialStore + 'static,
    V: litellm_ports::mcp::UserVariableStore + 'static,
    A: litellm_ports::mcp::UserOAuth + 'static,
    I: litellm_ports::mcp::CredentialInvalidation + 'static,
{
    fn evict(
        &self,
        user: litellm_domain::ids::UserId,
        server: litellm_domain::ids::McpServerId,
    ) -> futures_util::future::BoxFuture<'_, ()> {
        Box::pin(UserCredentialService::evict(self, user, server))
    }
}

impl<F, S, L> TokenForget for McpUpstreamTokens<F, S, L>
where
    F: litellm_ports::sessions::FlowStore + 'static,
    S: litellm_ports::secrets::OrgRowSealer + 'static,
    L: litellm_ports::mcp::TokenLock + 'static,
{
    fn forget(
        &self,
        user: litellm_domain::ids::UserId,
        server: litellm_domain::ids::McpServerId,
    ) -> futures_util::future::BoxFuture<'_, ()> {
        Box::pin(async move {
            if let Err(error) = McpUpstreamTokens::forget(self, user, server).await {
                tracing::warn!(%error, "mcp_cached_token_not_dropped");
            }
        })
    }
}

/// An on-demand health check younger than this answers with the stored row.
const HEALTH_MIN_INTERVAL: Duration = Duration::from_secs(10);
/// The most servers one import carries.
const IMPORT_MAX: usize = 100;
/// One probe of a server definition: its time and how many pages of tools it reads.
const PROBE_TIMEOUT: Duration = Duration::from_secs(15);
/// The largest OpenAPI document a specification download accepts.
const OPENAPI_MAX_BYTES: u64 = 8 << 20;

/// How long a parsed OpenAPI document is served before the store is read again, and how many are kept.
const OPENAPI_SPEC_TTL: Duration = Duration::from_secs(30);
const OPENAPI_MAX_CACHED: u64 = 256;

pub(crate) struct AdminParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) http: &'a HttpClients,
    pub(crate) pools: &'a PgPools,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) redis: &'a RedisClient,
    pub(crate) keys: &'a KeySpace,
    pub(crate) instance: InstanceId,
    pub(crate) identity: &'a Identity,
    pub(crate) credentials: McpCredentials,
    pub(crate) credential_service: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) resolver: &'a Arc<Resolver>,
}

/// The management routes that run on the credential stack: server drafts, import, tests, health
/// and pins, OpenAPI specifications, the per-user credential routes and the embedded catalogs.
pub(crate) async fn admin(
    parts: AdminParts<'_>,
    tasks: Tasks<'_>,
) -> Result<McpAdmin, StartupError> {
    let AdminParts {
        cfg,
        http,
        pools,
        snapshot,
        redis,
        keys,
        instance,
        identity,
        credentials,
        credential_service,
        resolver,
    } = parts;
    let Tasks { stop, set } = tasks;
    let clock: Arc<dyn litellm_ports::clock::Clock> = Arc::new(SystemClock);
    let ids: Arc<dyn litellm_ports::clock::IdGen> = Arc::new(UlidGen);
    let stdio = stdio_connector(StdioParts {
        cfg,
        pools,
        snapshot,
        resolver,
        credential_service,
        credentials: &credentials,
        identity,
    })
    .await?
    .map(|(connector, _)| connector);
    let admin_metrics: Arc<dyn McpMetrics> = Arc::new(litellm_ports::telemetry::NoopMcpMetrics);
    user_stack! {
        cfg: cfg, http: http, pools: pools, snapshot: snapshot, redis: redis, keys: keys,
        identity: identity, credentials: credentials, credential_service: credential_service,
        resolver: resolver, stop: stop, set: set, clock: clock, ids: ids, stdio: stdio,
        metrics: admin_metrics, notices: None::<Arc<NoticeRouter>>;
        tokens: _tokens, user_credentials: user_credentials,
        upstream_credentials: upstream_credentials, connector: connector
    }
    let sealer = credentials.sealer.clone();
    let auth = || identity.admin_auth();
    let edge = || identity.edge();
    let probe = Arc::new(ConnectorProbe::new(
        connector,
        upstream_credentials,
        OptionalRunner(stdio_runner(cfg, pools, resolver).await?),
        ProbeLimits {
            timeout: PROBE_TIMEOUT,
            max_pages: usize::try_from(cfg.mcp.page_cap).unwrap_or(usize::MAX),
        },
    ));
    let jobs = jobs(JobParts {
        cfg,
        http,
        pools,
        snapshot,
        redis,
        keys,
        instance,
        probe: probe.clone(),
    });
    let server_ops = Arc::new(ServerOps::new(
        PgMcpServerRepo::new(pools),
        UlidGen,
        probe,
        RedisMcpDrafts::new(redis.clone(), keys.clone()),
        identity.subkeys(),
        CredentialDraftTokens::new(
            PgUpstreamCredentials::new(pools, sealer.clone()),
            Arc::clone(credential_service),
            PgKekStore::new(pools),
        ),
        ServerOpsConfig {
            instance: instance.to_string(),
            health_min_interval: HEALTH_MIN_INTERVAL,
            import_max: IMPORT_MAX,
        },
    ));
    let specs = Arc::new(OpenApiSpecService::new(
        PgOpenApiSpecRepo::new(pools),
        HttpDocumentFetcher::new(Arc::new(http.clone()), cfg.http.global_url_policy()),
        UlidGen,
        OPENAPI_MAX_BYTES,
    ));
    let credential_admin = Arc::new(CredentialAdminService::new(
        user_credentials,
        PgUpstreamCredentials::new(pools, sealer),
        PgCredentialUsers::new(pools),
        PgMcpDirectory::new(pools),
        PgMcpServerRepo::new(pools),
        PgMcpCatalogRepo::new(pools),
        UlidGen,
    ));
    let (draft_callbacks, draft_router) = match draft_oauth(DraftParts {
        cfg,
        http,
        pools,
        redis,
        keys,
        identity,
        credentials: &credentials,
        ops: &server_ops,
    }) {
        Some((callbacks, router)) => (Some(callbacks), router),
        None => (None, Router::new()),
    };
    let oauth = oauth_routes(OAuthRoutes {
        cfg,
        http,
        pools,
        snapshot,
        redis,
        keys,
        identity,
        credentials: &credentials,
        credential_service,
        resolver,
        admin: Arc::clone(&credential_admin),
        drafts: draft_callbacks,
    })
    .await?;
    let signing_keys = Arc::new(SigningKeyService::new(
        PgMcpServerRepo::new(pools),
        CredentialServerSecrets::new(
            Arc::clone(credential_service),
            Arc::clone(resolver),
            snapshot.clone(),
        ),
        UlidGen,
        cfg.mcp.jwt_signer_jwks_cache,
    ));
    let router = mcp_server_ops::router(auth(), Arc::clone(&server_ops), edge())
        .merge(draft_router)
        .merge(mcp_servers::signing_keys_router(
            auth(),
            signing_keys,
            edge(),
        ))
        .merge(mcp_server_ops::rest_test_router(auth(), server_ops, edge()))
        .merge(mcp_server_ops::specs_router(auth(), specs, edge()))
        .merge(mcp_me::router(auth(), credential_admin, edge()))
        .merge(mcp_me::catalog_router(
            auth(),
            Arc::new(EmbeddedCatalogs),
            edge(),
        ))
        .merge(oauth)
        .merge(oauth_clients::router(
            auth(),
            Arc::new(OAuthClientAdmin::new(
                PgGrants::new(pools),
                Arc::new(UlidGen),
            )),
            edge(),
        ))
        .merge(mcp_stdio::specs_router(
            auth(),
            Arc::new(StdioSpecService::new(
                PgStdioSpecRepo::new(pools),
                UlidGen,
                cfg.sandbox_client.spec_limits(),
            )),
            edge(),
        ))
        .merge(mcp_stdio::instances_router(
            auth(),
            Arc::new(SandboxInstanceService::new(
                SandboxInstancesView::new(pools),
                OptionalRunner(stdio_runner(cfg, pools, resolver).await?),
                PgAuditSink::new(pools),
                UlidGen,
            )),
            edge(),
        ));
    Ok(McpAdmin { router, jobs })
}

/// `/registry.json` and `/public/mcp_hub`: unauthenticated, rate limited per address, answering
/// only while the bootstrap switch and the platform setting are on.
fn public_registry(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    edge: PublicEdge,
) -> Result<Router, StartupError> {
    let service = PublicRegistryService::new(
        PgMcpDirectory::new(pools),
        SettingsService::new(PgMcpSettingsRepo::new(pools), UlidGen),
        cfg.mcp.public_registry.enabled,
        public_base_url(cfg)?,
    );
    Ok(mcp_public::router(
        Arc::new(service),
        Arc::new(cfg.public_catalog.limiter()),
        edge,
    ))
}

/// The authorization server routes: the token endpoint requests per address and window.
const OAUTH_RATE: PublicRateLimit = PublicRateLimit {
    requests: 60,
    window: Duration::from_secs(60),
};
const OAUTH_RATE_ADDRESSES: usize = 10_000;

/// What the OAuth relay of server drafts is assembled from.
struct DraftParts<'a, S> {
    cfg: &'a BootstrapConfig,
    http: &'a HttpClients,
    pools: &'a PgPools,
    redis: &'a RedisClient,
    keys: &'a KeySpace,
    identity: &'a Identity,
    credentials: &'a McpCredentials,
    ops: &'a Arc<S>,
}

/// The OAuth relay of server drafts (design §8.10.15): its routes and the callbacks the
/// authorization server hands it. `None` where the authorization server is off, since the
/// upstream's callback would have nowhere to arrive.
fn draft_oauth<S: ServerOpsFlows>(
    parts: DraftParts<'_, S>,
) -> Option<(Arc<dyn DraftCallbacks>, Router)> {
    let DraftParts {
        cfg,
        http,
        pools,
        redis,
        keys,
        identity,
        credentials,
        ops,
    } = parts;
    let public = cfg.server.public_base_url().cloned()?;
    if cfg.oauth.signing_keys.is_empty() {
        return None;
    }
    let clock: Arc<dyn litellm_ports::clock::Clock> = Arc::new(SystemClock);
    let ids: Arc<dyn litellm_ports::clock::IdGen> = Arc::new(UlidGen);
    let flows = || RedisFlowStore::new(redis.clone(), keys.clone());
    let lock = || RedisTokenLock::new(redis.clone(), keys.clone());
    let oauth_http = OAuthHttp::new(
        http.clone(),
        UrlPolicy::public_only(),
        Egress::Direct,
        OAuthLimits {
            timeout: cfg.http.request_timeout(),
            connect_timeout: cfg.http.connect_timeout(),
            max_body_bytes: OAUTH_MAX_BODY_BYTES,
        },
    );
    let code_client = AuthorizationCodeClient::new(
        oauth_http.clone(),
        flows(),
        JwksIdTokenVerifier::new(oauth_http.clone()),
        PgUpstreamCredentials::new(pools, credentials.sealer.clone()),
        lock(),
        Sources {
            clock: Arc::clone(&clock),
            rng: Arc::new(OsSecretRng),
            ids,
        },
        AuthCodeConfig {
            state_ttl: AUTH_STATE_TTL,
            refresh_lead: TOKEN_REFRESH_LEAD,
            default_ttl: TOKEN_DEFAULT_TTL,
            lock_ttl: LOCK_TTL,
            lock_poll: LOCK_POLL,
        },
    );
    let subkeys: Arc<dyn SubkeySource> = identity.subkeys();
    let relay = Arc::new(DraftOAuth::new(
        OpsDrafts(Arc::clone(ops)),
        DraftRelayClient::new(oauth_http.clone(), flows(), code_client),
        flows(),
        lock(),
        PgCredentialUsers::new(pools),
        UserActors(PgMcpDirectory::new(pools)),
        litellm_app::oauth::SharedKeys(subkeys),
        Arc::new(litellm_api_http::admin::mcp_servers::draft_definition),
        clock,
        oauth_config(cfg, public),
        DraftOAuthConfig {
            ephemeral_ttl: EPHEMERAL_CLIENT_TTL,
            state_ttl: AUTH_STATE_TTL,
            lock_ttl: LOCK_TTL,
            lock_poll: LOCK_POLL,
        },
        Arc::new(PgAuditSink::new(pools)),
    ));
    let router = mcp_server_ops::draft_oauth_router(
        identity.admin_auth(),
        Arc::clone(ops),
        Arc::clone(&relay),
        identity.edge(),
    );
    let callbacks: Arc<dyn DraftCallbacks> = relay;
    Some((callbacks, router))
}

pub(crate) struct OAuthRoutes<'a, C> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) http: &'a HttpClients,
    pub(crate) pools: &'a PgPools,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) redis: &'a RedisClient,
    pub(crate) keys: &'a KeySpace,
    pub(crate) identity: &'a Identity,
    pub(crate) credentials: &'a McpCredentials,
    pub(crate) credential_service: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) resolver: &'a Arc<Resolver>,
    pub(crate) admin: Arc<C>,
    pub(crate) drafts: Option<Arc<dyn DraftCallbacks>>,
}

/// The gateway as OAuth authorization server (design §8.10.12): metadata, registration, the
/// browser flow, the token endpoints, introspection and the BYOK page flow. Without
/// `server.public_base_url` or without `oauth.signing_keys` every route answers 503.
async fn oauth_routes<C>(parts: OAuthRoutes<'_, C>) -> Result<Router, StartupError>
where
    C: litellm_app::mcp::me::CredentialAdminFlows + 'static,
{
    let OAuthRoutes {
        cfg,
        http,
        pools,
        snapshot,
        redis,
        keys,
        identity,
        credentials,
        credential_service,
        resolver,
        admin,
        drafts,
    } = parts;
    let Some(public) = cfg.server.public_base_url().cloned() else {
        tracing::warn!("oauth_server_off: server.public_base_url is unset");
        return Ok(litellm_api_http::oauth::unconfigured_router());
    };
    if cfg.oauth.signing_keys.is_empty() {
        tracing::warn!("oauth_server_off: oauth.signing_keys is empty");
        return Ok(litellm_api_http::oauth::unconfigured_router());
    }
    let gateway_keys = signing_keys(cfg, resolver).await?;
    let oauth_cfg = oauth_config(cfg, public);
    let clock: Arc<dyn litellm_ports::clock::Clock> = Arc::new(SystemClock);
    let ids: Arc<dyn litellm_ports::clock::IdGen> = Arc::new(UlidGen);
    let flows = || Shared(Arc::new(RedisFlowStore::new(redis.clone(), keys.clone())));
    let fetcher: Arc<dyn litellm_ports::media::DocumentFetcher> = Arc::new(
        HttpDocumentFetcher::new(Arc::new(http.clone()), cfg.http.global_url_policy()),
    );
    let registration = Arc::new(litellm_app::oauth::registration::RegistrationService::new(
        litellm_infra_postgres::oauth::PgOAuthClients::new(pools),
        flows(),
        Arc::clone(&fetcher),
        Arc::clone(&ids),
        Arc::clone(&oauth_cfg),
    ));
    let issuer = oauth_cfg.issuer();
    let grants = Arc::new(litellm_app::oauth::grants::GrantService::new(
        litellm_infra_postgres::oauth::PgGrants::new(pools),
        Arc::new(litellm_infra_identity::GatewayTokenSigner::new(
            Arc::clone(&gateway_keys),
            issuer.clone(),
            Arc::clone(&clock),
            Arc::new(OsSecretRng),
        )),
        Arc::new(litellm_infra_identity::GatewayTokenVerifier::new(
            Arc::clone(&gateway_keys),
            issuer,
        )),
        Arc::clone(&clock),
        Arc::new(OsSecretRng),
        Arc::clone(&ids),
    ));
    let logout: Arc<dyn LogoutHook> = Arc::new(litellm_app::oauth::grants::RevokeGrantsOnLogout(
        Arc::clone(&grants),
    ));
    if credentials.logout.0.set(logout).is_err() {
        tracing::error!("oauth_logout_hook_attached_twice");
    }
    let oauth_http = OAuthHttp::new(
        http.clone(),
        UrlPolicy::public_only(),
        Egress::Direct,
        OAuthLimits {
            timeout: cfg.http.request_timeout(),
            connect_timeout: cfg.http.connect_timeout(),
            max_body_bytes: OAUTH_MAX_BODY_BYTES,
        },
    );
    let code_client = AuthorizationCodeClient::new(
        oauth_http.clone(),
        flows(),
        JwksIdTokenVerifier::new(oauth_http),
        PgUpstreamCredentials::new(pools, credentials.sealer.clone()),
        RedisTokenLock::new(redis.clone(), keys.clone()),
        Sources {
            clock: Arc::clone(&clock),
            rng: Arc::new(OsSecretRng),
            ids: Arc::clone(&ids),
        },
        AuthCodeConfig {
            state_ttl: AUTH_STATE_TTL,
            refresh_lead: TOKEN_REFRESH_LEAD,
            default_ttl: TOKEN_DEFAULT_TTL,
            lock_ttl: LOCK_TTL,
            lock_poll: LOCK_POLL,
        },
    );
    let upstream = Arc::new(UserOAuthAdapter::new(
        code_client,
        PgUpstreamOAuthClients::new(pools),
        CredentialServerSecrets::new(
            Arc::clone(credential_service),
            Arc::clone(resolver),
            snapshot.clone(),
        ),
        snapshot.clone(),
    ));
    let connect = Shared(Arc::new(UpstreamConnect {
        credentials: Arc::clone(&admin),
        actors: UserActors(PgMcpDirectory::new(pools)),
        users: PgCredentialUsers::new(pools),
        upstream,
    }));
    let byok = CredentialByok {
        credentials: admin,
        actors: UserActors(PgMcpDirectory::new(pools)),
    };
    let subkeys: Arc<dyn SubkeySource> = identity.subkeys();
    let exchange = exchange_service(
        ExchangeParts {
            cfg,
            pools,
            identity,
            resolver,
            registration: &registration,
            grants: &grants,
            oauth_cfg: &oauth_cfg,
        },
        Shared(Arc::new(RedisFlowStore::new(redis.clone(), keys.clone()))),
        Arc::clone(&clock),
    )
    .await?;
    let server = litellm_app::oauth::OAuthServer::new(
        oauth_cfg,
        registration,
        grants,
        flows(),
        PgTeams(litellm_infra_postgres::oauth::PgUserTeams::new(pools)),
        connect,
        SnapshotResources(snapshot.clone()),
        byok,
        exchange,
        Arc::clone(&gateway_keys) as Arc<dyn litellm_ports::oauth::EnvelopeJws>,
        litellm_app::oauth::SharedKeys(subkeys),
        Arc::new(OsSecretRng),
        clock,
        fetcher,
        gateway_keys.jwks().clone(),
    );
    let server = server.with_upstream_signing_keys(Arc::new(SignerJwks::new(
        CredentialServerSecrets::new(
            Arc::clone(credential_service),
            Arc::clone(resolver),
            snapshot.clone(),
        ),
        PgMcpServerRepo::new(pools),
        snapshot.clone(),
    )));
    let server = Arc::new(match drafts {
        Some(drafts) => server.with_draft_callbacks(drafts),
        None => server,
    });
    let limiter = Arc::new(IpLimiter::new(OAUTH_RATE, OAUTH_RATE_ADDRESSES));
    let edge = identity.edge();
    Ok(litellm_api_http::oauth::router(
        Arc::clone(&server),
        identity.sessions(),
        Arc::clone(&limiter),
        edge.clone(),
    )
    .merge(litellm_api_http::oauth::introspect_router(
        server,
        identity.admin_auth(),
        limiter,
        edge,
    )))
}

/// The gateway's signing key ring of `oauth.signing_keys`; an entry that does not resolve refuses
/// the whole ring.
async fn signing_keys(
    cfg: &BootstrapConfig,
    resolver: &Arc<Resolver>,
) -> Result<Arc<litellm_infra_identity::GatewayKeys>, StartupError> {
    let entries: Vec<(String, litellm_domain::secret_ref::SecretRef)> = cfg
        .oauth
        .signing_keys
        .iter()
        .map(|key| (key.kid.clone(), key.secret_ref.clone()))
        .collect();
    litellm_infra_identity::GatewayKeys::resolve(&resolver.bootstrap(), &entries)
        .await
        .map(Arc::new)
        .map_err(|error| startup_failure("oauth_signing_keys_unavailable")(error.to_string()))
}

/// The deployment settings of the authorization server over the external base.
fn oauth_config(cfg: &BootstrapConfig, public: url::Url) -> Arc<litellm_app::oauth::OAuthConfig> {
    let console = (!cfg.console.console_url.is_empty())
        .then(|| url::Url::parse(&cfg.console.console_url).ok())
        .flatten();
    Arc::new(
        litellm_app::oauth::OAuthConfig::new(
            public.clone(),
            litellm_domain::oauth::redirect::RedirectPolicy {
                gateway_origin: public,
                trusted_https: cfg
                    .oauth
                    .trusted_redirect_origins
                    .iter()
                    .filter_map(|origin| {
                        litellm_domain::oauth::redirect::OriginPattern::parse(origin)
                    })
                    .collect(),
                native_callbacks: cfg.oauth.native_callbacks.clone(),
            },
        )
        .with_console(console)
        // The console is served under `/ui` of the external base when it is on
        // (`console_assets::routes`); the draft OAuth flow's callback page lives there.
        .with_console_served(cfg.console.enabled),
    )
}

/// Admission of the gateway's own access tokens and bridge envelopes at the MCP routes. `None`
/// where the authorization server is off (no external base or no signing keys): such a gateway
/// issues neither, so the MCP routes take the ordinary credentials only.
async fn gateway_admission(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    resolver: &Arc<Resolver>,
    identity: &Identity,
) -> Result<Option<Arc<GatewayAdmission<PgGrants>>>, StartupError> {
    let Some(public) = cfg.server.public_base_url().cloned() else {
        return Ok(None);
    };
    if cfg.oauth.signing_keys.is_empty() {
        return Ok(None);
    }
    let keys = signing_keys(cfg, resolver).await?;
    let oauth_cfg = oauth_config(cfg, public);
    let clock: Arc<dyn litellm_ports::clock::Clock> = Arc::new(SystemClock);
    let subkeys: Arc<dyn SubkeySource> = identity.subkeys();
    let envelopes = Arc::new(litellm_app::oauth::envelope::BridgeEnvelopes::new(
        Arc::clone(&keys) as Arc<dyn litellm_ports::oauth::EnvelopeJws>,
        litellm_app::oauth::SharedKeys(subkeys),
        Arc::clone(&clock),
        Arc::clone(&oauth_cfg),
    ));
    Ok(Some(Arc::new(GatewayAdmission::new(
        PgGrants::new(pools),
        Arc::new(litellm_infra_identity::GatewayTokenVerifier::new(
            keys,
            oauth_cfg.issuer(),
        )),
        envelopes,
        clock,
        oauth_cfg,
    ))))
}

/// Admits the gateway's own access tokens at the management API (design §8.21.8): the CLI login
/// grants carry `admin:read` and `admin:write`. Runs on every role, because the management API is
/// served by the admin role, and attaches the same admission the MCP routes use to the one
/// authenticator. Without an authorization server (no external base or no signing keys) nothing
/// is attached and such a token is not recognized.
pub(crate) async fn attach_admin_tokens(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    resolver: &Arc<Resolver>,
    identity: &Identity,
) -> Result<(), StartupError> {
    if let Some(admission) = gateway_admission(cfg, pools, resolver, identity).await?
        && !identity.api.inner().attach_admin_tokens(admission)
    {
        tracing::error!("admin_tokens_attached_twice");
    }
    Ok(())
}

/// What the exchange grants are assembled from.
struct ExchangeParts<'a, C, G> {
    cfg: &'a BootstrapConfig,
    pools: &'a PgPools,
    identity: &'a Identity,
    resolver: &'a Arc<Resolver>,
    registration: &'a Arc<C>,
    grants: &'a Arc<litellm_app::oauth::grants::GrantService<G>>,
    oauth_cfg: &'a Arc<litellm_app::oauth::OAuthConfig>,
}

/// The ID-JAG and token exchange grants (design §8.10.12, §8.21.11): served only for the
/// applications `oauth.idjag_apps` names, over the identity providers' JWT authentication, and
/// gated by the licence at every use. Without an application the grants answer
/// `unsupported_grant_type`.
async fn exchange_service<C, G, P>(
    parts: ExchangeParts<'_, C, G>,
    replay: P,
    clock: Arc<dyn litellm_ports::clock::Clock>,
) -> Result<Option<Arc<dyn litellm_app::oauth::exchange::IdentityExchange>>, StartupError>
where
    C: litellm_app::oauth::registration::ClientResolver + 'static,
    G: litellm_ports::oauth::GrantRepo + 'static,
    P: litellm_ports::sessions::ReplayGuard + 'static,
{
    let ExchangeParts {
        cfg,
        pools,
        identity,
        resolver,
        registration,
        grants,
        oauth_cfg,
    } = parts;
    if cfg.oauth.idjag_apps.is_empty() {
        return Ok(None);
    }
    let mut apps = Vec::with_capacity(cfg.oauth.idjag_apps.len());
    for app in &cfg.oauth.idjag_apps {
        let secret = match &app.secret_ref {
            Some(reference) => Some(resolver.resolve(reference).await.map_err(|error| {
                startup_failure("oauth_idjag_secret_unavailable")(error.to_string())
            })?),
            None => None,
        };
        apps.push(litellm_app::oauth::exchange::ExchangeApp {
            client_id: app.client_id.clone(),
            secret,
        });
    }
    let assertions = identity.assertions(PgTeams(litellm_infra_postgres::oauth::PgUserTeams::new(
        pools,
    )));
    Ok(Some(Arc::new(
        litellm_app::oauth::exchange::ExchangeService::new(
            Arc::clone(registration),
            Arc::clone(grants),
            Arc::clone(&assertions) as Arc<dyn litellm_app::oauth::exchange::AssertionVerifier>,
            assertions as Arc<dyn litellm_app::oauth::exchange::PrincipalDirectory>,
            replay,
            Arc::new(identity.gate.clone()),
            apps,
            clock,
            Arc::clone(oauth_cfg),
        ),
    )))
}

/// The runner client of `[sandbox_client]`; `None` without a configured runner.
async fn stdio_runner(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    resolver: &Arc<Resolver>,
) -> Result<Option<litellm_infra_sandbox_client::client::SandboxClient>, StartupError> {
    let Some(settings) = cfg.sandbox_client.runner() else {
        return Ok(None);
    };
    crate::p9_wiring::runner_client(
        settings,
        resolver,
        Arc::new(StoredSpecs(PgStdioSpecRepo::new(pools))),
    )
    .await
    .map(Some)
}

/// What the stdio upstreams are assembled from.
struct StdioParts<'a> {
    cfg: &'a BootstrapConfig,
    pools: &'a PgPools,
    snapshot: &'a SnapshotHandle,
    resolver: &'a Arc<Resolver>,
    credential_service: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    credentials: &'a McpCredentials,
    identity: &'a Identity,
}

/// The connector of stdio MCP servers (design §8.10.13): instances run in the sandbox runner,
/// secrets reach it in one use envelopes, and MCP runs over the runner's bridge. `None` without
/// `[sandbox_client]`: a stdio server is then unavailable and the gateway starts nothing itself.
async fn stdio_connector(
    parts: StdioParts<'_>,
) -> Result<Option<(Arc<dyn UpstreamConnector>, Arc<dyn SessionEndHook>)>, StartupError> {
    let StdioParts {
        cfg,
        pools,
        snapshot,
        resolver,
        credential_service,
        credentials,
        identity,
    } = parts;
    let Some(runner) = stdio_runner(cfg, pools, resolver).await? else {
        return Ok(None);
    };
    let ring = subkey_ring(
        &identity.subkeys(),
        SubkeyPurpose::StdioFingerprint,
        "stdio_fingerprint_key_unavailable",
    )?;
    let fingerprint_key = ring
        .first()
        .map(|key| **key)
        .ok_or_else(|| startup_failure("stdio_fingerprint_key_unavailable")(String::new()))?;
    let inputs: Arc<dyn litellm_ports::mcp::StdioInputs> = Arc::new(ServerStdioInputs::new(
        PgStdioSpecRepo::new(pools),
        PgUserVariables::new(pools, credentials.sealer.clone()),
        CredentialServerSecrets::new(
            Arc::clone(credential_service),
            Arc::clone(resolver),
            snapshot.clone(),
        ),
        snapshot.clone(),
    ));
    tracing::info!("stdio_runner_configured");
    let connector = Arc::new(StdioUpstreamConnector::new(
        Arc::new(runner),
        inputs,
        StdioConnectorConfig {
            fingerprint_key,
            request_timeout: cfg.sandbox_client.request_timeout(),
            max_pooled: cfg.sandbox_client.max_pooled(),
            idle_ttl: cfg.sandbox_client.idle_ttl(),
        },
    ));
    let session_end: Arc<dyn SessionEndHook> = connector.clone();
    Ok(Some((connector, session_end)))
}

/// The management routes and the jobs of the MCP side, built over the same upstream stack.
pub(crate) struct McpAdmin {
    pub(crate) router: Router,
    pub(crate) jobs: Vec<Box<dyn DynJob>>,
}

struct JobParts<'a> {
    cfg: &'a BootstrapConfig,
    http: &'a HttpClients,
    pools: &'a PgPools,
    snapshot: &'a SnapshotHandle,
    redis: &'a RedisClient,
    keys: &'a KeySpace,
    instance: InstanceId,
    probe: Arc<dyn ServerProbe>,
}

/// The leader-elected MCP jobs (design §8.16), registered on every role: the health check, the
/// retry of upstream OAuth metadata discovery, the cleanup of OAuth records and the refresh of
/// stored OpenAPI documents.
fn jobs(parts: JobParts<'_>) -> Vec<Box<dyn DynJob>> {
    let JobParts {
        cfg,
        http,
        pools,
        snapshot,
        redis,
        keys,
        instance,
        probe,
    } = parts;
    let servers: Arc<dyn McpServerSource> = Arc::new(SnapshotServers(snapshot.clone()));
    let discovery = MetadataDiscovery::new(
        OAuthHttp::new(
            http.clone(),
            UrlPolicy::public_only(),
            Egress::Direct,
            OAuthLimits {
                timeout: cfg.http.request_timeout(),
                connect_timeout: cfg.http.connect_timeout(),
                max_body_bytes: OAUTH_MAX_BODY_BYTES,
            },
        ),
        RedisFlowStore::new(redis.clone(), keys.clone()),
        PgUpstreamOAuthClients::new(pools),
    );
    vec![
        Box::new(McpHealthCheck {
            servers: Arc::clone(&servers),
            probe,
            store: PgMcpJobStore::new(pools),
            instance: instance.to_string(),
            period: cfg.mcp.health_check_interval,
        }),
        Box::new(McpDiscoveryRetry::new(
            servers,
            Arc::new(discovery),
            Arc::new(SystemClock),
        )),
        Box::new(OauthRecordCleanup {
            store: PgMcpJobStore::new(pools),
            clock: SystemClock,
        }),
        Box::new(OpenApiSpecRefresh {
            store: PgMcpJobStore::new(pools),
            fetcher: HttpDocumentFetcher::new(Arc::new(http.clone()), cfg.http.global_url_policy()),
            clock: SystemClock,
            max_bytes: OPENAPI_MAX_BYTES,
            period: cfg.mcp.openapi_refresh_interval,
        }),
    ]
}
