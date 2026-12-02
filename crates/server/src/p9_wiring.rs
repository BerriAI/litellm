//! Assembly of the P9 platform features (plan Task 54). A feature is wired here only together with
//! its consumer; the rest are named deferrals in the P9 ledger, never a stub that answers for them.

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::Router;
use litellm_api_http::a2a::{self, A2aApi};
use litellm_api_http::admin::{
    agents, mcp_settings, policies, prompts, sandbox, search_tools, vector_stores,
};
use litellm_api_http::inference::AgentChatEntry;
use litellm_api_http::inference::Edge;
use litellm_api_http::inference::harness::{self, HarnessApi};
use litellm_api_http::inference::traces::{self, TracesApi};
use litellm_api_http::search::{self, SearchApi};
use litellm_app::agents::{
    AgentCallParts, AgentCaller, AgentDeps, AgentService, AgentTimeouts, SnapshotAgentCredentials,
    SystemTeamSealer,
};
use litellm_app::catalog::SnapshotPrices;
use litellm_app::config::SnapshotHandle;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::search::{
    SearchAllowances, SearchCallConfig, SearchCallParts, SearchCaller, SearchToolProbe,
    SearchToolService,
};
use litellm_app::inference::{CredentialResolver, PipelineServices};
use litellm_app::platform::traces::TraceService;
use litellm_app::resources::vector_store_admin::VectorStoreAdmin;
use litellm_app::resources::vector_stores::{
    VectorStoreFilesEndpoint, VectorStoreUpstream, VectorStores, VectorStoresEndpoint,
};
use litellm_app::resources::{BindingSealer, Deleters, ManagedResourceService, ResourcesConfig};
use litellm_app::router::smart::Embedder;
use litellm_app::sandbox::{
    HarnessTurns, SandboxBilling, SessionConfig, SessionParts, SessionService,
};
use litellm_app::subcall::{EmbedReply, SubCallError, SubCallParent, SubCallRunner};
use litellm_app::{OsSecretRng, SystemClock, UlidGen};
use litellm_domain::router::Timeouts;
use litellm_domain::sandbox::wire::WireSpec;
use litellm_infra_a2a::HttpA2aClient;
use litellm_infra_http::{HttpAgentOutbound, HttpClients};
use litellm_infra_postgres::agents::{PgAgentRepo, PgSearchModels};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::harness_sessions::PgHarnessSessionRepo;
use litellm_infra_postgres::search_tools::PgSearchToolRepo;
use litellm_infra_postgres::traces::PgTraceRepo;
use litellm_infra_sandbox_client::client::{ClientConfig, SandboxClient, SpecResolver};
use litellm_ports::blob::ChunkSealer;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::passthrough::PassthroughCredentials;
use litellm_ports::sandbox::{RunnerError, SpecRef};
use litellm_ports::secrets::SecretResolver;
use litellm_util::jws::SigningKey;
use litellm_util::secret::SecretValue;
use url::Url;

use futures_util::future::BoxFuture;
use litellm_app::inference::PromptExpander;
use litellm_app::jobs::DynJob;
use litellm_app::license::RuntimeGate;
use litellm_app::mcp::settings::SettingsService;
use litellm_app::policy::admin::PolicyAdmin;
use litellm_app::prompts::sources::PromptSourceError;
use litellm_app::prompts::{
    ExternalVersions, ON_DEMAND_LIMITS, PromptService, PromptSources, PromptSyncJob,
    PromptSyncStatusService, RepoPromptExpander,
};
use litellm_app::sandbox::profiles::SandboxProfileService;
use litellm_app::secrets::CredentialService;
use litellm_domain::ids::PromptId;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::mcp_settings::PgMcpSettingsRepo;
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_infra_postgres::resources::PgResourceRepo;
use litellm_infra_postgres::sandbox_profiles::PgSandboxProfileRepo;
use litellm_infra_prompt_sources::{EngineLimits, MiniJinjaEngine, RepositorySource};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::platform::PromptVersion;
use litellm_ports::provider::ProviderRegistry;

use litellm_domain::secret_ref::SecretField;

use crate::config::{BootstrapConfig, RunnerSettings};
use crate::identity_wiring::Identity;
use crate::startup::{Exit, StartupError, fail};

/// The prompts whose text lives in an external source cannot be read until the outbound client
/// and the credential reader of the sources are wired, so a request that names one is refused.
struct ExternalSourcesNotWired;

impl ExternalVersions for ExternalSourcesNotWired {
    fn version_at<'a>(
        &'a self,
        _prompt: PromptId,
        _reference: Option<&'a str>,
    ) -> BoxFuture<'a, Result<PromptVersion, PromptSourceError>> {
        Box::pin(async { Err(PromptSourceError::Unavailable) })
    }
}

pub(crate) fn prompt_expander(
    pools: &PgPools,
    gate: Arc<dyn RuntimeGate>,
    limits: EngineLimits,
) -> Arc<dyn PromptExpander> {
    Arc::new(RepoPromptExpander::new(
        PgPromptRepo::new(pools),
        MiniJinjaEngine::new(limits),
        gate,
        Arc::new(ExternalSourcesNotWired),
    ))
}

/// The providers that serve the search protocol: the only ones a search tool may name.
pub(crate) fn search_providers(registry: &ProviderRegistry) -> BTreeSet<String> {
    registry
        .ids()
        .filter(|id| {
            registry
                .get(id)
                .is_some_and(|ports| ports.families.search.is_some())
        })
        .map(|id| id.0.clone())
        .collect()
}

/// The search data plane: `/v1/search`, `/v1/search/{name}` and `GET /v1/search/tools`, over the
/// inference authentication and the services of the model pipeline it shares admission,
/// credentials and the catalog with.
pub(crate) fn search_routes<A>(
    pools: &PgPools,
    services: &PipelineServices<A>,
    edge: &Edge,
    providers: BTreeSet<String>,
) -> Router
where
    A: ApiAuthentication + Clone + 'static,
{
    let caller = SearchCaller::new(SearchCallParts {
        tools: Arc::new(SearchToolService::new(
            PgSearchToolRepo::new(pools),
            UlidGen,
            providers,
        )),
        providers: Arc::clone(&services.providers),
        credentials: Arc::clone(&services.credentials),
        prices: Arc::new(SnapshotPrices::new(services.snapshot.clone())),
        admission: Arc::clone(&services.admission),
        snapshot: services.snapshot.clone(),
        clock: Arc::clone(&services.clock),
        tasks: services.tasks.clone(),
        cfg: SearchCallConfig::default(),
    });
    search::router(SearchApi {
        auth: Arc::new(services.auth.clone()),
        service: Arc::new(caller),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
        max_body_bytes: edge.max_body_bytes,
        tasks: services.tasks.clone(),
        shutdown: edge.shutdown.clone(),
    })
}

/// The management routes of the managed vector stores (design §8.11.7). They are part of the
/// admin side, so an instance that runs the admin role serves them whether or not it serves the
/// data plane: the stores are read from the database and deleted through the vector store use
/// cases over a resource service of their own (the deleters are the ones the data plane has).
fn vector_store_admin_routes(
    identity: &Identity,
    pools: &PgPools,
    snapshot: &SnapshotHandle,
    providers: &Arc<ProviderRegistry>,
    provider_credentials: &Arc<dyn CredentialResolver>,
    resources: VectorStoreResourceParts,
) -> Router {
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let ids: Arc<dyn IdGen> = Arc::new(UlidGen);
    let service = Arc::new(ManagedResourceService::new(
        Arc::new(PgResourceRepo::new(pools)),
        resources.sealer,
        snapshot.clone(),
        Arc::clone(&clock),
        Arc::clone(&ids),
        resources.deleters,
        resources.cfg,
    ));
    let upstream = Arc::new(VectorStoreUpstream::new(
        Arc::clone(providers),
        Arc::clone(provider_credentials),
        Timeouts::default(),
    ));
    let stores = VectorStores::new(
        Arc::clone(&service),
        Arc::new(VectorStoresEndpoint::new(Arc::clone(&upstream))),
        Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&upstream))),
        upstream,
        None,
    );
    vector_stores::router(
        identity.admin_auth(),
        Arc::new(VectorStoreAdmin::new(
            service,
            Arc::new(stores),
            Arc::new(PgAuditSink::new(pools)),
            clock,
            ids,
        )),
        identity.edge(),
    )
}

/// What the managed resource service of the vector store routes is built from.
pub(crate) struct VectorStoreResourceParts {
    pub(crate) sealer: Arc<dyn BindingSealer>,
    pub(crate) deleters: Deleters,
    pub(crate) cfg: ResourcesConfig,
}

/// The `/v1/traces*` read routes over the request log (design §8.23.13): inference-key
/// authentication like every data-plane route, the scope decided per caller by the use case.
pub(crate) fn trace_routes<A>(
    pools: &PgPools,
    services: &PipelineServices<A>,
    edge: &Edge,
    cfg: litellm_app::platform::traces::TraceConfig,
    statement_timeout: std::time::Duration,
) -> Router
where
    A: ApiAuthentication + Clone + 'static,
{
    traces::router(TracesApi {
        auth: Arc::new(services.auth.clone()),
        service: Arc::new(TraceService::new(
            PgTraceRepo::new(pools, statement_timeout),
            SystemClock,
            cfg,
        )),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
    })
}

/// What the agent-to-agent routes are assembled from.
pub(crate) struct A2aParts<'a, A: ApiAuthentication, S> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) pools: &'a PgPools,
    pub(crate) http: &'a HttpClients,
    pub(crate) services: &'a PipelineServices<A>,
    pub(crate) edge: &'a Edge,
    pub(crate) sealer: Arc<S>,
    pub(crate) credentials: Arc<dyn PassthroughCredentials>,
}

/// The A2A data plane: the card of a registered agent and the JSON-RPC forward to it, for the
/// agents the caller may reach. The cards name `server.public_base_url`, so without it the routes
/// are not mounted (a card with a guessed address would send clients to the wrong place).
pub(crate) fn a2a_routes<A, S>(
    parts: A2aParts<'_, A, S>,
) -> Option<(Router, Arc<dyn AgentChatEntry>)>
where
    A: ApiAuthentication + Clone + 'static,
    S: ChunkSealer + 'static,
{
    let A2aParts {
        cfg,
        pools,
        http,
        services,
        edge,
        sealer,
        credentials,
    } = parts;
    let Some(public_base_url) = cfg.server.public_base_url() else {
        tracing::warn!(
            event = "a2a_routes_not_mounted",
            "server.public_base_url is unset, so agent cards have no address to name"
        );
        return None;
    };
    let client = Arc::new(HttpA2aClient::new(
        Arc::new(http.clone()),
        cfg.http.private_networks(),
        cfg.a2a.limits(),
    ));
    let caller = AgentCaller::new(AgentCallParts {
        repo: Arc::new(PgAgentRepo::new(
            pools,
            SystemTeamSealer::new(sealer, services.snapshot.clone()),
        )),
        bridges: litellm_infra_a2a::all_bridges(&client),
        client,
        credentials,
        admission: Arc::clone(&services.admission),
        snapshot: services.snapshot.clone(),
        tasks: services.tasks.clone(),
        cfg: cfg.a2a.call_config(),
    });
    let caller = Arc::new(caller);
    let router = a2a::router(A2aApi {
        auth: Arc::new(services.auth.clone()),
        service: Arc::clone(&caller),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
        public_base_url: public_base_url.clone(),
        max_body_bytes: edge.max_body_bytes,
        sse_keepalive: Some(cfg.a2a.sse_keepalive),
        tasks: services.tasks.clone(),
        shutdown: edge.shutdown.clone(),
        request_log: edge.request_log.clone(),
    });
    Some((router, caller))
}

/// What the P9 management routes are assembled from.
pub(crate) struct AdminParts<'a> {
    pub(crate) identity: &'a Identity,
    pub(crate) pools: &'a PgPools,
    pub(crate) credentials: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) resolver: &'a Arc<Resolver>,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) prompt_limits: EngineLimits,
    pub(crate) search_providers: BTreeSet<String>,
    pub(crate) providers: Arc<ProviderRegistry>,
    pub(crate) provider_credentials: Arc<dyn CredentialResolver>,
    pub(crate) vector_store_resources: VectorStoreResourceParts,
}

/// The P9 management routes, behind the authentication of the identity side. A search tool may
/// only name a provider in `search_providers`.
pub(crate) fn admin_routes(parts: AdminParts<'_>) -> Router {
    let AdminParts {
        identity,
        pools,
        credentials,
        resolver,
        snapshot,
        prompt_limits,
        search_providers,
        providers,
        provider_credentials,
        vector_store_resources,
    } = parts;
    let tools = Arc::new(SearchToolService::new(
        PgSearchToolRepo::new(pools),
        UlidGen,
        search_providers,
    ));
    let vector_store_routes = vector_store_admin_routes(
        identity,
        pools,
        snapshot,
        &providers,
        &provider_credentials,
        vector_store_resources,
    );
    let search = search_tools::router(identity.admin_auth(), Arc::clone(&tools), identity.edge());
    let probe_routes = search_tools::probe_router(
        identity.admin_auth(),
        Arc::new(SearchToolProbe::new(
            tools,
            providers,
            provider_credentials,
            Arc::new(SnapshotPrices::new(snapshot.clone())),
            snapshot.clone(),
            Arc::new(SystemClock),
        )),
        identity.edge(),
    );
    let allowance_routes = search_tools::allowances_router(
        identity.admin_auth(),
        Arc::new(SearchAllowances::new(PgSearchToolRepo::new(pools), UlidGen)),
        identity.edge(),
    );
    let prompt_service = Arc::new(PromptService::new(
        PgPromptRepo::new(pools),
        MiniJinjaEngine::new(prompt_limits),
        SnapshotAgentCredentials::new(
            Arc::clone(credentials),
            Arc::clone(resolver),
            snapshot.clone(),
        ),
        UlidGen,
    ));
    let prompt_routes = prompts::router(
        identity.admin_auth(),
        Arc::clone(&prompt_service),
        identity.edge(),
    );
    let prompt_sync_routes = prompts::sync_router(
        identity.admin_auth(),
        Arc::new(PromptSyncStatusService::new(
            prompt_service,
            PgPromptRepo::new(pools),
        )),
        identity.edge(),
    );
    let sandbox_routes = sandbox::router(
        identity.admin_auth(),
        Arc::new(SandboxProfileService::new(
            PgSandboxProfileRepo::new(pools),
            UlidGen,
        )),
        identity.edge(),
    );
    let policy_routes = policies::router(
        identity.admin_auth(),
        Arc::new(PolicyAdmin::new(PgPolicyRepo::new(pools), UlidGen)),
        identity.edge(),
    );
    let mcp_settings_routes = mcp_settings::router(
        identity.admin_auth(),
        Arc::new(SettingsService::new(PgMcpSettingsRepo::new(pools), UlidGen)),
        identity.edge(),
    );
    search
        .merge(probe_routes)
        .merge(allowance_routes)
        .merge(prompt_routes)
        .merge(prompt_sync_routes)
        .merge(vector_store_routes)
        .merge(sandbox_routes)
        .merge(policy_routes)
        .merge(mcp_settings_routes)
}

/// What the external prompt sync job is assembled from.
pub(crate) struct PromptSyncParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) pools: &'a PgPools,
    pub(crate) http: &'a HttpClients,
    pub(crate) credentials: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) resolver: &'a Arc<Resolver>,
    pub(crate) snapshot: &'a SnapshotHandle,
}

/// The leader job that reads the tracked refs of the external-source prompts every
/// `prompts.sync_interval` (design §8.23.1). A source is reached through the outbound client that
/// sends to a private network only where `[http] private_networks` allows it, with the credential
/// of the prompt's own owner.
pub(crate) fn prompt_sync_job(parts: PromptSyncParts<'_>) -> Box<dyn DynJob> {
    let PromptSyncParts {
        cfg,
        pools,
        http,
        credentials,
        resolver,
        snapshot,
    } = parts;
    let sources = PromptSources::new(
        PgPromptRepo::new(pools),
        RepositorySource::new(HttpAgentOutbound::new(
            Arc::new(http.clone()),
            cfg.http.private_networks(),
        )),
        SnapshotAgentCredentials::new(
            Arc::clone(credentials),
            Arc::clone(resolver),
            snapshot.clone(),
        ),
        MiniJinjaEngine::new(cfg.prompts.engine_limits()),
        UlidGen,
        ON_DEMAND_LIMITS,
    );
    Box::new(PromptSyncJob::new(
        sources,
        PgPromptRepo::new(pools),
        SystemClock,
        cfg.prompts.sync_interval,
    ))
}

/// The harness session service over PostgreSQL, the sandbox runner and the sandbox billing.
pub(crate) type PgSessionService = SessionService<
    PgHarnessSessionRepo,
    PgSandboxProfileRepo,
    SandboxClient,
    UlidGen,
    SystemClock,
    OsSecretRng,
    SandboxBilling<PgBillingRepo, SystemClock>,
>;

const HARNESS_STEP: &str = "harness_runner";

/// The gateway serves no stdio specs to the runner client: the harness needs none.
struct NoStdioSpecs;

impl SpecResolver for NoStdioSpecs {
    fn resolve(&self, _spec: SpecRef) -> BoxFuture<'_, Result<WireSpec, RunnerError>> {
        Box::pin(async { Err(RunnerError::Rejected("no_stdio_specs".to_owned())) })
    }
}

/// The address the session CLIs call back: the runner appends `/v1` to it, so the requests land
/// on the `/harness/v1` routes.
fn callback_base(public_base_url: &Url) -> Result<Url, StartupError> {
    let mut base = public_base_url.clone();
    base.path_segments_mut()
        .map_err(|()| "the public base url cannot hold a path")
        .map_err(fail(HARNESS_STEP, Exit::Config, "callback_base_invalid"))?
        .pop_if_empty()
        .push("harness");
    Ok(base)
}

async fn secret_of(field: &SecretField, resolver: &Resolver) -> Result<SecretValue, StartupError> {
    match field {
        SecretField::Inline(value) => Ok(value.clone()),
        SecretField::Reference(reference) => resolver.resolve(reference).await.map_err(fail(
            HARNESS_STEP,
            Exit::Dependency,
            "secret_resolve_failed",
        )),
    }
}

fn unreadable(error: std::io::Error) -> StartupError {
    fail(HARNESS_STEP, Exit::Config, "runner_file_unreadable")(error)
}

/// The runner client of the connection `settings` describe; `specs` resolves the stdio spec a
/// request names (the harness needs none).
pub(crate) async fn runner_client(
    settings: RunnerSettings<'_>,
    resolver: &Resolver,
    specs: Arc<dyn SpecResolver>,
) -> Result<SandboxClient, StartupError> {
    let runner_ca_pem = tokio::fs::read(settings.ca_file)
        .await
        .map_err(unreadable)?;
    let identity_cert_pem = tokio::fs::read(settings.cert_file)
        .await
        .map_err(unreadable)?;
    let envelope_public_key_pem = tokio::fs::read_to_string(settings.envelope_public_key_file)
        .await
        .map_err(unreadable)?;
    let signing_pem = secret_of(settings.signing_key, resolver).await?;
    let signing_key = SigningKey::from_pem(signing_pem.expose())
        .ok_or("harness.signing_key is not a PEM private key")
        .map_err(fail(HARNESS_STEP, Exit::Config, "signing_key_invalid"))?;
    SandboxClient::new(
        ClientConfig {
            base_url: settings.url.clone(),
            runner_ca_pem,
            identity_cert_pem,
            identity_key_pem: secret_of(settings.client_key, resolver).await?,
            signing_key,
            kid: settings.signing_key_id.map(str::to_owned),
            envelope_public_key_pem,
            timeout: settings.request_timeout,
        },
        specs,
    )
    .map_err(fail(HARNESS_STEP, Exit::Config, "runner_client_invalid"))
}

/// What the harness session service is assembled from.
pub(crate) struct HarnessParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) pools: &'a PgPools,
    pub(crate) billing: &'a PgBillingRepo,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) resolver: &'a Resolver,
}

/// The harness session service, or `None` without a configured runner. The API and the reaper
/// share it.
pub(crate) async fn harness_service(
    parts: HarnessParts<'_>,
) -> Result<Option<Arc<PgSessionService>>, StartupError> {
    let HarnessParts {
        cfg,
        pools,
        billing,
        snapshot,
        resolver,
    } = parts;
    let Some(settings) = cfg.harness.runner() else {
        return Ok(None);
    };
    let public = cfg
        .server
        .public_base_url()
        .ok_or("server.public_base_url is unset")
        .map_err(fail(HARNESS_STEP, Exit::Config, "public_base_url_missing"))?;
    let defaults = SessionConfig::new(callback_base(public)?);
    let session_cfg = SessionConfig {
        heartbeat_timeout: cfg
            .harness
            .heartbeat_timeout()
            .unwrap_or(defaults.heartbeat_timeout),
        max_ttl: cfg.harness.session_ttl().unwrap_or(defaults.max_ttl),
        ..defaults
    };
    tracing::info!(
        event = "harness_runner_configured",
        callback_base = %session_cfg.callback_base_url,
    );
    let runner = runner_client(settings, resolver, Arc::new(NoStdioSpecs)).await?;
    let service = SessionService::new(
        SessionParts {
            sessions: PgHarnessSessionRepo::new(pools),
            profiles: PgSandboxProfileRepo::new(pools),
            runner,
            ids: UlidGen,
            clock: SystemClock,
            rng: OsSecretRng,
            billing: SandboxBilling::new(
                billing.clone(),
                Arc::new(SnapshotPrices::new(snapshot.clone())),
                Arc::new(snapshot.clone()),
                SystemClock,
            ),
        },
        session_cfg,
    );
    Ok(Some(Arc::new(service)))
}

/// The harness session API over `service`, behind the inference authentication.
pub(crate) fn harness_routes<A>(
    service: Arc<PgSessionService>,
    services: &PipelineServices<A>,
    edge: &Edge,
) -> Router
where
    A: ApiAuthentication + Clone + 'static,
{
    harness::router(HarnessApi {
        auth: Arc::new(services.auth.clone()),
        service: Arc::new(HarnessTurns::new(service, services.tasks.clone())),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
        max_body_bytes: edge.max_body_bytes,
        tasks: services.tasks.clone(),
    })
}

/// The embedder of an instance without a data plane: the agent search by meaning needs the
/// inference pipeline to embed with, which only an instance that serves it has, so it is refused
/// here and the other agent routes work.
struct NoPipelineEmbedder;

impl Embedder for NoPipelineEmbedder {
    fn embed<'a>(
        &'a self,
        _parent: &'a SubCallParent,
        _model: &'a str,
        _texts: Vec<String>,
        _timeout: std::time::Duration,
    ) -> BoxFuture<'a, Result<EmbedReply, SubCallError>> {
        Box::pin(async { Err(SubCallError::Internal("no_data_plane")) })
    }
}

/// What the agent management routes are assembled from.
pub(crate) struct AgentsAdminParts<'a, S> {
    pub(crate) pools: &'a PgPools,
    pub(crate) http: &'a HttpClients,
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) identity: &'a Identity,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) sealer: Arc<S>,
    pub(crate) credentials: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) resolver: &'a Arc<Resolver>,
}

/// The agent management routes (`/admin/v1/agents`), behind the authentication of the identity
/// side. The outbound calls reach a private network only where `[http] private_networks` says so,
/// an organization's agent credentials are opened for that organization alone, and the search by
/// meaning embeds through `embedder`.
fn agents_admin_routes<S, E>(parts: AgentsAdminParts<'_, S>, embedder: E) -> Router
where
    S: ChunkSealer + 'static,
    E: Embedder + 'static,
{
    let AgentsAdminParts {
        pools,
        http,
        cfg,
        identity,
        snapshot,
        sealer,
        credentials,
        resolver,
    } = parts;
    let service = AgentService::new(
        AgentDeps {
            repo: PgAgentRepo::new(pools, SystemTeamSealer::new(sealer, snapshot.clone())),
            outbound: HttpAgentOutbound::new(Arc::new(http.clone()), cfg.http.private_networks()),
            credentials: SnapshotAgentCredentials::new(
                Arc::clone(credentials),
                Arc::clone(resolver),
                snapshot.clone(),
            ),
            embedder,
            models: PgSearchModels::new(pools),
            ids: UlidGen,
        },
        snapshot.clone(),
        AgentTimeouts::default(),
    );
    agents::router(identity.admin_auth(), Arc::new(service), identity.edge())
}

/// The agent management routes of an instance that serves the data plane: the search by meaning
/// embeds through the inference pipeline of the instance.
pub(crate) fn agents_admin_with_pipeline<A, S>(
    parts: AgentsAdminParts<'_, S>,
    services: Arc<PipelineServices<A>>,
) -> Router
where
    A: ApiAuthentication + 'static,
    S: ChunkSealer + 'static,
{
    agents_admin_routes(parts, SubCallRunner::new(services))
}

/// The agent management routes of an instance without a data plane.
pub(crate) fn agents_admin_without_pipeline<S: ChunkSealer + 'static>(
    parts: AgentsAdminParts<'_, S>,
) -> Router {
    agents_admin_routes(parts, NoPipelineEmbedder)
}
