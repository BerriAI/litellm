//! Assembly of the P9 platform features (plan Task 54). A feature is wired here only together with
//! its consumer; the rest are named deferrals in the P9 ledger, never a stub that answers for them.

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::Router;
use litellm_api_http::a2a::{self, A2aApi};
use litellm_api_http::admin::{mcp_settings, policies, prompts, sandbox, search_tools};
use litellm_api_http::inference::Edge;
use litellm_api_http::search::{self, SearchApi};
use litellm_app::agents::{
    AgentCallParts, AgentCaller, SnapshotAgentCredentials, SystemTeamSealer,
};
use litellm_app::catalog::SnapshotPrices;
use litellm_app::config::SnapshotHandle;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::search::{
    SearchAllowances, SearchCallConfig, SearchCallParts, SearchCaller, SearchToolProbe,
    SearchToolService,
};
use litellm_app::inference::{CredentialResolver, PipelineServices};
use litellm_app::{SystemClock, UlidGen};
use litellm_infra_a2a::HttpA2aClient;
use litellm_infra_http::HttpClients;
use litellm_infra_postgres::agents::PgAgentRepo;
use litellm_infra_postgres::search_tools::PgSearchToolRepo;
use litellm_ports::blob::ChunkSealer;
use litellm_ports::passthrough::PassthroughCredentials;

use futures_util::future::BoxFuture;
use litellm_app::inference::PromptExpander;
use litellm_app::license::RuntimeGate;
use litellm_app::mcp::settings::SettingsService;
use litellm_app::policy::admin::PolicyAdmin;
use litellm_app::prompts::sources::PromptSourceError;
use litellm_app::prompts::{ExternalVersions, PromptService, RepoPromptExpander};
use litellm_app::sandbox::profiles::SandboxProfileService;
use litellm_app::secrets::CredentialService;
use litellm_domain::ids::PromptId;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::mcp_settings::PgMcpSettingsRepo;
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_infra_postgres::sandbox_profiles::PgSandboxProfileRepo;
use litellm_infra_prompt_sources::{EngineLimits, MiniJinjaEngine};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::platform::PromptVersion;
use litellm_ports::provider::ProviderRegistry;

use crate::config::BootstrapConfig;
use crate::identity_wiring::Identity;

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
pub(crate) fn a2a_routes<A, S>(parts: A2aParts<'_, A, S>) -> Option<Router>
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
    let caller = AgentCaller::new(AgentCallParts {
        repo: Arc::new(PgAgentRepo::new(
            pools,
            SystemTeamSealer::new(sealer, services.snapshot.clone()),
        )),
        client: Arc::new(HttpA2aClient::new(
            Arc::new(http.clone()),
            cfg.http.private_networks(),
            cfg.a2a.limits(),
        )),
        credentials,
        admission: Arc::clone(&services.admission),
        snapshot: services.snapshot.clone(),
        tasks: services.tasks.clone(),
        cfg: cfg.a2a.call_config(),
    });
    Some(a2a::router(A2aApi {
        auth: Arc::new(services.auth.clone()),
        service: Arc::new(caller),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
        public_base_url: public_base_url.clone(),
        max_body_bytes: edge.max_body_bytes,
        sse_keepalive: Some(cfg.a2a.sse_keepalive),
        tasks: services.tasks.clone(),
        shutdown: edge.shutdown.clone(),
    }))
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
    } = parts;
    let tools = Arc::new(SearchToolService::new(
        PgSearchToolRepo::new(pools),
        UlidGen,
        search_providers,
    ));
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
    let prompt_routes = prompts::router(
        identity.admin_auth(),
        Arc::new(PromptService::new(
            PgPromptRepo::new(pools),
            MiniJinjaEngine::new(prompt_limits),
            SnapshotAgentCredentials::new(
                Arc::clone(credentials),
                Arc::clone(resolver),
                snapshot.clone(),
            ),
            UlidGen,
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
        .merge(sandbox_routes)
        .merge(policy_routes)
        .merge(mcp_settings_routes)
}
