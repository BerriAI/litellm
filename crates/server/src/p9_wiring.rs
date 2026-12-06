//! Assembly of the P9 platform features (plan Task 54). A feature is wired here only together with
//! its consumer; the rest are named deferrals in the P9 ledger, never a stub that answers for them.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::ops_wiring::{PgTeamSealer, SharedSealer};
use axum::Router;
use litellm_api_http::a2a::{self, A2aApi};
use litellm_api_http::admin::{
    agent_identity, agents, beta_headers, claude_code_plugins, compliance as admin_compliance,
    mcp_settings, memories, policies, policy_templates, prompts, provider_budgets, router_insight,
    router_profiles, sandbox, search_tools, shadow_evals, skills, subscription_accounts,
    vector_stores, workflows as admin_workflows,
};
use litellm_api_http::claude_code::{self, MarketplaceApi};
use litellm_api_http::claude_code_gateway::{self, TelemetryApi};
use litellm_api_http::inference::Edge;
use litellm_api_http::inference::compliance::{self, ComplianceApi};
use litellm_api_http::inference::harness::{self, HarnessApi};
use litellm_api_http::inference::traces::{self, TracesApi};
use litellm_api_http::inference::{AgentChatEntry, PipelineAgentModels};
use litellm_api_http::mcp::public::{IpLimiter, PublicRateLimit};
use litellm_api_http::memory::{self as memory_api, MemoryApi};
use litellm_api_http::search::{self, SearchApi};
use litellm_api_http::skill_hub;
use litellm_api_http::skills_local::{self, PublicSkillsApi};
use litellm_api_http::workflows::{self, WorkflowsApi};
use litellm_app::admin::provider_budgets::ProviderBudgetService;
use litellm_app::admin::spend::SpendAdmin;
use litellm_app::agents::identity::AgentIdentityAdmin;
use litellm_app::agents::{
    AgentCallParts, AgentCaller, AgentDeps, AgentService, AgentTimeouts, SnapshotAgentCredentials,
    SnapshotAgentGuardrails, SystemTeamSealer,
};
use litellm_app::catalog::SnapshotPrices;
use litellm_app::config::SnapshotHandle;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::search::{
    SearchAllowances, SearchCallConfig, SearchCallParts, SearchCaller, SearchToolProbe,
    SearchToolService,
};
use litellm_app::inference::{CredentialResolver, PipelineServices};
use litellm_app::platform::beta_headers::{BetaHeaderAdmin, BetaHeaderLimits};
use litellm_app::platform::claude_code_marketplace::PluginAdmin;
use litellm_app::platform::claude_code_marketplace::{HubSettingsSwitch, Marketplace, SkillHub};
use litellm_app::platform::compliance::ComplianceAdmin;
use litellm_app::platform::memory::MemoryAdmin;
use litellm_app::platform::memory::MemoryService;
use litellm_app::platform::skills::SkillAdmin;
use litellm_app::platform::skills::{SkillDeps, SkillEdge, SkillService, SkillsThrottle};
use litellm_app::platform::subscription_accounts::SubscriptionAccountAdmin;
use litellm_app::platform::traces::TraceService;
use litellm_app::platform::workflows::WorkflowService;
use litellm_app::resources::vector_store_admin::VectorStoreAdmin;
use litellm_app::resources::vector_stores::{
    VectorStoreFilesEndpoint, VectorStoreUpstream, VectorStores, VectorStoresEndpoint,
};
use litellm_app::resources::{BindingSealer, Deleters, ManagedResourceService, ResourcesConfig};
use litellm_app::router::smart::Embedder;
use litellm_app::router::smart::adaptive::AdaptiveAccumulator;
use litellm_app::router::smart::admin::{RouterProfileAdmin, RouterRoutingTest};
use litellm_app::router::smart::insight::RouterProfileInsight;
use litellm_app::router::smart::shadow_evals::ShadowEvalAdmin;
use litellm_app::sandbox::session::DEFAULT_SESSION_TTL;
use litellm_app::sandbox::{
    HarnessTurns, SandboxBilling, SessionConfig, SessionParts, SessionService,
};
use litellm_app::subcall::{EmbedReply, SubCallError, SubCallParent, SubCallRunner};
use litellm_app::{OsSecretRng, SystemClock, UlidGen};
use litellm_domain::router::Timeouts;
use litellm_domain::sandbox::wire::WireSpec;
use litellm_infra_a2a::HttpA2aClient;
use litellm_infra_catalog::remote::RemoteCatalogSource;
use litellm_infra_documents::ZipInspector;
use litellm_infra_http::{HttpAgentOutbound, HttpClients};
use litellm_infra_postgres::adaptive::PgAdaptiveStore;
use litellm_infra_postgres::admin_router_profiles::PgRouterProfileAdminRepo;
use litellm_infra_postgres::agent_identities::PgAgentIdentityRepo;
use litellm_infra_postgres::agents::{PgAgentGrants, PgAgentRepo, PgSearchModels};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::beta_headers::PgBetaHeaderRepo;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::blobs::PgBlobStore;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::claude_code_plugins::PgClaudeCodePluginRepo;
use litellm_infra_postgres::compliance::PgComplianceRepo;
use litellm_infra_postgres::harness_sessions::PgHarnessSessionRepo;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::memories::PgMemoryRepo;
use litellm_infra_postgres::provider_budgets::PgProviderBudgetRepo;
use litellm_infra_postgres::search_tools::PgSearchToolRepo;
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_infra_postgres::shadow_evals::PgShadowEvalAdminRepo;
use litellm_infra_postgres::skills::PgSkillRepo;
use litellm_infra_postgres::smart_insight::PgSmartInsightRepo;
use litellm_infra_postgres::spend_admin::PgSpendReadRepo;
use litellm_infra_postgres::subscription_accounts::PgSubscriptionAdminRepo;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_postgres::traces::PgTraceRepo;
use litellm_infra_postgres::workflows::PgWorkflowRepo;
use litellm_infra_redis::RedisLimiter;
use litellm_infra_sandbox_client::client::{ClientConfig, SandboxClient, SpecResolver};
use litellm_ports::blob::ChunkSealer;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::passthrough::PassthroughCredentials;
use litellm_ports::sandbox::{RunnerError, SpecRef};
use litellm_ports::secrets::SecretResolver;
use litellm_util::jws::SigningKey;
use litellm_util::secret::SecretValue;
use std::time::Duration;
use url::Url;

use futures_util::future::BoxFuture;
use litellm_app::guardrails::runner::GuardrailRunner;
use litellm_app::inference::PromptExpander;
use litellm_app::jobs::DynJob;
use litellm_app::license::RuntimeGate;
use litellm_app::mcp::settings::SettingsService;
use litellm_app::policy::admin::{PolicyAdmin, PolicyBindings};
use litellm_app::policy::preview::{self as policy_preview, SnapshotPipelineDryRun};
use litellm_app::policy::templates::{
    AssistFailure, AssistModel, AssistReply, AssistRequest, ContentFilterTester,
    OutboundTemplateSource, PolicyTemplates, RemoteMode, SubCallAssist,
};
use litellm_app::prompts::{
    ON_DEMAND_LIMITS, PromptService, PromptSources, PromptSyncJob, PromptSyncStatusService,
    RepoPromptExpander,
};
use litellm_app::sandbox::profiles::SandboxProfileService;
use litellm_app::secrets::CredentialService;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::mcp_settings::PgMcpSettingsRepo;
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_infra_postgres::resources::PgResourceRepo;
use litellm_infra_postgres::sandbox_profiles::PgSandboxProfileRepo;
use litellm_infra_prompt_sources::{EngineLimits, MiniJinjaEngine, RepositorySource};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::provider::ProviderRegistry;

use litellm_domain::secret_ref::SecretField;

use crate::config::{BootstrapConfig, RunnerSettings};
use crate::identity_wiring::Identity;
use crate::startup::{Exit, StartupError, Tasks, fail};

/// What the prompt expander is assembled from.
pub(crate) struct PromptExpanderParts<'a> {
    pub(crate) pools: &'a PgPools,
    pub(crate) http: &'a HttpClients,
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) gate: Arc<dyn RuntimeGate>,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) credentials: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) resolver: &'a Arc<Resolver>,
}

/// The prompt expander. A prompt whose text lives in an external repository is read on demand
/// through the agent outbound client (every address passes the URL policy, redirects are not
/// followed) with the token of its own owner's credential, and a source that cannot be read is
/// refused, never answered from a guess.
///
/// Merge note: this build wires only the on-demand read. `PromptSources::new` still takes the
/// limits of the periodic sync, which no job runs here, so they are given `ON_DEMAND_LIMITS` (the
/// only limits this path uses). `feature/vector-prompts` wires the prompt sync job and
/// `[prompts] sync_interval`; at the merge its sync limits replace that argument and the expander
/// keeps `ON_DEMAND_LIMITS` for the on-demand path alone.
pub(crate) fn prompt_expander(parts: PromptExpanderParts<'_>) -> Arc<dyn PromptExpander> {
    let PromptExpanderParts {
        pools,
        http,
        cfg,
        gate,
        snapshot,
        credentials,
        resolver,
    } = parts;
    let limits = cfg.prompts.engine_limits();
    let external = PromptSources::new(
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
        MiniJinjaEngine::new(limits),
        UlidGen,
        ON_DEMAND_LIMITS,
    );
    Arc::new(RepoPromptExpander::new(
        PgPromptRepo::new(pools),
        MiniJinjaEngine::new(limits),
        gate,
        Arc::new(external),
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
    retry: litellm_domain::router::retry::RetryPolicy,
    max_fallbacks: usize,
) -> Router
where
    A: ApiAuthentication + Clone + 'static,
{
    let caller = SearchCaller::new(SearchCallParts {
        tools: Arc::new(
            SearchToolService::new(PgSearchToolRepo::new(pools), UlidGen, providers)
                .with_max_fallbacks(max_fallbacks),
        ),
        providers: Arc::clone(&services.providers),
        credentials: Arc::clone(&services.credentials),
        prices: Arc::new(SnapshotPrices::new(services.snapshot.clone())),
        admission: Arc::clone(&services.admission),
        snapshot: services.snapshot.clone(),
        clock: Arc::clone(&services.clock),
        tasks: services.tasks.clone(),
        cfg: SearchCallConfig::default(),
        retry,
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

/// The `/v1/workflows/runs*` routes (design §8.23.14): inference-key authentication like every
/// data-plane route, the read and write rules decided per caller by the use case.
pub(crate) fn workflow_routes<A>(
    pools: &PgPools,
    services: &PipelineServices<A>,
    edge: &Edge,
) -> Router
where
    A: ApiAuthentication + Clone + 'static,
{
    workflows::router(WorkflowsApi {
        auth: Arc::new(services.auth.clone()),
        service: Arc::new(WorkflowService::new(PgWorkflowRepo::new(pools), UlidGen)),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
    })
}

/// The stateless `POST /compliance/eu-ai-act` and `/compliance/gdpr` checks (design §8.23.22).
pub(crate) fn compliance_routes<A>(services: &PipelineServices<A>, edge: &Edge) -> Router
where
    A: ApiAuthentication + Clone + 'static,
{
    compliance::router(ComplianceApi {
        auth: Arc::new(services.auth.clone()),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
    })
}

/// `POST /v1/traces` and `POST /v1/logs` (410) and the Claude Code gateway telemetry sinks, which
/// authenticate like every data-plane route and discard what they read (design §8.23.12).
pub(crate) fn telemetry_routes<A>(
    services: &PipelineServices<A>,
    edge: &Edge,
    max_body_bytes: usize,
) -> Router
where
    A: ApiAuthentication + Clone + 'static,
{
    claude_code_gateway::telemetry_router(TelemetryApi {
        auth: Arc::new(services.auth.clone()),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
        max_body_bytes,
    })
}

/// What the agent-to-agent routes are assembled from.
pub(crate) struct A2aParts<'a, A: ApiAuthentication, S> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) pools: &'a PgPools,
    pub(crate) http: &'a HttpClients,
    pub(crate) services: &'a Arc<PipelineServices<A>>,
    pub(crate) edge: &'a Edge,
    pub(crate) sealer: Arc<S>,
    pub(crate) credentials: Arc<dyn PassthroughCredentials>,
    pub(crate) runner: Arc<GuardrailRunner>,
    pub(crate) guardrail_timeout: std::time::Duration,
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
        runner,
        guardrail_timeout,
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
        grants: Arc::new(PgAgentGrants::new(pools)),
        guardrails: Arc::new(SnapshotAgentGuardrails::new(
            services.snapshot.clone(),
            runner,
            guardrail_timeout,
        )),
        admission: Arc::clone(&services.admission),
        snapshot: services.snapshot.clone(),
        tasks: services.tasks.clone(),
        cfg: cfg.a2a.call_config(),
        models: Some(Arc::new(PipelineAgentModels::new(
            Arc::clone(services),
            edge.tool_loop.clone(),
        ))),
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
    /// The most fallbacks a search tool may list (`[search] max_fallbacks`).
    pub(crate) search_max_fallbacks: usize,
    pub(crate) providers: Arc<ProviderRegistry>,
    pub(crate) provider_credentials: Arc<dyn CredentialResolver>,
    pub(crate) team_sealer: Arc<PgTeamSealer>,
    pub(crate) vector_store_resources: VectorStoreResourceParts,
    pub(crate) beta_headers: BetaHeadersParts,
    /// The adaptive router updates of this instance, shown by the state route and flushed by the
    /// loop that startup spawns.
    pub(crate) adaptive: Arc<AdaptiveAccumulator>,
    /// Where a routing test takes its seat: the caller acting in a named team.
    pub(crate) seats: Arc<crate::startup::PgAuthenticator>,
    /// The routing of the data plane of this instance; a test of an instance without one is
    /// refused as unavailable.
    pub(crate) smart: Arc<dyn litellm_app::router::smart::hook::SmartRouting>,
    /// How long a routing test lets the router (its classifier calls included) take.
    pub(crate) test_routing_timeout: Duration,
    /// The longest a harness session lives; no sandbox profile may promise longer.
    pub(crate) harness_session_ttl: Duration,
}

/// What the beta header catalog management routes need besides the pools.
pub(crate) struct BetaHeadersParts {
    pub(crate) source: Option<RemoteCatalogSource>,
    pub(crate) limits: BetaHeaderLimits,
}

/// The management routes of the memories, the hosted skills and the Claude Code plugins
/// (`/admin/v1/memories`, `/admin/v1/skills`, `/admin/v1/claude-code-plugins`). A memory value is
/// opened with the team data key recorded on its row; deleting a skill removes its sealed archive.
fn platform_resource_routes(
    identity: &Identity,
    pools: &PgPools,
    team_sealer: &Arc<PgTeamSealer>,
) -> Router {
    let memories = memories::router(
        identity.admin_auth(),
        Arc::new(MemoryAdmin::new(
            PgMemoryRepo::new(pools),
            SharedSealer(Arc::clone(team_sealer)),
            UlidGen,
        )),
        identity.edge(),
    );
    let skills = skills::router(
        identity.admin_auth(),
        Arc::new(SkillAdmin::new(
            PgSkillRepo::new(pools),
            PgBlobStore::new(pools, SharedSealer(Arc::clone(team_sealer))),
            UlidGen,
        )),
        identity.edge(),
    );
    let plugins = claude_code_plugins::router(
        identity.admin_auth(),
        Arc::new(PluginAdmin::new(
            PgClaudeCodePluginRepo::new(pools),
            UlidGen,
        )),
        identity.edge(),
    );
    memories.merge(skills).merge(plugins)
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
        search_max_fallbacks,
        providers,
        provider_credentials,
        team_sealer,
        vector_store_resources,
        beta_headers,
        adaptive,
        seats,
        smart,
        test_routing_timeout,
        harness_session_ttl,
    } = parts;
    let resource_routes = platform_resource_routes(identity, pools, &team_sealer);
    let tools = Arc::new(
        SearchToolService::new(PgSearchToolRepo::new(pools), UlidGen, search_providers)
            .with_max_fallbacks(search_max_fallbacks),
    );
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
            harness_session_ttl,
        )),
        identity.edge(),
    );
    let policy_routes = policies::router(
        identity.admin_auth(),
        Arc::new(PolicyAdmin::new(PgPolicyRepo::new(pools), UlidGen)),
        identity.edge(),
    );
    let provider_budget_routes = provider_budgets::router(
        identity.admin_auth(),
        Arc::new(ProviderBudgetService::new(
            PgProviderBudgetRepo::new(pools),
            UlidGen,
        )),
        identity.edge(),
    );
    let binding_routes = policies::bindings_router(
        identity.admin_auth(),
        Arc::new(PolicyBindings::new(
            PgPolicyRepo::new(pools),
            identity.gate.clone(),
            UlidGen,
        )),
        identity.edge(),
    );
    let mcp_settings_routes = mcp_settings::router(
        identity.admin_auth(),
        Arc::new(SettingsService::new(PgMcpSettingsRepo::new(pools), UlidGen)),
        identity.edge(),
    );
    let workflow_routes = admin_workflows::router(
        identity.admin_auth(),
        Arc::new(WorkflowService::new(PgWorkflowRepo::new(pools), UlidGen)),
        identity.edge(),
    );
    let compliance_routes = admin_compliance::router(
        identity.admin_auth(),
        Arc::new(ComplianceAdmin::new(
            SpendAdmin::new(PgSpendReadRepo::new(pools), PgTenancyRepo::new(pools)),
            PgComplianceRepo::new(pools),
        )),
        identity.edge(),
    );
    let subscription_routes = subscription_accounts::router(
        identity.admin_auth(),
        Arc::new(SubscriptionAccountAdmin::new(
            PgSubscriptionAdminRepo::new(pools),
            PgIdempotencyRepo::new(pools),
            UlidGen,
        )),
        identity.edge(),
    );
    let router_profile_routes = router_profiles::router(
        identity.admin_auth(),
        Arc::new(RouterProfileAdmin::new(
            PgRouterProfileAdminRepo::new(pools),
            PgIdempotencyRepo::new(pools),
            UlidGen,
            identity.gate.clone(),
        )),
        identity.edge(),
    );
    let router_insight_routes = router_insight::router(
        identity.admin_auth(),
        Arc::new(RouterProfileInsight::new(
            PgRouterProfileAdminRepo::new(pools),
            PgAdaptiveStore::new(pools),
            PgSmartInsightRepo::new(pools),
            adaptive,
            identity.license(),
        )),
        identity.edge(),
    );
    let routing_test_routes = router_profiles::routing_test_router(
        identity.admin_auth(),
        Arc::new(RouterRoutingTest::new(
            seats,
            PgTenancyRepo::new(pools),
            smart,
            UlidGen,
            test_routing_timeout,
        )),
        identity.edge(),
    );
    let shadow_eval_routes = shadow_evals::router(
        identity.admin_auth(),
        Arc::new(ShadowEvalAdmin::new(
            PgShadowEvalAdminRepo::new(pools),
            UlidGen,
            SystemClock,
        )),
        identity.edge(),
    );
    let identity_routes = agent_identity::router(
        identity.admin_auth(),
        Arc::new(AgentIdentityAdmin::new(
            identity.directory.clone(),
            PgAgentIdentityRepo::new(pools),
            PgAgentIdentityRepo::admin(pools),
            UlidGen,
        )),
        identity.edge(),
    );
    let beta_header_routes = beta_headers::router(
        identity.admin_auth(),
        Arc::new(BetaHeaderAdmin::new(
            PgBetaHeaderRepo::new(pools, Arc::new(UlidGen)),
            PgCatalogStore::new(pools, Arc::new(UlidGen)),
            beta_headers.source,
            beta_headers.limits,
            UlidGen,
        )),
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
        .merge(binding_routes)
        .merge(mcp_settings_routes)
        .merge(resource_routes)
        .merge(workflow_routes)
        .merge(compliance_routes)
        .merge(subscription_routes)
        .merge(router_profile_routes)
        .merge(router_insight_routes)
        .merge(routing_test_routes)
        .merge(shadow_eval_routes)
        .merge(identity_routes)
        .merge(provider_budget_routes)
        .merge(beta_header_routes)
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
        SecretField::Reference(reference) => resolver.bootstrap().resolve(reference).await.map_err(
            fail(HARNESS_STEP, Exit::Dependency, "secret_resolve_failed"),
        ),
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
/// The longest a harness session lives: `harness.session_ttl`, or the default. Sessions and
/// sandbox profile writes are held to this one value.
pub(crate) fn harness_session_ttl(cfg: &BootstrapConfig) -> Duration {
    cfg.harness.session_ttl().unwrap_or(DEFAULT_SESSION_TTL)
}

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
        max_ttl: harness_session_ttl(cfg),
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
        shutdown: edge.shutdown.clone(),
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
            grants: Arc::new(PgAgentGrants::new(pools)),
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

const CACHE_STEP: &str = "cache_backends";

/// The L2 of the response cache: Redis, or the object store `[cache.object]` names.
pub(crate) enum L2Store {
    Redis(litellm_infra_redis::RedisCache),
    S3(litellm_infra_cache_object::S3CacheStore),
    Gcs(litellm_infra_cache_object::GcsCacheStore),
    AzureBlob(litellm_infra_cache_object::AzureBlobCacheStore),
}

impl litellm_ports::cache::CacheStore for L2Store {
    async fn get(
        &self,
        k: &litellm_ports::cache::CacheKey,
    ) -> Result<Option<litellm_ports::cache::CacheEntry>, litellm_ports::cache::CacheError> {
        match self {
            L2Store::Redis(store) => store.get(k).await,
            L2Store::S3(store) => store.get(k).await,
            L2Store::Gcs(store) => store.get(k).await,
            L2Store::AzureBlob(store) => store.get(k).await,
        }
    }

    async fn put(
        &self,
        k: &litellm_ports::cache::CacheKey,
        e: litellm_ports::cache::CacheEntry,
    ) -> Result<(), litellm_ports::cache::CacheError> {
        match self {
            L2Store::Redis(store) => store.put(k, e).await,
            L2Store::S3(store) => store.put(k, e).await,
            L2Store::Gcs(store) => store.put(k, e).await,
            L2Store::AzureBlob(store) => store.put(k, e).await,
        }
    }

    async fn delete(
        &self,
        k: &litellm_ports::cache::CacheKey,
    ) -> Result<(), litellm_ports::cache::CacheError> {
        match self {
            L2Store::Redis(store) => store.delete(k).await,
            L2Store::S3(store) => store.delete(k).await,
            L2Store::Gcs(store) => store.delete(k).await,
            L2Store::AzureBlob(store) => store.delete(k).await,
        }
    }
}

/// The semantic store and the bounds of its layer.
pub(crate) type SemanticBackend = (
    Arc<dyn litellm_ports::semantic_cache::SemanticStore>,
    litellm_app::cache::semantic::SemanticConfig,
);

/// What `[cache]` selects beyond L1: the L2 store and, when configured, the semantic backend.
pub(crate) struct CacheBackends {
    pub(crate) l2: Arc<L2Store>,
    pub(crate) semantic: Option<SemanticBackend>,
}

pub(crate) struct CacheParts<'a> {
    pub(crate) cfg: &'a crate::config::BootstrapConfig,
    pub(crate) http: &'a HttpClients,
    pub(crate) resolver: &'a litellm_infra_secrets::Resolver,
    pub(crate) redis: &'a litellm_infra_redis::RedisClient,
    pub(crate) keys: &'a litellm_infra_redis::KeySpace,
}

/// Builds the L2 and the semantic store of `[cache]`. Credentials are resolved here, once; a
/// reference that does not resolve stops startup.
pub(crate) async fn cache_backends(parts: CacheParts<'_>) -> Result<CacheBackends, StartupError> {
    let clock: Arc<dyn litellm_ports::clock::Clock> = Arc::new(SystemClock);
    let egress = litellm_infra_integrations_core::EgressFactory::new(
        Arc::new(parts.http.clone()),
        litellm_infra_integrations_core::EgressConfig {
            allow_private: parts.cfg.http.allow_private_nets(),
            request_timeout: parts.cfg.integrations.request_timeout,
        },
    );
    let section = &parts.cfg.cache;
    let l2 = match &section.object {
        None => {
            let redis =
                litellm_infra_redis::RedisCache::new(parts.redis.clone(), parts.keys.clone());
            L2Store::Redis(match section.write_batch() {
                Some(batch) => redis.with_write_batch(batch),
                None => redis,
            })
        }
        Some(object) => object_store(object, &egress, &clock, parts.resolver).await?,
    };
    let semantic = match &section.semantic {
        None => None,
        Some(semantic) => {
            let store = semantic_store(semantic, &parts, &egress, &clock).await?;
            let cfg = litellm_app::cache::semantic::SemanticConfig {
                max_query_bytes: semantic.max_query_bytes.get(),
                max_payload_bytes: semantic.max_payload_bytes.get(),
                candidates: semantic.candidates.get(),
                embed_timeout: semantic.embed_timeout,
            };
            Some((store, cfg))
        }
    };
    Ok(CacheBackends {
        l2: Arc::new(l2),
        semantic,
    })
}

async fn reference(
    resolver: &litellm_infra_secrets::Resolver,
    source: &litellm_domain::secret_ref::SecretRef,
) -> Result<SecretValue, StartupError> {
    resolver.bootstrap().resolve(source).await.map_err(fail(
        CACHE_STEP,
        Exit::Dependency,
        "secret_resolve_failed",
    ))
}

fn egress_to(
    egress: &litellm_infra_integrations_core::EgressFactory,
    endpoint: &Url,
) -> Result<Arc<dyn litellm_ports::egress::Egress>, StartupError> {
    use litellm_ports::egress::EgressProvider;
    egress
        .egress_for(
            &litellm_domain::integrations::IntegrationScope::Global,
            endpoint,
            None,
        )
        .map_err(fail(CACHE_STEP, Exit::Config, "cache_endpoint_refused"))
}

async fn object_store(
    object: &crate::config::CacheObjectSection,
    egress: &litellm_infra_integrations_core::EgressFactory,
    clock: &Arc<dyn litellm_ports::clock::Clock>,
    resolver: &litellm_infra_secrets::Resolver,
) -> Result<L2Store, StartupError> {
    use crate::config::ObjectBackendKind;
    use litellm_infra_cache_object as store;
    let sink = egress_to(egress, &object.endpoint)?;
    let limits = store::ObjectLimits {
        max_object_bytes: object.max_object_bytes.get(),
        flush_page_size: object.flush_page_size.get(),
        flush_max_pages: object.flush_max_pages.get(),
        flush_concurrency: object.flush_concurrency.get(),
    };
    let auth_failed = fail(CACHE_STEP, Exit::Dependency, "cache_credentials_invalid");
    Ok(match object.backend {
        ObjectBackendKind::S3 => {
            let region = object.region.clone().unwrap_or_default();
            let static_keys = match (&object.access_key_id, &object.secret_access_key) {
                (Some(id), Some(secret)) => {
                    let token = match &object.session_token {
                        Some(token) => Some(reference(resolver, token).await?),
                        None => None,
                    };
                    Some((
                        reference(resolver, id).await?.expose().to_owned(),
                        reference(resolver, secret).await?,
                        token,
                    ))
                }
                _ => None,
            };
            let auth = litellm_infra_cloud_auth::aws::AwsAuth::new(
                litellm_infra_cloud_auth::aws::AwsAuthConfig {
                    region: region.clone(),
                    static_keys,
                    role_arn: None,
                    external_id: None,
                },
            )
            .map_err(auth_failed)?;
            L2Store::S3(store::S3CacheStore::new(
                store::S3Config {
                    endpoint: object.endpoint.clone(),
                    region,
                    bucket: object.bucket.clone(),
                },
                Arc::new(auth),
                sink,
                Arc::clone(clock),
                limits,
            ))
        }
        ObjectBackendKind::Gcs => {
            let scopes = [store::gcs::GCS_SCOPE];
            let auth = match &object.service_account_json {
                Some(json) => litellm_infra_cloud_auth::gcp::GcpAuth::from_service_account_json(
                    &reference(resolver, json).await?,
                    &scopes,
                ),
                None => litellm_infra_cloud_auth::gcp::GcpAuth::application_default(&scopes),
            }
            .map_err(auth_failed)?;
            L2Store::Gcs(store::GcsCacheStore::new(
                store::GcsConfig {
                    endpoint: object.endpoint.clone(),
                    bucket: object.bucket.clone(),
                },
                Arc::new(auth),
                sink,
                Arc::clone(clock),
                limits,
            ))
        }
        ObjectBackendKind::AzureBlob => {
            let auth = match (&object.tenant_id, &object.client_id, &object.client_secret) {
                (Some(tenant), Some(client), Some(secret)) => {
                    litellm_infra_cloud_auth::azure::AzureAuth::client_secret(
                        tenant,
                        client,
                        &reference(resolver, secret).await?,
                        litellm_infra_cloud_auth::azure::AzureCloud::Public,
                    )
                }
                _ => litellm_infra_cloud_auth::azure::AzureAuth::default_chain(),
            }
            .map_err(auth_failed)?;
            L2Store::AzureBlob(store::AzureBlobCacheStore::new(
                store::AzureBlobConfig {
                    endpoint: object.endpoint.clone(),
                    container: object.bucket.clone(),
                },
                Arc::new(store::azure_blob::AzureStorageToken(Arc::new(auth))),
                sink,
                Arc::clone(clock),
                limits,
            ))
        }
    })
}

async fn semantic_store(
    semantic: &crate::config::CacheSemanticSection,
    parts: &CacheParts<'_>,
    egress: &litellm_infra_integrations_core::EgressFactory,
    clock: &Arc<dyn litellm_ports::clock::Clock>,
) -> Result<Arc<dyn litellm_ports::semantic_cache::SemanticStore>, StartupError> {
    use crate::config::SemanticBackendKind;
    use litellm_infra_cache_semantic as store;
    match (semantic.backend, &semantic.qdrant) {
        (SemanticBackendKind::Redis, _) => Ok(Arc::new(store::RedisSemanticStore::new(
            parts.redis.clone(),
            parts.keys.clone(),
            semantic.max_entries_per_namespace.get(),
            store::FlushScan {
                count: semantic.flush_scan_count.get(),
                steps_per_call: semantic.flush_scan_steps.get(),
            },
        ))),
        (SemanticBackendKind::Qdrant, Some(qdrant)) => {
            let api_key = match &qdrant.api_key {
                Some(source) => Some(reference(parts.resolver, source).await?),
                None => None,
            };
            Ok(Arc::new(store::QdrantSemanticStore::new(
                store::QdrantConfig {
                    endpoint: qdrant.url.clone(),
                    collection: qdrant.collection.clone(),
                    api_key,
                },
                egress_to(egress, &qdrant.url)?,
                Arc::clone(clock),
            )))
        }
        (SemanticBackendKind::Qdrant, None) => Err(fail(
            CACHE_STEP,
            Exit::Config,
            "cache_semantic_qdrant_missing",
        )("the qdrant section is missing")),
    }
}

impl litellm_ports::cache_admin::TeamFlush for L2Store {
    /// The object stores are flushed here; Redis keys are retired by the base cache admin (behind
    /// the namespace fence), so a Redis L2 only drops the writes this instance still buffers.
    fn flush_team<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
    ) -> BoxFuture<'a, Result<u64, litellm_ports::cache::CacheError>> {
        match self {
            L2Store::Redis(store) => Box::pin(std::future::ready(Ok(store.forget_team(team)))),
            L2Store::S3(store) => store.flush_team(team),
            L2Store::Gcs(store) => store.flush_team(team),
            L2Store::AzureBlob(store) => store.flush_team(team),
        }
    }
}

impl CacheBackends {
    /// The Redis L2 whose write buffer must be flushed periodically and at shutdown, when
    /// `[cache.redis_batch]` is set.
    pub(crate) fn write_flusher(
        &self,
        cfg: &crate::config::BootstrapConfig,
    ) -> Option<litellm_infra_redis::RedisCache> {
        match (&*self.l2, cfg.cache.write_batch()) {
            (L2Store::Redis(store), Some(_)) => Some(store.clone()),
            _ => None,
        }
    }

    /// The layers a team flush must clear besides the Redis keys: the object store L2 and the
    /// semantic vectors.
    pub(crate) fn flush_layers(&self) -> Vec<Arc<dyn litellm_ports::cache_admin::TeamFlush>> {
        let mut layers: Vec<Arc<dyn litellm_ports::cache_admin::TeamFlush>> =
            vec![Arc::clone(&self.l2) as Arc<dyn litellm_ports::cache_admin::TeamFlush>];
        if let Some((store, _)) = &self.semantic {
            layers.push(Arc::new(litellm_app::admin::cache::SemanticFlush(
                Arc::clone(store),
            )));
        }
        layers
    }
}

impl litellm_ports::cache_admin::KeyDelete for L2Store {
    /// An object store L2 removes the entry here; for a Redis L2 the base cache admin has
    /// already removed it (behind the key fence), and the write this instance buffers is dropped.
    fn delete_key<'a>(
        &'a self,
        k: &'a litellm_ports::cache::CacheKey,
    ) -> BoxFuture<'a, Result<(), litellm_ports::cache::CacheError>> {
        match self {
            L2Store::Redis(store) => {
                store.forget_key(k);
                Box::pin(std::future::ready(Ok(())))
            }
            L2Store::S3(store) => store.delete_key(k),
            L2Store::Gcs(store) => store.delete_key(k),
            L2Store::AzureBlob(store) => store.delete_key(k),
        }
    }
}

/// How often one address may read the unauthenticated catalogs, and how many addresses are tracked.
const CATALOG_RATE: PublicRateLimit = PublicRateLimit {
    requests: 60,
    window: Duration::from_secs(60),
};
const CATALOG_RATE_ADDRESSES: usize = 10_000;
/// The longest the embedding of a skill or a skill query may take.
const SKILL_EMBED_TIMEOUT: Duration = Duration::from_secs(30);

/// What the memory, skills and marketplace data planes are assembled from.
pub(crate) struct PlatformPlaneParts<'a, A: ApiAuthentication> {
    pub(crate) pools: &'a PgPools,
    pub(crate) services: Arc<PipelineServices<A>>,
    pub(crate) edge: &'a Edge,
    pub(crate) identity: &'a Identity,
    pub(crate) sealer: Arc<PgTeamSealer>,
    pub(crate) limiter: Arc<RedisLimiter>,
    /// Requests per minute and address of the unauthenticated skill index.
    pub(crate) skills_per_minute: u64,
}

/// The data-plane routes of the platform resources and the edge the local `/v1/skills` routes are
/// served through (the interception layer reads it from the request, so the caller attaches it to
/// the whole data-plane router).
pub(crate) struct PlatformPlane {
    pub(crate) routes: Router,
    pub(crate) skills: Arc<dyn SkillEdge>,
}

/// `/v1/memory*`, the public skill index (`/.well-known/skills`), `GET /claude-code/marketplace.json`
/// and `GET /public/skill_hub`. Memory and skills authenticate with the inference key like every
/// data-plane route; the memory values and the skill archives are sealed under team data keys, a
/// skill query embeds through the inference pipeline, and the unauthenticated routes are limited
/// per address.
pub(crate) fn platform_plane<A>(parts: PlatformPlaneParts<'_, A>) -> PlatformPlane
where
    A: ApiAuthentication + Clone + 'static,
{
    let PlatformPlaneParts {
        pools,
        services,
        edge,
        identity,
        sealer,
        limiter,
        skills_per_minute,
    } = parts;
    let auth = Arc::new(services.auth.clone());
    let memory_routes = memory_api::router(MemoryApi {
        auth: Arc::clone(&auth),
        service: Arc::new(MemoryService::new(
            PgMemoryRepo::new(pools),
            SharedSealer(Arc::clone(&sealer)),
            UlidGen,
        )),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
    });
    let skills = Arc::new(SkillService::new(
        SkillDeps {
            repo: PgSkillRepo::new(pools),
            blobs: PgBlobStore::new(pools, SharedSealer(Arc::clone(&sealer))),
            inspector: ZipInspector,
            embedder: SubCallRunner::new(Arc::clone(&services)),
            models: PgSearchModels::new(pools),
            ids: UlidGen,
        },
        services.snapshot.clone(),
        SKILL_EMBED_TIMEOUT,
    ));
    let skills_edge: Arc<dyn SkillEdge> = skills;
    let public_skills = skills_local::public_router(PublicSkillsApi {
        edge: Arc::clone(&skills_edge),
        gate: Arc::new(SkillsThrottle::new(limiter, skills_per_minute)),
        trusted_proxies: edge.trusted_proxies.clone(),
    });
    let catalog_limiter = Arc::new(IpLimiter::new(CATALOG_RATE, CATALOG_RATE_ADDRESSES));
    let marketplace = claude_code::router(MarketplaceApi {
        auth,
        service: Arc::new(Marketplace::new(
            PgClaudeCodePluginRepo::new(pools),
            PgSettingsRepo::new(pools),
        )),
        trusted_proxies: edge.trusted_proxies.clone(),
        identity_header_names: edge.auth_headers.identity(),
        webhook_header_names: edge.auth_headers.webhook(),
        limiter: Arc::clone(&catalog_limiter),
        edge: identity.edge(),
    });
    let hub = skill_hub::router(
        Arc::new(SkillHub::new(
            PgClaudeCodePluginRepo::new(pools),
            HubSettingsSwitch::new(PgSettingsRepo::new(pools)),
        )),
        catalog_limiter,
        identity.edge(),
    );
    PlatformPlane {
        routes: litellm_api_http::request_log_mw::log_platform_routes(
            memory_routes
                .merge(public_skills)
                .merge(marketplace)
                .merge(hub),
            edge.request_log.clone(),
            edge.trusted_proxies.clone(),
        ),
        skills: skills_edge,
    }
}

/// What the policy helper routes (previews and templates) are assembled from.
pub(crate) struct PolicyAssistParts<'a> {
    pub(crate) pools: &'a PgPools,
    pub(crate) http: &'a HttpClients,
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) identity: &'a Identity,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) gate: Arc<dyn RuntimeGate>,
    pub(crate) runner: Arc<GuardrailRunner>,
    pub(crate) guardrail_timeout: std::time::Duration,
}

/// The model an instance without a data plane (an admin instance) asks template helpers questions
/// with: none. The discovery of names reports it in `warnings` and a suggestion answers 503, the
/// same way the agent search by meaning is refused there; the other helpers work.
struct NoPipelineAssist;

impl AssistModel for NoPipelineAssist {
    fn ask<'a>(
        &'a self,
        _actor: &'a litellm_ports::tenancy::Actor,
        _request: AssistRequest,
    ) -> BoxFuture<'a, Result<AssistReply, AssistFailure>> {
        Box::pin(std::future::ready(Err(AssistFailure::Failed)))
    }
}

/// The policy previews (`/admin/v1/policies/resolve` and `test-pipeline`) and the policy template
/// helpers (`/admin/v1/policy-templates`), behind the authentication of the identity side. They
/// are management routes: the caller mounts them where the other management routes are (roles
/// `all` and `admin`). `assist` makes the model calls of the helpers. The dry run and the template
/// tests run guardrails with the runner of the request path. A configured remote template list is
/// refreshed in the background every `[policy] templates_refresh_interval` on this instance (the
/// served list lives in its memory, so every instance that serves the routes refreshes its own).
fn policy_assist_routes<M>(parts: PolicyAssistParts<'_>, assist: M, tasks: Tasks<'_>) -> Router
where
    M: AssistModel + 'static,
{
    let PolicyAssistParts {
        pools,
        http,
        cfg,
        identity,
        snapshot,
        gate,
        runner,
        guardrail_timeout,
    } = parts;
    let preview = policy_preview::PolicyPreview::new(
        snapshot.clone(),
        crate::p8_wiring::policy_resolver(cfg, pools, gate),
        SnapshotPipelineDryRun::new(snapshot.clone(), Arc::clone(&runner), guardrail_timeout),
    );
    let preview_routes =
        policies::preview_router(identity.admin_auth(), Arc::new(preview), identity.edge());
    let mut templates =
        PolicyTemplates::new(assist, ContentFilterTester::new(runner, guardrail_timeout));
    let source = cfg.policy.templates_source();
    if let Some((url, timeout, mode)) = source {
        let outbound = HttpAgentOutbound::new(Arc::new(http.clone()), Vec::new());
        templates = templates.with_remote(
            Arc::new(OutboundTemplateSource::new(outbound, url.clone(), timeout)),
            mode,
        );
    }
    let templates = Arc::new(templates);
    if matches!(source, Some((_, _, RemoteMode::Refresh))) {
        let refreshed = Arc::clone(&templates);
        let stop = tasks.stop.clone();
        let every = cfg.policy.templates_refresh_interval;
        tasks
            .set
            .spawn(async move { refreshed.refresh_every(every, &stop).await });
    }
    let template_routes = policy_templates::router(
        identity.admin_auth(),
        templates,
        identity.edge(),
        cfg.policy.enrich_keepalive,
    );
    preview_routes.merge(template_routes)
}

/// The policy helper routes of an instance that serves the data plane too: the helpers call a
/// model through the inference pipeline of the instance, as the system team of the caller's
/// organization.
pub(crate) fn policy_assist_with_pipeline<A>(
    parts: PolicyAssistParts<'_>,
    services: Arc<PipelineServices<A>>,
    tasks: Tasks<'_>,
) -> Router
where
    A: ApiAuthentication + 'static,
{
    let assist = SubCallAssist::new(
        services,
        parts.snapshot.clone(),
        parts.cfg.policy.assist_timeout,
    );
    policy_assist_routes(parts, assist, tasks)
}

/// The policy helper routes of an instance without a data plane: no model is asked.
pub(crate) fn policy_assist_without_pipeline(
    parts: PolicyAssistParts<'_>,
    tasks: Tasks<'_>,
) -> Router {
    policy_assist_routes(parts, NoPipelineAssist, tasks)
}

use litellm_app::cache::retention::{RetentionDefaults, SnapshotRetention};
use litellm_app::inference::Tokenizers;
use litellm_app::platform::compression::{CompressionDeps, ScoreEmbedder};
use litellm_app::platform::skills::{ServiceSkills, SkillSource};
use litellm_app::plugins::PluginBinding;
use litellm_app::plugins::assemble::{
    CompressionParts, GatewayPluginParts, InterceptionParts, SkillsParts, gateway_bindings,
};
use litellm_app::plugins::rerun::RerunModel;
use litellm_app::plugins::runtime::{
    ControlsSavings, Late, PipelineRerun, ScopedCaller, ScopedEmbedder, ScopedExecutionScopes,
};
use litellm_app::sandbox::code_exec::{
    CodeExecLoop, ExecutionMeter, SandboxExecutionMeter, SharedRunner,
};
use litellm_infra_redis::{KeySpace, RedisClient, RedisOriginals, RedisSandboxCache};

const PLUGIN_STEP: &str = "gateway_plugins";
const SKILL_INJECTION_EMBED_TIMEOUT: Duration = Duration::from_secs(10);

/// The sealer of team data keys behind a handle, for the stores that take one by value.
struct ArcSealer(Arc<dyn ChunkSealer>);

impl ChunkSealer for ArcSealer {
    fn seal<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>> {
        self.0.seal(team, aad, plain)
    }

    fn open<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>> {
        self.0.open(team, aad, sealed)
    }
}

/// What the built-in plugins are assembled from.
pub(crate) struct PluginParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) redis: &'a RedisClient,
    pub(crate) keys: &'a KeySpace,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) sealer: Arc<dyn ChunkSealer>,
    pub(crate) tokenizers: &'a Tokenizers,
    pub(crate) estimate_tokenizer: &'static str,
    pub(crate) billing: &'a PgBillingRepo,
    /// The runner connection of `[sandbox_client]`, when one is configured.
    pub(crate) runner: Option<Arc<SandboxClient>>,
    /// The model the plugins ask through, bound once the pipeline services exist; the guardrail
    /// retrieve tool shares it.
    pub(crate) rerun: Late<dyn RerunModel>,
}

/// The built-in plugins that are on, and the collaborators that exist only once the pipeline
/// services do: [`GatewayPlugins::bind`] gives them those services.
pub(crate) struct GatewayPlugins {
    bindings: Vec<PluginBinding>,
    rerun: Late<dyn RerunModel>,
    embedder: Late<dyn Embedder>,
    skills: Late<dyn SkillSource>,
    skills_on: bool,
}

impl GatewayPlugins {
    pub(crate) fn bindings(&self) -> Arc<[PluginBinding]> {
        Arc::from(self.bindings.clone())
    }

    /// Gives the plugins the pipeline they ask the model through. Until it is called they refuse.
    pub(crate) fn bind<A>(
        &self,
        services: &Arc<PipelineServices<A>>,
        pools: &PgPools,
        sealer: Arc<dyn ChunkSealer>,
    ) where
        A: ApiAuthentication + 'static,
    {
        self.rerun
            .bind(Arc::new(PipelineRerun::new(Arc::clone(services))));
        self.embedder
            .bind(Arc::new(SubCallRunner::new(Arc::clone(services))));
        if self.skills_on {
            let service = Arc::new(SkillService::new(
                SkillDeps {
                    repo: PgSkillRepo::new(pools),
                    blobs: PgBlobStore::new(pools, ArcSealer(sealer)),
                    inspector: ZipInspector,
                    embedder: SubCallRunner::new(Arc::clone(services)),
                    models: PgSearchModels::new(pools),
                    ids: UlidGen,
                },
                services.snapshot.clone(),
                SKILL_INJECTION_EMBED_TIMEOUT,
            ));
            self.skills.bind(Arc::new(ServiceSkills::new(
                service,
                Arc::new(ZipInspector),
                ScopedCaller,
            )));
        }
    }
}

/// The plugins `[compression]` and `[code_exec]` turn on. A plugin that is off has no binding.
pub(crate) fn gateway_plugins(parts: PluginParts<'_>) -> Result<GatewayPlugins, StartupError> {
    let PluginParts {
        cfg,
        redis,
        keys,
        snapshot,
        sealer,
        tokenizers,
        estimate_tokenizer,
        billing,
        runner,
        rerun,
    } = parts;
    let embedder: Late<dyn Embedder> = Late::default();
    let skills: Late<dyn SkillSource> = Late::default();
    let compression = if cfg.compression.enabled {
        let tokenizer = tokenizers
            .get(estimate_tokenizer)
            .cloned()
            .ok_or("the tokenizer that counts compression input is not available")
            .map_err(fail(
                PLUGIN_STEP,
                Exit::Config,
                "compression_tokenizer_missing",
            ))?;
        let config = cfg.compression.settings().map_err(fail(
            PLUGIN_STEP,
            Exit::Config,
            "compression_config_invalid",
        ))?;
        let scoring = cfg.compression.embedding_model.clone().map(|model| {
            Arc::new(ScopedEmbedder::new(
                Arc::new(embedder.clone()),
                model,
                cfg.compression.embed_timeout,
            )) as Arc<dyn ScoreEmbedder>
        });
        Some(CompressionParts {
            deps: CompressionDeps {
                store: Arc::new(RedisOriginals::new(redis.clone(), keys.clone())),
                sealer: Arc::clone(&sealer),
                retention: Arc::new(SnapshotRetention::new(
                    snapshot.clone(),
                    RetentionDefaults {
                        request_log_days: cfg.retention.request_log_days,
                        body_days: cfg.retention.body_days,
                    },
                )),
                tokenizer,
                embedder: scoring,
                rerun: Arc::new(rerun.clone()),
                savings: Arc::new(ControlsSavings),
                ids: Arc::new(UlidGen),
            },
            config,
            timeout: cfg.compression.timeout,
        })
    } else {
        None
    };
    let (mut skills_parts, mut interception) = (None, None);
    if cfg.code_exec.enabled() {
        let runner = runner
            .ok_or("code_exec needs the runner connection of [sandbox_client]")
            .map_err(fail(PLUGIN_STEP, Exit::Config, "code_exec_runner_missing"))?;
        let profile = cfg
            .code_exec
            .profile()
            .map_err(fail(PLUGIN_STEP, Exit::Config, "code_exec_profile_invalid"))?
            .ok_or("code_exec.profile is unset")
            .map_err(fail(PLUGIN_STEP, Exit::Config, "code_exec_profile_missing"))?;
        let settings = cfg.code_exec.settings().map_err(fail(
            PLUGIN_STEP,
            Exit::Config,
            "code_exec_config_invalid",
        ))?;
        let meter: Arc<dyn ExecutionMeter> = Arc::new(SandboxExecutionMeter::new(
            Arc::new(SandboxBilling::new(
                billing.clone(),
                Arc::new(SnapshotPrices::new(snapshot.clone())),
                Arc::new(snapshot.clone()),
                SystemClock,
            )),
            ScopedExecutionScopes::new(profile),
        ));
        let timeout = cfg.code_exec.plugin_timeout();
        let make = || {
            CodeExecLoop::new(
                SharedRunner(Arc::clone(&runner)),
                Arc::clone(&meter),
                Arc::new(rerun.clone()),
                Arc::new(UlidGen),
                settings.clone(),
            )
        };
        if cfg.code_exec.skills {
            skills_parts = Some(SkillsParts {
                source: Arc::new(skills.clone()),
                code: make(),
                timeout,
            });
        }
        if cfg.code_exec.code_interpreter {
            interception = Some(InterceptionParts {
                code: make(),
                cache: Arc::new(RedisSandboxCache::new(redis.clone(), keys.clone())),
                ids: Arc::new(UlidGen),
                timeout,
            });
        }
    }
    let bindings = gateway_bindings(GatewayPluginParts {
        compression,
        skills: skills_parts,
        interception,
    });
    tracing::info!(
        event = "gateway_plugins_registered",
        plugins = ?bindings.iter().map(|b| b.plugin.id().to_owned()).collect::<Vec<_>>(),
    );
    Ok(GatewayPlugins {
        bindings,
        rerun,
        embedder,
        skills,
        skills_on: cfg.code_exec.skills,
    })
}

/// The runner connection code execution uses: the one of `[sandbox_client]`, built only when a
/// plugin that runs code is on.
pub(crate) async fn code_exec_runner(
    cfg: &BootstrapConfig,
    resolver: &Resolver,
) -> Result<Option<Arc<SandboxClient>>, StartupError> {
    if !cfg.code_exec.enabled() {
        return Ok(None);
    }
    let settings = cfg
        .sandbox_client
        .runner()
        .ok_or("code_exec needs the runner connection of [sandbox_client]")
        .map_err(fail(PLUGIN_STEP, Exit::Config, "code_exec_runner_missing"))?;
    Ok(Some(Arc::new(
        runner_client(settings, resolver, Arc::new(NoStdioSpecs)).await?,
    )))
}

/// What the smart routing of the pipeline is assembled from.
pub(crate) struct SmartRoutingParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) pools: &'a PgPools,
    pub(crate) redis: litellm_infra_redis::RedisClient,
    pub(crate) keys: litellm_infra_redis::KeySpace,
    /// Embeds through the pipeline the routing is part of, so it is bound after construction.
    pub(crate) embedder:
        litellm_app::plugins::runtime::Late<dyn litellm_app::router::smart::Embedder>,
    /// Asks the classifier models through the same pipeline, bound after construction.
    pub(crate) classifier: litellm_app::plugins::runtime::Late<
        dyn litellm_app::router::smart::complexity::classifier::ClassifierCaller,
    >,
    /// Health of the deployments, read by the complexity placement rules.
    pub(crate) health: Arc<litellm_app::router::health::HealthView>,
    /// Counts the prompt for the context-window placement.
    pub(crate) tokenizer: Option<Arc<dyn litellm_ports::tokenizer::Tokenizer>>,
    /// Seals the `user_turn` session state under the team key.
    pub(crate) sealer: Arc<dyn litellm_ports::blob::ChunkSealer>,
    pub(crate) snapshot: litellm_app::config::SnapshotHandle,
    pub(crate) retention: litellm_app::cache::retention::RetentionDefaults,
    /// The updates the adaptive router learns, flushed by the loop startup spawns.
    pub(crate) adaptive: Arc<AdaptiveAccumulator>,
    /// Counts the input tokens of the baseline request through the baseline deployment's provider.
    pub(crate) baseline_counter:
        Arc<dyn litellm_app::router::smart::baseline_recorder::BaselineCounter>,
    /// The key the cache plan of a baseline request is fingerprinted under (the prompt-cache
    /// fingerprint subkey); `None` when it cannot be derived, which makes every comparison
    /// uncertain.
    pub(crate) fingerprint_key: Option<zeroize::Zeroizing<[u8; 32]>>,
    /// What each deployment's prompt cache holds for a caller, read by cache-aware routing; `None`
    /// when the fingerprint key cannot be derived, which keeps every placement.
    pub(crate) prompt_cache: Option<Arc<litellm_app::inference::PromptCacheObservations>>,
}

/// Step 0 of the pipeline (design §8.24.1): one strategy per profile kind. With
/// `[routing] smart_enabled = false` every router group is unavailable.
pub(crate) fn smart_routing(
    parts: SmartRoutingParts<'_>,
) -> Arc<dyn litellm_app::router::smart::hook::SmartRouting> {
    use litellm_app::cache::retention::SnapshotRetention;
    use litellm_app::router::smart::adaptive::AdaptiveStrategy;
    use litellm_app::router::smart::complexity::ComplexityStrategy;
    use litellm_app::router::smart::complexity::classifier::Classifiers;
    use litellm_app::router::smart::complexity::facts::RouteEnv;
    use litellm_app::router::smart::complexity::session::SessionStates;
    use litellm_app::router::smart::hook::{NoSmartRouting, SmartRuntime, SmartStrategy};
    use litellm_app::router::smart::quality::QualityStrategy;
    use litellm_app::router::smart::semantic::{SemanticRouter, SemanticStrategy};
    use litellm_domain::smart_routing::profile::RouterKind;
    let SmartRoutingParts {
        cfg,
        pools,
        redis,
        keys,
        embedder,
        classifier,
        health,
        tokenizer,
        sealer,
        snapshot,
        retention,
        adaptive: accumulator,
        baseline_counter,
        fingerprint_key,
        prompt_cache,
    } = parts;
    if !cfg.routing.smart_enabled {
        return Arc::new(NoSmartRouting);
    }
    let mut strategies: std::collections::BTreeMap<RouterKind, Arc<dyn SmartStrategy>> =
        std::collections::BTreeMap::new();
    let keyword_embedder: Arc<dyn litellm_app::router::smart::Embedder> =
        Arc::new(embedder.clone());
    strategies.insert(
        RouterKind::Semantic,
        Arc::new(SemanticStrategy::new(
            SemanticRouter::new(
                litellm_infra_postgres::router_embeddings::PgRouterEmbeddings::new(pools),
                embedder,
                cfg.smart_routing.embeddings_pending_recheck,
            ),
            cfg.smart_routing.semantic_query_timeout,
        )),
    );
    let adaptive = Arc::new(AdaptiveStrategy::new(
        litellm_infra_postgres::adaptive::PgAdaptiveStore::new(pools),
        cfg.smart_routing.adaptive_cells_refresh,
    ));
    strategies.insert(
        RouterKind::Adaptive,
        Arc::clone(&adaptive) as Arc<dyn SmartStrategy>,
    );
    let classifiers = Classifiers::new(
        Arc::new(classifier),
        Arc::new(litellm_infra_redis::RedisSmartBreaker::new(
            redis.clone(),
            keys.clone(),
        )),
    );
    let complexity = ComplexityStrategy::new()
        .with_classifiers(classifiers)
        .with_env(RouteEnv { health, tokenizer })
        .with_sessions(SessionStates::new(
            Arc::new(litellm_infra_redis::RedisSmartSession::new(
                redis.clone(),
                keys.clone(),
            )),
            Arc::clone(&sealer),
            Arc::new(SnapshotRetention::new(snapshot.clone(), retention)),
        ))
        .with_adaptive(adaptive)
        .with_semantic_keywords(keyword_embedder, cfg.smart_routing.semantic_query_timeout);
    let complexity = match prompt_cache {
        Some(observations) => complexity.with_prompt_cache(observations),
        None => complexity,
    };
    strategies.insert(RouterKind::Complexity, Arc::new(complexity));
    match QualityStrategy::new() {
        Ok(strategy) => {
            strategies.insert(RouterKind::Quality, Arc::new(strategy));
        }
        Err(error) => tracing::error!(%error, "the quality router scorer does not build"),
    }
    let feedback = litellm_app::router::smart::feedback::AdaptiveFeedback::new(
        litellm_infra_postgres::adaptive::PgAdaptiveStore::new(pools),
        Arc::new(litellm_infra_redis::RedisAdaptiveSessions::new(
            redis.clone(),
            keys.clone(),
        )),
        sealer,
        Arc::new(SnapshotRetention::new(snapshot.clone(), retention)),
        accumulator,
    );
    let baseline_recorder =
        litellm_app::router::smart::baseline_recorder::AutorouterBaselineRecorder::new(
            litellm_infra_postgres::autorouter_baseline::PgAutorouterBaselineStore::new(pools),
            snapshot.clone(),
            baseline_counter,
            fingerprint_key,
        );
    Arc::new(
        SmartRuntime::new(strategies)
            .with_affinity(Arc::new(litellm_infra_redis::RedisSmartAffinity::new(
                redis, keys,
            )))
            .with_feedback(RouterKind::Adaptive, Arc::new(feedback))
            .with_feedback(RouterKind::Complexity, Arc::new(baseline_recorder)),
    )
}

/// What the shadow evaluation of the pipeline and of the event log is assembled from.
pub(crate) struct ShadowEvalParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) pools: &'a PgPools,
    pub(crate) redis: litellm_infra_redis::RedisClient,
    pub(crate) keys: litellm_infra_redis::KeySpace,
    pub(crate) snapshot: SnapshotHandle,
    /// Seals the staged replay bodies under the team data key.
    pub(crate) sealer: Arc<dyn ChunkSealer>,
    /// The billing scope a sampled request recorded, which its replays are billed to.
    pub(crate) scopes: Arc<dyn litellm_ports::billing::BillingScopes>,
}

/// The shadow evaluation (design §8.24.7): what stages the bodies in the pipeline, the consumer
/// that samples the event log, and the replay calls the pipeline binds once it exists.
pub(crate) struct ShadowEval {
    pub(crate) staging: Arc<dyn litellm_app::router::smart::shadow_stage::ShadowStaging>,
    /// `None` when smart routing is switched off: nothing is sampled.
    pub(crate) consumer: Option<Arc<dyn litellm_app::integrations::InternalConsumer>>,
    pub(crate) calls: litellm_app::plugins::runtime::Late<
        dyn litellm_app::router::smart::shadow_runner::ReplayCalls,
    >,
}

/// Builds the shadow evaluation and starts the loops that read the active legs and flush the funnel
/// counters of this instance.
pub(crate) fn shadow_eval(parts: ShadowEvalParts<'_>, tasks: Tasks<'_>) -> ShadowEval {
    use litellm_app::router::smart::shadow_consumer::{
        KeyArmAccess, ShadowEvalConsumer, SnapshotGroupNames,
    };
    use litellm_app::router::smart::shadow_jobs::{
        ActiveLegs, FunnelCounters, FunnelFlusher, REFRESH_PERIOD,
    };
    use litellm_app::router::smart::shadow_runner::{RandomSwap, ReplayCalls, ShadowRunner};
    use litellm_app::router::smart::shadow_stage::{NoShadowStaging, SealedStaging, StagedTurns};
    use litellm_infra_postgres::shadow_evals::PgShadowEvalRunRepo;
    let ShadowEvalParts {
        cfg,
        pools,
        redis,
        keys,
        snapshot,
        sealer,
        scopes,
    } = parts;
    let calls: litellm_app::plugins::runtime::Late<dyn ReplayCalls> =
        litellm_app::plugins::runtime::Late::default();
    if !cfg.routing.smart_enabled {
        return ShadowEval {
            staging: Arc::new(NoShadowStaging),
            consumer: None,
            calls,
        };
    }
    let Tasks { stop, set } = tasks;
    let legs = Arc::new(ActiveLegs::default());
    let funnel = Arc::new(FunnelCounters::default());
    set.spawn(Arc::clone(&legs).run(
        PgShadowEvalRunRepo::new(pools),
        REFRESH_PERIOD,
        stop.clone(),
    ));
    set.spawn(
        FunnelFlusher::new(Arc::clone(&funnel), PgShadowEvalRunRepo::new(pools))
            .run(REFRESH_PERIOD, stop.clone()),
    );
    let staging = Arc::new(SealedStaging::new(
        Arc::clone(&legs),
        Arc::new(litellm_infra_redis::RedisShadowStage::new(redis, keys)),
        sealer,
        Arc::new(SnapshotRetention::new(
            snapshot.clone(),
            RetentionDefaults {
                request_log_days: cfg.retention.request_log_days,
                body_days: cfg.retention.body_days,
            },
        )),
    ));
    let runner = Arc::new(ShadowRunner::new(
        (
            Arc::new(calls.clone()),
            Arc::new(PgShadowEvalRunRepo::new(pools)),
            Arc::clone(&funnel),
        ),
        (
            Arc::new(RandomSwap),
            stop.clone(),
            tokio_util::task::TaskTracker::new(),
        ),
        (
            usize::try_from(cfg.smart_routing.shadow_eval_concurrency).unwrap_or(usize::MAX),
            cfg.smart_routing.shadow_eval_call_timeout,
        ),
    ));
    let consumer = ShadowEvalConsumer::new(
        (legs, funnel),
        (
            Arc::clone(&staging) as Arc<dyn StagedTurns>,
            Arc::new(litellm_app::guardrails::logging::LedgerPrincipals::new(
                scopes,
                snapshot.clone(),
            )),
            Arc::new(SnapshotGroupNames(snapshot.clone())),
            Arc::new(KeyArmAccess {
                repo: PgShadowEvalRunRepo::new(pools),
                snapshot,
            }),
        ),
        runner,
    );
    ShadowEval {
        staging,
        consumer: Some(Arc::new(consumer)),
        calls,
    }
}
