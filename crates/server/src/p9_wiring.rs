//! Assembly of the P9 platform features (plan Task 54). A feature is wired here only together with
//! its consumer; the rest are named deferrals in the P9 ledger, never a stub that answers for them.

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::Router;
use litellm_api_http::admin::{policies, prompts, sandbox, search_tools};
use litellm_api_http::inference::Edge;
use litellm_api_http::search::{self, SearchApi};
use litellm_app::agents::SnapshotAgentCredentials;
use litellm_app::catalog::SnapshotPrices;
use litellm_app::config::SnapshotHandle;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::search::{
    SearchAllowances, SearchCallConfig, SearchCallParts, SearchCaller, SearchToolProbe,
    SearchToolService,
};
use litellm_app::inference::{CredentialResolver, PipelineServices};
use litellm_app::{SystemClock, UlidGen};
use litellm_infra_postgres::search_tools::PgSearchToolRepo;

use futures_util::future::BoxFuture;
use litellm_app::inference::PromptExpander;
use litellm_app::license::RuntimeGate;
use litellm_app::policy::admin::PolicyAdmin;
use litellm_app::prompts::sources::PromptSourceError;
use litellm_app::prompts::{ExternalVersions, PromptService, RepoPromptExpander};
use litellm_app::sandbox::profiles::SandboxProfileService;
use litellm_app::secrets::CredentialService;
use litellm_domain::ids::PromptId;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_infra_postgres::sandbox_profiles::PgSandboxProfileRepo;
use litellm_infra_prompt_sources::{EngineLimits, MiniJinjaEngine};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::platform::PromptVersion;
use litellm_ports::provider::ProviderRegistry;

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
    search
        .merge(probe_routes)
        .merge(allowance_routes)
        .merge(prompt_routes)
        .merge(sandbox_routes)
        .merge(policy_routes)
}
