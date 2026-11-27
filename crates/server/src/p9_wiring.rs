//! Assembly of the P9 platform features (plan Task 54). A feature is wired here only together with
//! its consumer; the rest are named deferrals in the P9 ledger, never a stub that answers for them.

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::Router;
use litellm_api_http::admin::search_tools;
use litellm_app::UlidGen;
use litellm_app::inference::search::SearchToolService;
use litellm_infra_postgres::search_tools::PgSearchToolRepo;

use futures_util::future::BoxFuture;
use litellm_app::inference::PromptExpander;
use litellm_app::license::RuntimeGate;
use litellm_app::prompts::sources::PromptSourceError;
use litellm_app::prompts::{ExternalVersions, RepoPromptExpander};
use litellm_domain::ids::PromptId;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_infra_prompt_sources::{EngineLimits, MiniJinjaEngine};
use litellm_ports::platform::PromptVersion;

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

/// The P9 management routes, behind the authentication of the identity side. No provider serves
/// the search protocol yet, so the set of providers a tool may name is empty and a create is
/// refused as an unknown provider.
pub(crate) fn admin_routes(identity: &Identity, pools: &PgPools) -> Router {
    search_tools::router(
        identity.admin_auth(),
        Arc::new(SearchToolService::new(
            PgSearchToolRepo::new(pools),
            UlidGen,
            BTreeSet::new(),
        )),
        identity.edge(),
    )
}
