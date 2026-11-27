//! Assembly of the P9 platform features (plan Task 54). A feature is wired here only together with
//! its consumer; the rest are named deferrals in the P9 ledger, never a stub that answers for them.

use std::sync::Arc;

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
