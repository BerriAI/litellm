//! The `mcp_skill_search` virtual tool (design §8.10.11): the skills of the caller ranked for a
//! query. It is `SkillService::search`, the function behind `GET /v1/skills?query=`, run for the
//! MCP principal, so the skills it can name are the `(team, owner)` scope of that listing and the
//! ones the caller administers. A hit carries the id, the name or title and the description,
//! never the instructions or the archive.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_ports::blob::BlobStore;
use litellm_ports::clock::IdGen;
use litellm_ports::documents::ArchiveInspector;
use litellm_ports::platform::{SearchModelSource, SkillRepo};

use super::injection::SKILL_ID_PREFIX;
use super::service::{SKILL_SEARCH_TOP_K_MAX, SkillError, SkillService};
use crate::mcp::McpPrincipal;
use crate::mcp::features::{RegistryHit, RegistrySearch, RegistrySearchError};
use crate::router::smart::Embedder;

pub struct SkillSearchTool<R, B, I, E, M, G> {
    service: Arc<SkillService<R, B, I, E, M, G>>,
}

impl<R, B, I, E, M, G> SkillSearchTool<R, B, I, E, M, G> {
    pub fn new(service: Arc<SkillService<R, B, I, E, M, G>>) -> SkillSearchTool<R, B, I, E, M, G> {
        SkillSearchTool { service }
    }
}

fn failure(error: SkillError) -> RegistrySearchError {
    match error {
        SkillError::SearchNotConfigured => RegistrySearchError::NotConfigured,
        SkillError::Budget(_) => RegistrySearchError::Budget,
        other => {
            tracing::warn!(event = "skill_search_tool_failed", error = %other);
            RegistrySearchError::Unavailable
        }
    }
}

impl<R, B, I, E, M, G> RegistrySearch for SkillSearchTool<R, B, I, E, M, G>
where
    R: SkillRepo + 'static,
    B: BlobStore + 'static,
    I: ArchiveInspector + 'static,
    E: Embedder + 'static,
    M: SearchModelSource + 'static,
    G: IdGen + 'static,
{
    fn search<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        query: &'a str,
        top_k: usize,
    ) -> BoxFuture<'a, Result<Vec<RegistryHit>, RegistrySearchError>> {
        Box::pin(async move {
            let listed = self
                .service
                .search(
                    &principal.principal,
                    query,
                    top_k.min(SKILL_SEARCH_TOP_K_MAX),
                )
                .await
                .map_err(failure)?;
            Ok(listed
                .into_iter()
                .map(|entry| RegistryHit {
                    id: format!("{SKILL_ID_PREFIX}{}", entry.skill.id),
                    name: entry
                        .skill
                        .display_title
                        .clone()
                        .unwrap_or_else(|| entry.skill.name.clone()),
                    description: entry.skill.description,
                    score: entry.score,
                })
                .collect())
        })
    }
}
