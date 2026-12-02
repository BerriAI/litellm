//! The `mcp_agent_search` virtual tool (design §8.10.11): the agent registry ranked for a query.
//! It is the data plane listing of agents, `GET /v1/agents?query=`, run for the MCP principal, so
//! the agents it can name are the ones that listing returns for the same caller: its organization,
//! team and project scope, enabled agents only. A hit carries the id, the name and the card's
//! description, never the agent's credentials, headers or backend address.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_ports::clock::IdGen;
use litellm_ports::platform::{AgentOutbound, AgentRepo, SearchModelSource};
use serde_json::Value;

use super::kill_switch::AgentCredentials;
use super::service::{AgentError, AgentService, ListQuery, SEARCH_TOP_K_MAX, SearchQuery};
use crate::mcp::McpPrincipal;
use crate::mcp::features::{RegistryHit, RegistrySearch, RegistrySearchError};
use crate::router::smart::Embedder;

pub struct AgentSearchTool<R, O, C, E, M, G> {
    service: Arc<AgentService<R, O, C, E, M, G>>,
}

impl<R, O, C, E, M, G> AgentSearchTool<R, O, C, E, M, G> {
    pub fn new(service: Arc<AgentService<R, O, C, E, M, G>>) -> AgentSearchTool<R, O, C, E, M, G> {
        AgentSearchTool { service }
    }
}

fn failure(error: AgentError) -> RegistrySearchError {
    match error {
        AgentError::SearchNotConfigured => RegistrySearchError::NotConfigured,
        AgentError::Budget(_) => RegistrySearchError::Budget,
        other => {
            tracing::warn!(event = "agent_search_tool_failed", error = %other);
            RegistrySearchError::Unavailable
        }
    }
}

fn description_of(card: &Value) -> Option<String> {
    card.get("description")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

impl<R, O, C, E, M, G> RegistrySearch for AgentSearchTool<R, O, C, E, M, G>
where
    R: AgentRepo + 'static,
    O: AgentOutbound + 'static,
    C: AgentCredentials + 'static,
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
                .listing(
                    &principal.principal,
                    ListQuery {
                        health_check: false,
                        search: Some(SearchQuery {
                            text: query.to_owned(),
                            top_k: top_k.min(SEARCH_TOP_K_MAX),
                        }),
                    },
                )
                .await
                .map_err(failure)?;
            Ok(listed
                .into_iter()
                .map(|entry| RegistryHit {
                    id: entry.agent.id.to_string(),
                    description: description_of(&entry.agent.spec.card),
                    name: entry.agent.spec.name,
                    score: entry.score,
                })
                .collect())
        })
    }
}
