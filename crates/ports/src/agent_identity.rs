//! What the managed identity check reads about an agent (design §8.23.7).

use std::future::Future;

use litellm_domain::ids::{AgentId, OrgId};
use litellm_domain::platform::agent::identity::IdentityBinding;
use litellm_domain::platform::agent::record::ExecutionMode;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum AgentIdentityError {
    #[error("agent identity storage failed: {0}")]
    Db(String),
}

/// An agent as the identity check needs it.
#[derive(Debug, Clone, PartialEq)]
pub struct ManagedAgentRow {
    pub id: AgentId,
    /// `None`: a gateway-wide agent.
    pub owner: Option<OrgId>,
    pub enabled: bool,
    pub mode: ExecutionMode,
    pub identity_managed: bool,
    pub binding: Option<IdentityBinding>,
}

pub trait AgentIdentityRepo: Send + Sync {
    /// The live agent `id` with its identity binding; `None` for a missing or deleted one.
    fn agent(
        &self,
        id: AgentId,
    ) -> impl Future<Output = Result<Option<ManagedAgentRow>, AgentIdentityError>> + Send;

    /// The agent whose binding names the application `(issuer, tenant_id, client_id)`: the one a
    /// token of that application can act as. Only a candidate: the token is verified afterwards.
    fn agent_of_application(
        &self,
        issuer: &str,
        tenant_id: &str,
        client_id: &str,
    ) -> impl Future<Output = Result<Option<AgentId>, AgentIdentityError>> + Send;

    /// Whether a person is a verified subject of (issuer, tenant): registered at an interactive
    /// login of that identity provider.
    fn verified_subject(
        &self,
        issuer: &str,
        tenant_id: &str,
        oid: &str,
    ) -> impl Future<Output = Result<bool, AgentIdentityError>> + Send;

    /// Records that the identity authenticated now, if it is still at `revision`.
    fn touch_authenticated(
        &self,
        id: AgentId,
        revision: i64,
    ) -> impl Future<Output = Result<(), AgentIdentityError>> + Send;
}
