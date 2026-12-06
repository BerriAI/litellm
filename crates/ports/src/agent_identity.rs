//! What the managed identity check reads about an agent (design §8.23.7).

use std::future::Future;

use litellm_domain::ids::{AgentId, OrgId, TeamId, UserId};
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
    /// The team and the user a stored definition belongs to (§8.23.7.1); `None` for a registered
    /// agent, which belongs to its organization alone.
    pub owner_team: Option<TeamId>,
    pub owner_user: Option<UserId>,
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

/// The application an agent is bound to, as an administrator writes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingDraft {
    pub provider: String,
    pub issuer: String,
    pub tenant_id: String,
    pub client_id: String,
    pub service_principal_id: Option<String>,
    pub required_roles: Vec<String>,
    pub required_scopes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BindingWriteError {
    #[error("no such agent")]
    NotFound,
    /// Another agent is already bound to the application or to the service principal.
    #[error("the application is bound to another agent")]
    Duplicate,
    #[error("agent identity storage failed: {0}")]
    Db(String),
}

/// Writes of an agent's identity binding. Every write records its audit row, bumps the owner's
/// configuration revision and raises the binding's own revision, so a token judged against the
/// earlier binding is refused (`StaleRevision`).
pub trait AgentIdentityAdminRepo: Send + Sync {
    /// Binds the agent (a first binding) or rewrites its binding (rotation): the revision rises,
    /// the binding is active and has never authenticated; a replaced application is recorded as
    /// retired. Returns the new revision.
    fn bind(
        &self,
        audit: &crate::tenancy::AuditEntry,
        agent: AgentId,
        owner: Option<OrgId>,
        draft: &BindingDraft,
    ) -> impl Future<Output = Result<i64, BindingWriteError>> + Send;

    /// Deactivates the binding (the revision rises, the application is recorded as retired) and
    /// disables the agent. `NotFound` when the agent has no binding.
    fn unbind(
        &self,
        audit: &crate::tenancy::AuditEntry,
        agent: AgentId,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<(), BindingWriteError>> + Send;
}

/// A person who completed an interactive login at a tenant-pinned Microsoft provider, as the
/// provider asserted them (design §8.23.7): the issuer of the tenant, the tenant, and the person's
/// object id (`oid`) there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSubjectLogin {
    pub user: litellm_domain::ids::UserId,
    pub issuer: String,
    pub tenant_id: String,
    pub oid: String,
}

/// Told about every such login, so a delegated token of that person can be accepted later. It
/// cannot fail the login, so it reports nothing back.
pub trait VerifiedSubjectSink: Send + Sync {
    fn register<'a>(
        &'a self,
        login: VerifiedSubjectLogin,
    ) -> futures_util::future::BoxFuture<'a, ()>;
}
