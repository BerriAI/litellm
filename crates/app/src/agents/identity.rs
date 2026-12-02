//! Managed agent identities (design §8.23.7): a token that claims to be an agent is verified by
//! the shared JWT verification against the issuers the agent's owner scope trusts, and only then
//! are its claims judged against the agent's binding.
//!
//! Trusted issuers follow the owner scope (ruling 2026-12-02): a gateway-wide agent trusts only
//! the platform's JWT providers; an organization's agent trusts only that organization's own,
//! never the platform's and never another organization's. A token whose issuer is not one of
//! those is refused whatever its signature says.

use std::sync::Arc;

use jiff::Timestamp;
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::identity::jwt::JwtRejection;
use litellm_domain::identity::provider::ProviderConfig;
use litellm_domain::ids::{AgentId, OrgId};
use litellm_domain::platform::agent::identity::{
    AgentSubject, IdentityDenied, classify, route_allowed,
};
use litellm_ports::agent_identity::{AgentIdentityError, AgentIdentityRepo, ManagedAgentRow};
use litellm_ports::identity::{IdentityRepo, JwksSource};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;

use crate::admin::failure::AdminFailure;
use crate::identity::directory::{IdentityDirectory, LoadedProvider};

/// The JWT providers an owner scope trusts.
pub trait TrustedProviders: Send + Sync {
    fn of(&self, owner: Option<OrgId>) -> Vec<Arc<LoadedProvider>>;
}

impl<R: IdentityRepo> TrustedProviders for IdentityDirectory<R> {
    fn of(&self, owner: Option<OrgId>) -> Vec<Arc<LoadedProvider>> {
        self.jwt_providers_of(owner)
    }
}

/// Why a managed identity was refused.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ManagedIdentityError {
    #[error("no such managed agent")]
    UnknownAgent,
    #[error("the agent is disabled or has no managed identity")]
    NotManaged,
    #[error("{0}")]
    Denied(IdentityDenied),
    #[error("the token was refused: {0:?}")]
    Token(JwtRejection),
    #[error("the route is not open to a managed identity")]
    RouteNotAllowed,
    #[error("the identity service is unavailable")]
    Unavailable,
}

impl From<IdentityDenied> for ManagedIdentityError {
    fn from(denied: IdentityDenied) -> Self {
        ManagedIdentityError::Denied(denied)
    }
}

impl From<AgentIdentityError> for ManagedIdentityError {
    fn from(error: AgentIdentityError) -> Self {
        tracing::error!(%error, "agent identity storage failed");
        ManagedIdentityError::Unavailable
    }
}

/// Who a verified token stands for and the agent it acts as.
#[derive(Debug, Clone, PartialEq)]
pub struct ManagedCaller {
    pub agent: AgentId,
    /// The agent's owner: `None` for a gateway-wide agent.
    pub owner: Option<OrgId>,
    pub subject: AgentSubject,
}

pub struct ManagedIdentityVerifier<P, J, R> {
    providers: P,
    jwks: J,
    repo: R,
}

impl<P, J, R> ManagedIdentityVerifier<P, J, R>
where
    P: TrustedProviders,
    J: JwksSource,
    R: AgentIdentityRepo,
{
    pub fn new(providers: P, jwks: J, repo: R) -> Self {
        Self {
            providers,
            jwks,
            repo,
        }
    }

    /// The agent a token presents itself as: the one whose binding names the application the
    /// token claims (`iss`, `tid`, `azp`). Nothing here trusts the token; `authenticate` verifies it.
    pub async fn agent_named(&self, token: &SecretValue) -> Option<AgentId> {
        let claims = litellm_util::jws::unverified_payload(token.expose())?;
        let text = |name: &str| claims.get(name).and_then(serde_json::Value::as_str);
        match self
            .repo
            .agent_of_application(text("iss")?, text("tid")?, text("azp")?)
            .await
        {
            Ok(agent) => agent,
            Err(error) => {
                tracing::error!(%error, "the agent of an application could not be read");
                None
            }
        }
    }

    /// The caller a bearer `token` stands for when it presents itself as `agent` on `path`.
    /// The route allowlist is judged first: a managed identity never reaches another route.
    pub async fn authenticate(
        &self,
        agent: AgentId,
        path: &str,
        token: &SecretValue,
        now: Timestamp,
    ) -> Result<ManagedCaller, ManagedIdentityError> {
        if !route_allowed(path) {
            return Err(ManagedIdentityError::RouteNotAllowed);
        }
        let row = self
            .repo
            .agent(agent)
            .await?
            .ok_or(ManagedIdentityError::UnknownAgent)?;
        let binding = managed_binding(&row)?;
        let provider = self.trusted_for(&row, &binding.issuer, token)?;
        let ProviderConfig::Jwt(cfg) = &provider.config else {
            return Err(IdentityDenied::UntrustedIssuer.into());
        };
        let verified = self
            .jwks
            .verify_jwt(&provider.row, cfg, token, now)
            .await
            .map_err(|rejection| match rejection {
                JwtRejection::JwksUnavailable => ManagedIdentityError::Unavailable,
                other => ManagedIdentityError::Token(other),
            })?;
        let subject = classify(binding, &verified.claims, row.mode)?;
        if let AgentSubject::Delegated { oid } = &subject {
            let known = self
                .repo
                .verified_subject(&binding.issuer, &binding.tenant_id, oid)
                .await?;
            if !known {
                return Err(IdentityDenied::UnverifiedSubject.into());
            }
        }
        // The binding may have been rewritten or removed while the token was judged.
        let current = self
            .repo
            .agent(agent)
            .await?
            .ok_or(ManagedIdentityError::UnknownAgent)?;
        let unchanged = current.enabled
            && current
                .binding
                .as_ref()
                .is_some_and(|b| b.active && b.revision == binding.revision);
        if !unchanged {
            return Err(IdentityDenied::StaleRevision.into());
        }
        self.repo
            .touch_authenticated(agent, binding.revision)
            .await?;
        Ok(ManagedCaller {
            agent,
            owner: row.owner,
            subject,
        })
    }

    /// The provider of the agent's owner scope whose issuer is the binding's and which accepts the
    /// token's audience; nothing outside the owner scope is looked at.
    fn trusted_for(
        &self,
        row: &ManagedAgentRow,
        issuer: &str,
        token: &SecretValue,
    ) -> Result<Arc<LoadedProvider>, ManagedIdentityError> {
        let audiences = self
            .jwks
            .peek(token)
            .filter(|peeked| peeked.issuer == issuer)
            .map(|peeked| peeked.audiences)
            .ok_or(IdentityDenied::UntrustedIssuer)?;
        self.providers
            .of(row.owner)
            .into_iter()
            .find(|provider| match &provider.config {
                ProviderConfig::Jwt(cfg) => {
                    cfg.issuer == issuer && audiences.iter().any(|a| *a == cfg.audience)
                }
                _ => false,
            })
            .ok_or_else(|| IdentityDenied::UntrustedIssuer.into())
    }
}

/// The binding of an enabled managed agent; anything else is refused.
fn managed_binding(
    row: &ManagedAgentRow,
) -> Result<&litellm_domain::platform::agent::identity::IdentityBinding, ManagedIdentityError> {
    match (&row.binding, row.enabled && row.identity_managed) {
        (Some(binding), true) => Ok(binding),
        _ => Err(ManagedIdentityError::NotManaged),
    }
}

/// One issuer an owner scope trusts for its managed agents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedIssuer {
    pub provider: litellm_domain::ids::IdentityProviderId,
    pub issuer: String,
    pub audience: String,
}

/// The identity status of an agent as the management API shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct IdentityStatus {
    pub identity_managed: bool,
    pub enabled: bool,
    pub execution_mode: &'static str,
    pub binding: Option<litellm_domain::platform::agent::identity::IdentityBinding>,
}

/// Management reads of the managed identities.
pub struct AgentIdentityAdmin<P, R> {
    providers: P,
    repo: R,
}

fn allowed(actor: &Actor, owner: Option<OrgId>) -> bool {
    crate::platform::allowed(actor, Action::Read(AdminResource::Agents), owner)
}

impl<P: TrustedProviders, R: AgentIdentityRepo> AgentIdentityAdmin<P, R> {
    pub fn new(providers: P, repo: R) -> Self {
        Self { providers, repo }
    }

    /// The issuers the owner scope `owner` trusts (the platform's for `None`, the organization's
    /// own for `Some`); a caller who may not read agents of that owner finds nothing.
    pub fn issuers(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> Result<Vec<TrustedIssuer>, AdminFailure> {
        if !allowed(actor, owner) {
            return Err(AdminFailure::NotFound);
        }
        Ok(self
            .providers
            .of(owner)
            .iter()
            .filter_map(|p| match &p.config {
                ProviderConfig::Jwt(cfg) => Some(TrustedIssuer {
                    provider: p.row.id,
                    issuer: cfg.issuer.clone(),
                    audience: cfg.audience.clone(),
                }),
                _ => None,
            })
            .collect())
    }

    /// The identity status of agent `id`; an agent the caller may not read is a missing one.
    pub async fn status(&self, actor: &Actor, id: AgentId) -> Result<IdentityStatus, AdminFailure> {
        let row = self
            .repo
            .agent(id)
            .await
            .map_err(|error| {
                tracing::error!(%error, "agent identity storage failed");
                AdminFailure::Persistence
            })?
            .ok_or(AdminFailure::NotFound)?;
        if !allowed(actor, row.owner) {
            return Err(AdminFailure::NotFound);
        }
        Ok(IdentityStatus {
            identity_managed: row.identity_managed,
            enabled: row.enabled,
            execution_mode: row.mode.as_str(),
            binding: row.binding,
        })
    }
}

/// What the HTTP layer needs from the identity reads.
pub trait AgentIdentityFlows: Send + Sync + 'static {
    fn issuers(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> Result<Vec<TrustedIssuer>, AdminFailure>;

    fn status(
        &self,
        actor: &Actor,
        id: AgentId,
    ) -> impl std::future::Future<Output = Result<IdentityStatus, AdminFailure>> + Send;
}

impl<P: TrustedProviders + 'static, R: AgentIdentityRepo + 'static> AgentIdentityFlows
    for AgentIdentityAdmin<P, R>
{
    fn issuers(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> Result<Vec<TrustedIssuer>, AdminFailure> {
        AgentIdentityAdmin::issuers(self, actor, owner)
    }

    async fn status(&self, actor: &Actor, id: AgentId) -> Result<IdentityStatus, AdminFailure> {
        AgentIdentityAdmin::status(self, actor, id).await
    }
}
