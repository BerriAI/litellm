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
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::identity::jwt::JwtRejection;
use litellm_domain::identity::provider::ProviderConfig;
use litellm_domain::ids::{AgentId, EventId, OrgId};
use litellm_domain::platform::agent::identity::{
    AgentSubject, IdentityDenied, classify, route_allowed,
};
use litellm_domain::platform::agent::record::ExecutionMode;
pub use litellm_ports::agent_identity::BindingDraft;
use litellm_ports::agent_identity::{
    AgentIdentityAdminRepo, AgentIdentityError, AgentIdentityRepo, BindingWriteError,
    ManagedAgentRow,
};
use litellm_ports::clock::IdGen;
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
                    cfg.issuer == issuer && audiences.contains(&cfg.audience)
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

/// Management reads and writes of the managed identities.
pub struct AgentIdentityAdmin<P, R, W, G> {
    providers: P,
    repo: R,
    writer: W,
    ids: G,
}

fn allowed(actor: &Actor, owner: Option<OrgId>) -> bool {
    crate::platform::allowed(actor, Action::Read(AdminResource::Agents), owner)
}

/// Binding an identity stays with the agent's organization (or the platform for a global agent):
/// a team's or a user's write grant on a stored definition does not reach it.
fn may_write(actor: &Actor, owner: Option<OrgId>) -> bool {
    crate::platform::allowed(actor, Action::Write(AdminResource::Agents), owner)
}

/// Whether `actor` may read the agent of `row`, judged against the agent itself: its
/// organization and, for a stored definition, its team and user, the target `AgentSpec::target`
/// gives the agent registry (§8.23.7.1), so the reader of a team's or a user's definition reads its
/// identity status as it reads the definition.
fn readable(actor: &Actor, row: &ManagedAgentRow) -> bool {
    let target = Target {
        org: row.owner,
        team: row.owner_team,
        owner_user: row.owner_user,
        ..Target::default()
    };
    let read = Action::Read(AdminResource::Agents);
    matches!(authorize(&actor.subject, &read, &target), Decision::Allow)
}

/// The most roles or scopes one binding lists, and the longest text of any field of it.
const MAX_LISTED: usize = 64;
const MAX_TEXT: usize = 256;

fn field(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![crate::admin::failure::FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

fn text_ok(text: &str) -> bool {
    !text.trim().is_empty() && text.chars().count() <= MAX_TEXT
}

fn list_ok(list: &[String]) -> bool {
    list.len() <= MAX_LISTED && list.iter().all(|item| text_ok(item))
}

fn write_failure(error: BindingWriteError) -> AdminFailure {
    match error {
        BindingWriteError::NotFound => AdminFailure::NotFound,
        BindingWriteError::Duplicate => AdminFailure::Conflict,
        BindingWriteError::Db(detail) => {
            tracing::error!(%detail, "agent identity storage failed");
            AdminFailure::Persistence
        }
    }
}

impl<P, R, W, G> AgentIdentityAdmin<P, R, W, G>
where
    P: TrustedProviders,
    R: AgentIdentityRepo,
    W: AgentIdentityAdminRepo,
    G: IdGen,
{
    pub fn new(providers: P, repo: R, writer: W, ids: G) -> Self {
        Self {
            providers,
            repo,
            writer,
            ids,
        }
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

    async fn load(&self, id: AgentId) -> Result<ManagedAgentRow, AdminFailure> {
        self.repo
            .agent(id)
            .await
            .map_err(|error| {
                tracing::error!(%error, "agent identity storage failed");
                AdminFailure::Persistence
            })?
            .ok_or(AdminFailure::NotFound)
    }

    /// The identity status of agent `id`; an agent the caller may not read is a missing one.
    pub async fn status(&self, actor: &Actor, id: AgentId) -> Result<IdentityStatus, AdminFailure> {
        let row = self.load(id).await?;
        if !readable(actor, &row) {
            return Err(AdminFailure::NotFound);
        }
        Ok(status_of(row))
    }

    /// The agent `id` when the caller may write it: one it cannot read is a missing one, one it
    /// can read but not write is refused.
    async fn writable(&self, actor: &Actor, id: AgentId) -> Result<ManagedAgentRow, AdminFailure> {
        let row = self.load(id).await?;
        if !readable(actor, &row) {
            return Err(AdminFailure::NotFound);
        }
        if !may_write(actor, row.owner) {
            return Err(AdminFailure::Forbidden);
        }
        Ok(row)
    }

    /// Binds the agent to the application `draft` names, or rewrites its binding (rotation); the
    /// binding's revision rises either way, so a token judged against the earlier one is refused.
    /// The issuer must be one the agent's owner scope trusts, and an autonomous agent needs the
    /// service principal that its tokens' `oid` is matched against.
    pub async fn bind(
        &self,
        actor: &Actor,
        id: AgentId,
        draft: BindingDraft,
    ) -> Result<IdentityStatus, AdminFailure> {
        let row = self.writable(actor, id).await?;
        if draft.provider != "entra" {
            return Err(field("provider", "is entra"));
        }
        for (path, value) in [
            ("issuer", &draft.issuer),
            ("tenant_id", &draft.tenant_id),
            ("client_id", &draft.client_id),
        ] {
            if !text_ok(value) {
                return Err(field(path, "must be 1 to 256 characters"));
            }
        }
        if draft
            .service_principal_id
            .as_deref()
            .is_some_and(|sp| !text_ok(sp))
        {
            return Err(field("service_principal_id", "must be 1 to 256 characters"));
        }
        if row.mode == ExecutionMode::Autonomous && draft.service_principal_id.is_none() {
            return Err(field(
                "service_principal_id",
                "an autonomous agent needs the service principal object id",
            ));
        }
        if !list_ok(&draft.required_roles) {
            return Err(field(
                "required_roles",
                "at most 64 names of 1 to 256 characters",
            ));
        }
        if !list_ok(&draft.required_scopes) {
            return Err(field(
                "required_scopes",
                "at most 64 names of 1 to 256 characters",
            ));
        }
        let trusted =
            self.providers.of(row.owner).iter().any(
                |p| matches!(&p.config, ProviderConfig::Jwt(cfg) if cfg.issuer == draft.issuer),
            );
        if !trusted {
            return Err(field("issuer", "is not trusted for this agent's owner"));
        }
        let audit = crate::admin::tenancy::audit_entry(actor, EventId::new(self.ids.ulid()));
        self.writer
            .bind(&audit, id, row.owner, &draft)
            .await
            .map_err(write_failure)?;
        self.status(actor, id).await
    }

    /// Ends the agent's binding: its tokens are refused from now on and the agent is disabled.
    pub async fn unbind(&self, actor: &Actor, id: AgentId) -> Result<(), AdminFailure> {
        let row = self.writable(actor, id).await?;
        let audit = crate::admin::tenancy::audit_entry(actor, EventId::new(self.ids.ulid()));
        self.writer
            .unbind(&audit, id, row.owner)
            .await
            .map_err(write_failure)
    }
}

fn status_of(row: ManagedAgentRow) -> IdentityStatus {
    IdentityStatus {
        identity_managed: row.identity_managed,
        enabled: row.enabled,
        execution_mode: row.mode.as_str(),
        binding: row.binding,
    }
}

/// What the HTTP layer needs from the identity use cases.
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

    fn bind(
        &self,
        actor: &Actor,
        id: AgentId,
        draft: BindingDraft,
    ) -> impl std::future::Future<Output = Result<IdentityStatus, AdminFailure>> + Send;

    fn unbind(
        &self,
        actor: &Actor,
        id: AgentId,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;
}

impl<P, R, W, G> AgentIdentityFlows for AgentIdentityAdmin<P, R, W, G>
where
    P: TrustedProviders + 'static,
    R: AgentIdentityRepo + 'static,
    W: AgentIdentityAdminRepo + 'static,
    G: IdGen + 'static,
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

    async fn bind(
        &self,
        actor: &Actor,
        id: AgentId,
        draft: BindingDraft,
    ) -> Result<IdentityStatus, AdminFailure> {
        AgentIdentityAdmin::bind(self, actor, id, draft).await
    }

    async fn unbind(&self, actor: &Actor, id: AgentId) -> Result<(), AdminFailure> {
        AgentIdentityAdmin::unbind(self, actor, id).await
    }
}
