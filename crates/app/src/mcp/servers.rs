//! Management of MCP servers (design §8.10.15, plan P7 Task 30): creation, listing, update,
//! deletion and the submission workflow. A global server is written by a platform administrator;
//! an organization server by that organization's administrators. A member submits an
//! organization server for review: it is stored `pending_review`, which no principal can see or
//! reach, until an administrator of the organization approves it.

use std::future::Future;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::authz::{Action, AdminResource, Decision, Role, RoleScope, Target, authorize};
use litellm_domain::ids::{CredentialId, EventId, McpServerId, ModelGroupId, OrgId, UserId};
use litellm_domain::mcp::auth::{CredentialFacts, JWT_SIGNER_MAX_TTL_SECS, UpstreamAuth};
use litellm_domain::mcp::server::{
    ApprovalStatus, LinkedClientFacts, McpServerDef, ServerInvalid, ServerWriteContext,
    validate_server,
};
use litellm_domain::money::Money;
use litellm_ports::clock::IdGen;
pub use litellm_ports::config::McpServerRow;
use litellm_ports::config::{ServerFeatures, ServerSettings};
use litellm_ports::idempotency::{IdempotencyKey, principal_id};
pub use litellm_ports::mcp::{LinkedClientChange, LinkedClientWrite, ServerCredentialRefs};
use litellm_ports::mcp::{McpServerRepo, ServerRepoError, SigningKeyRepo, SigningKeyState};
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::Actor;
use rust_decimal::Decimal;

use super::server_credentials::{SecretFailure, ServerSecrets, signing_jwk};
use crate::admin::tenancy::audit_entry;
pub use crate::agents::service::{CredentialEdit, IdempotencyRequest};
use crate::platform::{acting_user, admin_reach, allowed};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ServerAdminError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error(transparent)]
    Invalid(ServerInvalid),
    #[error("a server with this name already exists")]
    NameTaken,
    #[error("another server already uses this short prefix")]
    PrefixTaken,
    #[error("the server changed since it was read")]
    VersionConflict,
    #[error("the settings are not valid: {0}")]
    InvalidSettings(&'static str),
    #[error("the server is not waiting for a decision")]
    NotReviewable,
    #[error("a stdio server cannot be submitted")]
    StdioSubmission,
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    #[error("a stdio server is not probed")]
    NotTestable,
    #[error("the server has no credential the administrator can use")]
    PinRequiresCredential,
    /// The referenced credential does not exist, belongs to a user, or the actor may not use it;
    /// the three read the same so that a refusal reveals nothing about the credential.
    #[error("the credential does not exist or cannot be used by the caller")]
    CredentialUnavailable,
    /// A JWT signer server changes its signing credential only through two-phase key rotation
    /// (`/admin/v1/mcp-servers/{id}/signing-keys`, then `.../signing-keys/promote`).
    #[error("the signing credential of a jwt_signer server changes only through key rotation")]
    SigningKeyRotationRequired,
    #[error("the server already has an upstream OAuth client")]
    OauthClientExists,
    #[error("the request is too large")]
    TooLarge,
    /// The client secret a draft registered cannot be stored as a credential of the saved server;
    /// the draft is kept so that the client can be registered again.
    #[error("the client registered for the draft cannot be saved")]
    DraftClientUnusable,
    /// A signing key is rotated only on a `jwt_signer` server.
    #[error("the server does not sign tokens")]
    NotJwtSigner,
    /// The credential cannot sign for the server: not a private key bound to its owner, no `kid`,
    /// not RSA of at least 2048 bits, or a `kid` the server already uses.
    #[error("the credential cannot be a signing key: {0}")]
    SigningKeyUnusable(&'static str),
    #[error("the server already has a next signing key")]
    NextKeyExists,
    #[error("the server has no next signing key to promote")]
    NoNextKey,
    /// The credential is the current key of a server or was a next or retired key already: a
    /// retired private key never signs again.
    #[error("the credential is or was a signing key already")]
    SigningKeyTaken,
    #[error("the upstream check failed: {0}")]
    ProbeFailed(&'static str),
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<ServerRepoError> for ServerAdminError {
    fn from(error: ServerRepoError) -> ServerAdminError {
        match error {
            ServerRepoError::NotFound => ServerAdminError::NotFound,
            ServerRepoError::NameTaken => ServerAdminError::NameTaken,
            ServerRepoError::PrefixTaken => ServerAdminError::PrefixTaken,
            ServerRepoError::VersionConflict => ServerAdminError::VersionConflict,
            ServerRepoError::OauthClientExists => ServerAdminError::OauthClientExists,
            ServerRepoError::NextKeyExists => ServerAdminError::NextKeyExists,
            ServerRepoError::NoNextKey => ServerAdminError::NoNextKey,
            ServerRepoError::SigningKeyTaken => ServerAdminError::SigningKeyTaken,

            ServerRepoError::InvalidSettings => {
                ServerAdminError::InvalidSettings("sampling_default_model_group")
            }
            ServerRepoError::NotReviewable => ServerAdminError::NotReviewable,
            ServerRepoError::IdempotencyMismatch => ServerAdminError::IdempotencyMismatch,
            ServerRepoError::Db(detail) => {
                tracing::error!(event = "mcp_server_store_failed", %detail);
                ServerAdminError::Unavailable
            }
        }
    }
}

/// The body field a server write states its default per-call price in, by its Python name
/// (`mcp_server_cost_info.default_cost_per_query`, user ruling 2026-12-06, ruling 108).
pub const DEFAULT_PRICE_FIELD: &str = "default_cost_per_query";

/// A default per-call price as stated: never negative; an explicit 0.0 is a free server.
pub(crate) fn stated_default_price(price: Money) -> Result<Money, ServerAdminError> {
    if price.amount() < Decimal::ZERO {
        return Err(ServerAdminError::InvalidSettings(DEFAULT_PRICE_FIELD));
    }
    Ok(price)
}

/// Stating or changing the default per-call price of a server owned by `owner` writes its `*`
/// price row, so it needs `mcp-tool-prices` write there (rulings 108, 116; I75), beside the
/// server write itself.
pub(crate) fn check_price_write(
    actor: &Actor,
    owner: Option<OrgId>,
) -> Result<(), ServerAdminError> {
    check(actor, Action::Write(AdminResource::McpToolPrices), owner)
}

/// The idempotency key of `actor` for a request digest.
pub(crate) fn idempotency_key(
    actor: &Actor,
    request: Option<IdempotencyRequest>,
) -> Option<IdempotencyKey> {
    request.map(|request| IdempotencyKey {
        principal_id: principal_id(actor),
        key: request.key,
        request_sha256: request.request_sha256,
    })
}

/// The settings of a server a write changes; a field that is absent keeps its value. `rpm` and
/// `max_concurrent_requests` take `Some(None)` to remove the limit, and the default model group
/// takes `Some(None)` to clear it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServerSettingsPatch {
    pub allow_sampling: Option<bool>,
    pub allow_elicitation: Option<bool>,
    pub sampling_default_model_group: Option<Option<ModelGroupId>>,
    pub retry_read_only: Option<bool>,
    pub timeout: Option<Duration>,
    pub rpm: Option<Option<u64>>,
    pub max_concurrent_requests: Option<Option<u32>>,
    /// A new default per-call price, the server's `*` price row; `None` keeps the price there is
    /// (ruling 108).
    pub default_price: Option<Money>,
}

/// What an update does with the two credential references of a server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerCredentialEdits {
    pub credential: CredentialEdit,
    pub variables: CredentialEdit,
    /// A new linked client for a `client_credentials` server with `private_key_jwt` or `none`;
    /// `None` keeps the one there is.
    pub client: Option<LinkedClientWrite>,
}

/// The longest call timeout an administrator may set.
const MAX_TIMEOUT: Duration = Duration::from_secs(3600);

impl ServerSettingsPatch {
    /// `current` with this patch applied, or why the result is not acceptable.
    pub fn apply(&self, current: &ServerSettings) -> Result<ServerSettings, ServerAdminError> {
        let features = ServerFeatures {
            allow_sampling: self
                .allow_sampling
                .unwrap_or(current.features.allow_sampling),
            allow_elicitation: self
                .allow_elicitation
                .unwrap_or(current.features.allow_elicitation),
            sampling_default_model_group: self
                .sampling_default_model_group
                .unwrap_or(current.features.sampling_default_model_group),
            retry_read_only: self
                .retry_read_only
                .unwrap_or(current.features.retry_read_only),
        };
        let settings = ServerSettings {
            features,
            timeout: self.timeout.unwrap_or(current.timeout),
            rpm: self.rpm.unwrap_or(current.rpm),
            max_concurrent_requests: self
                .max_concurrent_requests
                .unwrap_or(current.max_concurrent_requests),
        };
        if settings.timeout.is_zero() || settings.timeout > MAX_TIMEOUT {
            return Err(ServerAdminError::InvalidSettings("timeout_ms"));
        }
        if settings.rpm == Some(0) {
            return Err(ServerAdminError::InvalidSettings("rpm"));
        }
        if settings.max_concurrent_requests == Some(0) {
            return Err(ServerAdminError::InvalidSettings("max_concurrent_requests"));
        }
        Ok(settings)
    }
}

pub trait ServerFlows: Send + Sync + 'static {
    /// The servers of the caller's visible scope (ruling 81: a platform reader sees the global and
    /// every organization's servers), narrowed to the organization `org` when one is named.
    fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<McpServerRow>, ServerAdminError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> impl Future<Output = Result<McpServerRow, ServerAdminError>> + Send;

    /// Creates a server; a key that made a server before answers with that server's id.
    /// Each credential reference must be one the actor may use and of the server's owner: the
    /// auth credential of a kind the auth variant takes, the variables credential an
    /// `integration_secret`.
    fn create(
        &self,
        actor: &Actor,
        def: McpServerDef,
        default_price: Money,
        credentials: ServerCredentialRefs,
        idempotency: Option<IdempotencyRequest>,
    ) -> impl Future<Output = Result<McpServerId, ServerAdminError>> + Send;

    /// A member's proposal of an organization server; the result is `pending_review`.
    fn submit(
        &self,
        actor: &Actor,
        def: McpServerDef,
        default_price: Money,
        credentials: ServerCredentialRefs,
        idempotency: Option<IdempotencyRequest>,
    ) -> impl Future<Output = Result<McpServerId, ServerAdminError>> + Send;

    /// Writes the mutable part of `def`; the owner, name, transport and specs of a server never
    /// change. A JWT signer server keeps its credential: changing it is a key rotation.
    fn update(
        &self,
        actor: &Actor,
        id: McpServerId,
        def: McpServerDef,
        credentials: ServerCredentialEdits,
        patch: ServerSettingsPatch,
        expected_version: u64,
    ) -> impl Future<Output = Result<McpServerRow, ServerAdminError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> impl Future<Output = Result<(), ServerAdminError>> + Send;

    fn review(
        &self,
        actor: &Actor,
        id: McpServerId,
        approve: bool,
        notes: Option<String>,
    ) -> impl Future<Output = Result<McpServerRow, ServerAdminError>> + Send;
}

pub struct ServerService<R, G> {
    repo: R,
    ids: G,
}

impl<R: McpServerRepo, G: IdGen> ServerService<R, G> {
    /// Whether `actor` may submit a server into `org` on their own behalf. A platform or organization
    /// administrator is judged at the organization; a member (or team administrator) acts through a
    /// team they hold a role in, and that team must belong to `org`: a team role says nothing about
    /// another organization.
    async fn may_submit(
        &self,
        actor: &Actor,
        org: OrgId,
        by: UserId,
    ) -> Result<(), ServerAdminError> {
        let judged = |team| {
            let target = Target {
                org: Some(org),
                team,
                owner_user: Some(by),
                ..Target::default()
            };
            matches!(
                authorize(&actor.subject, &Action::McpSubmit, &target),
                Decision::Allow
            )
        };
        if judged(None) {
            return Ok(());
        }
        for grant in &actor.subject.grants {
            let (Role::Member | Role::TeamAdmin, RoleScope::Team(team)) = (grant.role, grant.scope)
            else {
                continue;
            };
            if self.repo.team_org(team).await? == Some(org) && judged(Some(team)) {
                return Ok(());
            }
        }
        Err(ServerAdminError::Forbidden)
    }

    pub fn new(repo: R, ids: G) -> ServerService<R, G> {
        ServerService { repo, ids }
    }

    /// The facts of a credential `actor` puts on a server. A credential that does not exist, that
    /// belongs to a user or that the actor may not write is unavailable: seeing a credential does
    /// not grant using it, and every refusal reads the same.
    async fn usable_credential(
        &self,
        actor: &Actor,
        id: Option<CredentialId>,
    ) -> Result<Option<CredentialFacts>, ServerAdminError> {
        let Some(id) = id else {
            return Ok(None);
        };
        match self.repo.credential(id).await? {
            Some(found)
                if found.owner_user.is_none()
                    && allowed(
                        actor,
                        Action::Write(AdminResource::Credentials),
                        found.owner_org,
                    ) =>
            {
                Ok(Some(CredentialFacts {
                    kind: found.kind,
                    owner_org: found.owner_org,
                }))
            }
            _ => Err(ServerAdminError::CredentialUnavailable),
        }
    }

    /// The facts of the credentials and the client a create or submission references.
    async fn usable_refs(
        &self,
        actor: &Actor,
        refs: &ServerCredentialRefs,
    ) -> Result<ReferencedFacts, ServerAdminError> {
        Ok(ReferencedFacts {
            credential: self.usable_credential(actor, refs.credential).await?,
            variables: self.usable_credential(actor, refs.variables).await?,
            linked_client: match &refs.client {
                LinkedClientChange::Replace(write) => Some(LinkedClientFacts {
                    credential: self.usable_credential(actor, write.credential).await?,
                }),
                LinkedClientChange::Keep | LinkedClientChange::Remove => None,
            },
        })
    }

    /// The facts of a reference that is already stored: it was checked when it was set.
    async fn stored_facts(
        &self,
        id: Option<CredentialId>,
    ) -> Result<Option<CredentialFacts>, ServerAdminError> {
        let Some(id) = id else {
            return Ok(None);
        };
        Ok(self
            .repo
            .credential(id)
            .await?
            .map(|found| CredentialFacts {
                kind: found.kind,
                owner_org: found.owner_org,
            }))
    }

    /// The reference an update leaves in place of `stored` and its facts: a kept reference was
    /// checked when it was set, a new one must be usable by `actor`.
    async fn edited_credential(
        &self,
        actor: &Actor,
        edit: CredentialEdit,
        stored: Option<CredentialId>,
    ) -> Result<(Option<CredentialId>, Option<CredentialFacts>), ServerAdminError> {
        let credential = edit.apply(stored);
        let facts = match edit {
            CredentialEdit::Set(_) => self.usable_credential(actor, credential).await?,
            CredentialEdit::Keep | CredentialEdit::Clear => self.stored_facts(credential).await?,
        };
        Ok((credential, facts))
    }
}

pub(crate) fn check(
    actor: &Actor,
    action: Action,
    owner: Option<OrgId>,
) -> Result<(), ServerAdminError> {
    if allowed(actor, action, owner) {
        Ok(())
    } else {
        Err(ServerAdminError::Forbidden)
    }
}

/// The visible scope a management list of MCP rows of `resource` reads (`admin_reach`, the
/// visible-scope SSOT), with `org` as a narrowing filter inside it. Naming an organization the
/// caller cannot read, or reading no organization at all, is `None`: the list is refused.
pub(crate) fn admin_list_reach(
    actor: &Actor,
    resource: AdminResource,
    org: Option<OrgId>,
) -> Option<AdminReach> {
    if org.is_some_and(|org| !allowed(actor, Action::Read(resource), Some(org))) {
        return None;
    }
    admin_reach(actor, resource)
}

/// What the write path looked up about the credentials and the linked client of a server.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ReferencedFacts {
    pub(crate) credential: Option<CredentialFacts>,
    pub(crate) variables: Option<CredentialFacts>,
    pub(crate) linked_client: Option<LinkedClientFacts>,
}

/// The write rules of a server definition as the actor's role sees them, with what `facts` tells
/// of the credentials and the client it references.
pub(crate) fn validate(
    actor: &Actor,
    def: &McpServerDef,
    facts: ReferencedFacts,
) -> Result<(), ServerAdminError> {
    let ctx = ServerWriteContext {
        platform_admin: allowed(actor, Action::Write(AdminResource::McpServers), None),
        credential: facts.credential,
        variables_credential: facts.variables,
        linked_client: facts.linked_client,
        login_idp_saml: false,
    };
    validate_server(def, &ctx).map_err(ServerAdminError::Invalid)
}

/// A row the actor may not read is as absent as one that does not exist.
pub(crate) async fn visible<R: McpServerRepo>(
    repo: &R,
    actor: &Actor,
    id: McpServerId,
) -> Result<McpServerRow, ServerAdminError> {
    let row = repo.get(id).await?.ok_or(ServerAdminError::NotFound)?;
    allowed(
        actor,
        Action::Read(AdminResource::McpServers),
        row.def.owner_org,
    )
    .then_some(row)
    .ok_or(ServerAdminError::NotFound)
}

impl<R: McpServerRepo + 'static, G: IdGen + 'static> ServerFlows for ServerService<R, G> {
    async fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> Result<Vec<McpServerRow>, ServerAdminError> {
        let reach = admin_list_reach(actor, AdminResource::McpServers, org)
            .ok_or(ServerAdminError::Forbidden)?;
        Ok(self.repo.list_visible(&reach, org).await?)
    }

    async fn get(&self, actor: &Actor, id: McpServerId) -> Result<McpServerRow, ServerAdminError> {
        visible(&self.repo, actor, id).await
    }

    async fn create(
        &self,
        actor: &Actor,
        mut def: McpServerDef,
        default_price: Money,
        credentials: ServerCredentialRefs,
        idempotency: Option<IdempotencyRequest>,
    ) -> Result<McpServerId, ServerAdminError> {
        check(
            actor,
            Action::Write(AdminResource::McpServers),
            def.owner_org,
        )?;
        check_price_write(actor, def.owner_org)?;
        let by = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        def.approval_status = ApprovalStatus::Active;
        let default_price = stated_default_price(default_price)?;
        let facts = self.usable_refs(actor, &credentials).await?;
        validate(actor, &def, facts)?;
        let id = McpServerId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let key = idempotency_key(actor, idempotency);
        Ok(self
            .repo
            .create(
                &audit,
                id,
                &def,
                default_price,
                &credentials,
                by,
                None,
                key.as_ref(),
            )
            .await?)
    }

    async fn submit(
        &self,
        actor: &Actor,
        mut def: McpServerDef,
        default_price: Money,
        credentials: ServerCredentialRefs,
        idempotency: Option<IdempotencyRequest>,
    ) -> Result<McpServerId, ServerAdminError> {
        let Some(org) = def.owner_org else {
            return Err(ServerAdminError::Forbidden);
        };
        let by = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        self.may_submit(actor, org, by).await?;
        if def.transport == litellm_domain::mcp::server::UpstreamTransport::Stdio {
            return Err(ServerAdminError::StdioSubmission);
        }
        def.approval_status = ApprovalStatus::PendingReview;
        let default_price = stated_default_price(default_price)?;
        let facts = self.usable_refs(actor, &credentials).await?;
        validate(actor, &def, facts)?;
        let id = McpServerId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let key = idempotency_key(actor, idempotency);
        Ok(self
            .repo
            .create(
                &audit,
                id,
                &def,
                default_price,
                &credentials,
                by,
                None,
                key.as_ref(),
            )
            .await?)
    }

    async fn update(
        &self,
        actor: &Actor,
        id: McpServerId,
        def: McpServerDef,
        credentials: ServerCredentialEdits,
        patch: ServerSettingsPatch,
        expected_version: u64,
    ) -> Result<McpServerRow, ServerAdminError> {
        let current = visible(&self.repo, actor, id).await?;
        check(
            actor,
            Action::Write(AdminResource::McpServers),
            current.def.owner_org,
        )?;
        let by = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        let settings = patch.apply(&current.settings())?;
        let default_price = patch.default_price.map(stated_default_price).transpose()?;
        if default_price.is_some() {
            check_price_write(actor, current.def.owner_org)?;
        }
        let stored = current.credential_id;
        if credentials.credential.apply(stored) != stored
            && matches!(current.def.auth, UpstreamAuth::JwtSigner { .. })
        {
            return Err(ServerAdminError::SigningKeyRotationRequired);
        }
        let (credential, credential_facts) = self
            .edited_credential(actor, credentials.credential, stored)
            .await?;
        let (variables, variables_facts) = self
            .edited_credential(
                actor,
                credentials.variables,
                current.variables_credential_id,
            )
            .await?;
        let current_linked = current.def.auth.linked_client().is_some();
        let kept_client = current.oauth_client.clone();
        let merged = McpServerDef {
            alias: def.alias,
            short_prefix: def.short_prefix,
            url: def.url,
            protocol: def.protocol,
            auth: def.auth,
            static_headers: def.static_headers,
            forward_headers: def.forward_headers,
            visibility: def.visibility,
            network_exposure: def.network_exposure,
            ..current.def
        };
        let (client, linked_client) = match (credentials.client, merged.auth.linked_client()) {
            (Some(write), _) => {
                let facts = LinkedClientFacts {
                    credential: self.usable_credential(actor, write.credential).await?,
                };
                (LinkedClientChange::Replace(write), Some(facts))
            }
            // Only a client this kind of auth linked is kept: a client registered for another auth
            // (an authorization code server's) never becomes the client_credentials client.
            (None, Some((method, _))) => {
                match kept_client.filter(|kept| current_linked && kept.auth_method == method) {
                    Some(kept) => (
                        LinkedClientChange::Keep,
                        Some(LinkedClientFacts {
                            credential: self.stored_facts(kept.credential_id).await?,
                        }),
                    ),
                    None => (LinkedClientChange::Keep, None),
                }
            }
            // The auth no longer takes a linked client: the one it had goes with it.
            (None, None) if current_linked => (LinkedClientChange::Remove, None),
            (None, None) => (LinkedClientChange::Keep, None),
        };
        validate(
            actor,
            &merged,
            ReferencedFacts {
                credential: credential_facts,
                variables: variables_facts,
                linked_client,
            },
        )?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .update(
                &audit,
                id,
                &merged,
                default_price,
                &ServerCredentialRefs {
                    credential,
                    variables,
                    client,
                },
                &settings,
                expected_version,
                by,
            )
            .await?)
    }

    async fn delete(&self, actor: &Actor, id: McpServerId) -> Result<(), ServerAdminError> {
        let current = visible(&self.repo, actor, id).await?;
        check(
            actor,
            Action::Write(AdminResource::McpServers),
            current.def.owner_org,
        )?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete(&audit, id).await?)
    }

    async fn review(
        &self,
        actor: &Actor,
        id: McpServerId,
        approve: bool,
        notes: Option<String>,
    ) -> Result<McpServerRow, ServerAdminError> {
        let current = visible(&self.repo, actor, id).await?;
        check(actor, Action::McpReviewSubmission, current.def.owner_org)?;
        // Approving puts the submitted default price in force (ruling 116).
        if approve {
            check_price_write(actor, current.def.owner_org)?;
        }
        let by = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .review(&audit, id, by, approve, notes.as_deref())
            .await?)
    }
}

/// The place of a signing key of a `jwt_signer` server in its rotation (design §8.10.9 E-JWT-4).
/// Only the current key signs; next and retired keys are published, never used to sign.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigningKeyRole {
    Current,
    Next,
    Retired,
}

impl SigningKeyRole {
    pub fn name(self) -> &'static str {
        match self {
            SigningKeyRole::Current => "current",
            SigningKeyRole::Next => "next",
            SigningKeyRole::Retired => "retired",
        }
    }
}

/// One signing key of a server as the management API shows it: the credential and its `kid`,
/// never key material. `kid` is `None` when the credential can no longer be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigningKeyView {
    pub role: SigningKeyRole,
    pub credential: CredentialId,
    pub kid: Option<String>,
    pub retired_at: Option<Timestamp>,
    pub publish_until: Option<Timestamp>,
}

/// The two-phase `kid` rotation of a `jwt_signer` server (design §8.10.9 E-JWT-4): an
/// administrator adds a next key, which is published but does not sign; promoting it makes it the
/// current, signing key and retires the old current key, whose public half stays published for
/// the overlap window. Reading needs read access to the server, the writes write access.
pub trait SigningKeyFlows: Send + Sync + 'static {
    /// The current key first, then the next key, then the retired keys newest first.
    fn signing_keys(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> impl Future<Output = Result<Vec<SigningKeyView>, ServerAdminError>> + Send;

    fn add_next_key(
        &self,
        actor: &Actor,
        server: McpServerId,
        credential: CredentialId,
    ) -> impl Future<Output = Result<Vec<SigningKeyView>, ServerAdminError>> + Send;

    fn promote_next_key(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> impl Future<Output = Result<Vec<SigningKeyView>, ServerAdminError>> + Send;
}

pub struct SigningKeyService<R, Sec, G> {
    repo: R,
    secrets: Sec,
    ids: G,
    overlap: Duration,
}

impl<R: McpServerRepo + SigningKeyRepo, Sec: ServerSecrets, G: IdGen> SigningKeyService<R, Sec, G> {
    /// `jwks_cache` is the longest time an upstream keeps a JWK Set (`[mcp]
    /// jwt_signer_jwks_cache`). A retired key stays published for the longest token lifetime plus
    /// that time, so that every token it signed before the promotion still verifies at an
    /// upstream that refreshed its JWK Set just before the promotion.
    pub fn new(
        repo: R,
        secrets: Sec,
        ids: G,
        jwks_cache: Duration,
    ) -> SigningKeyService<R, Sec, G> {
        SigningKeyService {
            repo,
            secrets,
            ids,
            overlap: Duration::from_secs(u64::from(JWT_SIGNER_MAX_TTL_SECS)) + jwks_cache,
        }
    }

    /// The `jwt_signer` server `id` the actor may write.
    async fn writable(
        &self,
        actor: &Actor,
        id: McpServerId,
    ) -> Result<(McpServerRow, UserId), ServerAdminError> {
        let row = visible(&self.repo, actor, id).await?;
        check(
            actor,
            Action::Write(AdminResource::McpServers),
            row.def.owner_org,
        )?;
        let by = acting_user(actor).ok_or(ServerAdminError::Forbidden)?;
        if !matches!(row.def.auth, UpstreamAuth::JwtSigner { .. }) {
            return Err(ServerAdminError::NotJwtSigner);
        }
        Ok((row, by))
    }

    /// The `kid` of `credential` as a signing key of `row`, or why it cannot sign for it.
    async fn usable_kid(
        &self,
        row: &McpServerRow,
        credential: CredentialId,
    ) -> Result<String, ServerAdminError> {
        let opened = match self.secrets.open_credential(row, credential).await {
            Ok(opened) => opened,
            Err(SecretFailure::Unavailable) => return Err(ServerAdminError::Unavailable),
            Err(SecretFailure::NotFound | SecretFailure::Invalid) => {
                return Err(ServerAdminError::SigningKeyUnusable("credential_id"));
            }
        };
        signing_jwk(&opened)
            .map(|(kid, _)| kid)
            .ok_or(ServerAdminError::SigningKeyUnusable(
                "rsa_private_key_with_kid",
            ))
    }

    async fn kid_of(&self, row: &McpServerRow, credential: CredentialId) -> Option<String> {
        let opened = self.secrets.open_credential(row, credential).await.ok()?;
        signing_jwk(&opened).map(|(kid, _)| kid)
    }

    async fn views(&self, row: &McpServerRow) -> Result<Vec<SigningKeyView>, ServerAdminError> {
        let mut views = Vec::new();
        if let Some(credential) = row.credential_id {
            views.push(SigningKeyView {
                role: SigningKeyRole::Current,
                credential,
                kid: self.kid_of(row, credential).await,
                retired_at: None,
                publish_until: None,
            });
        }
        for key in self.repo.signing_keys(row.id).await? {
            views.push(SigningKeyView {
                role: match key.state {
                    SigningKeyState::Next => SigningKeyRole::Next,
                    SigningKeyState::Retired => SigningKeyRole::Retired,
                },
                credential: key.credential,
                kid: self.kid_of(row, key.credential).await,
                retired_at: key.retired_at,
                publish_until: key.publish_until,
            });
        }
        Ok(views)
    }
}

impl<R, Sec, G> SigningKeyFlows for SigningKeyService<R, Sec, G>
where
    R: McpServerRepo + SigningKeyRepo + 'static,
    Sec: ServerSecrets + 'static,
    G: IdGen + 'static,
{
    async fn signing_keys(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<Vec<SigningKeyView>, ServerAdminError> {
        let row = visible(&self.repo, actor, server).await?;
        if !matches!(row.def.auth, UpstreamAuth::JwtSigner { .. }) {
            return Err(ServerAdminError::NotJwtSigner);
        }
        self.views(&row).await
    }

    async fn add_next_key(
        &self,
        actor: &Actor,
        server: McpServerId,
        credential: CredentialId,
    ) -> Result<Vec<SigningKeyView>, ServerAdminError> {
        let (row, by) = self.writable(actor, server).await?;
        let kid = self.usable_kid(&row, credential).await?;
        // A key of this server again is refused as taken (the store refuses one of another
        // server). The upstream picks the verification key by `kid`: a key the server publishes
        // or published under the same `kid` would make the two indistinguishable.
        let existing = self.views(&row).await?;
        if existing.iter().any(|view| view.credential == credential) {
            return Err(ServerAdminError::SigningKeyTaken);
        }
        if existing
            .iter()
            .any(|view| view.kid.as_deref() == Some(&kid))
        {
            return Err(ServerAdminError::SigningKeyUnusable("kid_in_use"));
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .add_next_signing_key(&audit, server, credential, by)
            .await?;
        tracing::info!(%server, %credential, %kid, "mcp_jwt_signer_next_key_added");
        self.views(&row).await
    }

    async fn promote_next_key(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<Vec<SigningKeyView>, ServerAdminError> {
        let (row, by) = self.writable(actor, server).await?;
        let next = self
            .repo
            .signing_keys(server)
            .await?
            .into_iter()
            .find(|key| key.state == SigningKeyState::Next)
            .ok_or(ServerAdminError::NoNextKey)?;
        // The key is read again: a credential changed or removed since it was added must not
        // become the signing key.
        let kid = self.usable_kid(&row, next.credential).await?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let promoted = self
            .repo
            .promote_signing_key(&audit, server, next.credential, by, self.overlap)
            .await?;
        tracing::info!(
            %server,
            credential = %next.credential,
            %kid,
            retired = ?row.credential_id,
            overlap_secs = self.overlap.as_secs(),
            "mcp_jwt_signer_key_promoted"
        );
        self.views(&promoted).await
    }
}
