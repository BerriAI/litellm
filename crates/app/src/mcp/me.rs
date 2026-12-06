//! A user's own upstream credentials and variables, and the administrators' view of them (design
//! §8.10.9, §8.10.15, plan P7 Task 32).
//!
//! A user manages only their own credentials, for servers of the platform or of their own
//! organization. No response carries a key, a token or a variable value: a credential is shown
//! as its kind, expiry and scopes, a variable as set or unset. An administrator lists and revokes
//! the credentials of other users of an organization they manage, judged per user by the roles
//! that user holds now. Every write drops the cached copies on every instance and the token hot
//! cache, through the credential service.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;

use jiff::Timestamp;
use litellm_domain::authz::{
    Action, AdminResource, Decision, OwnerReach, RoleScope, Target, authorize, owner_reach,
};
use litellm_domain::ids::{EventId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::server::{ApprovalStatus, Visibility};
use litellm_domain::mcp::variable::{McpVariable, Resolved, VarScope};
use litellm_ports::clock::IdGen;
use litellm_ports::config::{Grantee, McpServerRow};
use litellm_ports::mcp::{
    CredentialInvalidation, CredentialUser, CredentialUsers, McpServerRepo,
    UpstreamCredentialStore, UserCredentialKind, UserCredentialMeta, UserOAuth, UserRoles,
    UserVariableStore,
};
use litellm_ports::mcp_catalog::{GrantAdminRepo, GrantResource};
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::{Actor, AuditEntry};
use litellm_util::secret::SecretValue;

use super::credentials::{CredError, ServerCredentials, UserCredentialService};
use crate::admin::tenancy::audit_entry;
use crate::platform::acting_user;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CredentialAdminError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("the server does not take a user supplied key")]
    NotByok,
    #[error("the server does not authorize users with an authorization code")]
    NotOauth,
    #[error("the key is empty, too long or contains control characters")]
    InvalidKey,
    #[error("`{0}` is not a variable the server declares for users")]
    UndeclaredVariable(String),
    #[error("a key rotation is in progress")]
    KekRotating,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<CredError> for CredentialAdminError {
    fn from(error: CredError) -> CredentialAdminError {
        match error {
            CredError::NotByok => CredentialAdminError::NotByok,
            CredError::InvalidKey => CredentialAdminError::InvalidKey,
            CredError::UndeclaredVariable(name) => CredentialAdminError::UndeclaredVariable(name),
            CredError::KekRotating => CredentialAdminError::KekRotating,
            CredError::PrincipalMismatch
            | CredError::IdentityUnverified
            | CredError::Unavailable => CredentialAdminError::Unavailable,
        }
    }
}

/// What a credential is, never what it holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialInfo {
    pub kind: UserCredentialKind,
    pub expires_at: Option<Timestamp>,
    pub scopes: Vec<String>,
    pub updated_at: Timestamp,
}

/// One server of the user's view: how it authenticates the user, whether the user has authorized
/// it, and the user variables still unset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnServerCredential {
    pub server: McpServerId,
    pub name: String,
    /// `byok`, `oauth` or `none`.
    pub auth: &'static str,
    pub credential: Option<CredentialInfo>,
    pub missing_variables: Vec<String>,
}

/// One server the user may see: what it is and how the user stands with it. Never a credential.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisibleServer {
    pub server: McpServerId,
    pub name: String,
    pub transport: &'static str,
    /// `byok`, `oauth` or `none`.
    pub auth: &'static str,
    pub credential: Option<CredentialInfo>,
    pub missing_variables: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariableState {
    pub name: String,
    pub secret: bool,
    pub description: Option<String>,
    pub set: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserCredentialRow {
    pub user: UserId,
    pub org: OrgId,
    pub info: CredentialInfo,
}

pub trait CredentialAdminFlows: Send + Sync + 'static {
    fn own_credentials(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<OwnServerCredential>, CredentialAdminError>> + Send;

    /// Every active server the user may see: those of the user's organization, and the global
    /// ones open to every key or granted to the user's organization, teams or projects.
    fn visible_servers(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<VisibleServer>, CredentialAdminError>> + Send;

    fn store_key(
        &self,
        actor: &Actor,
        server: McpServerId,
        key: SecretValue,
    ) -> impl Future<Output = Result<(), CredentialAdminError>> + Send;

    fn remove_key(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> impl Future<Output = Result<(), CredentialAdminError>> + Send;

    fn remove_authorization(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> impl Future<Output = Result<(), CredentialAdminError>> + Send;

    fn authorization_status(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> impl Future<Output = Result<Option<CredentialInfo>, CredentialAdminError>> + Send;

    fn variables(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> impl Future<Output = Result<Vec<VariableState>, CredentialAdminError>> + Send;

    fn store_variables(
        &self,
        actor: &Actor,
        server: McpServerId,
        values: BTreeMap<String, String>,
    ) -> impl Future<Output = Result<(), CredentialAdminError>> + Send;

    fn clear_variables(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> impl Future<Output = Result<(), CredentialAdminError>> + Send;

    /// The servers with user variables the caller has not set, with the names.
    fn variable_status(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<(McpServerId, Vec<String>)>, CredentialAdminError>> + Send;

    fn list_user_credentials(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> impl Future<Output = Result<Vec<UserCredentialRow>, CredentialAdminError>> + Send;

    fn revoke_user_credentials(
        &self,
        actor: &Actor,
        server: McpServerId,
        user: UserId,
    ) -> impl Future<Output = Result<(), CredentialAdminError>> + Send;
}

pub struct CredentialAdminService<M, S, V, A, I, U, R, Sv, Gr, G> {
    credentials: Arc<UserCredentialService<S, V, A, I>>,
    meta: M,
    users: U,
    roles: R,
    servers: Sv,
    grants: Gr,
    ids: G,
}

fn info_of(meta: &UserCredentialMeta) -> CredentialInfo {
    CredentialInfo {
        kind: meta.kind,
        expires_at: meta.expires_at,
        scopes: meta.scopes.clone(),
        updated_at: meta.updated_at,
    }
}

fn auth_label(auth: &UpstreamAuth) -> &'static str {
    match auth {
        UpstreamAuth::Byok { .. } => "byok",
        UpstreamAuth::Oauth2AuthorizationCode { .. } => "oauth",
        UpstreamAuth::OauthDelegate { dcr_bridge: true } => "bridge",
        _ => "none",
    }
}

fn user_variables(row: &McpServerRow) -> impl Iterator<Item = &McpVariable> {
    row.variables
        .iter()
        .filter(|var| var.scope == VarScope::User)
}

fn decided(actor: &Actor, action: Action, target: Target) -> bool {
    matches!(authorize(&actor.subject, &action, &target), Decision::Allow)
}

impl<M, S, V, A, I, U, R, Sv, Gr, G> CredentialAdminService<M, S, V, A, I, U, R, Sv, Gr, G>
where
    M: UpstreamCredentialStore,
    S: UpstreamCredentialStore,
    V: UserVariableStore,
    A: UserOAuth,
    I: CredentialInvalidation,
    U: CredentialUsers,
    R: UserRoles,
    Sv: McpServerRepo,
    Gr: GrantAdminRepo,
    G: IdGen,
{
    /// `meta` lists credential metadata (it never opens a secret); `credentials` is the service
    /// the gateway resolves tokens with, so a write here drops what that service caches.
    pub fn new(
        credentials: Arc<UserCredentialService<S, V, A, I>>,
        meta: M,
        users: U,
        roles: R,
        servers: Sv,
        grants: Gr,
        ids: G,
    ) -> Self {
        CredentialAdminService {
            credentials,
            meta,
            users,
            roles,
            servers,
            grants,
            ids,
        }
    }

    /// The gateway user behind the caller, who may manage their own credentials.
    async fn own_user(&self, actor: &Actor) -> Result<CredentialUser, CredentialAdminError> {
        let id = acting_user(actor).ok_or(CredentialAdminError::Forbidden)?;
        let user = self
            .users
            .resolve(id)
            .await
            .map_err(|error| {
                tracing::error!(%error, "mcp_credential_user_unavailable");
                CredentialAdminError::Unavailable
            })?
            .ok_or(CredentialAdminError::Forbidden)?;
        let target = Target {
            org: Some(user.org),
            owner_user: Some(user.id),
            ..Target::default()
        };
        if decided(actor, Action::ManageOwnMcpCredential, target) {
            Ok(user)
        } else {
            Err(CredentialAdminError::Forbidden)
        }
    }

    /// A server of the platform or of the user's organization that is active; any other is as
    /// absent as a missing one.
    async fn own_server(
        &self,
        user: &CredentialUser,
        id: McpServerId,
    ) -> Result<McpServerRow, CredentialAdminError> {
        let row = self
            .servers
            .get(id)
            .await
            .map_err(|error| {
                tracing::error!(%error, "mcp_credential_server_unavailable");
                CredentialAdminError::Unavailable
            })?
            .ok_or(CredentialAdminError::NotFound)?;
        let visible = row.def.approval_status == ApprovalStatus::Active
            && row.def.owner_org.is_none_or(|owner| owner == user.org);
        if visible {
            Ok(row)
        } else {
            Err(CredentialAdminError::NotFound)
        }
    }

    async fn own_servers(
        &self,
        user: &CredentialUser,
    ) -> Result<Vec<McpServerRow>, CredentialAdminError> {
        let mut rows = Vec::new();
        for owner in [None, Some(user.org)] {
            rows.extend(self.servers.list(owner).await.map_err(|error| {
                tracing::error!(%error, "mcp_credential_servers_unavailable");
                CredentialAdminError::Unavailable
            })?);
        }
        rows.retain(|row| row.def.approval_status == ApprovalStatus::Active);
        Ok(rows)
    }

    /// A fresh audit entry for a credential write made by `actor`: each write is its own
    /// `audit_log` row.
    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    /// The organization, teams and projects whose grants reach `user`: the same grantees the data
    /// plane matches against a principal.
    async fn grantees(&self, user: &CredentialUser) -> Result<Vec<Grantee>, CredentialAdminError> {
        let held = self.roles.held(&[user.id]).await.map_err(|error| {
            tracing::error!(%error, "mcp_visible_roles_unavailable");
            CredentialAdminError::Unavailable
        })?;
        let mut out = vec![Grantee::Org(user.org)];
        for (grant, _) in held.get(&user.id).map(Vec::as_slice).unwrap_or_default() {
            match grant.scope {
                RoleScope::Team(team) => out.push(Grantee::Team(team)),
                RoleScope::Project(project) => out.push(Grantee::Project(project)),
                RoleScope::Platform | RoleScope::Org(_) => {}
            }
        }
        Ok(out)
    }

    /// The active servers `user` sees: the organization's own, and the global ones open to every
    /// key or granted to one of the user's grantees. A global server that needs a grant and has
    /// none is absent, as it is on the data plane.
    async fn visible_rows(
        &self,
        user: &CredentialUser,
    ) -> Result<Vec<McpServerRow>, CredentialAdminError> {
        let grantees = self.grantees(user).await?;
        let grants = self
            .grants
            .list(&AdminReach::Orgs(vec![user.org]), None, Some(user.org))
            .await
            .map_err(|error| {
                tracing::error!(%error, "mcp_visible_grants_unavailable");
                CredentialAdminError::Unavailable
            })?;
        let granted = |server: McpServerId| {
            grants.iter().any(|grant| {
                grant.resource == GrantResource::Server(server) && grantees.contains(&grant.grantee)
            })
        };
        Ok(self
            .own_servers(user)
            .await?
            .into_iter()
            .filter(|row| {
                row.def.owner_org == Some(user.org)
                    || row.def.visibility == Visibility::AllKeys
                    || granted(row.id)
            })
            .collect())
    }

    async fn metas(
        &self,
        server: McpServerId,
    ) -> Result<Vec<UserCredentialMeta>, CredentialAdminError> {
        self.meta.list_for_server(server).await.map_err(|error| {
            tracing::error!(%error, "mcp_credential_listing_unavailable");
            CredentialAdminError::Unavailable
        })
    }

    async fn own_info(
        &self,
        user: &CredentialUser,
        server: McpServerId,
        kind: UserCredentialKind,
    ) -> Result<Option<CredentialInfo>, CredentialAdminError> {
        Ok(self
            .metas(server)
            .await?
            .iter()
            .find(|meta| meta.user == user.id && meta.kind == kind)
            .map(info_of))
    }

    /// The server as the credential service takes it. Global variable values are not needed here:
    /// only the variables declared for users are read, set or cleared.
    fn creds<'a>(row: &'a McpServerRow, none: &'a Resolved) -> ServerCredentials<'a> {
        ServerCredentials {
            id: row.id,
            auth: &row.def.auth,
            variables: &row.variables,
            global_values: none,
        }
    }

    async fn reaches(
        &self,
        org: OrgId,
        users: impl Iterator<Item = UserId>,
    ) -> Result<BTreeMap<UserId, OwnerReach>, CredentialAdminError> {
        let wanted: Vec<UserId> = users.collect::<BTreeSet<_>>().into_iter().collect();
        if wanted.is_empty() {
            return Ok(BTreeMap::new());
        }
        let held = self.roles.held(&wanted).await.map_err(|error| {
            tracing::error!(%error, "mcp_credential_roles_unavailable");
            CredentialAdminError::Unavailable
        })?;
        Ok(wanted
            .into_iter()
            .map(|user| {
                let reach = held
                    .get(&user)
                    .map_or(OwnerReach::NotInOrg, |grants| owner_reach(grants, org));
                (user, reach)
            })
            .collect())
    }

    async fn managed_server(&self, id: McpServerId) -> Result<McpServerRow, CredentialAdminError> {
        self.servers
            .get(id)
            .await
            .map_err(|error| {
                tracing::error!(%error, "mcp_credential_server_unavailable");
                CredentialAdminError::Unavailable
            })?
            .ok_or(CredentialAdminError::NotFound)
    }
}

impl<M, S, V, A, I, U, R, Sv, Gr, G> CredentialAdminFlows
    for CredentialAdminService<M, S, V, A, I, U, R, Sv, Gr, G>
where
    M: UpstreamCredentialStore + 'static,
    S: UpstreamCredentialStore + 'static,
    V: UserVariableStore + 'static,
    A: UserOAuth + 'static,
    I: CredentialInvalidation + 'static,
    U: CredentialUsers + 'static,
    R: UserRoles + 'static,
    Sv: McpServerRepo + 'static,
    Gr: GrantAdminRepo + 'static,
    G: IdGen + 'static,
{
    async fn own_credentials(
        &self,
        actor: &Actor,
    ) -> Result<Vec<OwnServerCredential>, CredentialAdminError> {
        let user = self.own_user(actor).await?;
        let none = Resolved::new();
        let mut out = Vec::new();
        for row in self.own_servers(&user).await? {
            let label = auth_label(&row.def.auth);
            if label == "none" && user_variables(&row).next().is_none() {
                continue;
            }
            let kind = match label {
                "oauth" => UserCredentialKind::OAuth,
                _ => UserCredentialKind::ApiKey,
            };
            let credential = if label == "none" {
                None
            } else {
                self.own_info(&user, row.id, kind).await?
            };
            let missing = self
                .credentials
                .variable_status(&user, &[Self::creds(&row, &none)])
                .await?
                .into_iter()
                .flat_map(|status| status.names)
                .collect();
            out.push(OwnServerCredential {
                server: row.id,
                name: row.def.name.clone(),
                auth: label,
                credential,
                missing_variables: missing,
            });
        }
        Ok(out)
    }

    async fn visible_servers(
        &self,
        actor: &Actor,
    ) -> Result<Vec<VisibleServer>, CredentialAdminError> {
        let user = self.own_user(actor).await?;
        let none = Resolved::new();
        let mut out = Vec::new();
        for row in self.visible_rows(&user).await? {
            let label = auth_label(&row.def.auth);
            let kind = match label {
                "oauth" => UserCredentialKind::OAuth,
                _ => UserCredentialKind::ApiKey,
            };
            let credential = if label == "none" {
                None
            } else {
                self.own_info(&user, row.id, kind).await?
            };
            let missing_variables = self
                .credentials
                .variable_status(&user, &[Self::creds(&row, &none)])
                .await?
                .into_iter()
                .flat_map(|status| status.names)
                .collect();
            out.push(VisibleServer {
                server: row.id,
                name: row.def.name.clone(),
                transport: row.def.transport.name(),
                auth: label,
                credential,
                missing_variables,
            });
        }
        Ok(out)
    }

    async fn store_key(
        &self,
        actor: &Actor,
        server: McpServerId,
        key: SecretValue,
    ) -> Result<(), CredentialAdminError> {
        let user = self.own_user(actor).await?;
        let row = self.own_server(&user, server).await?;
        let none = Resolved::new();
        self.credentials
            .store_byok(&user, &Self::creds(&row, &none), key, &self.audit(actor))
            .await?;
        tracing::info!(event = "mcp_user_key_stored", %server, user = %user.id, audit_id = %actor.audit_id);
        Ok(())
    }

    async fn remove_key(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<(), CredentialAdminError> {
        let user = self.own_user(actor).await?;
        let row = self.own_server(&user, server).await?;
        if auth_label(&row.def.auth) != "byok" {
            return Err(CredentialAdminError::NotByok);
        }
        self.credentials
            .revoke(&user, server, &|| self.audit(actor))
            .await?;
        tracing::info!(event = "mcp_user_key_removed", %server, user = %user.id, audit_id = %actor.audit_id);
        Ok(())
    }

    async fn remove_authorization(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<(), CredentialAdminError> {
        let user = self.own_user(actor).await?;
        let row = self.own_server(&user, server).await?;
        if auth_label(&row.def.auth) != "oauth" {
            return Err(CredentialAdminError::NotOauth);
        }
        self.credentials
            .revoke(&user, server, &|| self.audit(actor))
            .await?;
        tracing::info!(event = "mcp_user_authorization_removed", %server, user = %user.id, audit_id = %actor.audit_id);
        Ok(())
    }

    async fn authorization_status(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<Option<CredentialInfo>, CredentialAdminError> {
        let user = self.own_user(actor).await?;
        let row = self.own_server(&user, server).await?;
        if auth_label(&row.def.auth) != "oauth" {
            return Err(CredentialAdminError::NotOauth);
        }
        self.own_info(&user, server, UserCredentialKind::OAuth)
            .await
    }

    async fn variables(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<Vec<VariableState>, CredentialAdminError> {
        let user = self.own_user(actor).await?;
        let row = self.own_server(&user, server).await?;
        let none = Resolved::new();
        let missing: BTreeSet<String> = self
            .credentials
            .variable_status(&user, &[Self::creds(&row, &none)])
            .await?
            .into_iter()
            .flat_map(|status| status.names)
            .collect();
        Ok(user_variables(&row)
            .map(|var| VariableState {
                name: var.name.clone(),
                secret: var.secret,
                description: var.description.clone(),
                set: !missing.contains(&var.name),
            })
            .collect())
    }

    async fn store_variables(
        &self,
        actor: &Actor,
        server: McpServerId,
        values: BTreeMap<String, String>,
    ) -> Result<(), CredentialAdminError> {
        let user = self.own_user(actor).await?;
        let row = self.own_server(&user, server).await?;
        let none = Resolved::new();
        let resolved: Resolved = values
            .into_iter()
            .map(|(name, value)| (name, SecretValue::new(value)))
            .collect();
        self.credentials
            .store_variables(
                &user,
                &Self::creds(&row, &none),
                resolved,
                &self.audit(actor),
            )
            .await?;
        tracing::info!(event = "mcp_user_variables_stored", %server, user = %user.id, audit_id = %actor.audit_id);
        Ok(())
    }

    async fn clear_variables(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<(), CredentialAdminError> {
        let user = self.own_user(actor).await?;
        self.own_server(&user, server).await?;
        self.credentials
            .clear_variables(&user, server, &self.audit(actor))
            .await?;
        tracing::info!(event = "mcp_user_variables_cleared", %server, user = %user.id, audit_id = %actor.audit_id);
        Ok(())
    }

    async fn variable_status(
        &self,
        actor: &Actor,
    ) -> Result<Vec<(McpServerId, Vec<String>)>, CredentialAdminError> {
        let user = self.own_user(actor).await?;
        let rows = self.own_servers(&user).await?;
        let none = Resolved::new();
        let creds: Vec<ServerCredentials<'_>> =
            rows.iter().map(|row| Self::creds(row, &none)).collect();
        Ok(self
            .credentials
            .variable_status(&user, &creds)
            .await?
            .into_iter()
            .map(|status| (status.server, status.names))
            .collect())
    }

    async fn list_user_credentials(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<Vec<UserCredentialRow>, CredentialAdminError> {
        let row = self.managed_server(server).await?;
        let read = Action::Read(AdminResource::McpUserCredentials);
        let list_level = Target {
            org: row.def.owner_org,
            owner_reach: Some(OwnerReach::OrgOnly),
            ..Target::default()
        };
        if !decided(actor, read, list_level) {
            return Err(CredentialAdminError::Forbidden);
        }
        let metas = self.metas(server).await?;
        let confined = |meta: &UserCredentialMeta| row.def.owner_org.is_none_or(|o| o == meta.org);
        let reach_org = |meta: &UserCredentialMeta| row.def.owner_org.unwrap_or(meta.org);
        let mut rows = Vec::new();
        for meta in metas.iter().filter(|meta| confined(meta)) {
            let org = reach_org(meta);
            let reach = self.reaches(org, std::iter::once(meta.user)).await?;
            let target = Target {
                org: row.def.owner_org,
                owner_user: Some(meta.user),
                owner_reach: reach.get(&meta.user).copied(),
                ..Target::default()
            };
            if decided(actor, read, target) {
                rows.push(UserCredentialRow {
                    user: meta.user,
                    org: meta.org,
                    info: info_of(meta),
                });
            }
        }
        Ok(rows)
    }

    async fn revoke_user_credentials(
        &self,
        actor: &Actor,
        server: McpServerId,
        user: UserId,
    ) -> Result<(), CredentialAdminError> {
        let row = self.managed_server(server).await?;
        let metas = self.metas(server).await?;
        // A credential of another organization is as absent as a missing one: the organization of
        // an organization server confines the revocation.
        let held: Vec<&UserCredentialMeta> = metas
            .iter()
            .filter(|meta| {
                meta.user == user && row.def.owner_org.is_none_or(|owner| owner == meta.org)
            })
            .collect();
        let Some(first) = held.first() else {
            return Err(CredentialAdminError::NotFound);
        };
        let org = row.def.owner_org.unwrap_or(first.org);
        let reach = self.reaches(org, std::iter::once(user)).await?;
        let target = Target {
            org: row.def.owner_org,
            owner_user: Some(user),
            owner_reach: reach.get(&user).copied(),
            ..Target::default()
        };
        if !decided(actor, Action::McpRevokeUserCredential, target) {
            return Err(CredentialAdminError::Forbidden);
        }
        let target_user = CredentialUser {
            id: user,
            org: first.org,
            email: None,
        };
        self.credentials
            .revoke(&target_user, server, &|| self.audit(actor))
            .await?;
        tracing::info!(
            event = "mcp_user_credential_revoked",
            %server,
            %user,
            audit_id = %actor.audit_id,
            "an administrator removed a user's upstream credential"
        );
        Ok(())
    }
}
