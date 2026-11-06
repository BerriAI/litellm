//! SCIM v2 server use cases (design §8.21.7, §8.17.4, §8.17.9; plan Task 26).
//!
//! A SCIM caller is a provider, found through the hash of its bearer token. Every call works
//! inside that provider only: users and groups of another provider or organization do not exist
//! to it. Deactivation never deletes, a `disabled` user is never reactivated, destructive
//! changes pass the provider's change guard, and a `shadow` provider only has its would-be
//! changes audited. Error bodies carry fixed texts, never request content or internals.

use std::future::Future;
use std::str::FromStr;
use std::sync::Arc;

use ipnet::IpNet;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::identity::network::{CidrLayers, allowed};
use litellm_domain::identity::provider::{
    ProviderConfig, ProviderKind, ProviderScope, validate_config,
};
use litellm_domain::identity::scim::{
    GROUP_SCHEMA, ScimChange, ScimError, ScimFilter, ScimGroup, USER_SCHEMA, apply_group_patch,
    apply_user_patch, destructive_count, diff_group, diff_user, parse_filter, parse_group,
    parse_patch, parse_token, parse_user, parse_user_with, render_token, token_expires_at,
};
use litellm_domain::ids::{
    EventId, IdentityProviderId, ScimGroupId, ScimTokenId, TeamId, UserId, UserIdentityId,
};
use litellm_domain::keys::{KeyFormatError, hash_token};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::limits::LimitPoint;
use litellm_ports::clock::{Clock, IdGen, SecretRng};
use litellm_ports::idempotency::{IdempotencyKey, principal_id};
use litellm_ports::identity::{
    GroupLinkError, GuardRequest, IdentityRepo, IdentityRepoError, NewScimGroup, NewScimToken,
    NewScimUser, ProviderMode, ScimContext, ScimGroupRow, ScimRepo, ScimRepoError, ScimTokenError,
    ScimUserRow,
};
pub use litellm_ports::identity::{GuardState, ScimGroupLink, ScimTokenMeta};
use litellm_ports::license::{LicenseRepo, LimitContext};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use super::directory::{IdentityDirectory, LoadedProvider};
use super::providers::provider_target;
use crate::admin::tenancy::audit_entry;
use crate::auth::RequestContext;
use crate::license::{Gate, LicenseHandle, RuntimeDecision};

/// `idempotency_keys.key` length bound (DDL CHECK).
const IDEMPOTENCY_KEY_MAX: usize = 255;
const DEFAULT_PAGE: i64 = 100;
const MAX_PAGE: i64 = 200;
const RENDER_ATTEMPTS: usize = 4;
const PREFIX_BYTES: usize = 32;
const SECRET_BYTES: usize = 96;
/// The longest approval of a tripped guard an administrator may grant.
const MAX_GUARD_APPROVAL: SignedDuration = SignedDuration::from_hours(24);
const ERROR_SCHEMA: &str = "urn:ietf:params:scim:api:messages:2.0:Error";
const LIST_SCHEMA: &str = "urn:ietf:params:scim:api:messages:2.0:ListResponse";

/// A SCIM error response (RFC 7644 §3.12): `detail` is fixed text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScimHttpError {
    pub status: u16,
    pub scim_type: Option<&'static str>,
    pub detail: String,
    pub retry_after: Option<u64>,
}

impl ScimHttpError {
    fn new(status: u16, scim_type: Option<&'static str>, detail: &str) -> ScimHttpError {
        ScimHttpError {
            status,
            scim_type,
            detail: detail.to_owned(),
            retry_after: None,
        }
    }

    fn unauthorized() -> ScimHttpError {
        ScimHttpError::new(401, None, "authentication failed")
    }

    fn forbidden(detail: &str) -> ScimHttpError {
        ScimHttpError::new(403, None, detail)
    }

    fn not_found() -> ScimHttpError {
        ScimHttpError::new(404, None, "resource not found")
    }

    /// The JSON body of the error response.
    pub fn body(&self) -> Value {
        let mut body = json!({
            "schemas": [ERROR_SCHEMA],
            "status": self.status.to_string(),
            "detail": self.detail,
        });
        if let (Some(scim_type), Some(fields)) = (self.scim_type, body.as_object_mut()) {
            fields.insert("scimType".to_owned(), Value::from(scim_type));
        }
        body
    }
}

impl From<ScimError> for ScimHttpError {
    fn from(e: ScimError) -> ScimHttpError {
        let status = match e {
            ScimError::Uniqueness | ScimError::Mutability => 409,
            ScimError::InvalidFilter
            | ScimError::InvalidPath
            | ScimError::InvalidValue
            | ScimError::NoTarget
            | ScimError::TooMany => 400,
        };
        ScimHttpError::new(status, Some(e.scim_type()), &e.to_string())
    }
}

impl From<ScimRepoError> for ScimHttpError {
    fn from(e: ScimRepoError) -> ScimHttpError {
        match e {
            ScimRepoError::NotFound => ScimHttpError::not_found(),
            ScimRepoError::Uniqueness => ScimError::Uniqueness.into(),
            ScimRepoError::UnknownMember => ScimHttpError::new(
                400,
                Some("invalidValue"),
                "a member is not a user of this provider",
            ),
            ScimRepoError::DomainNotVerified => ScimHttpError::new(
                400,
                Some("invalidValue"),
                "the e-mail domain is not verified",
            ),
            ScimRepoError::Disabled => ScimHttpError::new(
                409,
                Some("mutability"),
                "the user is disabled and cannot be reactivated by SCIM",
            ),
            ScimRepoError::LicenseLimit(_) => ScimHttpError::forbidden("license_limit_exceeded"),
            ScimRepoError::GuardTripped { retry_after_s } => ScimHttpError {
                status: 503,
                scim_type: None,
                detail: "the change guard is tripped".to_owned(),
                retry_after: Some(retry_after_s),
            },
            ScimRepoError::LastPlatformAdmin => ScimHttpError::new(
                409,
                Some("mutability"),
                "the change would remove the last platform administrator",
            ),
            ScimRepoError::Persistence(error) => {
                tracing::error!(%error, "scim persistence failed");
                ScimHttpError::new(500, None, "internal error")
            }
        }
    }
}

/// A successful response: `body` is absent for `204`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScimReply {
    pub status: u16,
    pub body: Option<Value>,
    pub location: Option<String>,
}

impl ScimReply {
    fn ok(status: u16, body: Value) -> ScimReply {
        ScimReply {
            status,
            body: Some(body),
            location: None,
        }
    }

    fn created(body: Value, location: String) -> ScimReply {
        ScimReply {
            status: 201,
            body: Some(body),
            location: Some(location),
        }
    }

    fn no_content() -> ScimReply {
        ScimReply {
            status: 204,
            body: None,
            location: None,
        }
    }
}

/// The query of a list request; `start_index` is 1-based.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ListQuery<'a> {
    pub filter: Option<&'a str>,
    pub start_index: Option<i64>,
    pub count: Option<i64>,
}

/// An authenticated SCIM caller.
#[derive(Debug, Clone)]
pub struct ScimCaller {
    pub provider: IdentityProviderId,
    pub scope: ProviderScope,
    pub token: ScimTokenId,
    mode: ProviderMode,
    ctx: ScimContext,
}

impl ScimCaller {
    pub fn shadow(&self) -> bool {
        self.mode == ProviderMode::Shadow
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScimAdminError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("the provider already has the most valid tokens it may")]
    TooManyTokens,
    #[error("already exists")]
    Duplicate,
    #[error("invalid input: {0}")]
    Invalid(&'static str),
    #[error("idempotency key reused with a different request")]
    IdempotencyMismatch,
    /// A retry of a committed issue: the secret is not shown again.
    #[error("token already issued")]
    AlreadyIssued(ScimTokenId),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

impl From<ScimRepoError> for ScimAdminError {
    fn from(e: ScimRepoError) -> ScimAdminError {
        match e {
            ScimRepoError::NotFound => ScimAdminError::NotFound,
            other => ScimAdminError::Persistence(other.to_string()),
        }
    }
}

impl From<GroupLinkError> for ScimAdminError {
    fn from(e: GroupLinkError) -> ScimAdminError {
        match e {
            GroupLinkError::NotFound => ScimAdminError::NotFound,
            GroupLinkError::Duplicate => ScimAdminError::Duplicate,
            GroupLinkError::TeamNotLinkable => {
                ScimAdminError::Invalid("the team cannot be linked to this provider")
            }
            GroupLinkError::Persistence(error) => ScimAdminError::Persistence(error),
        }
    }
}

impl From<ScimTokenError> for ScimAdminError {
    fn from(e: ScimTokenError) -> ScimAdminError {
        match e {
            ScimTokenError::TooMany => ScimAdminError::TooManyTokens,
            ScimTokenError::NotFound => ScimAdminError::NotFound,
            ScimTokenError::IdempotencyMismatch => ScimAdminError::IdempotencyMismatch,
            ScimTokenError::AlreadyIssued(id) => ScimAdminError::AlreadyIssued(id),
            ScimTokenError::Persistence(error) => ScimAdminError::Persistence(error),
        }
    }
}

/// What the creation of a token returns; the plaintext exists only here.
#[derive(Debug, Clone)]
pub struct IssuedScimToken {
    pub id: ScimTokenId,
    pub secret: SecretValue,
    pub prefix: String,
    pub expires_at: Timestamp,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenRequest {
    pub ttl: Option<SignedDuration>,
    pub allowed_cidrs: Option<Vec<IpNet>>,
    /// The caller's `Idempotency-Key` (1 to 255 bytes): a retry of the same request is
    /// `AlreadyIssued` and returns no secret, another request under the key is
    /// `IdempotencyMismatch`.
    pub idempotency_key: Option<String>,
}

/// What the SCIM service reads and writes through.
pub struct ScimStores<R, I, L, G> {
    pub repo: R,
    pub identity: I,
    pub directory: IdentityDirectory<I>,
    pub gate: Gate<L, G>,
    pub license: LicenseHandle,
}

/// SCIM v2 service and its administration (tokens, change guard).
pub struct Scim<R, I, L, G, C, S> {
    repo: R,
    identity: I,
    directory: IdentityDirectory<I>,
    gate: Gate<L, G>,
    license: LicenseHandle,
    ids: G,
    clock: C,
    rng: S,
    base_url: Arc<str>,
}

impl<R, I, L, G, C, S> Scim<R, I, L, G, C, S>
where
    R: ScimRepo,
    I: IdentityRepo + Clone,
    L: LicenseRepo + 'static,
    G: IdGen + 'static,
    C: Clock,
    S: SecretRng,
{
    pub fn new(stores: ScimStores<R, I, L, G>, ids: G, clock: C, rng: S, base_url: &str) -> Self {
        Scim {
            repo: stores.repo,
            identity: stores.identity,
            directory: stores.directory,
            gate: stores.gate,
            license: stores.license,
            ids,
            clock,
            rng,
            base_url: Arc::from(base_url.trim_end_matches('/')),
        }
    }

    /// Resolves the bearer token to a provider: token shape, hash lookup, constant-time hash
    /// comparison, expiry and revocation (401); then the provider must be an enabled SCIM
    /// provider, the client IP must pass the platform, organization and token allowlists, and
    /// the `scim` (and for an organization provider `org_idp`) feature must be licensed (403).
    pub async fn authenticate(
        &self,
        token: &SecretValue,
        request: &RequestContext,
    ) -> Result<ScimCaller, ScimHttpError> {
        let parsed = parse_token(token.expose()).map_err(|_| ScimHttpError::unauthorized())?;
        let row = self
            .repo
            .token_lookup(&parsed.hash.0)
            .await?
            .ok_or_else(ScimHttpError::unauthorized)?;
        if row.revoked || row.expires_at <= self.clock.now() {
            return Err(ScimHttpError::unauthorized());
        }
        let loaded = self
            .directory
            .provider(row.provider)
            .filter(|p| p.row.kind == ProviderKind::Scim)
            .ok_or_else(ScimHttpError::unauthorized)?;
        self.admit(&loaded, row.allowed_cidrs, request)?;
        let ProviderConfig::Scim(config) = &loaded.config else {
            return Err(ScimHttpError::unauthorized());
        };
        Ok(ScimCaller {
            provider: loaded.row.id,
            scope: loaded.row.scope(),
            token: row.id,
            mode: loaded.row.mode,
            ctx: ScimContext {
                provider: loaded.row.id,
                owner_org: loaded.row.owner_org,
                auto_create_team_org: config.auto_create_team_org_id,
                max_role: loaded.row.max_role,
                role_sync: loaded.row.role_sync,
                mappings: loaded.mappings.clone(),
                guard: config.guard.clone(),
            },
        })
    }

    fn admit(
        &self,
        loaded: &LoadedProvider,
        token_cidrs: Option<Vec<IpNet>>,
        request: &RequestContext,
    ) -> Result<(), ScimHttpError> {
        let org = match loaded.row.owner_org {
            Some(org) => self
                .directory
                .org_cidrs(org)
                .ok_or_else(|| ScimHttpError::forbidden("forbidden"))?,
            None => None,
        };
        let layers = CidrLayers {
            platform: self.directory.auth_settings().ip_allowlist.clone(),
            org,
            key: None,
            scim_token: token_cidrs,
        };
        if allowed(request.client_ip, &layers).is_err() {
            return Err(ScimHttpError::forbidden("forbidden"));
        }
        let scope_key = loaded.row.id.to_string();
        let mut features = vec![FeatureId::Scim];
        features.extend(loaded.row.owner_org.map(|_| FeatureId::OrgIdp));
        let blocked = features
            .into_iter()
            .any(|f| self.gate.runtime(f, &scope_key) == RuntimeDecision::Block);
        if blocked {
            return Err(ScimHttpError::forbidden("license_required"));
        }
        Ok(())
    }

    fn audit(&self, caller: &ScimCaller) -> AuditEntry {
        AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::System,
            actor_id: format!("scim:{}", caller.provider),
        }
    }

    fn guard(&self) -> GuardRequest {
        GuardRequest {
            now: self.clock.now(),
            alert: EventId::new(self.ids.ulid()),
        }
    }

    fn limit_context(&self, point: LimitPoint) -> LimitContext {
        let evaluation = self.license.load();
        LimitContext {
            point,
            limits: evaluation.effective_license.map(|_| evaluation.limits),
            auto_router_entitled: false,
            audit_id: EventId::new(self.ids.ulid()),
            alert_id: EventId::new(self.ids.ulid()),
        }
    }

    fn location(&self, collection: &str, id: &str) -> String {
        format!("{}/scim/v2/{collection}/{id}", self.base_url)
    }

    fn user_json(&self, row: &ScimUserRow) -> Value {
        let id = row.id.to_string();
        let mut user = json!({
            "schemas": [USER_SCHEMA],
            "id": id,
            "userName": row.user_name,
            "active": row.active(),
            "emails": [{"value": row.user_name, "primary": true, "type": "work"}],
            "meta": {
                "resourceType": "User",
                "created": row.created_at.to_string(),
                "lastModified": row.updated_at.to_string(),
                "location": self.location("Users", &id),
            },
        });
        if let Some(fields) = user.as_object_mut() {
            if let Some(external) = &row.external_id {
                fields.insert("externalId".to_owned(), Value::from(external.as_str()));
            }
            if let Some(name) = &row.display_name {
                fields.insert("displayName".to_owned(), Value::from(name.as_str()));
                fields.insert("name".to_owned(), json!({"formatted": name}));
            }
        }
        user
    }

    fn group_json(&self, row: &ScimGroupRow) -> Value {
        let id = row.id.to_string();
        let members: Vec<Value> = row
            .members
            .iter()
            .map(|m| {
                json!({
                    "value": m.to_string(),
                    "$ref": self.location("Users", &m.to_string()),
                    "type": "User",
                })
            })
            .collect();
        let mut group = json!({
            "schemas": [GROUP_SCHEMA],
            "id": id,
            "displayName": row.display_name,
            "members": members,
            "meta": {
                "resourceType": "Group",
                "created": row.created_at.to_string(),
                "lastModified": row.updated_at.to_string(),
                "location": self.location("Groups", &id),
            },
        });
        if let (Some(external), Some(fields)) = (&row.external_id, group.as_object_mut()) {
            fields.insert("externalId".to_owned(), Value::from(external.as_str()));
        }
        group
    }

    async fn shadow_diff(
        &self,
        caller: &ScimCaller,
        resource: &'static str,
        operation: &'static str,
        affected: u64,
        detail: Value,
    ) -> Result<(), ScimHttpError> {
        let details = json!({
            "provider": caller.provider.to_string(),
            "resource": resource,
            "operation": operation,
            "destructive_affected": affected,
            "diff": detail,
        });
        Ok(self
            .repo
            .record_shadow(&self.audit(caller), &caller.ctx, &details)
            .await?)
    }

    pub async fn create_user(
        &self,
        caller: &ScimCaller,
        body: &Value,
    ) -> Result<ScimReply, ScimHttpError> {
        let user = parse_user(body)?;
        let new = NewScimUser {
            id: UserId::new(self.ids.ulid()),
            identity: UserIdentityId::new(self.ids.ulid()),
            user,
        };
        let id = new.id.to_string();
        if caller.shadow() {
            self.shadow_diff(
                caller,
                "User",
                "create",
                0,
                json!({"userName": new.user.user_name, "active": new.user.active}),
            )
            .await?;
            let now = self.clock.now();
            let preview = ScimUserRow {
                id: new.id,
                user_name: new.user.user_name,
                external_id: new.user.external_id,
                display_name: new.user.display_name,
                status: if new.user.active {
                    litellm_domain::identity::login::UserStatus::Active
                } else {
                    litellm_domain::identity::login::UserStatus::ScimDeactivated
                },
                created_at: now,
                updated_at: now,
            };
            return Ok(ScimReply::created(
                self.user_json(&preview),
                self.location("Users", &id),
            ));
        }
        let row = self
            .repo
            .create_user(
                &self.audit(caller),
                &caller.ctx,
                &new,
                &self.limit_context(LimitPoint::ScimProvision),
            )
            .await?;
        Ok(ScimReply::created(
            self.user_json(&row),
            self.location("Users", &id),
        ))
    }

    pub async fn get_user(
        &self,
        caller: &ScimCaller,
        id: &str,
    ) -> Result<ScimReply, ScimHttpError> {
        let row = self.repo.get_user(&caller.ctx, parse_user_id(id)?).await?;
        Ok(ScimReply::ok(200, self.user_json(&row)))
    }

    pub async fn list_users(
        &self,
        caller: &ScimCaller,
        query: ListQuery<'_>,
    ) -> Result<ScimReply, ScimHttpError> {
        let filter = query.filter.map(parse_filter).transpose()?;
        let (start, count) = page(&query);
        let (rows, total) = self
            .repo
            .list_users(&caller.ctx, filter.as_ref(), start, count)
            .await?;
        let resources: Vec<Value> = rows.iter().map(|r| self.user_json(r)).collect();
        Ok(ScimReply::ok(200, list_json(total, start, resources)))
    }

    pub async fn replace_user(
        &self,
        caller: &ScimCaller,
        id: &str,
        body: &Value,
    ) -> Result<ScimReply, ScimHttpError> {
        let current = self.repo.get_user(&caller.ctx, parse_user_id(id)?).await?;
        let new = parse_user_with(body, current.active())?;
        let change = diff_user(&current.scim_user(), &new);
        self.apply_user_change(caller, current, change).await
    }

    pub async fn patch_user(
        &self,
        caller: &ScimCaller,
        id: &str,
        body: &Value,
    ) -> Result<ScimReply, ScimHttpError> {
        let ops = parse_patch(body)?;
        let current = self.repo.get_user(&caller.ctx, parse_user_id(id)?).await?;
        let change = apply_user_patch(&current.scim_user(), &ops)?;
        self.apply_user_change(caller, current, change).await
    }

    async fn apply_user_change(
        &self,
        caller: &ScimCaller,
        current: ScimUserRow,
        change: litellm_domain::identity::scim::ScimUserChange,
    ) -> Result<ScimReply, ScimHttpError> {
        if change.is_empty() {
            return Ok(ScimReply::ok(200, self.user_json(&current)));
        }
        if caller.shadow() {
            let affected = destructive_count(ScimChange::User(&change));
            let diff = json!({
                "id": current.id.to_string(),
                "userName": change.user_name,
                "active": change.active,
                "displayName": change.display_name,
                "externalId": change.external_id,
            });
            self.shadow_diff(caller, "User", "update", affected, diff)
                .await?;
            return Ok(ScimReply::ok(200, self.user_json(&current)));
        }
        let row = self
            .repo
            .update_user(
                &self.audit(caller),
                &caller.ctx,
                current.id,
                &change,
                &self.limit_context(LimitPoint::ScimReactivate),
                &self.guard(),
            )
            .await?;
        Ok(ScimReply::ok(200, self.user_json(&row)))
    }

    /// `DELETE /Users/{id}` deactivates; the user, its keys and its history are kept.
    pub async fn delete_user(
        &self,
        caller: &ScimCaller,
        id: &str,
    ) -> Result<ScimReply, ScimHttpError> {
        let id = parse_user_id(id)?;
        if caller.shadow() {
            let current = self.repo.get_user(&caller.ctx, id).await?;
            let affected = u64::from(current.active());
            self.shadow_diff(
                caller,
                "User",
                "delete",
                affected,
                json!({"id": id.to_string()}),
            )
            .await?;
            return Ok(ScimReply::no_content());
        }
        self.repo
            .deactivate_user(
                &self.audit(caller),
                &caller.ctx,
                id,
                &self.limit_context(LimitPoint::ScimReactivate),
                &self.guard(),
            )
            .await?;
        Ok(ScimReply::no_content())
    }

    pub async fn create_group(
        &self,
        caller: &ScimCaller,
        body: &Value,
    ) -> Result<ScimReply, ScimHttpError> {
        let group = parse_group(body)?;
        let new = NewScimGroup {
            id: ScimGroupId::new(self.ids.ulid()),
            team: TeamId::new(self.ids.ulid()),
            group,
        };
        let id = new.id.to_string();
        if caller.shadow() {
            let diff =
                json!({"displayName": new.group.display_name, "members": new.group.members.len()});
            self.shadow_diff(caller, "Group", "create", 0, diff).await?;
            let now = self.clock.now();
            let preview = ScimGroupRow {
                id: new.id,
                display_name: new.group.display_name,
                external_id: new.group.external_id,
                members: new.group.members,
                team: None,
                created_at: now,
                updated_at: now,
            };
            return Ok(ScimReply::created(
                self.group_json(&preview),
                self.location("Groups", &id),
            ));
        }
        let row = self
            .repo
            .create_group(
                &self.audit(caller),
                &caller.ctx,
                &new,
                &self.limit_context(LimitPoint::CreateTeamScim),
            )
            .await?;
        Ok(ScimReply::created(
            self.group_json(&row),
            self.location("Groups", &id),
        ))
    }

    pub async fn get_group(
        &self,
        caller: &ScimCaller,
        id: &str,
    ) -> Result<ScimReply, ScimHttpError> {
        let row = self
            .repo
            .get_group(&caller.ctx, parse_group_id(id)?)
            .await?;
        Ok(ScimReply::ok(200, self.group_json(&row)))
    }

    pub async fn list_groups(
        &self,
        caller: &ScimCaller,
        query: ListQuery<'_>,
    ) -> Result<ScimReply, ScimHttpError> {
        let filter = query.filter.map(parse_filter).transpose()?;
        if matches!(filter, Some(ScimFilter::UserNameEq(_))) {
            return Err(ScimError::InvalidFilter.into());
        }
        let (start, count) = page(&query);
        let (rows, total) = self
            .repo
            .list_groups(&caller.ctx, filter.as_ref(), start, count)
            .await?;
        let resources: Vec<Value> = rows.iter().map(|r| self.group_json(r)).collect();
        Ok(ScimReply::ok(200, list_json(total, start, resources)))
    }

    pub async fn replace_group(
        &self,
        caller: &ScimCaller,
        id: &str,
        body: &Value,
    ) -> Result<ScimReply, ScimHttpError> {
        let new: ScimGroup = parse_group(body)?;
        let current = self
            .repo
            .get_group(&caller.ctx, parse_group_id(id)?)
            .await?;
        let change = diff_group(&current.members, &new.members, Some(new.display_name));
        self.apply_group_change(caller, current, change).await
    }

    pub async fn patch_group(
        &self,
        caller: &ScimCaller,
        id: &str,
        body: &Value,
    ) -> Result<ScimReply, ScimHttpError> {
        let ops = parse_patch(body)?;
        let current = self
            .repo
            .get_group(&caller.ctx, parse_group_id(id)?)
            .await?;
        let change = apply_group_patch(&current.members, &ops)?;
        self.apply_group_change(caller, current, change).await
    }

    async fn apply_group_change(
        &self,
        caller: &ScimCaller,
        current: ScimGroupRow,
        change: litellm_domain::identity::scim::GroupChange,
    ) -> Result<ScimReply, ScimHttpError> {
        if caller.shadow() {
            let affected = destructive_count(ScimChange::Group(&change));
            let diff = json!({
                "id": current.id.to_string(),
                "added": change.add.len(),
                "removed": change.remove.len(),
                "renamed": change.display_name.is_some(),
            });
            self.shadow_diff(caller, "Group", "update", affected, diff)
                .await?;
            return Ok(ScimReply::ok(200, self.group_json(&current)));
        }
        let row = self
            .repo
            .update_group(
                &self.audit(caller),
                &caller.ctx,
                current.id,
                &change,
                &self.guard(),
            )
            .await?;
        Ok(ScimReply::ok(200, self.group_json(&row)))
    }

    /// `DELETE /Groups/{id}` detaches: only the memberships this provider granted through the
    /// group go; the team, its keys and every other member stay.
    pub async fn delete_group(
        &self,
        caller: &ScimCaller,
        id: &str,
    ) -> Result<ScimReply, ScimHttpError> {
        let id = parse_group_id(id)?;
        if caller.shadow() {
            let current = self.repo.get_group(&caller.ctx, id).await?;
            let affected = u64::try_from(current.members.len()).unwrap_or(u64::MAX);
            self.shadow_diff(
                caller,
                "Group",
                "delete",
                affected,
                json!({"id": id.to_string()}),
            )
            .await?;
            return Ok(ScimReply::no_content());
        }
        self.repo
            .delete_group(&self.audit(caller), &caller.ctx, id, &self.guard())
            .await?;
        Ok(ScimReply::no_content())
    }

    pub fn service_provider_config(&self) -> Value {
        json!({
            "schemas": ["urn:ietf:params:scim:schemas:core:2.0:ServiceProviderConfig"],
            "patch": {"supported": true},
            "bulk": {"supported": false, "maxOperations": 0, "maxPayloadSize": 0},
            "filter": {"supported": true, "maxResults": MAX_PAGE},
            "changePassword": {"supported": false},
            "sort": {"supported": false},
            "etag": {"supported": false},
            "authenticationSchemes": [{
                "type": "oauthbearertoken",
                "name": "Bearer token",
                "description": "A SCIM token issued for the provider",
                "specUri": "https://www.rfc-editor.org/info/rfc6750",
                "primary": true,
            }],
            "meta": {
                "resourceType": "ServiceProviderConfig",
                "location": format!("{}/scim/v2/ServiceProviderConfig", self.base_url),
            },
        })
    }

    pub fn schemas(&self) -> Value {
        let attribute = |name: &str, kind: &str, required: bool, mutability: &str| {
            json!({
                "name": name, "type": kind, "multiValued": false, "required": required,
                "mutability": mutability, "returned": "default", "uniqueness": "none",
            })
        };
        let user = json!({
            "id": USER_SCHEMA, "name": "User", "description": "User account",
            "attributes": [
                attribute("userName", "string", true, "readWrite"),
                attribute("externalId", "string", false, "readWrite"),
                attribute("displayName", "string", false, "readWrite"),
                attribute("active", "boolean", false, "readWrite"),
            ],
            "meta": {"resourceType": "Schema", "location": format!("{}/scim/v2/Schemas/{USER_SCHEMA}", self.base_url)},
        });
        let group = json!({
            "id": GROUP_SCHEMA, "name": "Group", "description": "Group of users",
            "attributes": [
                attribute("displayName", "string", true, "readWrite"),
                attribute("externalId", "string", false, "readWrite"),
                {
                    "name": "members", "type": "complex", "multiValued": true, "required": false,
                    "mutability": "readWrite", "returned": "default", "uniqueness": "none",
                    "subAttributes": [attribute("value", "string", false, "immutable")],
                },
            ],
            "meta": {"resourceType": "Schema", "location": format!("{}/scim/v2/Schemas/{GROUP_SCHEMA}", self.base_url)},
        });
        list_json(2, 0, vec![user, group])
    }

    pub fn resource_types(&self) -> Value {
        let resource = |name: &str, endpoint: &str, schema: &str| {
            json!({
                "schemas": ["urn:ietf:params:scim:schemas:core:2.0:ResourceType"],
                "id": name, "name": name, "endpoint": endpoint, "schema": schema,
                "meta": {
                    "resourceType": "ResourceType",
                    "location": format!("{}/scim/v2/ResourceTypes/{name}", self.base_url),
                },
            })
        };
        list_json(
            2,
            0,
            vec![
                resource("User", "/Users", USER_SCHEMA),
                resource("Group", "/Groups", GROUP_SCHEMA),
            ],
        )
    }

    async fn provider_for(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        action: Action,
    ) -> Result<litellm_ports::identity::ProviderRow, ScimAdminError> {
        let row = match self.identity.get_provider(provider).await {
            Ok(row) if row.kind == ProviderKind::Scim => row,
            Ok(_) | Err(IdentityRepoError::NotFound) => {
                return Err(hide_missing(actor));
            }
            Err(error) => return Err(ScimAdminError::Persistence(error.to_string())),
        };
        match authorize(&actor.subject, &action, &provider_target(row.owner_org)) {
            Decision::Allow => Ok(row),
            Decision::Deny(_) => Err(ScimAdminError::Forbidden),
        }
    }

    /// Issues a token of `provider`: `scim-<prefix8>-<secret32>`, one year by default and two at
    /// most, optionally with its own allowlist. At most two valid tokens exist per provider.
    pub async fn create_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        request: TokenRequest,
    ) -> Result<IssuedScimToken, ScimAdminError> {
        self.provider_for(actor, provider, Action::Write(AdminResource::ScimTokens))
            .await?;
        self.issue_token(actor, provider, request, None).await
    }

    /// Issues a successor of the valid token `token`: the same lifetime and allowlist, so the
    /// IdP can switch over while the old token still works. The old token stays valid until it is
    /// revoked, and at most two valid tokens may exist, so a rotation is refused while the
    /// provider holds two.
    pub async fn rotate_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        token: ScimTokenId,
        idempotency_key: String,
    ) -> Result<IssuedScimToken, ScimAdminError> {
        self.provider_for(actor, provider, Action::Write(AdminResource::ScimTokens))
            .await?;
        let now = self.clock.now();
        let old = self
            .repo
            .list_tokens(provider)
            .await?
            .into_iter()
            .find(|t| t.id == token && t.revoked_at.is_none() && t.expires_at > now)
            .ok_or(ScimAdminError::NotFound)?;
        let request = TokenRequest {
            ttl: Some(old.expires_at.duration_since(old.created_at)),
            allowed_cidrs: old.allowed_cidrs,
            idempotency_key: Some(idempotency_key),
        };
        self.issue_token(actor, provider, request, Some(token))
            .await
    }

    async fn issue_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        request: TokenRequest,
        rotates: Option<ScimTokenId>,
    ) -> Result<IssuedScimToken, ScimAdminError> {
        let now = self.clock.now();
        let expires_at = token_expires_at(now, request.ttl)
            .ok_or(ScimAdminError::Invalid("token lifetime out of range"))?;
        let idempotency = token_idempotency(actor, provider, &request, rotates)?;
        let (secret, prefix) = self.render_token()?;
        let id = ScimTokenId::new(self.ids.ulid());
        let row = NewScimToken {
            id,
            token_hash: hash_token(secret.expose()).0,
            prefix: prefix.to_string(),
            expires_at,
            allowed_cidrs: request.allowed_cidrs,
            idempotency,
        };
        self.repo
            .create_token(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                provider,
                &row,
            )
            .await?;
        Ok(IssuedScimToken {
            id,
            secret,
            prefix: row.prefix,
            expires_at,
        })
    }

    fn render_token(
        &self,
    ) -> Result<(SecretValue, litellm_domain::keys::KeyPrefix), ScimAdminError> {
        for _ in 0..RENDER_ATTEMPTS {
            let mut prefix = Zeroizing::new([0u8; PREFIX_BYTES]);
            let mut secret = Zeroizing::new([0u8; SECRET_BYTES]);
            self.rng.fill(prefix.as_mut_slice());
            self.rng.fill(secret.as_mut_slice());
            match render_token(prefix.as_slice(), secret.as_slice()) {
                Ok(rendered) => return Ok(rendered),
                Err(KeyFormatError::NotEnoughEntropy) => continue,
                Err(e @ KeyFormatError::WrongShape) => {
                    return Err(ScimAdminError::Persistence(e.to_string()));
                }
            }
        }
        Err(ScimAdminError::Persistence(
            KeyFormatError::NotEnoughEntropy.to_string(),
        ))
    }

    pub async fn revoke_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        token: ScimTokenId,
    ) -> Result<(), ScimAdminError> {
        self.provider_for(actor, provider, Action::Write(AdminResource::ScimTokens))
            .await?;
        Ok(self
            .repo
            .revoke_token(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                provider,
                token,
            )
            .await?)
    }

    pub async fn list_tokens(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> Result<Vec<ScimTokenMeta>, ScimAdminError> {
        self.provider_for(actor, provider, Action::Read(AdminResource::ScimTokens))
            .await?;
        Ok(self.repo.list_tokens(provider).await?)
    }

    pub async fn list_group_links(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> Result<Vec<ScimGroupLink>, ScimAdminError> {
        self.provider_for(actor, provider, Action::Read(AdminResource::RoleMappings))
            .await?;
        Ok(self.repo.list_group_links(provider).await?)
    }

    /// Links the IdP group `external_group` to `team`: a SCIM `POST /Groups` of that name then
    /// lands in the team instead of creating one. Takes effect for groups created afterwards.
    pub async fn create_group_link(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> Result<ScimGroupLink, ScimAdminError> {
        self.provider_for(actor, provider, Action::Write(AdminResource::RoleMappings))
            .await?;
        check_external_group(external_group)?;
        Ok(self
            .repo
            .create_group_link(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                provider,
                external_group,
                team,
            )
            .await?)
    }

    pub async fn update_group_link(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> Result<ScimGroupLink, ScimAdminError> {
        self.provider_for(actor, provider, Action::Write(AdminResource::RoleMappings))
            .await?;
        Ok(self
            .repo
            .update_group_link(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                provider,
                external_group,
                team,
            )
            .await?)
    }

    pub async fn delete_group_link(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        external_group: &str,
    ) -> Result<(), ScimAdminError> {
        self.provider_for(actor, provider, Action::Write(AdminResource::RoleMappings))
            .await?;
        Ok(self
            .repo
            .delete_group_link(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                provider,
                external_group,
            )
            .await?)
    }

    /// Lets destructive requests through until `until` (at most a day away) after an
    /// administrator checked a trip.
    pub async fn approve_guard(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        until: Timestamp,
    ) -> Result<(), ScimAdminError> {
        self.provider_for(actor, provider, Action::ApproveScimGuard)
            .await?;
        let now = self.clock.now();
        let latest = now
            .checked_add(MAX_GUARD_APPROVAL)
            .map_err(|_| ScimAdminError::Invalid("approval out of range"))?;
        if until <= now || until > latest {
            return Err(ScimAdminError::Invalid("approval out of range"));
        }
        Ok(self
            .repo
            .approve_guard(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                provider,
                until,
            )
            .await?)
    }

    pub async fn reset_guard(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> Result<(), ScimAdminError> {
        self.provider_for(actor, provider, Action::Write(AdminResource::ScimGuard))
            .await?;
        Ok(self
            .repo
            .reset_guard(&audit_entry(actor, EventId::new(self.ids.ulid())), provider)
            .await?)
    }

    pub async fn guard_state(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> Result<GuardState, ScimAdminError> {
        let row = self
            .provider_for(actor, provider, Action::Read(AdminResource::ScimGuard))
            .await?;
        let ProviderConfig::Scim(config) = validate_config(row.kind, row.scope(), &row.config)
            .map_err(|_| ScimAdminError::Invalid("the stored provider config is invalid"))?
        else {
            return Err(ScimAdminError::NotFound);
        };
        Ok(self
            .repo
            .guard_state(provider, &config.guard, self.clock.now())
            .await?)
    }
}

/// The idempotency slot of a token request: the digest covers the provider and the requested
/// lifetime and allowlist, never a secret.
fn token_idempotency(
    actor: &Actor,
    provider: IdentityProviderId,
    request: &TokenRequest,
    rotates: Option<ScimTokenId>,
) -> Result<Option<IdempotencyKey>, ScimAdminError> {
    let Some(key) = &request.idempotency_key else {
        return Ok(None);
    };
    if key.is_empty() || key.len() > IDEMPOTENCY_KEY_MAX {
        return Err(ScimAdminError::Invalid(
            "`Idempotency-Key` must be 1 to 255 bytes",
        ));
    }
    let digest = json!({
        "op": if rotates.is_some() { "scim_token.rotate" } else { "scim_token.create" },
        "provider": provider.to_string(),
        "rotates": rotates.map(|token| token.to_string()),
        "ttl_s": request.ttl.map(|ttl| ttl.as_secs()),
        "allowed_cidrs": request
            .allowed_cidrs
            .as_ref()
            .map(|cidrs| cidrs.iter().map(ToString::to_string).collect::<Vec<_>>()),
    });
    let canonical = serde_json::to_vec(&digest)
        .map_err(|_| ScimAdminError::Persistence("request does not encode".to_owned()))?;
    Ok(Some(IdempotencyKey {
        principal_id: principal_id(actor),
        key: key.clone(),
        request_sha256: Sha256::digest(canonical).into(),
    }))
}

/// Longest external group name a link takes (the SCIM `displayName` it is matched against).
const EXTERNAL_GROUP_MAX: usize = 255;

fn check_external_group(name: &str) -> Result<(), ScimAdminError> {
    if name.is_empty() || name.len() > EXTERNAL_GROUP_MAX || name.chars().any(char::is_control) {
        return Err(ScimAdminError::Invalid(
            "the external group name must be 1 to 255 bytes without control characters",
        ));
    }
    Ok(())
}

/// A missing provider is `NotFound` only to an actor allowed to administer tokens everywhere;
/// to anyone else it is `Forbidden`, so ids of other tenants are not an oracle.
fn hide_missing(actor: &Actor) -> ScimAdminError {
    match authorize(
        &actor.subject,
        &Action::Write(AdminResource::ScimTokens),
        &Target::default(),
    ) {
        Decision::Allow => ScimAdminError::NotFound,
        Decision::Deny(_) => ScimAdminError::Forbidden,
    }
}

fn parse_user_id(id: &str) -> Result<UserId, ScimHttpError> {
    UserId::from_str(id).map_err(|_| ScimHttpError::not_found())
}

fn parse_group_id(id: &str) -> Result<ScimGroupId, ScimHttpError> {
    ScimGroupId::from_str(id).map_err(|_| ScimHttpError::not_found())
}

/// The 0-based offset and the count of a list request.
fn page(query: &ListQuery<'_>) -> (u64, u64) {
    let start = query.start_index.unwrap_or(1).max(1);
    let count = query.count.unwrap_or(DEFAULT_PAGE).clamp(0, MAX_PAGE);
    (
        u64::try_from(start - 1).unwrap_or(0),
        u64::try_from(count).unwrap_or(0),
    )
}

fn list_json(total: u64, offset: u64, resources: Vec<Value>) -> Value {
    json!({
        "schemas": [LIST_SCHEMA],
        "totalResults": total,
        "startIndex": offset + 1,
        "itemsPerPage": resources.len(),
        "Resources": resources,
    })
}

impl From<IdentityRepoError> for ScimAdminError {
    fn from(e: IdentityRepoError) -> ScimAdminError {
        match e {
            IdentityRepoError::NotFound => ScimAdminError::NotFound,
            other => ScimAdminError::Persistence(other.to_string()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScimResource {
    Users,
    Groups,
}

/// The query of a list request, as received.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ListParams {
    pub filter: Option<String>,
    pub start_index: Option<i64>,
    pub count: Option<i64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScimOp {
    Create(Value),
    Get(String),
    List(ListParams),
    Replace(String, Value),
    Patch(String, Value),
    Delete(String),
}

/// What the HTTP layer needs from the SCIM use cases.
pub trait ScimFlows: Send + Sync + 'static {
    fn authenticate(
        &self,
        token: &SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<ScimCaller, ScimHttpError>> + Send;

    fn handle(
        &self,
        caller: &ScimCaller,
        resource: ScimResource,
        op: ScimOp,
    ) -> impl Future<Output = Result<ScimReply, ScimHttpError>> + Send;

    fn service_provider_config(&self) -> Value;
    fn schemas(&self) -> Value;
    fn resource_types(&self) -> Value;
}

impl<R, I, L, G, C, S> ScimFlows for Scim<R, I, L, G, C, S>
where
    R: ScimRepo,
    I: IdentityRepo + Clone,
    L: LicenseRepo + 'static,
    G: IdGen + 'static,
    C: Clock,
    S: SecretRng,
    Scim<R, I, L, G, C, S>: Send + Sync + 'static,
{
    fn authenticate(
        &self,
        token: &SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<ScimCaller, ScimHttpError>> + Send {
        Scim::authenticate(self, token, ctx)
    }

    async fn handle(
        &self,
        caller: &ScimCaller,
        resource: ScimResource,
        op: ScimOp,
    ) -> Result<ScimReply, ScimHttpError> {
        match (resource, op) {
            (ScimResource::Users, ScimOp::Create(body)) => self.create_user(caller, &body).await,
            (ScimResource::Users, ScimOp::Get(id)) => self.get_user(caller, &id).await,
            (ScimResource::Users, ScimOp::List(q)) => self.list_users(caller, query(&q)).await,
            (ScimResource::Users, ScimOp::Replace(id, body)) => {
                self.replace_user(caller, &id, &body).await
            }
            (ScimResource::Users, ScimOp::Patch(id, body)) => {
                self.patch_user(caller, &id, &body).await
            }
            (ScimResource::Users, ScimOp::Delete(id)) => self.delete_user(caller, &id).await,
            (ScimResource::Groups, ScimOp::Create(body)) => self.create_group(caller, &body).await,
            (ScimResource::Groups, ScimOp::Get(id)) => self.get_group(caller, &id).await,
            (ScimResource::Groups, ScimOp::List(q)) => self.list_groups(caller, query(&q)).await,
            (ScimResource::Groups, ScimOp::Replace(id, body)) => {
                self.replace_group(caller, &id, &body).await
            }
            (ScimResource::Groups, ScimOp::Patch(id, body)) => {
                self.patch_group(caller, &id, &body).await
            }
            (ScimResource::Groups, ScimOp::Delete(id)) => self.delete_group(caller, &id).await,
        }
    }

    fn service_provider_config(&self) -> Value {
        Scim::service_provider_config(self)
    }

    fn schemas(&self) -> Value {
        Scim::schemas(self)
    }

    fn resource_types(&self) -> Value {
        Scim::resource_types(self)
    }
}

fn query(params: &ListParams) -> ListQuery<'_> {
    ListQuery {
        filter: params.filter.as_deref(),
        start_index: params.start_index,
        count: params.count,
    }
}

/// What the HTTP layer needs from SCIM token and change-guard administration.
pub trait ScimAdminFlows: Send + Sync + 'static {
    fn create_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        request: TokenRequest,
    ) -> impl Future<Output = Result<IssuedScimToken, ScimAdminError>> + Send;

    fn rotate_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        token: ScimTokenId,
        idempotency_key: String,
    ) -> impl Future<Output = Result<IssuedScimToken, ScimAdminError>> + Send;

    fn revoke_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        token: ScimTokenId,
    ) -> impl Future<Output = Result<(), ScimAdminError>> + Send;

    fn list_tokens(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<ScimTokenMeta>, ScimAdminError>> + Send;

    fn list_group_links(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<ScimGroupLink>, ScimAdminError>> + Send;

    fn create_group_link(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> impl Future<Output = Result<ScimGroupLink, ScimAdminError>> + Send;

    fn update_group_link(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> impl Future<Output = Result<ScimGroupLink, ScimAdminError>> + Send;

    fn delete_group_link(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        external_group: &str,
    ) -> impl Future<Output = Result<(), ScimAdminError>> + Send;

    fn approve_guard(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        until: Timestamp,
    ) -> impl Future<Output = Result<(), ScimAdminError>> + Send;

    fn reset_guard(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<(), ScimAdminError>> + Send;

    fn guard_state(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<GuardState, ScimAdminError>> + Send;
}

impl<R, I, L, G, C, S> ScimAdminFlows for Scim<R, I, L, G, C, S>
where
    R: ScimRepo,
    I: IdentityRepo + Clone,
    L: LicenseRepo + 'static,
    G: IdGen + 'static,
    C: Clock,
    S: SecretRng,
    Scim<R, I, L, G, C, S>: Send + Sync + 'static,
{
    fn create_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        request: TokenRequest,
    ) -> impl Future<Output = Result<IssuedScimToken, ScimAdminError>> + Send {
        Scim::create_token(self, actor, provider, request)
    }

    fn rotate_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        token: ScimTokenId,
        idempotency_key: String,
    ) -> impl Future<Output = Result<IssuedScimToken, ScimAdminError>> + Send {
        Scim::rotate_token(self, actor, provider, token, idempotency_key)
    }

    fn revoke_token(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        token: ScimTokenId,
    ) -> impl Future<Output = Result<(), ScimAdminError>> + Send {
        Scim::revoke_token(self, actor, provider, token)
    }

    fn list_tokens(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<ScimTokenMeta>, ScimAdminError>> + Send {
        Scim::list_tokens(self, actor, provider)
    }

    fn list_group_links(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<ScimGroupLink>, ScimAdminError>> + Send {
        Scim::list_group_links(self, actor, provider)
    }

    fn create_group_link(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> impl Future<Output = Result<ScimGroupLink, ScimAdminError>> + Send {
        Scim::create_group_link(self, actor, provider, external_group, team)
    }

    fn update_group_link(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> impl Future<Output = Result<ScimGroupLink, ScimAdminError>> + Send {
        Scim::update_group_link(self, actor, provider, external_group, team)
    }

    fn delete_group_link(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        external_group: &str,
    ) -> impl Future<Output = Result<(), ScimAdminError>> + Send {
        Scim::delete_group_link(self, actor, provider, external_group)
    }

    fn approve_guard(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
        until: Timestamp,
    ) -> impl Future<Output = Result<(), ScimAdminError>> + Send {
        Scim::approve_guard(self, actor, provider, until)
    }

    fn reset_guard(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<(), ScimAdminError>> + Send {
        Scim::reset_guard(self, actor, provider)
    }

    fn guard_state(
        &self,
        actor: &Actor,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<GuardState, ScimAdminError>> + Send {
        Scim::guard_state(self, actor, provider)
    }
}
