//! Identity configuration persistence (design §8.21.2, §8.21.3, §8.21.6, §8.21.14; plan Task 16).
//!
//! Every write method is one transaction that writes the entity, bumps the configuration
//! revision of the affected scope (platform-level rows bump the global scope, organization-level
//! rows that organization's) and records one `audit_log` row plus one `admin_audit` outbox event.
//! A create method that takes an [`IdempotencyKey`] writes the record in that same transaction; a
//! retry of the same request returns the id the first attempt created.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;

use ipnet::IpNet;
use litellm_domain::authz::{Role, RoleGrant};
use litellm_domain::credential::CredentialKind;
use litellm_domain::identity::AuthSettings;
use litellm_domain::identity::login::{
    IdentityChannel, InvitationMatch, LinkedUser, LoginPlan, OrgAuthPolicy, UserStatus,
    VerifiedAssertion,
};
use litellm_domain::identity::mapping::{
    GrantTarget, MappingMatch, MappingTarget, RoleDiff, RoleMapping, RoleSync,
};
use litellm_domain::identity::provider::{ProviderKind, ProviderScope, SsoWebhookConfig};
use litellm_domain::identity::webhook::SsoWebhookResponse;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, EventId, IdentityProviderId, InvitationId, JwtKeyMappingId,
    MembershipId, OrgId, RoleMappingId, TeamId, UserId, UserIdentityId,
};

use litellm_util::secret::SecretValue;

pub use litellm_domain::identity::provider::ProviderMode;

use crate::idempotency::IdempotencyKey;
use crate::license::{LimitContext, LimitRejected};
use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IdentityRepoError {
    #[error("not found")]
    NotFound,
    #[error("version conflict")]
    VersionConflict,
    #[error("duplicate: {0}")]
    Duplicate(String),
    /// The write breaks a rule the database enforces (a check or foreign key, or the scope rule
    /// of a jwt-key mapping).
    #[error("invalid: {0}")]
    Invalid(String),
    #[error("idempotency key reused with a different request")]
    IdempotencyMismatch,
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// A stored, non-deleted provider.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderRow {
    pub id: IdentityProviderId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub kind: ProviderKind,
    pub enabled: bool,
    pub mode: ProviderMode,
    pub config: serde_json::Value,
    pub credential_id: Option<CredentialId>,
    pub aux_credential_id: Option<CredentialId>,
    pub max_role: Role,
    pub role_sync: RoleSync,
    pub jit_enabled: bool,
    pub created_by_role: Option<Role>,
    pub version: u64,
}

impl ProviderRow {
    pub fn scope(&self) -> ProviderScope {
        scope_of(self.owner_org)
    }
}

/// The scope of a provider owned by `owner_org`.
pub fn scope_of(owner_org: Option<OrgId>) -> ProviderScope {
    owner_org.map_or(ProviderScope::Platform, ProviderScope::Org)
}

/// What a caller chooses when creating a provider.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderDraft {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub kind: ProviderKind,
    pub enabled: bool,
    pub mode: ProviderMode,
    pub config: serde_json::Value,
    pub credential_id: Option<CredentialId>,
    pub aux_credential_id: Option<CredentialId>,
    pub max_role: Role,
    pub role_sync: RoleSync,
    pub jit_enabled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewProvider {
    pub id: IdentityProviderId,
    pub draft: ProviderDraft,
    pub created_by_user: Option<UserId>,
    pub created_by_role: Option<Role>,
}

/// Fields to change; `None` leaves a field as is. `kind` and `owner_org` never change.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProviderPatch {
    pub name: Option<String>,
    pub enabled: Option<bool>,
    pub mode: Option<ProviderMode>,
    pub config: Option<serde_json::Value>,
    pub credential_id: Option<Option<CredentialId>>,
    pub aux_credential_id: Option<Option<CredentialId>>,
    pub max_role: Option<Role>,
    pub role_sync: Option<RoleSync>,
    pub jit_enabled: Option<bool>,
}

/// A stored `idp_role_mappings` row. The organization inside a `MappingTarget::Team` is the
/// `teams.org_id` the repository joined, never a stored copy (E-T5-1 ①).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappingRow {
    pub id: RoleMappingId,
    pub provider_id: IdentityProviderId,
    pub match_: MappingMatch,
    pub target: MappingTarget,
    pub confirm_platform_role: bool,
    pub created_by_user: Option<UserId>,
}

impl MappingRow {
    pub fn role_mapping(&self) -> RoleMapping {
        RoleMapping {
            id: self.id,
            match_: self.match_.clone(),
            target: self.target,
            confirm_platform_role: self.confirm_platform_role,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JwtKeyMappingRow {
    pub id: JwtKeyMappingId,
    pub provider_id: IdentityProviderId,
    pub claim_name: String,
    pub claim_value: String,
    pub key_id: ApiKeyId,
    pub created_by: String,
    pub version: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JwtKeyMappingPatch {
    pub claim_name: Option<String>,
    pub claim_value: Option<String>,
    pub key_id: Option<ApiKeyId>,
}

/// A credential's owner and kind, the facts a provider reference is checked against (D34).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CredentialRef {
    pub owner_org: Option<OrgId>,
    pub kind: CredentialKind,
}

/// The key a jwt-key mapping points at, with what `authz::owner_reach` needs: the owner user's
/// platform and membership roles, or a ServiceAccount's bound role row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappedKey {
    pub org: OrgId,
    pub owner_user: Option<UserId>,
    pub held: Vec<(RoleGrant, Option<OrgId>)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrgIdentityRow {
    pub org: OrgId,
    pub auth_policy: OrgAuthPolicy,
    pub allowed_cidrs: Option<Vec<IpNet>>,
}

/// Everything an `IdentityDirectory` serves, read in one read-only transaction: enabled providers
/// with their mappings, the platform settings and the organizations' policies and allowlists.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectoryRows {
    pub providers: Vec<ProviderRow>,
    pub mappings: Vec<MappingRow>,
    pub settings: AuthSettings,
    pub orgs: Vec<OrgIdentityRow>,
}

pub trait IdentityRepo: Send + Sync {
    fn create_provider(
        &self,
        audit: &AuditEntry,
        p: &NewProvider,
        idem: Option<&IdempotencyKey>,
    ) -> impl Future<Output = Result<IdentityProviderId, IdentityRepoError>> + Send;

    /// Returns the new version; `VersionConflict` when the row moved on.
    fn update_provider(
        &self,
        audit: &AuditEntry,
        id: IdentityProviderId,
        expected_version: u64,
        patch: &ProviderPatch,
    ) -> impl Future<Output = Result<u64, IdentityRepoError>> + Send;

    /// Soft-deletes the provider; its SCIM tokens and jwt-key mappings go with it, and the
    /// `user_identities` it linked stay for the audit trail.
    fn delete_provider(
        &self,
        audit: &AuditEntry,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;

    /// The providers of `owner`, or of every scope for `None`.
    fn list_providers(
        &self,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<ProviderRow>, IdentityRepoError>> + Send;

    fn get_provider(
        &self,
        id: IdentityProviderId,
    ) -> impl Future<Output = Result<ProviderRow, IdentityRepoError>> + Send;

    fn create_mapping(
        &self,
        audit: &AuditEntry,
        m: &MappingRow,
        idem: Option<&IdempotencyKey>,
    ) -> impl Future<Output = Result<RoleMappingId, IdentityRepoError>> + Send;

    fn delete_mapping(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        id: RoleMappingId,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;

    fn list_mappings(
        &self,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<MappingRow>, IdentityRepoError>> + Send;

    /// `Invalid` when the key is not in the provider's scope: an organization provider maps only
    /// keys of its own organization.
    fn create_jwt_key_mapping(
        &self,
        audit: &AuditEntry,
        m: &JwtKeyMappingRow,
        idem: Option<&IdempotencyKey>,
    ) -> impl Future<Output = Result<JwtKeyMappingId, IdentityRepoError>> + Send;

    fn update_jwt_key_mapping(
        &self,
        audit: &AuditEntry,
        id: JwtKeyMappingId,
        expected_version: u64,
        patch: &JwtKeyMappingPatch,
    ) -> impl Future<Output = Result<u64, IdentityRepoError>> + Send;

    /// Deletes the mapping only while it still points at `key`, the key the caller was
    /// authorized against; otherwise `VersionConflict`.
    fn delete_jwt_key_mapping(
        &self,
        audit: &AuditEntry,
        id: JwtKeyMappingId,
        key: ApiKeyId,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;

    fn list_jwt_key_mappings(
        &self,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<JwtKeyMappingRow>, IdentityRepoError>> + Send;

    fn get_jwt_key_mapping(
        &self,
        id: JwtKeyMappingId,
    ) -> impl Future<Output = Result<JwtKeyMappingRow, IdentityRepoError>> + Send;

    fn get_auth_settings(
        &self,
    ) -> impl Future<Output = Result<(AuthSettings, u64), IdentityRepoError>> + Send;

    fn update_auth_settings(
        &self,
        audit: &AuditEntry,
        expected_version: u64,
        settings: &AuthSettings,
    ) -> impl Future<Output = Result<u64, IdentityRepoError>> + Send;

    fn get_auth_policy(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<OrgAuthPolicy, IdentityRepoError>> + Send;

    fn put_auth_policy(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        policy: &OrgAuthPolicy,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;

    fn load_directory(
        &self,
    ) -> impl Future<Output = Result<DirectoryRows, IdentityRepoError>> + Send;

    /// The `teams.org_id` of each live team among `teams`; missing teams are absent.
    fn team_orgs(
        &self,
        teams: &[TeamId],
    ) -> impl Future<Output = Result<BTreeMap<TeamId, OrgId>, IdentityRepoError>> + Send;

    fn credential_ref(
        &self,
        id: CredentialId,
    ) -> impl Future<Output = Result<CredentialRef, IdentityRepoError>> + Send;

    fn mapped_key(
        &self,
        key: ApiKeyId,
    ) -> impl Future<Output = Result<MappedKey, IdentityRepoError>> + Send;
}

/// Why an identity-provider call or a password operation failed. Texts never carry a secret.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IdpError {
    #[error("provider discovery failed")]
    Discovery,
    #[error("provider key set unavailable")]
    Jwks,
    #[error("token request failed")]
    Token,
    /// The id token was refused; the payload names the reason (an enum variant name).
    #[error("id token rejected: {0}")]
    IdTokenRejected(String),
    #[error("provider policy violated")]
    PolicyViolation,
    #[error("service unavailable")]
    Unavailable,
}

/// The outcome of checking a password against a stored hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PasswordCheck {
    /// `needs_rehash` is set when the stored hash uses weaker parameters than the current ones.
    Match {
        needs_rehash: bool,
    },
    Mismatch,
}

pub trait PasswordHasher: Send + Sync {
    /// A PHC string for `pw` with a fresh random salt.
    fn hash(&self, pw: &SecretValue) -> impl Future<Output = Result<String, IdpError>> + Send;

    /// Checks `pw` against `phc`; a stored hash that cannot be parsed is a `Mismatch`.
    fn verify(
        &self,
        pw: &SecretValue,
        phc: &str,
    ) -> impl Future<Output = Result<PasswordCheck, IdpError>> + Send;
}

pub trait BreachedPasswords: Send + Sync {
    /// Whether `pw` appears in a known breach corpus.
    fn is_breached(&self, pw: &SecretValue) -> impl Future<Output = Result<bool, IdpError>> + Send;
}

/// The local account a login name resolves to.
#[derive(Clone, PartialEq, Eq)]
pub struct LocalCredential {
    pub user: UserId,
    /// `None` for an account without a local password.
    pub phc: Option<String>,
    pub status: UserStatus,
    pub home_org: Option<OrgId>,
    pub is_platform_admin: bool,
}

impl std::fmt::Debug for LocalCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalCredential")
            .field("user", &self.user)
            .field("status", &self.status)
            .field("home_org", &self.home_org)
            .field("is_platform_admin", &self.is_platform_admin)
            .finish_non_exhaustive()
    }
}

/// What a request authenticated by a session is checked against, read from the database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSubject {
    pub status: UserStatus,
    pub session_epoch: u64,
    pub grants: Vec<RoleGrant>,
}

/// What the database says about an assertion before the login is decided (§8.21.4 steps 1 and 2).
/// `invitation` is a pending invitation for the assertion's e-mail, addressed by
/// `invitation_id`; `current_provider_grants` is what the provider granted to the linked user (or
/// to the invited user when there is no link) so far.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LoginLookup {
    pub linked: Option<LinkedUser>,
    pub invitation: Option<InvitationMatch>,
    pub invitation_id: Option<InvitationId>,
    pub verified_domain_org: Option<OrgId>,
    pub current_provider_grants: BTreeSet<GrantTarget>,
    pub user_is_platform_admin: bool,
}

/// Ids the login transaction may need, drawn from the `IdGen` by the caller: the new user, the
/// new identity row, one membership per added grant plus one for an accepted invitation, the
/// role-sync audit row and the alert raised when a platform role is protected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoginIds {
    pub user: UserId,
    pub identity: UserIdentityId,
    pub memberships: Vec<MembershipId>,
    pub sync_audit: EventId,
    pub alert: EventId,
}

/// A decided login, ready to be written in one transaction. `email` is the normalized form;
/// `limit` is set for the plans that add to a license counter.
#[derive(Debug, Clone, PartialEq)]
pub struct AppliedPlan {
    pub plan: LoginPlan,
    pub provider: IdentityProviderId,
    pub subject: String,
    pub channel: IdentityChannel,
    pub email: Option<String>,
    pub invitation: Option<InvitationId>,
    pub diff: RoleDiff,
    pub limit: Option<LimitContext>,
    pub ids: LoginIds,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoginApplied {
    pub user: UserId,
    pub created: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LoginRepoError {
    /// A just-in-time user would take an e-mail another live user holds (D38).
    #[error("e-mail already in use")]
    EmailInUse,
    #[error("license limit reached")]
    LicenseLimit(LimitRejected),
    /// The sync would remove the last platform_admin that can still sign in locally; nothing was
    /// written and an `identity` alert was queued.
    #[error("the last platform admin cannot be removed by a role sync")]
    LastPlatformAdmin,
    /// A concurrent login moved the facts this one was decided on; deciding again is safe.
    #[error("login facts changed concurrently")]
    Raced,
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// Calls the platform's `custom_sso_webhook` provider (§8.21.8). Only `display_name` and groups
/// come back, and groups act through role mappings alone.
pub trait SsoWebhookClient: Send + Sync {
    /// The signing secret of the provider's credential.
    fn hmac_key(
        &self,
        p: &ProviderRow,
    ) -> impl Future<Output = Result<SecretValue, IdpError>> + Send;

    fn enrich(
        &self,
        p: &ProviderRow,
        cfg: &SsoWebhookConfig,
        hmac: &SecretValue,
        assertion: &VerifiedAssertion,
    ) -> impl Future<Output = Result<SsoWebhookResponse, IdpError>> + Send;
}

pub trait LoginRepo: Send + Sync {
    /// The stored PHC string of a live user; `None` for an unknown user or one without a local
    /// password.
    fn password_hash(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<Option<String>, IdentityRepoError>> + Send;

    /// The live user whose e-mail equals `login_name` (already `normalize_login_name`d).
    fn local_credentials(
        &self,
        login_name: &str,
    ) -> impl Future<Output = Result<Option<LocalCredential>, IdentityRepoError>> + Send;

    /// One transaction: stores `phc`, stamps `password_changed_at`, raises the user's
    /// `session_epoch` by one (every existing session stops being valid) and audits under
    /// `audit`.
    fn set_password(
        &self,
        audit: &AuditEntry,
        user: UserId,
        phc: &str,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;

    /// Replaces `current_phc` by `new_phc` of the same password, only while the stored hash is
    /// still `current_phc`. Sessions stay valid. Returns whether a row changed.
    fn upgrade_password_hash(
        &self,
        user: UserId,
        current_phc: &str,
        new_phc: &str,
    ) -> impl Future<Output = Result<bool, IdentityRepoError>> + Send;

    /// `None` when the user does not exist or was deleted.
    fn session_subject(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<Option<SessionSubject>, IdentityRepoError>> + Send;

    /// The facts `decide_login` needs: the user `(provider, subject)` is linked to, else a
    /// pending invitation of `email` (already normalized), the organization that verified the
    /// e-mail's domain, and what the provider granted so far. Never matches a user by e-mail.
    fn login_facts(
        &self,
        provider: IdentityProviderId,
        subject: &str,
        email: Option<&str>,
    ) -> impl Future<Output = Result<LoginLookup, IdentityRepoError>> + Send;

    /// One transaction, serialized per `(provider, subject)`: creates the user of a JIT plan or
    /// links the invited one (consuming the invitation exactly once and granting its
    /// membership), writes the `user_identities` row, counts the license counters of
    /// `plan.limit`, applies `plan.diff` to the memberships and platform role the provider
    /// granted, raises `session_epoch` by one when anything was removed, stamps `last_login_at`,
    /// bumps the revision of the organizations touched and audits `identity.login_jit` or
    /// `identity.link` under `audit` and `identity.role_sync` under `plan.ids.sync_audit`.
    fn apply_login(
        &self,
        audit: &AuditEntry,
        plan: &AppliedPlan,
    ) -> impl Future<Output = Result<LoginApplied, LoginRepoError>> + Send;
}
