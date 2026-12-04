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
use jiff::Timestamp;
use litellm_domain::authz::{Role, RoleGrant};
use litellm_domain::credential::CredentialKind;
use litellm_domain::identity::AuthSettings;
use litellm_domain::identity::jwt::JwtRejection;
use litellm_domain::identity::login::{
    ClaimStatus, IdentityChannel, InvitationMatch, LinkedUser, LoginPlan, OrgAuthPolicy,
    UserStatus, VerifiedAssertion,
};
use litellm_domain::identity::mapping::{
    GrantTarget, MappingMatch, MappingTarget, RoleDiff, RoleMapping, RoleSync,
};
use litellm_domain::identity::provider::{
    AuthWebhookConfig, GuardConfig, IntrospectionConfig, JwtConfig, OidcConfig, ProviderKind,
    ProviderScope, SamlConfig, SsoWebhookConfig,
};
use litellm_domain::identity::scim::{
    GroupChange, ScimFilter, ScimGroup, ScimUser, ScimUserChange,
};
use litellm_domain::identity::webhook::{
    AuthWebhookRequest, AuthWebhookResponse, SsoWebhookResponse,
};
use litellm_domain::ids::{
    ApiKeyId, CredentialId, EmailDomainClaimId, EventId, IdentityProviderId, InvitationId,
    JwtKeyMappingId, MembershipId, OrgId, RoleMappingId, ScimGroupId, ScimTokenId, TeamId, UserId,
    UserIdentityId,
};

use litellm_domain::license::limits::Limits;
use litellm_util::secret::SecretValue;
use url::Url;

pub use litellm_domain::identity::provider::ProviderMode;

use crate::idempotency::IdempotencyKey;
use crate::jobs::{JobError, LeaderLease};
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
    /// When an administrator last forced a refresh of the provider's JWK Set: a copy fetched
    /// before it is not used, on any instance.
    pub jwks_refreshed_at: Option<Timestamp>,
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
    pub team: TeamId,
    /// The key can be used now: active or rotating, and not past its expiry.
    pub active: bool,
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

    /// Records that an administrator refreshed the JWK Set of the provider at `at` and bumps the
    /// configuration revision of its scope, so every instance reloads the provider and drops the
    /// copies of its JWK Set fetched before `at`.
    fn mark_jwks_refreshed(
        &self,
        audit: &AuditEntry,
        id: IdentityProviderId,
        at: Timestamp,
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

    /// `confirmed_lockout`: the change took the caller's own address out of an allowlist and the
    /// caller confirmed it; it is recorded in the audit details as `confirmed_lockout`.
    fn update_auth_settings(
        &self,
        audit: &AuditEntry,
        expected_version: u64,
        settings: &AuthSettings,
        confirmed_lockout: bool,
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

/// What an OIDC login starts with: the URL to send the browser to and the one-time values the
/// callback needs. `state` and `nonce` travel in the authorization URL; the PKCE verifier is the
/// secret that never leaves the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OidcBegin {
    pub authorize_url: Url,
    pub state: String,
    pub nonce: SecretValue,
    pub pkce_verifier: SecretValue,
}

/// The callback side of one OIDC login: the authorization `code`, and what `begin` produced for it.
#[derive(Debug, Clone)]
pub struct OidcExchange<'a> {
    pub code: SecretValue,
    pub pkce_verifier: SecretValue,
    pub nonce: &'a SecretValue,
    pub redirect_uri: &'a Url,
}

/// The tokens an IdP issued at login, kept for later token exchanges (§8.10.9). `expires_at` is the
/// id token's `exp`.
#[derive(Debug, Clone)]
pub struct IdpTokens {
    pub id_token: SecretValue,
    pub refresh_token: Option<SecretValue>,
    pub expires_at: Timestamp,
}

#[derive(Debug, Clone)]
pub struct OidcCompleted {
    pub assertion: VerifiedAssertion,
    pub tokens: IdpTokens,
}

/// The OpenID Connect authorization code flow with PKCE (§8.21.4). Failures carry no token,
/// code or claim content.
pub trait OidcClient: Send + Sync {
    /// Builds the authorization request: fresh `state`, `nonce` and PKCE (S256) values.
    fn begin(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        redirect_uri: &Url,
    ) -> impl Future<Output = Result<OidcBegin, IdpError>> + Send;

    /// Trades `code` for an id token and returns the assertion it carries once the signature,
    /// issuer, audience, expiry and `nonce` are verified.
    fn complete(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
        client_secret: Option<&SecretValue>,
        exchange: OidcExchange<'_>,
    ) -> impl Future<Output = Result<OidcCompleted, IdpError>> + Send;
}

/// The client secret of a confidential OIDC provider, opened through the credential service; `None`
/// for a public client.
pub trait OidcCredentials: Send + Sync {
    fn client_secret(
        &self,
        p: &ProviderRow,
    ) -> impl Future<Output = Result<Option<SecretValue>, IdpError>> + Send;
}

/// The claims of a compact JWT read without checking anything: only enough to choose which
/// provider's keys and rules the token is verified under.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnverifiedJwt {
    pub issuer: String,
    pub audiences: Vec<String>,
}

/// A JWT whose signature, issuer, audience, tenant pin and time claims all held. `subject` is the
/// value of the provider's `claim_map.user_id` claim.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedJwt {
    pub provider: IdentityProviderId,
    pub subject: String,
    pub claims: serde_json::Map<String, serde_json::Value>,
    pub expires_at: Timestamp,
}

/// Parses and verifies compact JWS tokens against a provider's JWK Set (§8.21.8, D16).
pub trait JwksSource: Send + Sync {
    /// `None` unless `token` is three base64url segments whose payload is a JSON object with a
    /// string `iss`; the format decision of the authentication chain.
    fn peek(&self, token: &SecretValue) -> Option<UnverifiedJwt>;

    /// Checks the header (algorithm list, `kid`) before any key is fetched, then the signature,
    /// then the claims, all against `now`. `JwksUnavailable` only when no usable key set could
    /// be had.
    fn verify_jwt(
        &self,
        p: &ProviderRow,
        cfg: &JwtConfig,
        token: &SecretValue,
        now: Timestamp,
    ) -> impl Future<Output = Result<VerifiedJwt, JwtRejection>> + Send;
}

/// What an RFC 7662 introspection endpoint said. `claims` is everything it returned and is only
/// ever used to select existing entities.
#[derive(Debug, Clone, PartialEq)]
pub struct IntrospectionResult {
    pub active: bool,
    pub claims: serde_json::Map<String, serde_json::Value>,
    pub exp: Option<Timestamp>,
}

/// Calls the platform's OAuth2 introspection endpoint (§8.21.8).
pub trait TokenIntrospector: Send + Sync {
    /// `Unavailable` when the endpoint cannot answer: an error status, an unreadable body, a
    /// timeout, or a policy refusal.
    fn introspect(
        &self,
        p: &ProviderRow,
        cfg: &IntrospectionConfig,
        client_secret: &SecretValue,
        token: &SecretValue,
    ) -> impl Future<Output = Result<IntrospectionResult, IdpError>> + Send;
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
/// `invitations` are the pending, unexpired invitations of the e-mail (read only when no user is
/// linked), oldest first.
/// `current_provider_grants` is what the provider granted to the linked user so far, empty when
/// there is no link.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LoginLookup {
    pub linked: Option<LinkedUser>,
    pub invitations: Vec<InvitationMatch>,
    pub verified_domain_org: Option<OrgId>,
    pub current_provider_grants: BTreeSet<GrantTarget>,
    pub user_is_platform_admin: bool,
}

/// Ids the login transaction may need, drawn from the `IdGen` by the caller: the new user, the
/// new identity row, the membership of an accepted invitation, one membership per added grant, the
/// role-sync audit row and the alert raised when a platform role is protected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoginIds {
    pub user: UserId,
    pub identity: UserIdentityId,
    pub invitation_membership: MembershipId,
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
    /// The sanitized display name of the verified assertion; written to the user when present.
    pub display_name: Option<String>,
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

/// Calls the platform's `custom_auth_webhook` provider (§8.21.8). The reply can only select an
/// existing entity; it never carries a role, scope, limit or model.
pub trait AuthWebhookClient: Send + Sync {
    /// The signing secret of the provider's credential.
    fn hmac_key(
        &self,
        p: &ProviderRow,
    ) -> impl Future<Output = Result<SecretValue, IdpError>> + Send;

    /// `raw_credential` is forwarded as the `Authorization` header only when the provider's
    /// config sets `forward_credential`; the caller passes `None` otherwise.
    /// `IdpError::Unavailable`: transport failure, timeout or a non-success status.
    /// `IdpError::Token`: the reply's signature, shape or fields are refused.
    fn decide(
        &self,
        p: &ProviderRow,
        cfg: &AuthWebhookConfig,
        hmac: &SecretValue,
        req: &AuthWebhookRequest,
        raw_credential: Option<&SecretValue>,
    ) -> impl Future<Output = Result<AuthWebhookResponse, IdpError>> + Send;
}

/// A client certificate and key for mutual TLS.
#[derive(Debug, Clone)]
pub struct ClientCertificate {
    pub chain_pem: String,
    pub key_pem: SecretValue,
}

/// The plaintext of a webhook provider's credentials, opened through the credential service:
/// the signing secret in `credential_id` and the optional mTLS identity in `aux_credential_id`.
pub trait WebhookCredentials: Send + Sync {
    fn hmac_key(
        &self,
        p: &ProviderRow,
    ) -> impl Future<Output = Result<SecretValue, IdpError>> + Send;

    fn client_certificate(
        &self,
        p: &ProviderRow,
    ) -> impl Future<Output = Result<Option<ClientCertificate>, IdpError>> + Send;
}

/// Queues `identity` alerts raised by API authentication.
pub trait IdentityAlerts: Send + Sync {
    /// The auth webhook's circuit breaker opened after `failures` consecutive failures. One
    /// alert per provider and UTC hour is kept; `event` identifies the row written.
    fn auth_webhook_circuit_opened(
        &self,
        event: EventId,
        provider: IdentityProviderId,
        failures: u32,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;
}

/// A user's role grants, each with the organization of its membership (`None` for a platform role).
pub type HeldRoles = Vec<(RoleGrant, Option<OrgId>)>;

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

    /// Every role row of a live user with the organization of its membership (`None` for a
    /// platform role), as `authz::owner_reach` takes them; `None` when the user does not exist or
    /// was deleted.
    fn held_roles(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<Option<HeldRoles>, IdentityRepoError>> + Send;

    /// The facts `decide_login` needs: the user `(provider, subject)` is linked to, the
    /// organization that verified the e-mail's domain, and what the provider granted so far. Never matches a user by e-mail.
    fn login_facts(
        &self,
        provider: IdentityProviderId,
        subject: &str,
        email: Option<&str>,
    ) -> impl Future<Output = Result<LoginLookup, IdentityRepoError>> + Send;

    /// One transaction, serialized per `(provider, subject)`: creates the user of a JIT plan, or of an
    /// invited plan together with the consumption of its invitation (exactly once, granting its
    /// membership), writes the
    /// `user_identities` row, counts the license counters of
    /// `plan.limit`, applies `plan.diff` to the memberships and platform role the provider
    /// granted, raises `session_epoch` by one when anything was removed, stamps `last_login_at`,
    /// bumps the revision of the organizations touched and audits `identity.login_jit` under `audit` and `identity.role_sync` under `plan.ids.sync_audit`.
    fn apply_login(
        &self,
        audit: &AuditEntry,
        plan: &AppliedPlan,
    ) -> impl Future<Output = Result<LoginApplied, LoginRepoError>> + Send;
}

/// Reads the TXT records of a DNS name (§8.21.5).
pub trait DnsTxtResolver: Send + Sync {
    /// The TXT records at `name`, the character-strings of each record joined. A name without
    /// records is `Ok` and empty. A failure, a timeout included, is an `Err`, which callers
    /// treat as not verified.
    fn txt(&self, name: &str) -> impl Future<Output = Result<Vec<String>, IdpError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DomainError {
    /// Another organization holds the domain (a pending or verified claim).
    #[error("domain is already claimed")]
    AlreadyClaimed,
    /// The organization already holds the most pending claims it may (`MAX_PENDING_CLAIMS_PER_ORG`).
    #[error("too many pending claims")]
    TooManyPending,
    #[error("invalid domain")]
    Invalid,
    #[error("not found")]
    NotFound,
    /// The claim is no longer in the status an action was authorized against.
    #[error("the claim changed status")]
    StatusChanged,
    #[error(transparent)]
    Fenced(JobError),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// A claim to record: `domain` is a `normalize_domain` form and `challenge_token` the secret
/// the TXT record must carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewClaim {
    pub id: EmailDomainClaimId,
    pub org: OrgId,
    pub domain: String,
    pub challenge_token: SecretValue,
    pub requested_by: Option<UserId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimRow {
    pub id: EmailDomainClaimId,
    pub org: OrgId,
    pub domain: String,
    pub status: ClaimStatus,
    pub requested_by: Option<UserId>,
    pub verified_at: Option<Timestamp>,
    pub verified_by: Option<String>,
    pub last_checked_at: Option<Timestamp>,
    /// Set while the claim is pending, so its owner can read the challenge again.
    pub challenge_token: Option<SecretValue>,
}

/// A claim the verification task still has to check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingClaim {
    pub id: EmailDomainClaimId,
    pub org: OrgId,
    pub domain: String,
    pub challenge_token: SecretValue,
}

/// Who turns a claim into `verified`, and on what ground.
#[derive(Debug, Clone, Copy)]
pub enum VerifyActor<'a> {
    /// The verification task, on a DNS answer; the write is fenced by the lease.
    Lease(&'a LeaderLease),
    /// An administrator's own check, on a DNS answer.
    Dns(&'a AuditEntry),
    /// A platform administrator's approval without DNS.
    Manual(&'a AuditEntry),
}

/// Organization e-mail domain claims (§8.21.5). Every status change is one transaction that
/// bumps the organization's configuration revision and audits under the actor's id.
pub trait DomainRepo: Send + Sync {
    /// Records a pending claim. A domain held by any organization's pending or verified claim is
    /// `AlreadyClaimed`, whatever the interleaving of concurrent claims.
    fn claim(
        &self,
        audit: &AuditEntry,
        claim: &NewClaim,
    ) -> impl Future<Output = Result<EmailDomainClaimId, DomainError>> + Send;

    fn get(
        &self,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<ClaimRow, DomainError>> + Send;

    /// The claims of `org`, or of every organization for `None`; revoked ones are listed too.
    fn list(
        &self,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<ClaimRow>, DomainError>> + Send;

    /// Up to `limit` pending claims, the longest unchecked first.
    fn pending(
        &self,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<PendingClaim>, DomainError>> + Send;

    /// `NotFound` unless the claim is still pending.
    fn mark_verified(
        &self,
        actor: VerifyActor<'_>,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<(), DomainError>> + Send;

    /// Stamps `last_checked_at` of a pending claim whose check did not verify it.
    fn mark_checked(
        &self,
        lease: &LeaderLease,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<(), DomainError>> + Send;

    /// Revokes the pending claims older than `PENDING_CLAIM_TTL`, fenced by `lease`; returns how
    /// many.
    fn expire_pending(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<u64, DomainError>> + Send;

    /// Takes the right to check a pending claim on request: stamps `last_checked_at` and returns
    /// `true` unless the last check is younger than `VERIFY_NOW_MIN_INTERVAL` (or the claim is
    /// no longer pending).
    fn reserve_check(
        &self,
        id: EmailDomainClaimId,
    ) -> impl Future<Output = Result<bool, DomainError>> + Send;

    /// Revokes a claim only while it is still in `judged`, the status the caller's right to revoke
    /// was decided on; a claim that has moved on (a verification committed in between) is
    /// `StatusChanged` and stays as it is.
    fn revoke(
        &self,
        audit: &AuditEntry,
        id: EmailDomainClaimId,
        judged: ClaimStatus,
    ) -> impl Future<Output = Result<(), DomainError>> + Send;
}

/// A `user_identities` row with what the authorization of an action on it needs: the
/// organization of the linking provider and the roles the linked user holds, from the database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserIdentityRow {
    pub id: UserIdentityId,
    pub user: UserId,
    pub provider: IdentityProviderId,
    pub provider_owner_org: Option<OrgId>,
    pub subject: String,
    pub channel: IdentityChannel,
    pub linked_at: Timestamp,
    pub linked_by: String,
    pub last_login_at: Option<Timestamp>,
    pub owner_grants: Vec<(RoleGrant, Option<OrgId>)>,
}

/// A user as a merge party.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeParty {
    pub id: UserId,
    pub status: UserStatus,
    pub home_org: Option<OrgId>,
    pub has_platform_role: bool,
    pub held: Vec<(RoleGrant, Option<OrgId>)>,
}

/// A merge decided by the use case. `org` is the home organization both parties were authorized
/// in; `source_audit` is the id of the audit row written for the absorbed user.
#[derive(Debug, Clone, PartialEq)]
pub struct MergeRequest {
    pub from: UserId,
    pub into: UserId,
    pub org: Option<OrgId>,
    pub limits: Option<Limits>,
    pub source_audit: EventId,
    /// Whether the initiator may move links of providers other than the merge organization's
    /// (platform administrators only, like unlinking them).
    pub foreign_links_allowed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeReport {
    pub identities: u64,
    pub invitations_voided: u64,
    pub memberships_moved: u64,
    pub memberships_dropped: u64,
    pub keys: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MergeError {
    #[error("cannot merge a user into itself")]
    SameUser,
    #[error("a party holds a platform role")]
    PlatformRole,
    #[error("the parties belong to different organizations")]
    CrossOrg,
    /// The facts the merge was authorized on changed before it ran.
    #[error("merge facts changed concurrently")]
    Conflict,
    #[error("a party is not an active user")]
    Inactive,
    #[error("not found")]
    NotFound,
    #[error("persistence failed: {0}")]
    Persistence(String),
}

pub trait UserIdentityRepo: Send + Sync {
    /// Identities of `user`, and/or of providers owned by `org`; both `None` lists everything.
    fn list(
        &self,
        user: Option<UserId>,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<UserIdentityRow>, IdentityRepoError>> + Send;

    fn get(
        &self,
        id: UserIdentityId,
    ) -> impl Future<Output = Result<UserIdentityRow, IdentityRepoError>> + Send;

    /// One transaction: deletes the link of `id` while it still belongs to `user`, raises the
    /// user's `session_epoch` by one and, when it was the last controlled-channel link of an
    /// active user, releases one `idp_users` unit under `limits`.
    fn unlink(
        &self,
        audit: &AuditEntry,
        id: UserIdentityId,
        user: UserId,
        limits: Option<&Limits>,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;

    fn merge_party(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<MergeParty, MergeError>> + Send;

    /// One transaction: moves the links, the memberships (the higher role where both hold the
    /// same one) and the keys of `req.from` to `req.into`, deactivates `req.from`, raises both
    /// users' `session_epoch` by one, releases the license units the two accounts no longer
    /// need and audits both users. Every rule is checked again inside the transaction.
    fn merge(
        &self,
        audit: &AuditEntry,
        req: &MergeRequest,
    ) -> impl Future<Output = Result<MergeReport, MergeError>> + Send;
}

/// A stored SCIM token, found by the hash of its secret. The hash never appears in `Debug`.
#[derive(Clone, PartialEq, Eq)]
pub struct ScimTokenRow {
    pub id: ScimTokenId,
    pub provider: IdentityProviderId,
    pub expires_at: Timestamp,
    pub revoked: bool,
    pub allowed_cidrs: Option<Vec<IpNet>>,
}

impl std::fmt::Debug for ScimTokenRow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScimTokenRow")
            .field("id", &self.id)
            .field("provider", &self.provider)
            .field("expires_at", &self.expires_at)
            .field("revoked", &self.revoked)
            .finish_non_exhaustive()
    }
}

/// A token to store; the plaintext exists only in the creation response.
#[derive(Clone, PartialEq, Eq)]
pub struct NewScimToken {
    pub id: ScimTokenId,
    pub token_hash: [u8; 32],
    pub prefix: String,
    pub expires_at: Timestamp,
    pub allowed_cidrs: Option<Vec<IpNet>>,
    /// Taken in the transaction that stores the token, so a retry cannot issue a second secret.
    pub idempotency: Option<IdempotencyKey>,
}

impl std::fmt::Debug for NewScimToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NewScimToken")
            .field("id", &self.id)
            .field("prefix", &self.prefix)
            .field("expires_at", &self.expires_at)
            .finish_non_exhaustive()
    }
}

/// What a token listing shows: no secret and no hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScimTokenMeta {
    pub id: ScimTokenId,
    pub prefix: String,
    pub expires_at: Timestamp,
    pub allowed_cidrs: Option<Vec<IpNet>>,
    pub revoked_at: Option<Timestamp>,
    pub last_used_at: Option<Timestamp>,
    pub created_by: String,
    pub created_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScimTokenError {
    /// The provider already holds the most valid tokens it may (`MAX_ACTIVE_TOKENS`).
    #[error("too many valid tokens")]
    TooMany,
    #[error("not found")]
    NotFound,
    /// The idempotency key was used with a different request.
    #[error("idempotency key reused with a different request")]
    IdempotencyMismatch,
    /// A retry of a committed issue: the secret is not shown again.
    #[error("token already issued")]
    AlreadyIssued(ScimTokenId),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// What a SCIM write needs to know about the calling provider; every row it touches is filtered
/// by `provider` (and `owner_org` for an organization provider).
#[derive(Debug, Clone, PartialEq)]
pub struct ScimContext {
    pub provider: IdentityProviderId,
    pub owner_org: Option<OrgId>,
    pub auto_create_team_org: Option<OrgId>,
    pub max_role: Role,
    pub role_sync: RoleSync,
    pub mappings: Vec<RoleMapping>,
    pub guard: GuardConfig,
}

/// The time and alert id a destructive write brings to the change guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuardRequest {
    pub now: Timestamp,
    pub alert: EventId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScimUserRow {
    pub id: UserId,
    pub user_name: String,
    pub external_id: Option<String>,
    pub display_name: Option<String>,
    pub status: UserStatus,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

impl ScimUserRow {
    pub fn active(&self) -> bool {
        self.status == UserStatus::Active
    }

    pub fn scim_user(&self) -> ScimUser {
        ScimUser {
            user_name: self.user_name.clone(),
            external_id: self.external_id.clone(),
            display_name: self.display_name.clone(),
            active: self.active(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewScimUser {
    pub id: UserId,
    pub identity: UserIdentityId,
    pub user: ScimUser,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScimGroupRow {
    pub id: ScimGroupId,
    pub display_name: String,
    pub external_id: Option<String>,
    /// Members this provider manages, in id order.
    pub members: BTreeSet<UserId>,
    pub team: Option<TeamId>,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

/// A group to create; `team` is the id of the team created for it when none is linked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewScimGroup {
    pub id: ScimGroupId,
    pub team: TeamId,
    pub group: ScimGroup,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScimRepoError {
    /// The resource does not exist for the calling provider.
    #[error("not found")]
    NotFound,
    /// An e-mail, external id, group name or team name is already in use.
    #[error("already in use")]
    Uniqueness,
    /// A member to add is not a user the provider manages.
    #[error("unknown member")]
    UnknownMember,
    /// The e-mail's domain is not verified by the provider's organization.
    #[error("e-mail domain not verified")]
    DomainNotVerified,
    /// SCIM never reactivates a user an administrator disabled or a merge absorbed.
    #[error("user is disabled")]
    Disabled,
    #[error("license limit reached")]
    LicenseLimit(LimitRejected),
    #[error("change guard tripped")]
    GuardTripped { retry_after_s: u64 },
    #[error("the last platform admin cannot be removed by a role sync")]
    LastPlatformAdmin,
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// The change guard of a provider (§8.21.7, D42).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardState {
    pub tripped_at: Option<Timestamp>,
    pub approved_until: Option<Timestamp>,
    /// Destructive operations currently inside the window.
    pub in_window: u64,
}

/// An administrator's link of an external group to an existing team (§8.21.7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScimGroupLink {
    pub external_group: String,
    pub team: TeamId,
    pub created_by: String,
    pub created_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GroupLinkError {
    #[error("not found")]
    NotFound,
    #[error("the external group is already linked")]
    Duplicate,
    /// The team does not exist, is deleted or a system team, or lies outside the provider's
    /// organization.
    #[error("the team cannot be linked")]
    TeamNotLinkable,
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// SCIM provisioning persistence. Every write is one transaction that also audits; a write that
/// removes people first takes the provider's change-guard row `FOR UPDATE` and asks
/// `guard_admit`. All reads and writes address only rows of the context's provider.
pub trait ScimRepo: Send + Sync {
    /// The token whose secret hashes to `hash`; stamps `last_used_at` at most once a minute.
    fn token_lookup(
        &self,
        hash: &[u8; 32],
    ) -> impl Future<Output = Result<Option<ScimTokenRow>, ScimRepoError>> + Send;

    /// Under the provider's row lock, refuses a third valid token.
    fn create_token(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        row: &NewScimToken,
    ) -> impl Future<Output = Result<(), ScimTokenError>> + Send;

    fn revoke_token(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        id: ScimTokenId,
    ) -> impl Future<Output = Result<(), ScimTokenError>> + Send;

    fn list_tokens(
        &self,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<ScimTokenMeta>, ScimRepoError>> + Send;

    fn list_group_links(
        &self,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<Vec<ScimGroupLink>, ScimRepoError>> + Send;

    /// Links `external_group` to `team`, which must be a live non-system team of the provider's
    /// organization (any organization for a platform provider).
    fn create_group_link(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> impl Future<Output = Result<ScimGroupLink, GroupLinkError>> + Send;

    fn update_group_link(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> impl Future<Output = Result<ScimGroupLink, GroupLinkError>> + Send;

    fn delete_group_link(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        external_group: &str,
    ) -> impl Future<Output = Result<(), GroupLinkError>> + Send;

    /// Creates a user managed by the provider. `limit` is counted only for an active user.
    fn create_user(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        new: &NewScimUser,
        limit: &LimitContext,
    ) -> impl Future<Output = Result<ScimUserRow, ScimRepoError>> + Send;

    fn get_user(
        &self,
        ctx: &ScimContext,
        id: UserId,
    ) -> impl Future<Output = Result<ScimUserRow, ScimRepoError>> + Send;

    /// The users matching `filter` in id order from `offset`, with the total.
    fn list_users(
        &self,
        ctx: &ScimContext,
        filter: Option<&ScimFilter>,
        offset: u64,
        count: u64,
    ) -> impl Future<Output = Result<(Vec<ScimUserRow>, u64), ScimRepoError>> + Send;

    /// Applies `change`. Deactivating (`active = false`) sets `scim_deactivated`, blocks the
    /// user's keys (`owner_disabled`), raises `session_epoch` and releases the license units; it
    /// is guarded. `active = true` reactivates only a `scim_deactivated` user, counting `limit`;
    /// a `disabled` user is `Disabled` and the refusal is audited.
    fn update_user(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: UserId,
        change: &ScimUserChange,
        limit: &LimitContext,
        guard: &GuardRequest,
    ) -> impl Future<Output = Result<ScimUserRow, ScimRepoError>> + Send;

    /// `DELETE /Users/{id}`: deactivates like `active = false`; a user already deactivated or
    /// disabled stays as it is.
    fn deactivate_user(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: UserId,
        limit: &LimitContext,
        guard: &GuardRequest,
    ) -> impl Future<Output = Result<(), ScimRepoError>> + Send;

    /// Creates the group and, per the context, its team: the linked team, a new team managed
    /// by the provider (`limit` counts it), or none.
    fn create_group(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        new: &NewScimGroup,
        limit: &LimitContext,
    ) -> impl Future<Output = Result<ScimGroupRow, ScimRepoError>> + Send;

    fn get_group(
        &self,
        ctx: &ScimContext,
        id: ScimGroupId,
    ) -> impl Future<Output = Result<ScimGroupRow, ScimRepoError>> + Send;

    fn list_groups(
        &self,
        ctx: &ScimContext,
        filter: Option<&ScimFilter>,
        offset: u64,
        count: u64,
    ) -> impl Future<Output = Result<(Vec<ScimGroupRow>, u64), ScimRepoError>> + Send;

    /// Applies `change` to the members and name, then syncs the grants of every user whose
    /// membership moved (only users the provider manages are ever granted anything). Removed
    /// members count against the guard.
    fn update_group(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: ScimGroupId,
        change: &GroupChange,
        guard: &GuardRequest,
    ) -> impl Future<Output = Result<ScimGroupRow, ScimRepoError>> + Send;

    /// Removes the memberships the provider granted through the group and marks its team
    /// `scim_detached_at`; the team, its keys and every other member stay. Guarded by the
    /// number of members.
    fn delete_group(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: ScimGroupId,
        guard: &GuardRequest,
    ) -> impl Future<Output = Result<(), ScimRepoError>> + Send;

    /// Audits what a shadow-mode provider's request would have changed (`scim.shadow_diff`).
    fn record_shadow(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        details: &serde_json::Value,
    ) -> impl Future<Output = Result<(), ScimRepoError>> + Send;

    fn approve_guard(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        until: Timestamp,
    ) -> impl Future<Output = Result<(), ScimRepoError>> + Send;

    fn reset_guard(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
    ) -> impl Future<Output = Result<(), ScimRepoError>> + Send;

    fn guard_state(
        &self,
        provider: IdentityProviderId,
        guard: &GuardConfig,
        now: Timestamp,
    ) -> impl Future<Output = Result<GuardState, ScimRepoError>> + Send;
}

/// An invitation to create. `token_sha256` is the hash of the link token, never the token. The
/// invitation names an e-mail address (already normalized) and no account: whether the address
/// belongs to one is decided only when the invitation is claimed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewInvitation {
    pub id: InvitationId,
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub email: String,
    pub role: Role,
    pub token_sha256: [u8; 32],
    pub expires_at: Timestamp,
}

/// A stored invitation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvitationRow {
    pub id: InvitationId,
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub email: String,
    pub role: Role,
    pub expires_at: Timestamp,
    pub accepted_at: Option<Timestamp>,
    pub revoked_at: Option<Timestamp>,
    pub created_by: String,
    pub created_at: Timestamp,
}

/// What a claim creates: the invitation consumed, the id of the new user and of its membership.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvitationClaim {
    pub invitation: InvitationId,
    pub user: UserId,
    pub membership: MembershipId,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ClaimError {
    #[error("the invitation was already accepted")]
    AlreadyAccepted,
    #[error("the invitation has expired")]
    Expired,
    #[error("the invitation was revoked")]
    Revoked,
    /// The invitation does not exist, is not an address invitation, or its organization or
    /// team is gone.
    #[error("the invitation cannot be claimed")]
    NotClaimable,
    /// A live account already holds the invitation's address; nothing was written.
    #[error("an account already holds the address")]
    AccountExists,
    /// A hard license limit would be crossed by the new user; nothing was written.
    #[error("license limit exceeded: {} would be {}, the limit is {}", .0.counter, .0.value, .0.limit)]
    LicenseLimit(LimitRejected),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// An existing account accepting an invitation addressed to it (plan P10 Task 15).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExistingAcceptance {
    pub invitation: InvitationId,
    pub user: UserId,
    pub membership: MembershipId,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AcceptError {
    /// Missing, accepted, revoked or expired, or its organization or team is gone: one answer
    /// for all of them, so the caller learns nothing about which.
    #[error("the invitation cannot be accepted")]
    NotAcceptable,
    /// The account already holds this membership; the invitation stays pending.
    #[error("the account is already a member")]
    AlreadyMember,
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// Why a link token is replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenRotation {
    /// An administrator re-sent the invitation.
    Resend,
    /// The new link could not be delivered: the previous token is put back.
    UndoResend,
}

/// Invitations (design §8.23.23): every write is one transaction with its audit row.
pub trait InvitationRepo: Send + Sync {
    /// One transaction: while the invitation is neither accepted, revoked nor expired at `now`
    /// and its organization and team are live, and `a.user` is not yet a member there, marks it
    /// accepted, grants the invited membership, bumps the organization's revision and audits
    /// `invitation.accept_existing`. No user is created or changed. Of any number of concurrent
    /// acceptances of one invitation exactly one succeeds.
    fn accept_existing(
        &self,
        audit: &AuditEntry,
        now: Timestamp,
        a: &ExistingAcceptance,
    ) -> impl Future<Output = Result<(), AcceptError>> + Send;

    /// Replaces the link token hash of a pending invitation by `new`, so the old link stops
    /// working at once, and returns the hash it replaced. With `expect`, only a pending invitation
    /// whose current hash is `expect` is changed (`NotFound` otherwise), so an undo never
    /// overwrites a later rotation.
    fn rotate_token(
        &self,
        audit: &AuditEntry,
        id: InvitationId,
        expect: Option<&[u8; 32]>,
        new: &[u8; 32],
        why: TokenRotation,
    ) -> impl Future<Output = Result<[u8; 32], IdentityRepoError>> + Send;

    /// Creates the invitation. Neither the address nor any account is looked at.
    fn create(
        &self,
        audit: &AuditEntry,
        new: &NewInvitation,
    ) -> impl Future<Output = Result<InvitationId, IdentityRepoError>> + Send;

    fn get_by_token(
        &self,
        token_sha256: &[u8; 32],
    ) -> impl Future<Output = Result<Option<InvitationRow>, IdentityRepoError>> + Send;

    fn get(
        &self,
        id: InvitationId,
    ) -> impl Future<Output = Result<Option<InvitationRow>, IdentityRepoError>> + Send;

    /// Every invitation of `org`, newest first.
    fn list(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<Vec<InvitationRow>, IdentityRepoError>> + Send;

    /// Removes a pending invitation whose link could not be delivered, so it can never be
    /// claimed; `NotFound` when it is not pending.
    fn discard(
        &self,
        audit: &AuditEntry,
        id: InvitationId,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;

    /// Voids a pending invitation; `NotFound` when it is not pending.
    fn revoke(
        &self,
        audit: &AuditEntry,
        id: InvitationId,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;

    /// Changes expiry and role of a pending invitation; `NotFound` when it is not pending.
    fn update(
        &self,
        audit: &AuditEntry,
        id: InvitationId,
        expires_at: Timestamp,
        role: Role,
    ) -> impl Future<Output = Result<(), IdentityRepoError>> + Send;

    /// One transaction: while the invitation is neither accepted, revoked nor expired at `now`
    /// and its organization and team are live, marks it accepted, creates the user holding its
    /// address with `phc` as password (counted under `limit`), grants the membership, bumps the
    /// organization's revision and audits `invitation.claim`. Of any number of concurrent claims
    /// of one invitation, or of invitations for one address, exactly one succeeds.
    fn claim(
        &self,
        audit: &AuditEntry,
        now: Timestamp,
        claim: &InvitationClaim,
        phc: &str,
        limit: &LimitContext,
    ) -> impl Future<Output = Result<(), ClaimError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DeliveryError {
    #[error("the invitation could not be delivered: {0}")]
    Failed(String),
}

/// Sends an invitation link to the invited address and nowhere else (design §8.23.23). The link
/// carries the claim token, so it is a secret: it is never returned to the inviter, logged or stored.
pub trait InvitationDelivery: Send + Sync {
    fn deliver(
        &self,
        email: &str,
        link: SecretValue,
    ) -> impl Future<Output = Result<(), DeliveryError>> + Send;
}

/// One SP signing keypair: a PKCS#8 private key and the certificate chain that publishes its
/// public half. Loaders build it with [`SpKeypair::validated`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpKeypair {
    key_pem: SecretValue,
    cert_chain_pem: String,
}

impl SpKeypair {
    /// Checks the pair with the function that vets a keypair written inline, so a key resolved from
    /// `secret://` is held to the rules of an inline one, and refuses an EC key: the gateway signs
    /// requests with RSA only (RUSTSEC-2026-0387 on the EC curves of this workspace).
    pub fn validated(
        key_pem: SecretValue,
        cert_chain_pem: String,
    ) -> Result<SpKeypair, litellm_domain::credential::CredentialError> {
        litellm_domain::credential::validate_rsa_keypair_pem(key_pem.expose(), &cert_chain_pem)?;
        Ok(SpKeypair {
            key_pem,
            cert_chain_pem,
        })
    }

    pub fn key_pem(&self) -> &SecretValue {
        &self.key_pem
    }

    pub fn cert_chain_pem(&self) -> &str {
        &self.cert_chain_pem
    }
}

/// The SP keys of a SAML provider: `current` signs, `next` is published ahead of a rotation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpKeys {
    pub current: SpKeypair,
    pub next: Option<SpKeypair>,
}

/// Clock skew a SAML message is accepted within, in seconds, and the time past its own end that an
/// assertion is remembered as used.
pub const SAML_CLOCK_SKEW_S: i64 = 60;

const UNTRUSTED_DISPLAY_BYTES: usize = 128;

/// Text taken from a message before its signature was checked, made safe for a log line: cut to
/// 128 bytes and shown Debug-escaped.
pub fn display_untrusted(text: &str) -> String {
    let cut = (0..=UNTRUSTED_DISPLAY_BYTES.min(text.len()))
        .rev()
        .find(|i| text.is_char_boundary(*i))
        .unwrap_or(0);
    format!("{:?}", text.get(..cut).unwrap_or_default())
}

/// What the ACS endpoint knows about the response it just received.
#[derive(Debug, Clone)]
pub struct SamlExpectations {
    pub provider: IdentityProviderId,
    pub sp_entity_id: String,
    pub acs_url: Url,
    /// The id of the `AuthnRequest` this response answers, when the browser came back from one
    /// this gateway started.
    pub in_response_to: Option<String>,
    pub allow_idp_initiated: bool,
    pub now: Timestamp,
}

/// An assertion that passed every check, with the instant until which it must be remembered as
/// used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSaml {
    pub assertion_id: String,
    pub not_on_or_after: Timestamp,
    pub assertion: VerifiedAssertion,
}

/// Why a SAML response was refused. The text is for the audit log and the app layer; the browser
/// only ever learns that the login failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SamlRejection {
    #[error("response too large")]
    TooLarge,
    #[error("document type declaration")]
    Doctype,
    #[error("document nested too deeply")]
    TooDeep,
    #[error("too many attributes")]
    TooManyAttributes,
    #[error("bad encoding")]
    BadEncoding,
    #[error(
        "encrypted assertions are not supported, switch the identity provider to sign without encrypting"
    )]
    EncryptedAssertionUnsupported,
    #[error("structure: {0}")]
    Structure(&'static str),
    #[error("algorithm not allowed: {}", display_untrusted(.0))]
    Algorithm(String),
    #[error("signing key is not trusted")]
    UntrustedKey,
    #[error("signature invalid")]
    Signature,
    #[error("clock: {0}")]
    Clock(&'static str),
    #[error("audience mismatch")]
    Audience,
    #[error("recipient mismatch")]
    Recipient,
    #[error("destination mismatch")]
    Destination,
    #[error("in-response-to mismatch")]
    InResponseTo,
    #[error("browser binding missing or wrong")]
    BindingMismatch,
    #[error("unsolicited response not allowed")]
    UnsolicitedNotAllowed,
    #[error("status not success: {}", display_untrusted(.0))]
    Status(String),
    #[error("assertion replayed")]
    Replay,
    #[error("replay cache unavailable")]
    ReplayCacheUnavailable,
    #[error("name id missing or malformed")]
    NameId,
    #[error("service provider configuration unusable")]
    Configuration,
}

/// Checks a SAML 2.0 response and builds the requests and metadata of the service provider
/// (design §8.21.4, adr_034). Synchronous: the work is CPU only, and the app runs it on a
/// blocking thread.
pub trait SamlVerifier: Send + Sync {
    /// A fresh `AuthnRequest` for the redirect binding: its id, and the URL to send the browser
    /// to. The request id doubles as the `RelayState`, so a signed request already covers it.
    fn authn_request(
        &self,
        cfg: &SamlConfig,
        sp_keys: Option<&SpKeys>,
        acs: &Url,
    ) -> Result<(String, Url), SamlRejection>;

    /// Verifies the base64 `SAMLResponse` of an ACS POST. Never uses the SP private key.
    fn verify(
        &self,
        cfg: &SamlConfig,
        sp_keys: Option<&SpKeys>,
        saml_response_b64: &str,
        exp: &SamlExpectations,
    ) -> Result<VerifiedSaml, SamlRejection>;

    fn sp_metadata(
        &self,
        cfg: &SamlConfig,
        sp_keys: Option<&SpKeys>,
        acs: &Url,
    ) -> Result<String, SamlRejection>;

    /// The state of the signing certificates in the provider's metadata at `now`. Verification
    /// never consults certificate dates (a pinned key outlives its certificate), so this is what a
    /// provider write refuses an expired certificate with and what logs a nearing expiry.
    fn check_idp_metadata(
        &self,
        cfg: &SamlConfig,
        now: Timestamp,
    ) -> Result<IdpMetadataStatus, SamlRejection>;
}

/// How far the pinned signing certificates of an identity provider are from their end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdpMetadataStatus {
    pub expired: bool,
    pub expires_within_30_days: bool,
}

/// The SP keypairs of a SAML provider, opened through the credential service; `None` when the
/// provider has no `SamlSpKeypair` credential.
pub trait SamlCredentials: Send + Sync {
    fn sp_keys(
        &self,
        p: &ProviderRow,
    ) -> impl Future<Output = Result<Option<SpKeys>, IdpError>> + Send;
}

/// Fetches an OIDC provider's discovery document and JWK Set on demand, past every cache and
/// cooldown (design §8.21.14 `test` and `jwks/refresh`). Failures name the step, never a URL or body.
pub trait OidcProbe: Send + Sync {
    /// Reads the discovery document again and keeps it as the cached copy.
    fn probe_discovery(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
    ) -> impl Future<Output = Result<(), IdpError>> + Send;

    /// Fetches the JWK Set named by the discovery document again and keeps it as the cached copy.
    fn refresh_jwks(
        &self,
        p: &ProviderRow,
        cfg: &OidcConfig,
    ) -> impl Future<Output = Result<(), IdpError>> + Send;
}

/// The same for the JWK Set of an API JWT provider.
pub trait JwtProbe: Send + Sync {
    fn refresh_jwks(
        &self,
        p: &ProviderRow,
        cfg: &JwtConfig,
    ) -> impl Future<Output = Result<(), IdpError>> + Send;
}
