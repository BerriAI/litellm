//! Credential persistence contract (design §8.13).

use std::future::Future;
use std::time::Duration;

use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{CredentialId, UserId};
use litellm_util::secret::SecretValue;
use url::Url;

use crate::config::{ConfigScope, CredentialRow};
use crate::jobs::{JobError, LeaderLease};
use crate::secrets::SealedRecord;
use crate::tenancy::AuditEntry;

/// A credential to store, already sealed: the repository never sees plaintext.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewCredential {
    pub id: CredentialId,
    /// The owning scope; `Org(id)` is the `owner_org` column, `Global` is NULL.
    pub scope: ConfigScope,
    pub owner_user: Option<UserId>,
    pub name: String,
    pub kind: CredentialKind,
    pub allowed_provider: Option<String>,
    pub allowed_origins: Vec<String>,
    pub sealed: SealedRecord,
}

/// The owner and kind a credential write was validated against. `replace_sealed` only touches a
/// row that still has exactly this owner and kind, so a payload validated for one scope or
/// kind can never be stored under another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CredentialOwner {
    pub scope: ConfigScope,
    pub owner_user: Option<UserId>,
    pub kind: CredentialKind,
}

/// Why a credential write failed. `Db` carries the database error text, never payload bytes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CredentialRepoError {
    /// Another credential of the same owner already uses the name.
    #[error("a credential with this name already exists for the owner")]
    DuplicateName,
    /// No row matches the id, version and owner (it changed, never existed, or belongs to
    /// another owner or kind).
    #[error("credential version conflict")]
    VersionConflict,
    /// The record is not sealed under the active KEK of `kek_state` (or `kek_state` is not
    /// initialized); nothing was written (D42). The caller reloads its snapshot and retries.
    #[error("credential is not sealed under the active kek")]
    StaleKek,
    #[error("database error: {0}")]
    Db(String),
}

/// Credential writes. Each write bumps the configuration revision of the credential's scope in
/// the same transaction, so a snapshot reload observes it, and is accepted only when the record
/// is sealed under the active KEK, checked under a `FOR SHARE` lock on `kek_state` held until
/// commit (D42).
pub trait CredentialRepo: Send + Sync {
    /// Inserts `c` and returns its version (1).
    fn insert(
        &self,
        c: &NewCredential,
    ) -> impl Future<Output = Result<u64, CredentialRepoError>> + Send;

    /// Replaces the sealed payload of `id` if it is still at `expected_version` and owned by
    /// `owner` with the same kind; returns the new version.
    fn replace_sealed(
        &self,
        id: CredentialId,
        expected_version: u64,
        owner: &CredentialOwner,
        sealed: &SealedRecord,
    ) -> impl Future<Output = Result<u64, CredentialRepoError>> + Send;
}

/// How the refresh token of an `oauth_device` credential is turned into an access token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OauthFlow {
    /// RFC 6749 section 6 against the credential's token endpoint.
    Standard,
    /// The credential holds a GitHub token that is exchanged for a short-lived Copilot token.
    GithubCopilot,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OauthExchangeRequest {
    pub flow: OauthFlow,
    pub token_endpoint: Url,
    pub client_id: String,
    pub scopes: Vec<String>,
    pub refresh_token: SecretValue,
}

/// An access token and, when the provider rotated it, the refresh token that replaces the one
/// used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OauthExchange {
    pub access_token: SecretValue,
    pub expires_at: Option<jiff::Timestamp>,
    pub rotated_refresh_token: Option<SecretValue>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OauthExchangeError {
    /// The provider refused the refresh token: it is revoked, expired or already rotated.
    #[error("the provider refused the refresh token")]
    InvalidGrant,
    #[error("token exchange failed: {0}")]
    Unavailable(String),
}

pub trait OauthExchanger: Send + Sync {
    fn exchange(
        &self,
        request: &OauthExchangeRequest,
    ) -> impl Future<Output = Result<OauthExchange, OauthExchangeError>> + Send;
}

/// A sealed access token with the lifetime the store still keeps it for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredOauthToken {
    pub sealed: Vec<u8>,
    pub ttl_left: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OauthTokenStoreError {
    #[error("the token store is unavailable")]
    Unavailable,
    #[error("token store failure: {0}")]
    Backend(String),
}

/// Access tokens by credential version. Values are ciphertext; the store never sees a token.
pub trait OauthTokenStore: Send + Sync {
    fn get(
        &self,
        id: CredentialId,
        version: u64,
    ) -> impl Future<Output = Result<Option<StoredOauthToken>, OauthTokenStoreError>> + Send;

    fn put(
        &self,
        id: CredentialId,
        version: u64,
        sealed: &[u8],
        ttl: Duration,
    ) -> impl Future<Output = Result<(), OauthTokenStoreError>> + Send;

    fn delete(
        &self,
        id: CredentialId,
        version: u64,
    ) -> impl Future<Output = Result<(), OauthTokenStoreError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OauthRepoError {
    #[error(transparent)]
    Fenced(JobError),
    /// The credential changed or is gone since it was read.
    #[error("credential version conflict")]
    VersionConflict,
    #[error("credential is not sealed under the active kek")]
    StaleKek,
    #[error("database error: {0}")]
    Db(String),
}

/// What the provider OAuth refresh job reads and writes, every write fenced by the lease.
pub trait OauthCredentialRepo: Send + Sync {
    /// `Fenced` when `lease` is no longer the job's current epoch; checked before a refresh token
    /// is spent, because the exchange cannot be undone.
    fn ensure_leader(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<(), OauthRepoError>> + Send;

    /// The `oauth_device` credentials that are not waiting for re-authorization and are not
    /// `per_user_oauth` (those hold no platform token: each user connects their own, user ruling
    /// 28 of 2026-12-04).
    fn refreshable(
        &self,
    ) -> impl Future<Output = Result<Vec<CredentialRow>, OauthRepoError>> + Send;

    /// Replaces the sealed payload of `id` when it is still at `expected_version`; returns the
    /// new version.
    fn rotate(
        &self,
        lease: &LeaderLease,
        id: CredentialId,
        expected_version: u64,
        sealed: &SealedRecord,
    ) -> impl Future<Output = Result<u64, OauthRepoError>> + Send;

    /// Sets `reauth_required` on `id` when it is still at `expected_version`; `false` when the
    /// credential changed in the meantime.
    fn require_reauth(
        &self,
        lease: &LeaderLease,
        id: CredentialId,
        expected_version: u64,
    ) -> impl Future<Output = Result<bool, OauthRepoError>> + Send;
}

/// Credential writes that record their audit row in the same transaction as the write (design
/// §8.11.4: credential writes are audited). A write has the effects of [`CredentialRepo`]'s.
pub trait AuditedCredentialRepo: CredentialRepo {
    fn insert_audited(
        &self,
        audit: &AuditEntry,
        c: &NewCredential,
    ) -> impl Future<Output = Result<u64, CredentialRepoError>> + Send;

    fn replace_sealed_audited(
        &self,
        audit: &AuditEntry,
        id: CredentialId,
        expected_version: u64,
        owner: &CredentialOwner,
        sealed: &SealedRecord,
    ) -> impl Future<Output = Result<u64, CredentialRepoError>> + Send;
}
