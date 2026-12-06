//! The gateway as OAuth authorization server (design §8.10.12, plan P7 Task 7): registered
//! clients, grant families, access token signing and verification, id token verification.
//!
//! One-time state (authorization codes, device codes, upstream `state`) lives in `FlowStore`, and
//! ID-JAG `jti` single use in `ReplayGuard`, both from `ports::sessions`.

use std::collections::BTreeSet;
use std::future::Future;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{ApiKeyId, OAuthClientId, OAuthGrantId, TeamId, UserId};
use litellm_domain::oauth::client::RegisteredClient;
use litellm_domain::oauth::grant::{GrantKind, GrantRow, RefreshOutcome};
use litellm_domain::oauth::scope::OAuthScope;
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value};
use url::Url;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OAuthStoreError {
    #[error("oauth store unavailable")]
    Unavailable,
    #[error("database error: {0}")]
    Db(String),
}

pub trait OAuthClientRepo: Send + Sync {
    fn create(
        &self,
        client: &RegisteredClient,
    ) -> impl Future<Output = Result<(), OAuthStoreError>> + Send;

    /// Inserts the client, or replaces the redirect URIs and names of the one with that id. A
    /// client id metadata document is fetched again once its cache entry expires, so its stored
    /// record follows the document.
    fn upsert(
        &self,
        client: &RegisteredClient,
    ) -> impl Future<Output = Result<(), OAuthStoreError>> + Send;

    fn get(
        &self,
        id: OAuthClientId,
    ) -> impl Future<Output = Result<Option<RegisteredClient>, OAuthStoreError>> + Send;

    fn touch_used(
        &self,
        id: OAuthClientId,
        now: Timestamp,
    ) -> impl Future<Output = Result<(), OAuthStoreError>> + Send;

    fn delete(
        &self,
        id: OAuthClientId,
    ) -> impl Future<Output = Result<bool, OAuthStoreError>> + Send;
}

/// What a grant family stores: who authorized which client for which scopes and audience, plus
/// the refresh state. Never a token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrantRecord {
    pub id: OAuthGrantId,
    pub user: UserId,
    pub client: OAuthClientId,
    pub team: TeamId,
    /// The key a mapped assertion stands for: its state and limits apply to every use of the grant.
    pub key: Option<ApiKeyId>,
    pub kind: GrantKind,
    pub scopes: BTreeSet<OAuthScope>,
    pub audience: Url,
    pub row: GrantRow,
    pub created_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrantSummary {
    pub id: OAuthGrantId,
    pub client: OAuthClientId,
    pub kind: GrantKind,
    pub scopes: BTreeSet<OAuthScope>,
    pub created_at: Timestamp,
    pub revoked: bool,
}

pub trait GrantRepo: Send + Sync {
    fn create(
        &self,
        grant: &GrantRecord,
    ) -> impl Future<Output = Result<(), OAuthStoreError>> + Send;

    /// One transaction compares `presented_hash` with the family's current refresh hash. A match
    /// installs `new_hash` (`Rotated`). A retired, unknown or already revoked family's hash revokes
    /// the whole family (`ReuseDetected`). `Expired` leaves the family untouched.
    fn rotate(
        &self,
        family: OAuthGrantId,
        presented_hash: &[u8; 32],
        new_hash: &[u8; 32],
        now: Timestamp,
    ) -> impl Future<Output = Result<RefreshOutcome, OAuthStoreError>> + Send;

    fn revoke_family(
        &self,
        family: OAuthGrantId,
    ) -> impl Future<Output = Result<bool, OAuthStoreError>> + Send;

    fn revoke_for_user(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<u64, OAuthStoreError>> + Send;

    fn list(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<Vec<GrantSummary>, OAuthStoreError>> + Send;

    fn get_by_hash(
        &self,
        refresh_hash: &[u8; 32],
    ) -> impl Future<Output = Result<Option<GrantRecord>, OAuthStoreError>> + Send;

    /// The family by id, whatever its state: a request checks `row.revoked` on every use of an
    /// access token, so a revocation takes effect at once.
    fn get(
        &self,
        family: OAuthGrantId,
    ) -> impl Future<Output = Result<Option<GrantRecord>, OAuthStoreError>> + Send;
}

/// The administrative revocation of a grant family (design §8.11.1 `oauth-clients`, ruling 137):
/// the family's rows are revoked and the audit row of the revocation written in one transaction.
pub trait GrantAdminRepo: Send + Sync {
    /// `false` when the family was already revoked (the audit row is written either way).
    fn revoke_audited(
        &self,
        audit: &crate::tenancy::AuditEntry,
        family: OAuthGrantId,
        owner: UserId,
    ) -> impl Future<Output = Result<bool, OAuthStoreError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessClaims {
    pub sub: UserId,
    pub client_id: String,
    pub team_id: TeamId,
    pub grant_id: OAuthGrantId,
    pub aud: Url,
    pub scopes: BTreeSet<OAuthScope>,
    pub ttl: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SignError {
    #[error("no active signing key")]
    NoActiveKey,
    #[error("signing key unavailable")]
    KeyUnavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum VerifyError {
    #[error("bad signature")]
    BadSignature,
    #[error("algorithm not allowed")]
    AlgNotAllowed,
    #[error("token expired")]
    Expired,
    #[error("token not yet valid")]
    NotYetValid,
    #[error("wrong issuer")]
    WrongIssuer,
    #[error("wrong audience")]
    WrongAudience,
    #[error("nonce mismatch")]
    NonceMismatch,
    #[error("verification key unavailable")]
    KeyUnavailable,
    #[error("malformed token")]
    Malformed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedAccess {
    pub sub: UserId,
    pub client_id: String,
    pub team_id: TeamId,
    pub grant_id: OAuthGrantId,
    pub aud: Url,
    pub scopes: BTreeSet<OAuthScope>,
    pub exp: Timestamp,
    pub jti: String,
}

pub trait AccessTokenSigner: Send + Sync {
    fn sign(&self, claims: &AccessClaims) -> Result<SecretValue, SignError>;
}

pub trait AccessTokenVerifier: Send + Sync {
    fn verify(&self, token: &SecretValue, now: Timestamp) -> Result<VerifiedAccess, VerifyError>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct IdClaims {
    pub issuer: String,
    pub subject: String,
    pub email: Option<String>,
    pub email_verified: Option<bool>,
    pub audience: Vec<String>,
    pub nonce: Option<String>,
    pub exp: Timestamp,
    pub extra: Map<String, Value>,
}

/// Verifies an id token against the issuer's JWKS, so it fetches keys and is asynchronous.
pub trait IdTokenVerifier: Send + Sync {
    fn verify(
        &self,
        token: &SecretValue,
        issuer: &str,
        jwks_url: &Url,
        audiences: &[String],
        nonce: Option<&str>,
        now: Timestamp,
    ) -> impl Future<Output = Result<IdClaims, VerifyError>> + Send;
}

/// The gateway's own compact JWS for envelopes (design §8.10.12 "bridge 信封"): signed with the
/// newest key of the same ring as the access tokens, verified against every key of it. It hands
/// out claims, not meaning: the caller checks issuer, kind and expiry.
pub trait EnvelopeJws: Send + Sync {
    fn sign(&self, claims: &Map<String, Value>) -> Result<String, SignError>;

    fn verify(&self, token: &str) -> Result<Map<String, Value>, VerifyError>;
}
