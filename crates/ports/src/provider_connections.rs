//! A user's own provider connections (design §8.11.1 `me/provider-connections`, A.3.11; plan P10
//! Task 14): the credentials that ask each user to authorize once (`per_user_oauth`), the sealed
//! token a finished device flow leaves, and the device flow itself. A token is never read back
//! by any of these ports for display: the repository hands out ciphertext only.

use std::future::Future;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::{CredentialId, OrgId, TeamId, UserId};
use litellm_util::secret::SecretValue;

use crate::tenancy::AuditEntry;

/// A credential users connect to one by one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersonalCredential {
    pub id: CredentialId,
    pub name: String,
    pub provider: String,
    /// The owning organization; `None` for a gateway-wide credential.
    pub org: Option<OrgId>,
}

/// What the table keeps of one connection: ciphertext and when it was made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredConnection {
    pub team: TeamId,
    pub ciphertext: Vec<u8>,
    pub connected_at: Timestamp,
    pub reauth_required: bool,
}

/// The connection a call made by its user is served with (design §7.3.5, user ruling 28 of
/// 2026-12-04): found only for a `per_user_oauth` credential the user may still use and only
/// while it is connected. `version` changes with every write of the row; a rotation or a reauth
/// mark is written only at the version that was read, and a cached access token is bound to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallConnection {
    pub credential: PersonalCredential,
    pub team: TeamId,
    pub ciphertext: Vec<u8>,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConnectionRepoError {
    #[error("database error: {0}")]
    Db(String),
}

pub trait PersonalConnectionRepo: Send + Sync {
    /// The personal credentials `user` may connect to (gateway-wide ones and those of the
    /// organizations the user belongs to), each with the user's own connection when there is one.
    fn list(
        &self,
        user: UserId,
    ) -> impl Future<
        Output = Result<Vec<(PersonalCredential, Option<StoredConnection>)>, ConnectionRepoError>,
    > + Send;

    /// The personal credential named `name` that `user` may connect to; `None` when there is no
    /// such credential, it is not marked `per_user_oauth`, or the user may not use it.
    fn credential(
        &self,
        user: UserId,
        name: &str,
    ) -> impl Future<Output = Result<Option<PersonalCredential>, ConnectionRepoError>> + Send;

    /// The team whose data key seals the user's token: the team of the user with the smallest id
    /// inside the credential's organization (any organization for a gateway-wide credential).
    fn team_of(
        &self,
        user: UserId,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Option<TeamId>, ConnectionRepoError>> + Send;

    /// Stores (or replaces) the user's connection to `credential` and audits it, in one
    /// transaction.
    fn put(
        &self,
        audit: &AuditEntry,
        user: UserId,
        credential: &PersonalCredential,
        team: TeamId,
        ciphertext: &[u8],
        at: Timestamp,
    ) -> impl Future<Output = Result<(), ConnectionRepoError>> + Send;

    /// Removes the user's connection to `credential` and audits it; `false` when there was none.
    fn delete(
        &self,
        audit: &AuditEntry,
        user: UserId,
        credential: &PersonalCredential,
    ) -> impl Future<Output = Result<bool, ConnectionRepoError>> + Send;

    /// Audits the start of the user's device flow for `credential` (sealed with `team`'s key);
    /// nothing else is stored, the flow state travels in the sealed handle.
    fn record_start(
        &self,
        audit: &AuditEntry,
        credential: &PersonalCredential,
        team: TeamId,
    ) -> impl Future<Output = Result<(), ConnectionRepoError>> + Send;

    /// `user`'s own connection to `credential` for a call: `None` unless the credential is
    /// `per_user_oauth`, the user may use it (gateway-wide, or of an organization the user belongs
    /// to) and the connection is `connected`. Never another user's row.
    fn connection(
        &self,
        user: UserId,
        credential: CredentialId,
    ) -> impl Future<Output = Result<Option<CallConnection>, ConnectionRepoError>> + Send;

    /// Replaces the sealed token of the connection (the provider rotated it) while it is still at
    /// `expected_version` and connected; `false` when another write came first.
    fn rotate(
        &self,
        user: UserId,
        credential: CredentialId,
        expected_version: u64,
        ciphertext: &[u8],
    ) -> impl Future<Output = Result<bool, ConnectionRepoError>> + Send;

    /// Marks the connection `reauth_required` (the provider refused its token) while it is still at
    /// `expected_version`; `false` when another write came first.
    fn mark_reauth(
        &self,
        user: UserId,
        credential: CredentialId,
        expected_version: u64,
    ) -> impl Future<Output = Result<bool, ConnectionRepoError>> + Send;
}

/// Where a cached copy of a user's access token lives, so a deleted connection stops working at
/// once. The value is ciphertext sealed by the caller; this port never sees a token.
pub trait PersonalTokenCache: Send + Sync {
    fn invalidate(
        &self,
        user: UserId,
        credential: CredentialId,
    ) -> BoxFuture<'_, Result<(), ConnectionRepoError>>;

    /// The sealed access token cached for the pair, if any.
    fn load(
        &self,
        user: UserId,
        credential: CredentialId,
    ) -> BoxFuture<'_, Result<Option<Vec<u8>>, ConnectionRepoError>>;

    /// Caches a sealed access token for the pair for `ttl`.
    fn store<'a>(
        &'a self,
        user: UserId,
        credential: CredentialId,
        sealed: &'a [u8],
        ttl: std::time::Duration,
    ) -> BoxFuture<'a, Result<(), ConnectionRepoError>>;
}

/// The access token a call sends, from the long-lived token of a connection, and the long-lived
/// token that replaces it when the provider rotated it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessGrant {
    pub access_token: SecretValue,
    pub expires_at: Option<Timestamp>,
    pub rotated: Option<SecretValue>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExchangeError {
    /// The provider refused the connection's token (revoked, expired, no seat any more): the user
    /// must connect again.
    #[error("the provider refused the connection's token")]
    Revoked,
    /// The credential's settings are missing or unusable.
    #[error("the connection's exchange is not configured")]
    NotConfigured,
    /// The provider could not be reached or answered unreadably.
    #[error("the token exchange failed: {0}")]
    Unavailable(String),
    /// The credential no longer points at the provider host the connection was made with: the
    /// stored token is not sent, and the user must connect again.
    #[error("the credential moved off the host the connection was made with")]
    Rebound,
}

/// Turns the long-lived token of a user's connection into the access token of one call, per the
/// credential's provider (GitHub Copilot token exchange, ChatGPT refresh grant). `bound_host` is
/// the provider host the connection was made with; an exchange whose credential now points
/// elsewhere sends nothing and answers [`ExchangeError::Rebound`].
pub trait PersonalTokenExchange: Send + Sync {
    fn exchange<'a>(
        &'a self,
        credential: &'a PersonalCredential,
        bound_host: &'a str,
        token: &'a SecretValue,
    ) -> BoxFuture<'a, Result<AccessGrant, ExchangeError>>;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FlowError {
    /// The credential's device flow settings are missing or unusable.
    #[error("the device flow is not configured")]
    NotConfigured,
    /// The provider could not be reached or answered unreadably.
    #[error("the provider failed: {0}")]
    Provider(String),
}

/// A device flow just started.
#[derive(Debug, Clone)]
pub struct FlowStart {
    pub user_code: String,
    pub verification_uri: String,
    pub interval_s: u64,
    pub expires_in_s: u64,
    /// The host of the provider's device endpoint; the flow handle is bound to it.
    pub host: String,
    pub device_code: SecretValue,
}

/// What a poll needs of the flow started earlier; carried inside the sealed flow handle.
#[derive(Debug, Clone)]
pub struct FlowResume {
    pub device_code: SecretValue,
    pub verification_uri: String,
    pub interval_s: u64,
    pub expires_in_s: u64,
}

#[derive(Debug, Clone)]
pub enum FlowPoll {
    Pending,
    SlowDown,
    Expired,
    Denied,
    /// The account authorized but holds no seat of the service; nothing is stored.
    NoCopilotSeat,
    Granted {
        token: SecretValue,
        login: Option<String>,
    },
}

/// One provider's device flow, bound to one credential's settings.
pub trait PersonalFlow: Send + Sync {
    /// The host of the provider's device endpoint, the one a flow handle is bound to.
    fn host(&self) -> &str;

    fn start(&self) -> BoxFuture<'_, Result<FlowStart, FlowError>>;

    fn poll<'a>(&'a self, resume: &'a FlowResume) -> BoxFuture<'a, Result<FlowPoll, FlowError>>;
}

/// Builds the device flow of a credential from its settings.
pub trait PersonalFlows: Send + Sync {
    fn flow<'a>(
        &'a self,
        credential: &'a PersonalCredential,
    ) -> BoxFuture<'a, Result<Arc<dyn PersonalFlow>, FlowError>>;
}
