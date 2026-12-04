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
}

/// Where a cached copy of a user's access token lives, so a deleted connection stops working at
/// once.
pub trait PersonalTokenCache: Send + Sync {
    fn invalidate(
        &self,
        user: UserId,
        credential: CredentialId,
    ) -> BoxFuture<'_, Result<(), ConnectionRepoError>>;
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
