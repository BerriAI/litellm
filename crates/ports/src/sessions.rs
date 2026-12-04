//! Server-side sessions, single-use flow state, SAML assertion replay protection and login
//! throttling (design §8.21.10, D10, D11, D13; plan Task 17).
//!
//! A session is addressed only by the sha256 of its cookie token, so a stored key or record never
//! discloses a usable credential. Stores report [`SessionStoreError`] kinds only, never values.

use std::fmt;
use std::future::Future;
use std::net::IpAddr;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::identity::throttle::{ThrottleParams, ThrottleSource};
use litellm_domain::ids::{IdentityProviderId, UserId};

/// Why a session-store operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SessionStoreError {
    /// The backend cannot be reached; callers fail closed.
    #[error("session store unavailable")]
    Unavailable,
    /// The backend did not answer in time.
    #[error("session store timed out")]
    Timeout,
    /// Stored data does not decode.
    #[error("session store data is corrupt")]
    Corrupt,
    /// The throttle parameters are outside the range `validate_throttle` allows.
    #[error("throttle parameters out of range")]
    InvalidParams,
}

/// sha256 of a session token.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionHash(pub [u8; 32]);

impl fmt::Debug for SessionHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SessionHash(..)")
    }
}

/// What the server knows about one login session.
#[derive(Clone, PartialEq, Eq)]
pub struct SessionRecord {
    pub user_id: UserId,
    pub provider_id: Option<IdentityProviderId>,
    pub session_epoch: u64,
    pub created_at: Timestamp,
    pub last_seen_at: Timestamp,
    pub absolute_expires_at: Timestamp,
    pub csrf_sha256: [u8; 32],
    pub client_ip: IpAddr,
    /// The normalized address a trusted single sign-on provider asserted as verified at this
    /// login (`email_verified = true`); `None` for a password session and for a provider that
    /// does not vouch for the address. Invitation acceptance by an existing account reads it.
    pub sso_verified_email: Option<String>,
}

impl fmt::Debug for SessionRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionRecord")
            .field("user_id", &self.user_id)
            .field("provider_id", &self.provider_id)
            .field("session_epoch", &self.session_epoch)
            .field("created_at", &self.created_at)
            .field("last_seen_at", &self.last_seen_at)
            .field("absolute_expires_at", &self.absolute_expires_at)
            .finish_non_exhaustive()
    }
}

pub trait SessionStore: Send + Sync {
    /// Stores `rec` under `h` for `ttl` and adds `h` to the user's session index.
    fn create(
        &self,
        h: &SessionHash,
        rec: &SessionRecord,
        ttl: Duration,
    ) -> impl Future<Output = Result<(), SessionStoreError>> + Send;

    /// The live record, or `None` once it expired or was deleted.
    fn get(
        &self,
        h: &SessionHash,
    ) -> impl Future<Output = Result<Option<SessionRecord>, SessionStoreError>> + Send;

    /// Records `last_seen` and renews the lifetime to `ttl`; `false` when the session is gone
    /// (a touch never recreates one).
    fn touch(
        &self,
        h: &SessionHash,
        last_seen: Timestamp,
        ttl: Duration,
    ) -> impl Future<Output = Result<bool, SessionStoreError>> + Send;

    fn delete(&self, h: &SessionHash)
    -> impl Future<Output = Result<(), SessionStoreError>> + Send;

    /// The user's live sessions; index members whose session expired are removed on the way.
    fn list_for_user(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<Vec<(SessionHash, SessionRecord)>, SessionStoreError>> + Send;

    /// Deletes every session of `user` and returns how many were still live.
    fn delete_for_user(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<u64, SessionStoreError>> + Send;
}

/// The login flows that park one-time state between redirect and callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlowKind {
    Oidc,
    SamlRequest,
    LoginCode,
    OidcDebug,
    McpUpstreamState,
    OAuthFlow,
    OAuthCode,
    DeviceCode,
    ByokCode,
    McpDraft,
    McpCache,
}

pub trait FlowStore: Send + Sync {
    /// Parks `value` under `(kind, id)` for `ttl`, replacing any previous value.
    fn put(
        &self,
        kind: FlowKind,
        id: &str,
        value: &[u8],
        ttl: Duration,
    ) -> impl Future<Output = Result<(), SessionStoreError>> + Send;

    /// Atomically reads and removes the value: of any number of concurrent calls exactly one gets
    /// it.
    fn take(
        &self,
        kind: FlowKind,
        id: &str,
    ) -> impl Future<Output = Result<Option<Vec<u8>>, SessionStoreError>> + Send;

    /// Reads the value without removing it, for records that several requests read before the
    /// last one consumes them (connect page, device code polling, metadata and token caches).
    fn peek(
        &self,
        kind: FlowKind,
        id: &str,
    ) -> impl Future<Output = Result<Option<Vec<u8>>, SessionStoreError>> + Send;
}

/// Longest an assertion is remembered, in milliseconds. A SAML assertion accepted for longer than
/// this could be replayed after the guard forgot it, so verifiers refuse such an assertion.
pub const MAX_REPLAY_MS: u64 = 7 * 24 * 3_600_000;

pub trait ReplayGuard: Send + Sync {
    /// `true` the first time `assertion_id` is seen, remembered until `until`. Any error means the
    /// answer is unknown and the caller must reject the assertion. An `until` more than seven days
    /// away is `InvalidParams`: the assertion must be rejected, never remembered for a shorter time.
    fn first_use(
        &self,
        assertion_id: &str,
        until: Timestamp,
    ) -> impl Future<Output = Result<bool, SessionStoreError>> + Send;
}

/// Where a login attempt stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThrottleState {
    /// Failed attempts are answered after `delay` (zero unless the username is being sprayed); a successful login is never delayed.
    Allowed { delay: Duration },
    /// The source is banned for `retry_after`.
    Banned { retry_after: Duration },
}

/// The result of recording one failed login.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FailureOutcome {
    pub state: ThrottleState,
    /// Set once, when the cross-source failures of the username reach the alert level.
    pub slow_alert: bool,
}

pub trait LoginThrottle: Send + Sync {
    /// The state for an attempt from `src` for `username` (any spelling; the store normalizes it with
    /// `normalize_login_name`).
    fn check(
        &self,
        src: &ThrottleSource,
        username: &str,
    ) -> impl Future<Output = Result<ThrottleState, SessionStoreError>> + Send;

    fn record_failure(
        &self,
        src: &ThrottleSource,
        username: &str,
        p: &ThrottleParams,
    ) -> impl Future<Output = Result<FailureOutcome, SessionStoreError>> + Send;

    /// Clears the failure counts of this source and username pair and the username's slow-down.
    fn record_success(
        &self,
        src: &ThrottleSource,
        username: &str,
    ) -> impl Future<Output = Result<(), SessionStoreError>> + Send;
}
