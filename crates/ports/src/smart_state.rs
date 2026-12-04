//! Session state of the smart routers on Redis (design §8.24.1): which group a session of a router
//! group was routed to. The entry names a group and a tier label and never holds message content.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{ModelGroupId, OrgId, RequestId, RouterProfileId};
use litellm_domain::smart_routing::complexity::breaker::Permit;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffinityEntry {
    pub target: ModelGroupId,
    pub tier: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SmartStateError {
    #[error("smart routing state unavailable")]
    Unavailable,
    #[error("smart routing state is corrupt")]
    Corrupt,
}

/// The sessions' pins, per router group and organization: one tenant's session id never reaches
/// another tenant's pin, even on a global router group.
pub trait SmartAffinity: Send + Sync {
    /// The pin of the session; a pin that exists lives `ttl` more from this read.
    fn get<'a>(
        &'a self,
        router: ModelGroupId,
        org: OrgId,
        session: &'a str,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<Option<AffinityEntry>, SmartStateError>>;

    fn set<'a>(
        &'a self,
        router: ModelGroupId,
        org: OrgId,
        session: &'a str,
        entry: &'a AffinityEntry,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>>;
}

/// Whose classifier breaker: the organization of the caller, the router profile, and the group
/// the classifier model is served by. One breaker per triple, so one tenant's classifier trouble
/// never opens the breaker of another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BreakerKey {
    pub org: String,
    pub profile: String,
    pub classifier_group: String,
}

/// The circuit breakers of the complexity router's classifiers (design §8.24.3), shared by every
/// gateway instance. The transitions are those of
/// `domain::smart_routing::complexity::breaker`; the store makes each of them atomic, so exactly
/// one caller is granted the recovery probe.
pub trait ClassifierBreakers: Send + Sync {
    /// A permit while the breaker is closed, the probe permit for the one caller that arrives
    /// first after the cooldown, `None` for everyone else.
    fn acquire<'a>(
        &'a self,
        key: &'a BreakerKey,
        now_ms: u64,
    ) -> BoxFuture<'a, Result<Option<Permit>, SmartStateError>>;

    fn record_success<'a>(
        &'a self,
        key: &'a BreakerKey,
        permit: Permit,
    ) -> BoxFuture<'a, Result<(), SmartStateError>>;

    fn record_failure<'a>(
        &'a self,
        key: &'a BreakerKey,
        permit: Permit,
        is_timeout: bool,
        now_ms: u64,
        cooldown_ms: u64,
    ) -> BoxFuture<'a, Result<(), SmartStateError>>;

    /// Hands a probe back when its call was cancelled: the cancellation says nothing about the
    /// classifier, so it neither closes nor reopens the breaker.
    fn release<'a>(
        &'a self,
        key: &'a BreakerKey,
        permit: Permit,
    ) -> BoxFuture<'a, Result<(), SmartStateError>>;
}

/// The sealed session state of a complexity router profile (`lgw:cxs`, design §8.24.3), per
/// profile and organization. The store holds opaque bytes: the application seals them under the
/// team's data key, so a store never sees a tier or a group.
pub trait SmartSession: Send + Sync {
    /// The sealed state of the session. Reading does not extend its life.
    fn get<'a>(
        &'a self,
        profile: RouterProfileId,
        org: OrgId,
        session: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, SmartStateError>>;

    /// Stores the sealed state for `ttl`, replacing what was there.
    fn put<'a>(
        &'a self,
        profile: RouterProfileId,
        org: OrgId,
        session: &'a str,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>>;
}

/// What a session of an adaptive router leaves for its next turn (design §8.24.4), per profile and
/// organization. The bytes are sealed under the team data key by the caller; the store never sees
/// content in the clear.
pub trait AdaptiveSessions: Send + Sync {
    fn get<'a>(
        &'a self,
        profile: RouterProfileId,
        org: OrgId,
        session: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, SmartStateError>>;

    /// Stores `sealed`, replacing what the session had, for `ttl`.
    fn set<'a>(
        &'a self,
        profile: RouterProfileId,
        org: OrgId,
        session: &'a str,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>>;
}

/// The replay body of a sampled request on Redis for the shadow evaluation (design §8.24.7), per
/// organization and request. The bytes are sealed under the team data key by the caller and expire
/// by themselves; the store never sees content in the clear.
pub trait ShadowStage: Send + Sync {
    fn get<'a>(
        &'a self,
        org: OrgId,
        request: RequestId,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, SmartStateError>>;

    /// Stores `sealed`, replacing what the request had, for `ttl`.
    fn set<'a>(
        &'a self,
        org: OrgId,
        request: RequestId,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>>;
}
