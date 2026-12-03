//! Session state of the smart routers on Redis (design §8.24.1): which group a session of a router
//! group was routed to. The entry names a group and a tier label and never holds message content.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{ModelGroupId, OrgId, RequestId, RouterProfileId};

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
