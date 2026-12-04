//! Prompt-cache prefix observations (design §8.3 affinity slot, §8.23 cost optimisation): what
//! the provider reported about a cache prefix, kept per team and deployment so that a cost
//! prediction can tell whether the next request is likely to hit a warm cache.
//!
//! The scope is the owner team and its organization plus the deployment: another team never
//! reads an observation, and the store never sees a prompt, only keyed fingerprints.

use futures_util::future::BoxFuture;
use litellm_domain::cache::prefix::CacheObservation;
use litellm_domain::ids::{DeploymentId, OrgId, TeamId};

/// Whose observations these are, and which deployment's cache they describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObservationScope {
    pub org: OrgId,
    pub team: TeamId,
    pub deployment: DeploymentId,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PromptCacheError {
    #[error("prompt cache observation store unavailable")]
    Unavailable,
    #[error("prompt cache observation store timed out")]
    Timeout,
    #[error("prompt cache observation store failed: {0}")]
    Backend(String),
}

pub trait PromptCacheStore: Send + Sync {
    /// Stores `observation` under its fingerprint for the retention period.
    fn record<'a>(
        &'a self,
        scope: &'a ObservationScope,
        observation: &'a CacheObservation,
    ) -> BoxFuture<'a, Result<(), PromptCacheError>>;

    /// The stored observation of each fingerprint, in order, `None` where there is none or the
    /// stored record is not the one of that fingerprint.
    fn read<'a>(
        &'a self,
        scope: &'a ObservationScope,
        fingerprints: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<CacheObservation>>, PromptCacheError>>;
}
