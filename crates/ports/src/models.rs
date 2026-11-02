//! Upstream models discovered behind wildcard deployments (design §8.4.2.4, plan P-7): the
//! discovery job writes them, `/v1/models` reads them. The request path never lists upstream.

use std::future::Future;

use litellm_domain::ids::DeploymentId;

use crate::jobs::{LeaderEpoch, LeaderLease};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredModel {
    pub deployment: DeploymentId,
    pub model_id: String,
    pub last_seen_at: jiff::Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DiscoveryError {
    /// A newer discovery leader was elected; nothing was written.
    #[error("leader epoch {mine} is stale, the current epoch is {current}")]
    Fenced {
        mine: LeaderEpoch,
        current: LeaderEpoch,
    },
    #[error("database error: {0}")]
    Db(String),
}

pub trait DiscoveryRepo: Send + Sync {
    /// The models of `deployments`, ordered by deployment, then model id.
    fn discovered(
        &self,
        deployments: &[DeploymentId],
    ) -> impl Future<Output = Result<Vec<DiscoveredModel>, DiscoveryError>> + Send;

    /// Fenced by `lease`: inserts each new model of `deployment` and refreshes `last_seen_at` of
    /// the ones already known (`first_seen_at` is kept). Models no longer listed stay. When a
    /// model is new, the deployment owner's configuration revision is bumped in the same
    /// transaction (§8.4.2.4 via §8.12).
    fn record(
        &self,
        lease: &LeaderLease,
        deployment: DeploymentId,
        models: &[String],
    ) -> impl Future<Output = Result<(), DiscoveryError>> + Send;
}
