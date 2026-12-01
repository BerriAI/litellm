//! The effective request log policy of a team, refreshed from the stored rows (design §8.26.4):
//! platform, organization and team layers, each only tightening the one above.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use litellm_domain::ids::{OrgId, TeamId};
use litellm_domain::request_log::RetentionPolicy;
use litellm_ports::request_log::{
    PolicyRows, RequestLogError, RequestLogPolicyRepo, RequestLogPolicySource,
};
use tokio_util::sync::CancellationToken;

#[derive(Default)]
struct Layers {
    platform: RetentionPolicy,
    orgs: HashMap<OrgId, RetentionPolicy>,
    teams: HashMap<TeamId, RetentionPolicy>,
}

/// The in-memory copy the request path reads; `refresh` replaces it as a whole.
#[derive(Clone, Default)]
pub struct PolicyCache {
    layers: Arc<RwLock<Layers>>,
}

impl PolicyCache {
    pub fn new() -> PolicyCache {
        PolicyCache::default()
    }

    /// Replaces the layers with `rows`. A team's policy is always read together with the
    /// organization it belongs to by the caller of `resolve`.
    pub fn apply(&self, rows: PolicyRows) {
        let layers = Layers {
            platform: rows.platform.unwrap_or_default(),
            orgs: rows.orgs.into_iter().collect(),
            teams: rows.teams.into_iter().collect(),
        };
        let mut guard = self
            .layers
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = layers;
    }

    pub async fn refresh(&self, repo: &impl RequestLogPolicyRepo) -> Result<(), RequestLogError> {
        self.apply(repo.load().await?);
        Ok(())
    }

    /// Refreshes every `every` until cancelled. A failed refresh keeps the previous layers and is
    /// logged: stale policy is stricter or equal only when the last write tightened, so the
    /// failure is a warning, never silent.
    pub async fn run(
        self,
        repo: impl RequestLogPolicyRepo,
        every: Duration,
        stop: CancellationToken,
    ) {
        let mut tick = tokio::time::interval(every);
        loop {
            tokio::select! {
                () = stop.cancelled() => return,
                _ = tick.tick() => {
                    if let Err(error) = self.refresh(&repo).await {
                        tracing::warn!(event = "request_log_policy_refresh_failed", %error);
                    }
                }
            }
        }
    }
}

impl RequestLogPolicySource for PolicyCache {
    fn resolve(&self, org: OrgId, team: TeamId) -> RetentionPolicy {
        let guard = self
            .layers
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        RetentionPolicy::tighten(
            &guard.platform,
            guard.orgs.get(&org),
            guard.teams.get(&team),
        )
    }

    fn platform(&self) -> RetentionPolicy {
        self.layers
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .platform
            .clone()
    }
}
