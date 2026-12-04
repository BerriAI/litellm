//! The once-per-window gate of manual health checks (design §8.26.6; plan P10 Task 21): one
//! `SET NX PX` per deployment in the shared Redis, so the window holds across instances.

use litellm_domain::ids::DeploymentId;
use litellm_ports::health_log::{HealthLogError, ManualCheckGate};

use crate::client::RedisClient;
use crate::keys::KeySpace;

pub struct RedisManualCheckGate {
    client: RedisClient,
    keys: KeySpace,
}

impl RedisManualCheckGate {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisManualCheckGate {
        RedisManualCheckGate { client, keys }
    }

    /// `{prefix}hcheck:{deployment:<id>}`.
    fn key(&self, deployment: DeploymentId) -> String {
        self.keys
            .scoped("hcheck", "deployment", &deployment.to_string(), &[])
    }
}

fn unavailable(error: impl std::fmt::Display) -> HealthLogError {
    tracing::warn!(%error, "the manual check gate could not answer");
    HealthLogError::Unavailable
}

impl ManualCheckGate for RedisManualCheckGate {
    async fn try_acquire(
        &self,
        deployment: DeploymentId,
        window: jiff::SignedDuration,
    ) -> Result<Option<u64>, HealthLogError> {
        let key = self.key(deployment);
        let ttl = std::time::Duration::try_from(window).map_err(unavailable)?;
        if self
            .client
            .set_if_absent(&key, ttl)
            .await
            .map_err(unavailable)?
        {
            return Ok(None);
        }
        let left_ms = self
            .client
            .remaining_ms(&key)
            .await
            .map_err(unavailable)?
            .unwrap_or(1000);
        Ok(Some(left_ms.div_ceil(1000).max(1)))
    }
}
