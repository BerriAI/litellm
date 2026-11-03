//! The load this instance puts on deployments: attempts in flight and the average latency of
//! successes. Both stay local, so a crashed instance leaves nothing behind (§8.3 `least_busy`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use litellm_domain::ids::DeploymentId;

/// Weight of the newest latency sample in the moving average, in percent.
const EWMA_NEW_PERCENT: u64 = 20;
const EWMA_OLD_PERCENT: u64 = 100 - EWMA_NEW_PERCENT;

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct LocalStats {
    pub(super) in_flight: u64,
    pub(super) ewma_latency_ms: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub(super) struct Load(Arc<Mutex<HashMap<DeploymentId, LocalStats>>>);

impl Load {
    pub(super) fn stats(&self, d: DeploymentId) -> LocalStats {
        self.lock().get(&d).copied().unwrap_or_default()
    }

    pub(super) fn begin(&self, d: DeploymentId) -> InFlight {
        let mut stats = self.lock();
        let entry = stats.entry(d).or_default();
        entry.in_flight = entry.in_flight.saturating_add(1);
        InFlight {
            load: self.clone(),
            deployment: d,
            held: true,
        }
    }

    fn release(&self, d: DeploymentId, latency_ms: Option<u64>) {
        let mut stats = self.lock();
        let entry = stats.entry(d).or_default();
        entry.in_flight = entry.in_flight.saturating_sub(1);
        if let Some(sample) = latency_ms {
            entry.ewma_latency_ms = Some(entry.ewma_latency_ms.map_or(sample, |average| {
                average
                    .saturating_mul(EWMA_OLD_PERCENT)
                    .saturating_add(sample.saturating_mul(EWMA_NEW_PERCENT))
                    / 100
            }));
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<DeploymentId, LocalStats>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One attempt in flight on a deployment. Dropping it releases the count, so an attempt whose
/// caller went away is not counted forever; `Router::observe` settles it with the outcome.
#[derive(Debug)]
pub struct InFlight {
    load: Load,
    deployment: DeploymentId,
    held: bool,
}

impl InFlight {
    pub fn deployment(&self) -> DeploymentId {
        self.deployment
    }

    pub(super) fn settle(mut self, latency_ms: Option<u64>) {
        self.held = false;
        self.load.release(self.deployment, latency_ms);
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if self.held {
            self.load.release(self.deployment, None);
        }
    }
}
