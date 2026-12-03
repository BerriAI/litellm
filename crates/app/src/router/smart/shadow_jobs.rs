//! The legs a gateway instance may sample for and what it counted on the way (design §8.24.7). The
//! active legs are read from the store every 10 seconds, so a job that starts, stops or runs out of
//! budget reaches sampling within one period. The funnel counters accumulate in memory and every
//! instance adds them to the funnel rows every 10 seconds: the add is commutative, so no leader is
//! elected.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::Duration;

use litellm_domain::ids::{ApiKeyId, ShadowEvalJobId, TeamId, UserId};
use litellm_ports::shadow_evals::{ActiveLeg, LegFunnel, ShadowEvalRunRepo, TargetKind};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

/// How often the active legs are read, and how often the funnel counters are flushed.
pub const REFRESH_PERIOD: Duration = Duration::from_secs(10);

/// The legs that may sample now, as of the last read.
#[derive(Default)]
pub struct ActiveLegs {
    legs: RwLock<Arc<Vec<ActiveLeg>>>,
}

impl ActiveLegs {
    pub fn all(&self) -> Arc<Vec<ActiveLeg>> {
        Arc::clone(&self.legs.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// The legs whose target is the key, the team or the user of a request.
    pub fn of_request(
        &self,
        key: Option<ApiKeyId>,
        team: TeamId,
        user: Option<UserId>,
    ) -> Vec<ActiveLeg> {
        self.all()
            .iter()
            .filter(|leg| match leg.target.kind {
                TargetKind::Key => key.is_some_and(|key| key.ulid() == leg.target.id),
                TargetKind::Team => team.ulid() == leg.target.id,
                TargetKind::User => user.is_some_and(|user| user.ulid() == leg.target.id),
            })
            .cloned()
            .collect()
    }

    /// Whether a request of this identity has any leg to sample for.
    pub fn wants(&self, key: Option<ApiKeyId>, team: TeamId, user: Option<UserId>) -> bool {
        !self.of_request(key, team, user).is_empty()
    }

    fn replace(&self, legs: Vec<ActiveLeg>) {
        *self.legs.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(legs);
    }

    /// Reads the legs now. A failed read keeps the previous ones for one more period and no
    /// longer: legs that cannot be confirmed are dropped after `STALE_AFTER` failed reads.
    pub async fn refresh<R: ShadowEvalRunRepo>(&self, repo: &R, failures: &mut u32) {
        match repo.active_legs().await {
            Ok(legs) => {
                *failures = 0;
                self.replace(legs);
            }
            Err(error) => {
                *failures = failures.saturating_add(1);
                tracing::warn!(event = "shadow_eval_legs_unreadable", %error, failures = *failures);
                if *failures >= STALE_AFTER {
                    self.replace(Vec::new());
                }
            }
        }
    }

    /// Reads the legs every period until `shutdown`.
    pub async fn run<R: ShadowEvalRunRepo>(
        self: Arc<Self>,
        repo: R,
        period: Duration,
        shutdown: CancellationToken,
    ) {
        let mut tick = tokio::time::interval(period);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut failures = 0;
        loop {
            tokio::select! {
                () = shutdown.cancelled() => return,
                _ = tick.tick() => self.refresh(&repo, &mut failures).await,
            }
        }
    }
}

/// Failed reads in a row after which no leg is trusted: sampling stops rather than going on for
/// a job that may have been stopped.
const STALE_AFTER: u32 = 3;

/// Which funnel stage a request fell out at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    NotSampled,
    Unjudgeable,
    Shed,
    Withheld,
}

/// What this instance counted since it last flushed.
#[derive(Default)]
pub struct FunnelCounters {
    pending: Mutex<HashMap<ShadowEvalJobId, LegFunnel>>,
}

impl FunnelCounters {
    pub fn add(&self, leg: ShadowEvalJobId, stage: Stage) {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let counts = pending.entry(leg).or_default();
        match stage {
            Stage::NotSampled => counts.not_sampled += 1,
            Stage::Unjudgeable => counts.unjudgeable += 1,
            Stage::Shed => counts.shed += 1,
            Stage::Withheld => counts.withheld += 1,
        }
    }

    fn take(&self) -> Vec<(ShadowEvalJobId, LegFunnel)> {
        std::mem::take(&mut *self.pending.lock().unwrap_or_else(PoisonError::into_inner))
            .into_iter()
            .collect()
    }

    /// Puts back what a failed flush did not persist, added to what was counted meanwhile.
    fn restore(&self, batch: Vec<(ShadowEvalJobId, LegFunnel)>) {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        for (leg, back) in batch {
            let counts = pending.entry(leg).or_default();
            counts.not_sampled += back.not_sampled;
            counts.unjudgeable += back.unjudgeable;
            counts.shed += back.shed;
            counts.withheld += back.withheld;
        }
    }

    /// What is waiting to be flushed for `leg`.
    pub fn pending_of(&self, leg: ShadowEvalJobId) -> LegFunnel {
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&leg)
            .cloned()
            .unwrap_or_default()
    }
}

/// Adds the counted funnel stages to the store.
pub struct FunnelFlusher<R> {
    counters: Arc<FunnelCounters>,
    repo: R,
}

impl<R: ShadowEvalRunRepo> FunnelFlusher<R> {
    pub fn new(counters: Arc<FunnelCounters>, repo: R) -> FunnelFlusher<R> {
        FunnelFlusher { counters, repo }
    }

    /// One flush. A failed flush keeps its counts for the next one.
    pub async fn flush_once(&self) {
        let batch = self.counters.take();
        if batch.is_empty() {
            return;
        }
        if let Err(error) = self.repo.add_funnel(&batch).await {
            tracing::error!(event = "shadow_eval_funnel_flush_failed", %error);
            self.counters.restore(batch);
        }
    }

    /// Flushes every `period` until `shutdown`, then once more.
    pub async fn run(self, period: Duration, shutdown: CancellationToken) {
        let mut tick = tokio::time::interval(period);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = shutdown.cancelled() => break,
                _ = tick.tick() => self.flush_once().await,
            }
        }
        self.flush_once().await;
    }
}
