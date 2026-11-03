//! The router's view of shared deployment health (design §8.3; plan Task 15): states read from
//! the store are cached for one second, and what this instance observes is counted locally and
//! reported in one batch per second.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::cooldown::counts_toward_failure_rate;
use litellm_domain::router::cooldown::{AllowedFails, FailureClass, MinuteStats};
use litellm_domain::router::health::HealthState;
use litellm_ports::clock::Clock;
use litellm_ports::health::{
    FailureSample, HealthError, HealthKey, HealthReport, HealthStore, ProbeResult,
};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

/// How long a state read from the store is trusted.
const STATE_TTL_MS: i64 = 1_000;
/// Cached states untouched for this long are dropped at the next flush.
const CACHE_EVICT_MS: i64 = 60_000;
const REPORT_INTERVAL: Duration = Duration::from_secs(1);

/// An upstream failure with what the cooldown rules need beyond its class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Failure {
    pub status: u16,
    pub class: UpstreamErrorClass,
    pub single: bool,
    pub lone: bool,
    pub allowed_fails: Option<AllowedFails>,
    pub cooldown_ms: NonZeroU64,
}

/// The result of one attempt on a deployment. `probe` marks the attempt that held the probe
/// right.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Success { probe: bool },
    Failure { failure: Failure, probe: bool },
}

#[derive(Debug, Clone, Copy)]
struct Cached {
    state: HealthState,
    at_ms: i64,
}

#[derive(Default)]
struct Pending {
    requests: u64,
    failures: u64,
    samples: Vec<FailureSample>,
    probe: Option<ProbeResult>,
}

pub struct HealthView {
    store: Arc<dyn HealthStore>,
    clock: Arc<dyn Clock>,
    cache: Mutex<HashMap<HealthKey, Cached>>,
    pending: Mutex<HashMap<HealthKey, Pending>>,
    unreachable: Mutex<HashSet<HealthKey>>,
    report_down: AtomicBool,
}

impl HealthView {
    pub fn new(store: Arc<dyn HealthStore>, clock: Arc<dyn Clock>) -> HealthView {
        HealthView {
            store,
            clock,
            cache: Mutex::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
            unreachable: Mutex::new(HashSet::new()),
            report_down: AtomicBool::new(false),
        }
    }

    /// The state of `k`, at most one second old. When the store cannot answer, the last known
    /// state stands (healthy if there is none) and the next read tries again after a second.
    pub async fn state(&self, k: &HealthKey) -> HealthState {
        let now_ms = self.now_ms();
        let previous = {
            let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            match cache.get_mut(k) {
                Some(cached) if now_ms.saturating_sub(cached.at_ms) < STATE_TTL_MS => {
                    return cached.state;
                }
                Some(cached) => {
                    cached.at_ms = now_ms;
                    Some(cached.state)
                }
                None => None,
            }
        };
        let state = match self.store.snapshot(std::slice::from_ref(k)).await {
            Ok(states) => {
                self.mark_reachable(k);
                states.first().copied()
            }
            Err(error) => {
                self.mark_unreachable(k, &error);
                None
            }
        };
        let state = state.or(previous).unwrap_or(HealthState::Healthy);
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                k.clone(),
                Cached {
                    state,
                    at_ms: now_ms,
                },
            );
        state
    }

    /// Counts one attempt; it reaches the store with the next [`HealthView::flush`].
    pub fn record(&self, k: &HealthKey, outcome: Outcome) {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = pending.entry(k.clone()).or_default();
        entry.requests = entry.requests.saturating_add(1);
        match outcome {
            Outcome::Success { probe } => {
                if probe {
                    entry.probe = Some(ProbeResult::Succeeded);
                }
            }
            Outcome::Failure { failure, probe } => {
                let class = FailureClass::from(failure.class);
                let counts = counts_toward_failure_rate(class);
                if probe {
                    entry.probe = Some(if counts {
                        ProbeResult::Failed {
                            cooldown_ms: failure.cooldown_ms.get(),
                        }
                    } else {
                        ProbeResult::Succeeded
                    });
                }
                if counts {
                    entry.failures = entry.failures.saturating_add(1);
                    let sample = FailureSample {
                        status: failure.status,
                        class,
                        single: failure.single,
                        lone: failure.lone,
                        allowed_fails: failure.allowed_fails,
                        cooldown_ms: failure.cooldown_ms.get(),
                    };
                    if !entry.samples.contains(&sample) {
                        entry.samples.push(sample);
                    }
                }
            }
        }
    }

    /// Reports everything counted since the previous flush in one batch. A batch the store
    /// refuses is dropped: counts of an earlier minute must not land in the current one.
    pub async fn flush(&self) {
        let now_ms = self.now_ms();
        self.evict_stale(now_ms);
        let drained =
            std::mem::take(&mut *self.pending.lock().unwrap_or_else(PoisonError::into_inner));
        if drained.is_empty() {
            return;
        }
        let batch: Vec<HealthReport> = drained
            .into_iter()
            .map(|(key, pending)| HealthReport {
                key,
                delta: MinuteStats {
                    requests: pending.requests,
                    failures: pending.failures,
                },
                failures: pending.samples,
                probe: pending.probe,
            })
            .collect();
        let span = tracing::info_span!("health.report", items = batch.len());
        match self.store.report(&batch).instrument(span).await {
            Ok(()) => {
                if self.report_down.swap(false, Ordering::Relaxed) {
                    tracing::info!("health reports reach the store again");
                }
            }
            Err(error) => {
                if !self.report_down.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        %error,
                        items = batch.len(),
                        "health report failed; every item was attempted and earlier ones may be stored, the batch is not retried"
                    );
                }
            }
        }
    }

    fn evict_stale(&self, now_ms: i64) {
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        cache.retain(|_, cached| now_ms.saturating_sub(cached.at_ms) < CACHE_EVICT_MS);
        self.unreachable
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|k| cache.contains_key(k));
    }

    fn mark_unreachable(&self, k: &HealthKey, error: &HealthError) {
        let first = self
            .unreachable
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(k.clone());
        if first {
            tracing::warn!(%error, deployment = %k.deployment, "health snapshot failed, keeping the last known state");
        }
    }

    fn mark_reachable(&self, k: &HealthKey) {
        let was_down = self
            .unreachable
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(k);
        if was_down {
            tracing::info!(deployment = %k.deployment, "health snapshot answers again");
        }
    }

    /// Flushes every second until `shutdown`, then once more.
    pub async fn run(&self, shutdown: CancellationToken) {
        let mut ticker = tokio::time::interval(REPORT_INTERVAL);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                () = shutdown.cancelled() => {
                    self.flush().await;
                    return;
                }
                _ = ticker.tick() => self.flush().await,
            }
        }
    }

    fn now_ms(&self) -> i64 {
        self.clock.now().as_millisecond()
    }
}
