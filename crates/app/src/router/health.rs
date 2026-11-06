//! The router's view of shared deployment health (design §8.3; plan Task 15): states read from
//! the store are cached for one second, and what this instance observes is counted locally and
//! reported in one batch per second.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::try_join;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::cooldown::counts_toward_failure_rate;
use litellm_domain::router::cooldown::{AllowedFails, FailureClass, MinuteStats};
use litellm_domain::router::health::HealthState;
use litellm_ports::clock::Clock;
use litellm_ports::health::{
    CooldownOpened, FailureSample, HealthError, HealthKey, HealthReport, HealthStore, MinuteUsage,
    ProbeResult,
};
use litellm_ports::telemetry::ServiceMetrics;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use super::deployment_metrics::ORG_PRIVATE;
use crate::config::SnapshotHandle;

const UNKNOWN_PROVIDER: &str = "unknown";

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
    usage: MinuteUsage,
    at_ms: i64,
}

/// A key's breaker state and the minute's usage of its deployment, read together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyHealth {
    pub state: HealthState,
    pub usage: MinuteUsage,
}

#[derive(Default)]
struct Pending {
    requests: u64,
    failures: u64,
    tokens: u64,
    samples: Vec<FailureSample>,
    probe: Option<ProbeResult>,
}

/// Counts the cooldowns this instance opened (`litellm_deployment_cooldowns_total`). The
/// provider label of an organization's private deployment is `org_private`, as the registry
/// would fold it unless the organization is whitelisted.
struct CooldownCounter {
    snapshot: SnapshotHandle,
    metrics: Arc<dyn ServiceMetrics>,
}

impl CooldownCounter {
    fn opened(&self, opened: &CooldownOpened) {
        let snapshot = self.snapshot.load();
        let id = opened.key.deployment;
        let provider = snapshot
            .global
            .deployments
            .iter()
            .chain(snapshot.orgs.values().flat_map(|org| &org.deployments))
            .find(|row| row.id == id)
            .map_or(UNKNOWN_PROVIDER, |row| match row.owner_org {
                None => row.provider.as_str(),
                Some(_) => ORG_PRIVATE,
            });
        self.metrics.deployment_cooldown_opened(provider);
    }
}

pub struct HealthView {
    store: Arc<dyn HealthStore>,
    clock: Arc<dyn Clock>,
    cache: Mutex<HashMap<HealthKey, Cached>>,
    pending: Mutex<HashMap<HealthKey, Pending>>,
    unreachable: Mutex<HashSet<HealthKey>>,
    report_down: AtomicBool,
    cooldowns: Option<CooldownCounter>,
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
            cooldowns: None,
        }
    }

    /// The same view, counting each cooldown its reports open into `metrics`.
    pub fn with_cooldown_metrics(
        mut self,
        snapshot: SnapshotHandle,
        metrics: Arc<dyn ServiceMetrics>,
    ) -> HealthView {
        self.cooldowns = Some(CooldownCounter { snapshot, metrics });
        self
    }

    /// The state of `k`, at most one second old. When the store cannot answer, the last known
    /// state stands (healthy if there is none) and the next read tries again after a second.
    pub async fn state(&self, k: &HealthKey) -> HealthState {
        self.read(k).await.state
    }

    /// The state of `k` and the shared usage of its deployment this minute, read in one round
    /// and cached for one second together. The usage is the store's count with whatever this
    /// instance has counted since its last report added.
    pub async fn read(&self, k: &HealthKey) -> KeyHealth {
        let now_ms = self.now_ms();
        let previous = {
            let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            match cache.get_mut(k) {
                Some(cached) if now_ms.saturating_sub(cached.at_ms) < STATE_TTL_MS => {
                    return self.with_unreported(k, cached.state, cached.usage);
                }
                Some(cached) => {
                    cached.at_ms = now_ms;
                    Some((cached.state, cached.usage))
                }
                None => None,
            }
        };
        let fetched = try_join(
            self.store.snapshot(std::slice::from_ref(k)),
            self.store.usage(std::slice::from_ref(k)),
        )
        .await;
        let fresh = match fetched {
            Ok((states, usages)) => {
                self.mark_reachable(k);
                states.first().copied().zip(usages.first().copied())
            }
            Err(error) => {
                self.mark_unreachable(k, &error);
                None
            }
        };
        let (state, usage) = fresh
            .or(previous)
            .unwrap_or((HealthState::Healthy, MinuteUsage::default()));
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                k.clone(),
                Cached {
                    state,
                    usage,
                    at_ms: now_ms,
                },
            );
        self.with_unreported(k, state, usage)
    }

    fn with_unreported(&self, k: &HealthKey, state: HealthState, shared: MinuteUsage) -> KeyHealth {
        let pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let (requests, tokens) = pending
            .iter()
            .filter(|(key, _)| key.deployment == k.deployment && key.captured == k.captured)
            .fold((0u64, 0u64), |(requests, tokens), (_, p)| {
                (
                    requests.saturating_add(p.requests),
                    tokens.saturating_add(p.tokens),
                )
            });
        KeyHealth {
            state,
            usage: MinuteUsage {
                requests: shared.requests.saturating_add(requests),
                tokens: shared.tokens.saturating_add(tokens),
            },
        }
    }

    /// Counts the tokens of an attempt recorded for `k`; they reach the store with the next
    /// [`HealthView::flush`].
    pub fn add_tokens(&self, k: &HealthKey, tokens: u64) {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = pending.entry(k.clone()).or_default();
        entry.tokens = entry.tokens.saturating_add(tokens);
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
                tokens: pending.tokens,
                failures: pending.samples,
                probe: pending.probe,
            })
            .collect();
        let span = tracing::info_span!("health.report", items = batch.len());
        match self.store.report(&batch).instrument(span).await {
            Ok(opened) => {
                if self.report_down.swap(false, Ordering::Relaxed) {
                    tracing::info!("health reports reach the store again");
                }
                if let Some(cooldowns) = &self.cooldowns {
                    opened.iter().for_each(|opened| cooldowns.opened(opened));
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
