//! The adaptive router's state in the application layer (design §8.24.4): updates accumulate in
//! memory and every instance adds them to the persisted cells every 10 seconds. The add is
//! commutative, so no leader is elected; an update that would take a cell past the sample cap is
//! dropped by the store. The state the admin API shows holds counters and deltas, never content.

use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::adaptive::request_type::RequestType;
use litellm_domain::smart_routing::adaptive::signals::{Signals, increments};
use litellm_ports::adaptive::{AdaptiveStore, CellDelta, FlushReport};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

/// How often an instance adds its updates to the persisted cells.
pub const FLUSH_PERIOD: Duration = Duration::from_secs(10);
/// Updates held between flushes; a further update is dropped and counted.
pub const MAX_PENDING: usize = 65_536;

/// What this instance has done with its updates since it started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InstanceCounters {
    pub pending: u64,
    pub flushed: u64,
    pub dropped_over_cap: u64,
    pub unknown_model: u64,
    pub failed_flushes: u64,
    pub dropped_pending_full: u64,
}

/// The updates of this instance that are not persisted yet.
#[derive(Default)]
pub struct AdaptiveAccumulator {
    pending: Mutex<Vec<CellDelta>>,
    flushed: AtomicU64,
    dropped_over_cap: AtomicU64,
    unknown_model: AtomicU64,
    failed_flushes: AtomicU64,
    dropped_pending_full: AtomicU64,
}

impl AdaptiveAccumulator {
    /// Records what a turn's signals teach one cell. A turn whose signals teach nothing (no
    /// signal, or exhaustion only) records nothing.
    pub fn record(
        &self,
        profile: RouterProfileId,
        request_type: RequestType,
        model: &str,
        signals: &Signals,
    ) {
        let (alpha, beta) = increments(signals);
        if alpha == 0.0 && beta == 0.0 {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        if pending.len() >= MAX_PENDING {
            self.dropped_pending_full.fetch_add(1, Ordering::Relaxed);
            return;
        }
        pending.push(CellDelta {
            profile,
            request_type,
            model: model.to_owned(),
            alpha,
            beta,
        });
    }

    fn take(&self) -> Vec<CellDelta> {
        std::mem::take(&mut *self.pending.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Puts back updates a failed flush did not persist, ahead of the newer ones.
    fn restore(&self, mut batch: Vec<CellDelta>) {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        batch.append(&mut pending);
        if batch.len() > MAX_PENDING {
            let excess = batch.len() - MAX_PENDING;
            batch.drain(..excess);
            self.dropped_pending_full
                .fetch_add(u64::try_from(excess).unwrap_or(u64::MAX), Ordering::Relaxed);
        }
        *pending = batch;
    }

    pub fn counters(&self) -> InstanceCounters {
        let pending = self
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        InstanceCounters {
            pending: u64::try_from(pending).unwrap_or(u64::MAX),
            flushed: self.flushed.load(Ordering::Relaxed),
            dropped_over_cap: self.dropped_over_cap.load(Ordering::Relaxed),
            unknown_model: self.unknown_model.load(Ordering::Relaxed),
            failed_flushes: self.failed_flushes.load(Ordering::Relaxed),
            dropped_pending_full: self.dropped_pending_full.load(Ordering::Relaxed),
        }
    }

    fn account(&self, report: FlushReport) {
        self.flushed.fetch_add(report.applied, Ordering::Relaxed);
        self.dropped_over_cap
            .fetch_add(report.dropped_over_cap, Ordering::Relaxed);
        self.unknown_model
            .fetch_add(report.unknown_model, Ordering::Relaxed);
    }
}

/// Adds the accumulated updates to the store.
pub struct AdaptiveFlusher<S> {
    accumulator: std::sync::Arc<AdaptiveAccumulator>,
    store: S,
}

impl<S: AdaptiveStore> AdaptiveFlusher<S> {
    pub fn new(accumulator: std::sync::Arc<AdaptiveAccumulator>, store: S) -> AdaptiveFlusher<S> {
        AdaptiveFlusher { accumulator, store }
    }

    /// One flush. A failed flush keeps its updates for the next one.
    pub async fn flush_once(&self) {
        let batch = self.accumulator.take();
        if batch.is_empty() {
            return;
        }
        match self.store.flush_cells(&batch).await {
            Ok(report) => {
                self.accumulator.account(report);
                if report.dropped_over_cap > 0 || report.unknown_model > 0 {
                    tracing::warn!(
                        event = "adaptive_router_updates_dropped",
                        over_cap = report.dropped_over_cap,
                        unknown_model = report.unknown_model
                    );
                }
            }
            Err(error) => {
                self.accumulator
                    .failed_flushes
                    .fetch_add(1, Ordering::Relaxed);
                tracing::error!(event = "adaptive_router_flush_failed", %error);
                self.accumulator.restore(batch);
            }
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
