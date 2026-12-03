//! The adaptive router's state in the application layer (design §8.24.4): updates accumulate in
//! memory and every instance adds them to the persisted cells every 10 seconds. The add is
//! commutative, so no leader is elected; an update that would take a cell past the sample cap is
//! dropped by the store. The state the admin API shows holds counters and deltas, never content.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::adaptive::bandit::{
    self, Beta, Candidate, DEFAULT_QUALITY_TIER, Prefs, SplitMix64,
};
use litellm_domain::smart_routing::adaptive::request_type::{self, RequestType};
use litellm_domain::smart_routing::adaptive::signals::{Signals, increments};
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::RouterProfileConfig;
use litellm_domain::smart_routing::text::last_user_text;
use litellm_ports::adaptive::{AdaptiveStore, CellDelta, FlushReport, StoredCell};
use litellm_ports::config::RouterProfileRow;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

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

/// The header that carries the caller's floor on the quality tier.
pub const MIN_TIER_HEADER: &str = "x-litellm-min-quality-tier";
/// The label-only response header that names the group the router picked.
pub const MODEL_HEADER: &str = "x-litellm-adaptive-router-model";

/// The cells of each profile with the instant they were read from the store.
type ProfileCells = HashMap<RouterProfileId, (Instant, Arc<Vec<StoredCell>>)>;

/// The adaptive router as a strategy of step 0 (design §8.24.4): a Thompson draw per eligible
/// model from its cell for the request type, the cell being the model's prior plus what the
/// persisted updates taught. The cells are read from the store at most once per `refresh` for a
/// profile; a store that fails leaves the last read, or the priors when there is none.
pub struct AdaptiveStrategy<S> {
    store: S,
    refresh: Duration,
    cells: Mutex<ProfileCells>,
    draws: Mutex<SplitMix64>,
}

impl<S: AdaptiveStore> AdaptiveStrategy<S> {
    pub fn new(store: S, refresh: Duration) -> AdaptiveStrategy<S> {
        AdaptiveStrategy {
            store,
            refresh,
            cells: Mutex::new(HashMap::new()),
            draws: Mutex::new(SplitMix64(Ulid::new().random() as u64)),
        }
    }

    async fn cells_of(&self, profile: RouterProfileId) -> Arc<Vec<StoredCell>> {
        let known = self
            .cells
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&profile)
            .cloned();
        if let Some((read_at, cells)) = &known
            && read_at.elapsed() < self.refresh
        {
            return Arc::clone(cells);
        }
        match self.store.cells(profile).await {
            Ok(cells) => {
                let cells = Arc::new(cells);
                self.cells
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(profile, (Instant::now(), Arc::clone(&cells)));
                cells
            }
            Err(error) => {
                tracing::warn!(%profile, %error, "adaptive cells unavailable; using the last read");
                known.map_or_else(|| Arc::new(Vec::new()), |(_, cells)| cells)
            }
        }
    }
}

/// What the group declares, as the bandit reads it: the tier (1 to 3) and the request types the
/// model is good at. A tier outside 1 to 3 is the default, never a reason to fail the call.
pub(crate) fn prefs_of(
    group: Option<&litellm_domain::smart_routing::quality::GroupPreferences>,
) -> Prefs {
    let Some(group) = group else {
        return Prefs::default();
    };
    let tier = group
        .quality_tier
        .and_then(|tier| u8::try_from(tier).ok())
        .filter(|tier| (1..=3).contains(tier))
        .unwrap_or(DEFAULT_QUALITY_TIER);
    Prefs {
        quality_tier: tier,
        strengths: group
            .strengths
            .iter()
            .filter_map(|name| name.parse().ok())
            .collect(),
    }
}

impl<S> super::hook::SmartStrategy for AdaptiveStrategy<S>
where
    S: AdaptiveStore + 'static,
{
    fn candidate_groups(&self, profile: &RouterProfileRow) -> Vec<String> {
        match &profile.config {
            Some(RouterProfileConfig::Adaptive(cfg)) => cfg.available_models.clone(),
            _ => Vec::new(),
        }
    }

    fn route<'a>(
        &'a self,
        cx: &'a super::hook::SmartCtx<'a>,
    ) -> BoxFuture<'a, Result<super::hook::StrategyDecision, super::hook::SmartError>> {
        use super::hook::{SmartError, StrategyDecision};
        Box::pin(async move {
            let RouterProfileConfig::Adaptive(cfg) = cx.config else {
                return Err(SmartError::Config);
            };
            let text = last_user_text(cx.messages, usize::MAX).unwrap_or_default();
            let kind = request_type::classify(&text);
            let floor =
                bandit::min_quality_tier(cx.header(MIN_TIER_HEADER), cx.body.get("metadata"));
            let models: Vec<(String, Prefs, Option<f64>)> = cfg
                .available_models
                .iter()
                .filter_map(|name| {
                    let resolved = cx.resolve(name)?;
                    let row = crate::router::group_row(cx.snapshot, cx.principal, resolved.group)?;
                    let price = super::savings::input_cost_per_token(
                        cx.snapshot,
                        &crate::router::group_deployments(
                            cx.snapshot,
                            cx.principal,
                            resolved.group,
                        ),
                    );
                    Some((
                        name.clone(),
                        prefs_of(row.routing_preferences.as_ref()),
                        price,
                    ))
                })
                .collect();
            let eligible = bandit::eligible(&models, |(_, prefs, _)| prefs.quality_tier, floor);
            let stored = self.cells_of(cx.profile.id).await;
            let cells: Vec<(&str, Beta, Option<f64>)> = eligible
                .iter()
                .filter_map(|(name, prefs, price)| {
                    let prior = bandit::prior(prefs, kind).ok()?;
                    let learned = stored
                        .iter()
                        .find(|cell| cell.request_type == kind && cell.model == *name);
                    let cell = learned.map_or(prior, |cell| Beta {
                        alpha: prior.alpha + cell.alpha_delta,
                        beta: prior.beta + cell.beta_delta,
                    });
                    Some((name.as_str(), cell, *price))
                })
                .collect();
            let prices: Vec<Option<f64>> = cells.iter().map(|(_, _, price)| *price).collect();
            let candidates: Vec<Candidate<'_>> = cells
                .iter()
                .zip(bandit::without_cost_advantage(&prices))
                .map(|((model, cell, _), cost)| Candidate {
                    model,
                    cell: *cell,
                    cost,
                })
                .collect();
            let picked = {
                let mut draws = self.draws.lock().unwrap_or_else(PoisonError::into_inner);
                bandit::sample_pick(&candidates, &cfg.weights, &mut *draws)
            }
            .ok_or(SmartError::Forbidden)?;
            let mut decision = StrategyDecision::to(picked, Cause::Bandit);
            decision.response_headers = vec![(MODEL_HEADER.to_owned(), picked.to_owned())];
            Ok(decision)
        })
    }
}

/// Where the complexity router's adaptive soft floor reads the learned cells of a profile.
pub trait AdaptiveCellSource: Send + Sync {
    fn cells<'a>(&'a self, profile: RouterProfileId) -> BoxFuture<'a, Arc<Vec<StoredCell>>>;
}

impl<S: AdaptiveStore> AdaptiveCellSource for AdaptiveStrategy<S> {
    fn cells<'a>(&'a self, profile: RouterProfileId) -> BoxFuture<'a, Arc<Vec<StoredCell>>> {
        Box::pin(self.cells_of(profile))
    }
}
