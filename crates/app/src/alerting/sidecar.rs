//! The `db_exceptions` sidecar (design §8.22.4): when PostgreSQL cannot take an alert, the
//! instance aggregates its own transaction failures per 60 s window, claims the window on Redis
//! so one instance sends it, and delivers straight to the platform core channels it last saw.
//! Nothing here reads or writes PostgreSQL; the alerts it sent are written to `event_outbox`
//! afterwards by [`AlertSidecar::backfill`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::alerting::{AlertType, Level};
use litellm_ports::alerting::{
    AlertChannel, AlertRepo, ChannelCx, ChannelRow, ConsumerLag, CoreChannelRepo, DbFailureClass,
    RenderedAlert, SidecarAlert, SidecarClaims, SidecarLedger,
};
use litellm_ports::clock::Clock;
use litellm_ports::integration::RepoError;
use litellm_util::redaction::SecretRedactor;

use super::channels::{ChannelEnv, ChannelResources};

pub const SIDECAR_QUEUE: usize = 1000;
pub const SIDECAR_WINDOW_SECONDS: i64 = 60;
const MESSAGE_LIMIT: usize = 2000;
const KEEP_WINDOWS: i64 = 60;

/// One failed PostgreSQL transaction, as the code that saw it reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbFailure {
    pub operation: &'static str,
    pub class: DbFailureClass,
    pub message: String,
    pub at: Timestamp,
}

struct Target {
    row: ChannelRow,
    channel: Arc<dyn AlertChannel>,
    resources: ChannelResources,
}

/// The platform core channels as they were when PostgreSQL last answered, with their secrets
/// opened. Holding them is what lets an alert go out while PostgreSQL is down.
#[derive(Default)]
pub struct SidecarTargets {
    targets: RwLock<Arc<Vec<Target>>>,
}

impl SidecarTargets {
    pub fn new() -> SidecarTargets {
        SidecarTargets::default()
    }

    /// Replaces the snapshot with the platform core channels PostgreSQL names now. A channel
    /// that cannot be read or opened is left out; when PostgreSQL itself fails the previous
    /// snapshot stays.
    pub async fn refresh(
        &self,
        core: &dyn CoreChannelRepo,
        repo: &dyn AlertRepo,
        env: &dyn ChannelEnv,
        drivers: &[Arc<dyn AlertChannel>],
    ) -> Result<usize, RepoError> {
        let mut targets = Vec::new();
        for id in core.core_channels(Level::High).await? {
            let Some(row) = repo.channel(id).await?.filter(|row| row.active) else {
                continue;
            };
            let Some(channel) = drivers.iter().find(|d| d.kind() == row.kind) else {
                continue;
            };
            match env.open(&row).await {
                Ok(resources) => targets.push(Target {
                    row,
                    channel: Arc::clone(channel),
                    resources,
                }),
                Err(error) => {
                    tracing::warn!(channel = %id, ?error, "sidecar channel could not be opened");
                }
            }
        }
        let count = targets.len();
        *self.targets.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(targets);
        Ok(count)
    }

    fn current(&self) -> Arc<Vec<Target>> {
        Arc::clone(&self.targets.read().unwrap_or_else(PoisonError::into_inner))
    }
}

#[derive(Default)]
struct State {
    queue: VecDeque<DbFailure>,
    dropped: u64,
    owned: BTreeSet<(DbFailureClass, i64)>,
    done: BTreeSet<(DbFailureClass, i64)>,
    unrecorded: VecDeque<SidecarAlert>,
}

pub struct AlertSidecar {
    instance: String,
    claims: Arc<dyn SidecarClaims>,
    targets: Arc<SidecarTargets>,
    clock: Arc<dyn Clock>,
    redactor: SecretRedactor,
    capacity: usize,
    state: Mutex<State>,
}

enum Outcome {
    Delivered,
    Skipped,
    Retry,
}

fn signed(d: Duration) -> SignedDuration {
    SignedDuration::try_from(d).unwrap_or(SignedDuration::MAX)
}

fn window_of(at: Timestamp) -> i64 {
    at.as_second().div_euclid(SIDECAR_WINDOW_SECONDS)
}

fn bounded<T>(queue: &mut VecDeque<T>, capacity: usize) -> u64 {
    let mut dropped = 0;
    while queue.len() > capacity {
        queue.pop_front();
        dropped += 1;
    }
    dropped
}

fn truncated(mut text: String) -> String {
    if text.len() > MESSAGE_LIMIT {
        let mut end = MESSAGE_LIMIT;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

impl AlertSidecar {
    pub fn new(
        instance: String,
        claims: Arc<dyn SidecarClaims>,
        targets: Arc<SidecarTargets>,
        clock: Arc<dyn Clock>,
        redactor: SecretRedactor,
        capacity: usize,
    ) -> AlertSidecar {
        AlertSidecar {
            instance,
            claims,
            targets,
            clock,
            redactor,
            capacity,
            state: Mutex::new(State::default()),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Records a failure. It never waits: the queue is bounded and the oldest entry makes room.
    pub fn observe(&self, failure: DbFailure) {
        let mut state = self.state();
        state.queue.push_back(failure);
        let dropped = bounded(&mut state.queue, self.capacity);
        state.dropped += dropped;
    }

    pub fn dropped(&self) -> u64 {
        self.state().dropped
    }

    pub fn queued(&self) -> usize {
        self.state().queue.len()
    }

    /// Sends the alert of every window that has closed, once per `(class, window)` across
    /// instances. Returns how many alerts this instance delivered.
    pub async fn flush(&self) -> usize {
        let current = window_of(self.clock.now());
        let (closed, open) = {
            let mut state = self.state();
            let queue = std::mem::take(&mut state.queue);
            queue
                .into_iter()
                .partition::<VecDeque<_>, _>(|f| window_of(f.at) < current)
        };
        self.state().queue.extend(open);
        let mut groups: BTreeMap<(DbFailureClass, i64), Vec<DbFailure>> = BTreeMap::new();
        for failure in closed {
            groups
                .entry((failure.class, window_of(failure.at)))
                .or_default()
                .push(failure);
        }
        let mut sent = 0;
        for ((class, window), failures) in groups {
            match self.send_window(class, window, &failures).await {
                Outcome::Delivered => sent += 1,
                Outcome::Skipped => {}
                Outcome::Retry => self.requeue(failures),
            }
        }
        self.forget_old(current);
        sent
    }

    fn requeue(&self, failures: Vec<DbFailure>) {
        let mut state = self.state();
        for failure in failures.into_iter().rev() {
            state.queue.push_front(failure);
        }
        let dropped = bounded(&mut state.queue, self.capacity);
        state.dropped += dropped;
    }

    fn forget_old(&self, current: i64) {
        let mut state = self.state();
        state
            .done
            .retain(|(_, window)| *window > current - KEEP_WINDOWS);
        state
            .owned
            .retain(|(_, window)| *window > current - KEEP_WINDOWS);
    }

    async fn holds_claim(&self, class: DbFailureClass, window: i64) -> bool {
        if self.state().owned.contains(&(class, window)) {
            return true;
        }
        let ttl = Duration::from_secs(u64::try_from(2 * SIDECAR_WINDOW_SECONDS).unwrap_or(120));
        match self.claims.claim(class.name(), window, ttl).await {
            Ok(false) => {
                self.state().done.insert((class, window));
                false
            }
            Ok(true) | Err(_) => {
                self.state().owned.insert((class, window));
                true
            }
        }
    }

    async fn send_window(
        &self,
        class: DbFailureClass,
        window: i64,
        failures: &[DbFailure],
    ) -> Outcome {
        if self.state().done.contains(&(class, window)) || !self.holds_claim(class, window).await {
            return Outcome::Skipped;
        }
        let mut operations: BTreeMap<String, u64> = BTreeMap::new();
        for failure in failures {
            *operations.entry(failure.operation.to_owned()).or_default() += 1;
        }
        let total: u64 = operations.values().sum();
        let message = truncated(
            failures
                .first()
                .map(|f| self.redactor.redact(&f.message))
                .unwrap_or_default(),
        );
        let msg = RenderedAlert {
            alert_type: AlertType::DbExceptions,
            level: Level::High,
            title: format!("db_exceptions ({})", class.name()),
            body: format!(
                "instance={} class={} count={} operations={}\n{}",
                self.instance,
                class.name(),
                total,
                operations
                    .iter()
                    .map(|(op, n)| format!("{op}:{n}"))
                    .collect::<Vec<_>>()
                    .join(","),
                message
            ),
            dedup_key: format!("dbx:{}:{window}", class.name()),
            count: u32::try_from(total).unwrap_or(u32::MAX),
            resolved: false,
            budget_scope: None,
            key: None,
        };
        let now = self.clock.now();
        let mut delivered = 0;
        for target in self.targets.current().iter() {
            let cx = ChannelCx {
                channel: target.row.id,
                config: &target.row.config,
                secrets: &target.resources.secrets,
                egress: target.resources.egress.as_ref(),
                now,
            };
            match target.channel.send(&cx, &msg).await {
                Ok(()) => delivered += 1,
                Err(error) => {
                    tracing::warn!(channel = %target.row.id, ?error, "sidecar delivery failed");
                }
            }
        }
        if delivered == 0 {
            return Outcome::Retry;
        }
        let mut state = self.state();
        state.owned.remove(&(class, window));
        state.done.insert((class, window));
        state.unrecorded.push_back(SidecarAlert {
            instance: self.instance.clone(),
            class,
            window,
            operations,
            message,
            sent_at: now,
        });
        let capacity = self.capacity;
        bounded(&mut state.unrecorded, capacity);
        Outcome::Delivered
    }

    /// Writes the alerts sent while PostgreSQL was out to the ledger. What cannot be written
    /// stays for the next call. Returns how many were written.
    pub async fn backfill(&self, ledger: &dyn SidecarLedger) -> usize {
        let pending: Vec<SidecarAlert> = self.state().unrecorded.drain(..).collect();
        let mut written = 0;
        let mut kept = Vec::new();
        for alert in pending {
            match ledger.record(&alert).await {
                Ok(()) => written += 1,
                Err(error) => {
                    tracing::warn!(?error, "sidecar alert was not recorded");
                    kept.push(alert);
                }
            }
        }
        let mut state = self.state();
        for alert in kept.into_iter().rev() {
            state.unrecorded.push_front(alert);
        }
        written
    }

    pub fn unrecorded(&self) -> usize {
        self.state().unrecorded.len()
    }
}

impl AlertSidecar {
    /// Delivers one alert straight to the platform core channels, without a claim: the callers
    /// below decide when an alert is due. Returns how many channels took it.
    pub async fn announce(
        &self,
        alert_type: AlertType,
        level: Level,
        title: String,
        body: String,
        dedup_key: String,
    ) -> usize {
        let msg = RenderedAlert {
            alert_type,
            level,
            title,
            body,
            dedup_key,
            count: 1,
            resolved: false,
            budget_scope: None,
            key: None,
        };
        let now = self.clock.now();
        let mut delivered = 0;
        for target in self.targets.current().iter() {
            let cx = ChannelCx {
                channel: target.row.id,
                config: &target.row.config,
                secrets: &target.resources.secrets,
                egress: target.resources.egress.as_ref(),
                now,
            };
            match target.channel.send(&cx, &msg).await {
                Ok(()) => delivered += 1,
                Err(error) => {
                    tracing::warn!(channel = %target.row.id, ?error, "sidecar delivery failed");
                }
            }
        }
        delivered
    }
}

pub const SETTLE_FAIL_ALERT_AFTER: u32 = 3;
pub const SETTLE_FAIL_ALERT_EVERY: Duration = Duration::from_secs(3600);
pub const ROUTER_STALL_AFTER: Duration = Duration::from_secs(300);

/// Counts this instance's consecutive failed settlement transactions and raises
/// `failed_tracking_spend` through the sidecar after [`SETTLE_FAIL_ALERT_AFTER`] of them, at
/// most once an hour (design §8.22.2, D37).
pub struct SettlementFailureCounter {
    sidecar: Arc<AlertSidecar>,
    clock: Arc<dyn Clock>,
    state: Mutex<(u32, Option<Timestamp>)>,
}

impl SettlementFailureCounter {
    pub fn new(sidecar: Arc<AlertSidecar>, clock: Arc<dyn Clock>) -> SettlementFailureCounter {
        SettlementFailureCounter {
            sidecar,
            clock,
            state: Mutex::new((0, None)),
        }
    }

    pub fn succeeded(&self) {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).0 = 0;
    }

    /// Records one failed settlement; true when it raised the alert.
    pub async fn failed(&self) -> bool {
        let now = self.clock.now();
        let consecutive = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.0 = state.0.saturating_add(1);
            let due = state.0 >= SETTLE_FAIL_ALERT_AFTER
                && state
                    .1
                    .is_none_or(|at| at.duration_until(now) >= signed(SETTLE_FAIL_ALERT_EVERY));
            if !due {
                return false;
            }
            state.1 = Some(now);
            state.0
        };
        self.sidecar
            .announce(
                AlertType::FailedTrackingSpend,
                AlertType::FailedTrackingSpend.default_level(),
                "failed_tracking_spend".to_owned(),
                format!(
                    "instance={} consecutive_failed_settlements={consecutive}",
                    self.sidecar.instance
                ),
                format!("failed_tracking_spend:{}", self.sidecar.instance),
            )
            .await;
        true
    }
}

/// Reports a stalled internal consumer (the alert router) straight to the core channels,
/// because an alert that went through the stalled router would never arrive (design D27).
pub struct AlertPipelineWatchdog {
    lag: Arc<dyn ConsumerLag>,
    sidecar: Arc<AlertSidecar>,
    clock: Arc<dyn Clock>,
    consumer: &'static str,
    stalled: Mutex<bool>,
}

impl AlertPipelineWatchdog {
    pub fn new(
        lag: Arc<dyn ConsumerLag>,
        sidecar: Arc<AlertSidecar>,
        clock: Arc<dyn Clock>,
        consumer: &'static str,
    ) -> AlertPipelineWatchdog {
        AlertPipelineWatchdog {
            lag,
            sidecar,
            clock,
            consumer,
            stalled: Mutex::new(false),
        }
    }

    /// One look at the consumer: a report when it has been behind for more than
    /// [`ROUTER_STALL_AFTER`], one recovery notice when it catches up. PostgreSQL not
    /// answering leaves the last verdict as it was.
    pub async fn check(&self) -> Result<(), RepoError> {
        let pending = self.lag.oldest_pending(self.consumer).await?;
        let now = self.clock.now();
        let behind = pending.is_some_and(|at| at.duration_until(now) > signed(ROUTER_STALL_AFTER));
        let was = std::mem::replace(
            &mut *self.stalled.lock().unwrap_or_else(PoisonError::into_inner),
            behind,
        );
        let (title, body) = match (was, behind) {
            (false, true) => (
                format!("{} stalled", self.consumer),
                format!(
                    "{} has events it did not consume for over {ROUTER_STALL_AFTER:?}",
                    self.consumer
                ),
            ),
            (true, false) => (
                format!("{} recovered", self.consumer),
                format!("{} caught up", self.consumer),
            ),
            _ => return Ok(()),
        };
        let level = if behind { Level::High } else { Level::Low };
        self.sidecar
            .announce(
                AlertType::IntegrationStalled,
                level,
                title,
                body,
                format!("watchdog:{}:{}", self.consumer, behind),
            )
            .await;
        Ok(())
    }
}
