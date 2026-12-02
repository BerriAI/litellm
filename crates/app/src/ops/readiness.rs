//! Instance readiness (design §4.1): the conditions behind `/health/ready` and the heartbeat's
//! `ready` flag, and the task that publishes the verdict.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use litellm_ports::clock::Clock;
use litellm_ports::secrets::KekId;
use tokio::sync::{Notify, watch};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use crate::config::{SnapshotHandle, SyncState};

const CHECK_CONFIG: &str = "config";
const CHECK_POSTGRES: &str = "postgres";
const CHECK_REDIS: &str = "redis";
const CHECK_KEK: &str = "kek";
const CHECK_TASKS: &str = "tasks";

const OK: &str = "ok";

/// Smallest publisher period; `tokio::time::interval` rejects a zero period.
const MIN_PUBLISH_INTERVAL: Duration = Duration::from_millis(1);

/// Static inputs of the readiness computation.
#[derive(Debug, Clone)]
pub struct ReadinessConfig {
    /// How long the configuration snapshot may go unconfirmed before it counts as stale.
    pub config_deadline: Duration,
    /// How old the last successful PostgreSQL probe may be.
    pub probe_max_age: Duration,
    /// KEKs this instance holds.
    pub loaded_keks: BTreeSet<KekId>,
}

/// Outcome of the latest PostgreSQL persistence probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostgresHealth {
    Ok,
    ProbeFailed(String),
    SyncReplicationUnavailable(String),
}

/// Redis reachability as reported to readiness; it never gates readiness (D13).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RedisHealth {
    Up,
    Down,
}

/// Overall verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadyStatus {
    Starting,
    Ready,
    NotReady,
    ShuttingDown,
    /// Maintenance mode (`billing.maintenance`): the instance is deliberately out of rotation, so
    /// it reports not ready while it refuses new admissions and the admin plane keeps serving.
    Maintenance,
}

impl ReadyStatus {
    /// The wire name used in probe bodies.
    pub fn as_str(self) -> &'static str {
        match self {
            ReadyStatus::Starting => "starting",
            ReadyStatus::Ready => "ready",
            ReadyStatus::NotReady => "not_ready",
            ReadyStatus::ShuttingDown => "shutting_down",
            ReadyStatus::Maintenance => "maintenance",
        }
    }
}

/// The verdict with the individual checks behind it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadinessReport {
    pub status: ReadyStatus,
    pub checks: BTreeMap<&'static str, &'static str>,
}

struct State {
    started: bool,
    shutting_down: bool,
    maintenance: bool,
    postgres: Option<(PostgresHealth, jiff::Timestamp)>,
    redis: RedisHealth,
    /// The guarded re-registration of this instance was refused (D42).
    registration_refused: bool,
    /// Supervised background loops that ended or panicked before shutdown.
    ended_tasks: BTreeSet<&'static str>,
}

struct Inner {
    cfg: ReadinessConfig,
    clock: Arc<dyn Clock>,
    snapshot: SnapshotHandle,
    state: Mutex<State>,
    /// Wakes the publisher after a state change.
    changed: Notify,
    ready: watch::Sender<bool>,
}

impl Inner {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Constructor namespace of the readiness state.
pub struct Readiness;

impl Readiness {
    /// Creates the readiness state, not yet started. `clock` and `snapshot` are held by the
    /// returned handle so that readers need neither.
    #[allow(clippy::new_ret_no_self)] // `Readiness` only names the constructor; the pair is the state
    pub fn new(
        cfg: ReadinessConfig,
        clock: Arc<dyn Clock>,
        snapshot: SnapshotHandle,
    ) -> (ReadinessWriter, ReadinessHandle) {
        let (ready, _) = watch::channel(false);
        let inner = Arc::new(Inner {
            cfg,
            clock,
            snapshot,
            state: Mutex::new(State {
                started: false,
                shutting_down: false,
                maintenance: false,
                postgres: None,
                // Not confirmed up until the server reports it.
                redis: RedisHealth::Down,
                registration_refused: false,
                ended_tasks: BTreeSet::new(),
            }),
            changed: Notify::new(),
            ready,
        });
        (
            ReadinessWriter {
                inner: Arc::clone(&inner),
            },
            ReadinessHandle { inner },
        )
    }
}

/// The side that feeds state in; every call wakes the publisher.
pub struct ReadinessWriter {
    inner: Arc<Inner>,
}

impl ReadinessWriter {
    /// Startup finished.
    pub fn set_started(&self) {
        self.inner.state().started = true;
        self.inner.changed.notify_one();
    }

    /// Shutdown began; irreversible.
    pub fn set_shutting_down(&self) {
        self.inner.state().shutting_down = true;
        self.inner.changed.notify_one();
    }

    /// Enters or leaves maintenance mode (`billing.maintenance`, set once from the bootstrap file).
    pub fn set_maintenance(&self, on: bool) {
        self.inner.state().maintenance = on;
        self.inner.changed.notify_one();
    }

    /// Records a probe outcome observed at `at`.
    pub fn set_postgres(&self, status: PostgresHealth, at: jiff::Timestamp) {
        let previous = self.inner.state().postgres.replace((status.clone(), at));
        let class_changed = previous
            .as_ref()
            .is_none_or(|(old, _)| std::mem::discriminant(old) != std::mem::discriminant(&status));
        if class_changed {
            match &status {
                PostgresHealth::Ok => tracing::info!("postgres_probe_ok"),
                PostgresHealth::ProbeFailed(reason) => {
                    tracing::warn!(%reason, "postgres_probe_failed");
                }
                PostgresHealth::SyncReplicationUnavailable(reason) => {
                    tracing::warn!(%reason, "postgres_sync_replication_unavailable");
                }
            }
        }
        self.inner.changed.notify_one();
    }

    /// Marks (or clears) a refused re-registration: the instance lacks the active KEK or a KEK
    /// still in use, so the KEK check reports `registration_refused` and it is not ready.
    pub fn set_registration_refused(&self, refused: bool) {
        self.inner.state().registration_refused = refused;
        self.inner.changed.notify_one();
    }

    /// Records that the supervised loop `task` ended or panicked before shutdown; irreversible,
    /// the instance reports not ready until it is replaced.
    pub fn set_task_ended(&self, task: &'static str) {
        self.inner.state().ended_tasks.insert(task);
        self.inner.changed.notify_one();
    }

    /// Records Redis reachability.
    pub fn set_redis(&self, health: RedisHealth) {
        self.inner.state().redis = health;
        self.inner.changed.notify_one();
    }
}

/// Read side: evaluates readiness against the handle's own clock and snapshot.
#[derive(Clone)]
pub struct ReadinessHandle {
    inner: Arc<Inner>,
}

struct Evaluation {
    report: ReadinessReport,
    /// The snapshot's active KEK when this instance does not hold it.
    missing_kek: Option<KekId>,
}

impl ReadinessHandle {
    pub fn report(&self) -> ReadinessReport {
        self.evaluate().report
    }

    /// The published readiness flag; `false` until [`run_publisher`] has computed `Ready`.
    pub fn watch(&self) -> watch::Receiver<bool> {
        self.inner.ready.subscribe()
    }

    fn evaluate(&self) -> Evaluation {
        let inner = &self.inner;
        let now = inner.clock.now();
        let (
            started,
            shutting_down,
            maintenance,
            postgres,
            redis,
            registration_refused,
            ended_tasks,
        ) = {
            let state = inner.state();
            (
                state.started,
                state.shutting_down,
                state.maintenance,
                state.postgres.clone(),
                state.redis,
                state.registration_refused,
                state.ended_tasks.clone(),
            )
        };
        let config = if inner.snapshot.is_admissible(now, inner.cfg.config_deadline) {
            OK
        } else if matches!(inner.snapshot.sync_state(), SyncState::Starting) {
            "starting"
        } else {
            "stale"
        };
        let postgres = postgres_check(postgres, now, inner.cfg.probe_max_age);
        let missing_kek = inner
            .snapshot
            .load()
            .global
            .kek
            .as_ref()
            .map(|kek| &kek.active)
            .filter(|active| !inner.cfg.loaded_keks.contains(active))
            .cloned();
        let kek = if missing_kek.is_some() {
            "active_not_loaded"
        } else if registration_refused {
            "registration_refused"
        } else {
            OK
        };
        let redis = match redis {
            RedisHealth::Up => OK,
            RedisHealth::Down => "degraded",
        };
        let tasks = if ended_tasks.is_empty() {
            OK
        } else {
            "task_ended"
        };
        let status = if shutting_down {
            ReadyStatus::ShuttingDown
        } else if !started {
            ReadyStatus::Starting
        } else if maintenance {
            ReadyStatus::Maintenance
        } else if [config, postgres, kek, tasks]
            .iter()
            .all(|check| *check == OK)
        {
            ReadyStatus::Ready
        } else {
            ReadyStatus::NotReady
        };
        let mut checks = BTreeMap::from([
            (CHECK_CONFIG, config),
            (CHECK_POSTGRES, postgres),
            (CHECK_REDIS, redis),
            (CHECK_KEK, kek),
        ]);
        if !ended_tasks.is_empty() {
            checks.insert(CHECK_TASKS, tasks);
        }
        Evaluation {
            report: ReadinessReport {
                status,
                checks,
            },
            missing_kek,
        }
    }
}

fn postgres_check(
    observed: Option<(PostgresHealth, jiff::Timestamp)>,
    now: jiff::Timestamp,
    max_age: Duration,
) -> &'static str {
    match observed {
        None => "probe_stale",
        Some((PostgresHealth::Ok, at)) => {
            let limit =
                jiff::SignedDuration::try_from(max_age).unwrap_or(jiff::SignedDuration::MAX);
            if now.duration_since(at) <= limit {
                OK
            } else {
                "probe_stale"
            }
        }
        Some((PostgresHealth::ProbeFailed(_), _)) => "probe_failed",
        Some((PostgresHealth::SyncReplicationUnavailable(_), _)) => "sync_replication_unavailable",
    }
}

/// Publishes `report().status == Ready` to [`ReadinessHandle::watch`] every `interval` and
/// right after every writer call, sending only when the value changes. Logs an ERROR when the
/// snapshot's active KEK turns out not to be loaded. Returns when `shutdown` is cancelled.
pub async fn run_publisher(
    handle: ReadinessHandle,
    interval: Duration,
    shutdown: CancellationToken,
) {
    let mut ticker = tokio::time::interval(interval.max(MIN_PUBLISH_INTERVAL));
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut kek_missing = false;
    loop {
        tokio::select! {
            () = shutdown.cancelled() => return,
            _ = ticker.tick() => {}
            () = handle.inner.changed.notified() => {}
        }
        publish(&handle, &mut kek_missing);
    }
}

fn publish(handle: &ReadinessHandle, kek_missing: &mut bool) {
    let evaluation = handle.evaluate();
    let ready = evaluation.report.status == ReadyStatus::Ready;
    handle.inner.ready.send_if_modified(|current| {
        let changed = *current != ready;
        *current = ready;
        changed
    });
    if let Some(active) = &evaluation.missing_kek
        && !*kek_missing
    {
        let loaded: Vec<&str> = handle
            .inner
            .cfg
            .loaded_keks
            .iter()
            .map(|kek| kek.0.as_str())
            .collect();
        tracing::error!(active = %active.0, ?loaded, "kek_active_not_loaded");
    }
    *kek_missing = evaluation.missing_kek.is_some();
}
