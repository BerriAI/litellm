//! The DB health watchdog of the pools (A.3.10, [用户裁定 2026-12-06：ruling 92]), after the
//! reference's `_db_health_watchdog_loop`: every interval each pool is probed under a timeout. A
//! probe that times out or fails with a connection-class error rebuilds that pool (at most once
//! per cooldown); a primary pool whose session answers `transaction_read_only = on` (the
//! primary failed over and the pool still talks to the old node) is rebuilt with a doubling
//! backoff, capped at ten minutes, until a probe sees a writable session again. The caller reports
//! every rebuild as an ops alert.

use std::time::{Duration, Instant};

use litellm_ports::alerting::DbFailureClass;
use sqlx::PgPool;

use crate::error::PoolError;
use crate::pools::{PgPools, PoolName, failure_class};

/// The longest wait between two rebuilds of a pool whose primary session stays read only
/// (the reference's `_READ_ONLY_RECREATE_BACKOFF_CAP_SECONDS`).
const READ_ONLY_BACKOFF_CAP: Duration = Duration::from_secs(600);
/// The exponent at which the read-only backoff stops doubling (the reference's `min(streak, 10)`).
const READ_ONLY_MAX_DOUBLINGS: u32 = 10;

/// The watchdog's timing (`[postgres.watchdog]`).
#[derive(Debug, Clone, Copy)]
pub struct WatchdogConfig {
    pub interval: Duration,
    pub probe_timeout: Duration,
    /// The shortest time between two rebuilds of one pool after a failed probe, and the first
    /// read-only backoff step.
    pub cooldown: Duration,
}

/// Why a pool was rebuilt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebuildReason {
    /// The probe timed out or failed with an error of this class.
    Unreachable(DbFailureClass),
    /// A session of a pool on the primary is read only.
    ReadOnly,
}

/// One rebuild of one round.
#[derive(Debug, Clone)]
pub struct PoolRebuilt {
    pub pool: PoolName,
    pub reason: RebuildReason,
    /// What the probe saw; never a connection URL or credential.
    pub detail: String,
}

#[derive(Debug, Default, Clone, Copy)]
struct PoolWatch {
    last_rebuild: Option<Instant>,
    read_only_streak: u32,
}

/// The watchdog of one set of pools.
pub struct PoolWatchdog {
    pools: PgPools,
    cfg: WatchdogConfig,
    watched: [PoolWatch; 6],
}

/// What one probe of one pool found.
enum Probe {
    Healthy,
    ReadOnly,
    Failed(RebuildReason, String),
}

async fn probe(pool: &PgPool, timeout: Duration, on_primary: bool) -> Probe {
    let read_only =
        sqlx::query_scalar!(r#"SELECT current_setting('transaction_read_only') AS "read_only!""#)
            .fetch_one(pool);
    match tokio::time::timeout(timeout, read_only).await {
        Err(_) => Probe::Failed(
            RebuildReason::Unreachable(DbFailureClass::Timeout),
            format!("the probe did not answer within {timeout:?}"),
        ),
        Ok(Err(error)) => match failure_class(&error) {
            Some(class) => Probe::Failed(RebuildReason::Unreachable(class), error.to_string()),
            None => {
                tracing::debug!(%error, "db_watchdog_probe_error_not_of_the_database");
                Probe::Healthy
            }
        },
        Ok(Ok(setting)) if on_primary && setting == "on" => Probe::ReadOnly,
        Ok(Ok(_)) => Probe::Healthy,
    }
}

impl PoolWatchdog {
    /// Every duration must be non-zero and the probe must time out within the interval.
    pub fn new(pools: PgPools, cfg: WatchdogConfig) -> Result<PoolWatchdog, PoolError> {
        if cfg.interval.is_zero() || cfg.probe_timeout.is_zero() || cfg.cooldown.is_zero() {
            return Err(PoolError::Config("watchdog durations must not be zero"));
        }
        if cfg.probe_timeout >= cfg.interval {
            return Err(PoolError::Config(
                "watchdog probe_timeout must be shorter than its interval",
            ));
        }
        Ok(PoolWatchdog {
            pools,
            cfg,
            watched: [PoolWatch::default(); 6],
        })
    }

    pub fn interval(&self) -> Duration {
        self.cfg.interval
    }

    /// Probes every pool once and rebuilds those found broken; the result names each rebuild.
    pub async fn check(&mut self) -> Vec<PoolRebuilt> {
        let mut rebuilt = Vec::new();
        for (index, name) in PoolName::ALL.into_iter().enumerate() {
            let pool = self.pools.pool(name).clone();
            let found = probe(&pool, self.cfg.probe_timeout, self.pools.on_primary(name)).await;
            let now = Instant::now();
            let watch = &mut self.watched[index];
            let (reason, detail, wait) = match found {
                Probe::Healthy => {
                    watch.read_only_streak = 0;
                    continue;
                }
                Probe::Failed(reason, detail) => (reason, detail, self.cfg.cooldown),
                Probe::ReadOnly => (
                    RebuildReason::ReadOnly,
                    "a session of a pool on the primary is read only".to_owned(),
                    read_only_backoff(self.cfg.cooldown, watch.read_only_streak),
                ),
            };
            let waited = watch
                .last_rebuild
                .is_none_or(|last| now.saturating_duration_since(last) >= wait);
            if !waited {
                tracing::debug!(
                    pool = name.as_str(),
                    ?reason,
                    ?wait,
                    "db_watchdog_rebuild_backing_off"
                );
                continue;
            }
            watch.last_rebuild = Some(now);
            if reason == RebuildReason::ReadOnly {
                watch.read_only_streak = watch.read_only_streak.saturating_add(1);
            }
            self.pools.rebuild(name);
            rebuilt.push(PoolRebuilt {
                pool: name,
                reason,
                detail,
            });
        }
        rebuilt
    }
}

/// `cooldown` doubled once per rebuild that still found the session read only, capped.
fn read_only_backoff(cooldown: Duration, streak: u32) -> Duration {
    cooldown
        .saturating_mul(1 << streak.min(READ_ONLY_MAX_DOUBLINGS))
        .min(READ_ONLY_BACKOFF_CAP)
}
