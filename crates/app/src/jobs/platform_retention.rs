//! The retention of the smart router tables (design §8.16 "导出产物清理", §8.24.7): once a day the
//! leader removes the autorouter baseline observations and comparisons and the folded-event
//! markers of the smart router rollups that are older than their configured retention. The
//! spend export chunks are `SpendExportCleanup`'s, the rollup rows themselves are kept.

use jiff::{SignedDuration, Timestamp};
use litellm_ports::autorouter_baseline::{AutorouterBaselineStore, BaselineStoreError};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::smart_rollups::{RollupStoreError, SmartRollupStore};

use super::{Job, RunFailure, Schedule};

const PLATFORM_RETENTION: JobName = JobName("platform_retention");
const EVENT: &str = "platform_retention_failed";
const RUN_AT: jiff::civil::Time = jiff::civil::Time::constant(3, 45, 0, 0);

/// How long each table is kept, in whole days.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlatformRetentionDays {
    /// The autorouter baseline observations, and the comparisons left without any.
    pub autorouter_baseline: u32,
    /// The markers of the usage events the rollups folded; they must outlive the replay window
    /// of the event log, or a replayed event would be folded twice.
    pub smart_rollup_events: u32,
}

/// Removes the expired rows of the smart router tables (leader-elected, admin only).
#[derive(Debug, Clone)]
pub struct PlatformRetention<B, R, C> {
    pub baseline: B,
    pub rollups: R,
    pub clock: C,
    pub days: PlatformRetentionDays,
}

fn cutoff(now: Timestamp, days: u32) -> Result<Timestamp, String> {
    now.checked_sub(SignedDuration::from_hours(24 * i64::from(days)))
        .map_err(|error| error.to_string())
}

impl<B, R, C> Job for PlatformRetention<B, R, C>
where
    B: AutorouterBaselineStore,
    R: SmartRollupStore,
    C: Clock,
{
    fn name(&self) -> JobName {
        PLATFORM_RETENTION
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(RUN_AT)
    }

    fn admin_only(&self) -> bool {
        true
    }

    /// Both tables are tried even when the first fails; a fenced purge ends the run at once.
    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let now = self.clock.now();
        let mut failures = Vec::new();
        match cutoff(now, self.days.autorouter_baseline) {
            Err(reason) => failures.push(reason),
            Ok(before) => match self.baseline.purge_before(lease, before).await {
                Ok(purged) => tracing::info!(
                    event = "autorouter_baseline_purged",
                    observations = purged.observations,
                    comparisons = purged.comparisons
                ),
                Err(BaselineStoreError::Fenced { mine, current }) => {
                    return Err(JobError::Fenced { mine, current });
                }
                Err(error) => failures.push(error.to_string()),
            },
        }
        match cutoff(now, self.days.smart_rollup_events) {
            Err(reason) => failures.push(reason),
            Ok(before) => match self.rollups.purge_applied_before(lease, before).await {
                Ok(markers) => {
                    tracing::info!(event = "smart_rollup_markers_purged", markers);
                }
                Err(RollupStoreError::Fenced { mine, current }) => {
                    return Err(JobError::Fenced { mine, current });
                }
                Err(error) => failures.push(error.to_string()),
            },
        }
        if failures.is_empty() {
            return Ok(());
        }
        Err(RunFailure::failed(failures.join("; ")).into_job_error(EVENT))
    }
}
