//! Partition pre-creation and cleanup of the ledger tables (design §8.16; plan D23, R3).

use std::time::Duration;

use jiff::tz::TimeZone;
use jiff::{Timestamp, ToSpan};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::partitions::{Granularity, PartitionMaintenanceRepo, PartitionedTable};

use super::{Job, RunFailure, Schedule};

const PARTITION_MAINTENANCE: JobName = JobName("partition_maintenance");
const PARTITION_MAINTENANCE_PERIOD: Duration = Duration::from_secs(86_400);

/// Months created ahead of the current one (§8.16).
pub const DEFAULT_AHEAD_MONTHS: i32 = 3;
/// Days created ahead of the current one for the day-partitioned event log tables (§8.19.3).
pub const DAY_PARTITIONS_AHEAD: i32 = 7;

/// How far ahead the partitions of `t` are created: `months` for a monthly table,
/// [`DAY_PARTITIONS_AHEAD`] days for a daily one. The start-up `ensure` and the daily job both
/// use it, so a daily table has the same lead time before and after the first job run.
pub fn partitions_ahead(t: PartitionedTable, months: i32) -> i32 {
    match t.granularity() {
        Granularity::Month => months,
        Granularity::Day => DAY_PARTITIONS_AHEAD,
    }
}

/// `spend_events` detail retention in months (§8.7, `spend_events.retention`).
pub const DEFAULT_RETENTION_MONTHS: u32 = 13;
/// How long after a UTC month starts the size cap still keeps the previous month: an admission
/// that began in it may not have committed yet when the open-operation floor is read (E-T12-1).
pub const DEFAULT_MONTH_MARGIN: Duration = Duration::from_secs(3600);

/// Daily partition maintenance (leader-elected, admin only): reports rows in a DEFAULT
/// partition, creates the current and `ahead_months` next monthly partitions of both ledger
/// tables and the current and next [`DAY_PARTITIONS_AHEAD`] daily partitions of the event log
/// tables (their drop belongs to `EventLogRetention`), then drops the `spend_events` months before `min(now − retention, month_start(earliest open
/// operation))` (D23), and with `max_bytes` the oldest further months down to the earlier of
/// the month of `now − month_margin` and the earliest open operation's month (E-T12-1).
#[derive(Debug, Clone)]
pub struct PartitionMaintenance<P, C> {
    pub repo: P,
    pub clock: C,
    pub ahead_months: i32,
    pub retention_months: u32,
    pub max_bytes: Option<u64>,
    /// Days a `guardrail_results` partition is kept after it ends (`[guardrails] results_retention_days`).
    pub guardrail_results_retention_days: u32,
    /// Cross-month margin of the size cap ([`DEFAULT_MONTH_MARGIN`]).
    pub month_margin: Duration,
}

impl<P: PartitionMaintenanceRepo, C: Clock> Job for PartitionMaintenance<P, C> {
    fn name(&self) -> JobName {
        PARTITION_MAINTENANCE
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(PARTITION_MAINTENANCE_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        // The alert comes before `ensure`: rows of a month in DEFAULT make that month's
        // creation fail, and the failure must not hide its cause.
        for t in PartitionedTable::ALL {
            let rows = self.repo.default_rows(t).await?;
            if rows > 0 {
                tracing::error!(event = "partition_default_has_rows", table = t.name(), rows);
                self.repo.report_default_rows(lease, t, rows).await?;
            }
        }
        for t in PartitionedTable::ALL {
            let created = self
                .repo
                .ensure(lease, t, partitions_ahead(t, self.ahead_months))
                .await?;
            if created > 0 {
                tracing::info!(event = "partitions_created", table = t.name(), created);
            }
        }
        let now = self.clock.now();
        let floor = self.repo.open_operation_floor().await?;
        let cutoff = retention_cutoff(now, self.retention_months, floor)
            .map_err(|e| e.into_job_error("partition_maintenance_failed"))?;
        let dropped = self
            .repo
            .drop_before(lease, PartitionedTable::SpendEvents, cutoff)
            .await?;
        if dropped > 0 {
            tracing::info!(
                event = "partitions_dropped",
                table = PartitionedTable::SpendEvents.name(),
                dropped
            );
        }
        if let Some(max_bytes) = self.max_bytes {
            self.cap_size(lease, now, floor, max_bytes).await?;
        }
        self.drop_expired_guardrail_results(lease, now).await?;
        Ok(())
    }
}

impl<P: PartitionMaintenanceRepo, C: Clock> PartitionMaintenance<P, C> {
    /// Drops the `guardrail_results` partitions that ended before `now` minus the retention days;
    /// `guardrail_rollups` is not partitioned and is never touched.
    async fn drop_expired_guardrail_results(
        &self,
        lease: &LeaderLease,
        now: Timestamp,
    ) -> Result<(), JobError> {
        let t = PartitionedTable::GuardrailResults;
        let cutoff = now
            .checked_sub(jiff::SignedDuration::from_hours(
                24 * i64::from(self.guardrail_results_retention_days),
            ))
            .map_err(|e| RunFailure::failed(e).into_job_error("partition_maintenance_failed"))?;
        let dropped = self.repo.drop_before(lease, t, cutoff).await?;
        if dropped > 0 {
            tracing::info!(event = "partitions_dropped", table = t.name(), dropped);
        }
        Ok(())
    }

    /// Drops `spend_events` months oldest first while the table is over `max_bytes`, never a
    /// month at or after the one of `now − month_margin` or the earliest open operation's.
    async fn cap_size(
        &self,
        lease: &LeaderLease,
        now: Timestamp,
        floor: Option<Timestamp>,
        max_bytes: u64,
    ) -> Result<(), JobError> {
        let t = PartitionedTable::SpendEvents;
        let bound = size_cap_bound(now, self.month_margin, floor)
            .map_err(|e| e.into_job_error("partition_maintenance_failed"))?;
        let parts = self.repo.sizes(t).await?;
        let mut total = parts
            .iter()
            .fold(0_u64, |sum, p| sum.saturating_add(p.bytes));
        for part in &parts {
            if total <= max_bytes || part.to > bound {
                break;
            }
            self.repo.drop_before(lease, t, part.to).await?;
            tracing::info!(event = "partitions_dropped_over_size", table = t.name(), from = %part.from, bytes = part.bytes);
            total = total.saturating_sub(part.bytes);
        }
        if total > max_bytes {
            tracing::warn!(
                event = "spend_events_over_max_bytes",
                bytes = total,
                max_bytes
            );
        }
        Ok(())
    }
}

/// `min(now − retention_months, month_start(floor))` in UTC (D23).
fn retention_cutoff(
    now: Timestamp,
    retention_months: u32,
    floor: Option<Timestamp>,
) -> Result<Timestamp, RunFailure> {
    let expired = now
        .to_zoned(TimeZone::UTC)
        .checked_sub(i64::from(retention_months).months())
        .map_err(RunFailure::failed)?
        .timestamp();
    match floor {
        Some(floor) => Ok(expired.min(month_start(floor)?)),
        None => Ok(expired),
    }
}

/// The earlier of the month start of `now − margin` and the earliest open operation's month
/// start.
fn size_cap_bound(
    now: Timestamp,
    margin: Duration,
    floor: Option<Timestamp>,
) -> Result<Timestamp, RunFailure> {
    let settled = now
        .checked_sub(jiff::SignedDuration::try_from(margin).map_err(RunFailure::failed)?)
        .map_err(RunFailure::failed)?;
    let current = month_start(settled)?;
    match floor {
        Some(floor) => Ok(current.min(month_start(floor)?)),
        None => Ok(current),
    }
}

/// UTC midnight of the first day of `at`'s UTC month.
fn month_start(at: Timestamp) -> Result<Timestamp, RunFailure> {
    Ok(at
        .to_zoned(TimeZone::UTC)
        .date()
        .first_of_month()
        .to_zoned(TimeZone::UTC)
        .map_err(RunFailure::failed)?
        .timestamp())
}
