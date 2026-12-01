//! The request log's leader-elected jobs (design §8.16, §8.26.7): partition pre-creation, the
//! drop of expired partitions, the short retention of organizations and teams, and the batches of
//! erasure requests. Every business transaction is the repository's and starts with the fence.

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::ids::EventId;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::partitions::{Granularity, PartitionMaintenanceRepo, PartitionedTable};
use litellm_ports::request_log::RequestLogMaintenance;
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};

use crate::jobs::{Job, Schedule};

const PARTITIONS: JobName = JobName("request_log_partitions");
const RETENTION: JobName = JobName("request_log_retention");
const SHORT_RETENTION: JobName = JobName("request_log_short_retention");
const ERASURE: JobName = JobName("request_log_erasure");

/// Daily partitions created ahead of today (design §8.26: 7 days).
pub const DAY_PARTITIONS_AHEAD: i32 = 7;
/// Monthly partitions created ahead of this month (design §8.26: 3 months).
pub const MONTH_PARTITIONS_AHEAD: i32 = 3;
/// Rows one delete or erasure batch touches.
pub const DELETE_BATCH_ROWS: u32 = 5_000;
/// Batches one organization or team gets in a single run; the rest waits for the next hour.
pub const MAX_BATCHES_PER_RUN: u32 = 200;

/// The retention of the request log tables, in days (`[retention]`; design §8.16 defaults).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestLogRetention {
    /// `request_logs` detail rows, and the default of an organization without its own period.
    pub details_days: u32,
    /// `request_log_bodies`: the platform ceiling of `body_retention_days`.
    pub bodies_days: u32,
    /// `request_rollups` and `tool_call_rollups`.
    pub rollup_days: u32,
    /// `deployment_health_checks`.
    pub health_days: u32,
}

impl Default for RequestLogRetention {
    fn default() -> RequestLogRetention {
        RequestLogRetention {
            details_days: 30,
            bodies_days: 30,
            rollup_days: 400,
            health_days: 90,
        }
    }
}

/// How far ahead the partitions of `t` are created: 7 days for a daily table, 3 months for a monthly one.
pub fn partitions_ahead(t: PartitionedTable) -> i32 {
    match t.granularity() {
        Granularity::Day => DAY_PARTITIONS_AHEAD,
        Granularity::Month => MONTH_PARTITIONS_AHEAD,
    }
}

fn days_before(now: Timestamp, days: u32) -> Result<Timestamp, JobError> {
    now.checked_sub(SignedDuration::from_hours(24 * i64::from(days)))
        .map_err(|e| JobError::Job(format!("request_log_retention_failed: {e}")))
}

/// Creates the day partitions of the log tables 7 days ahead and the month partitions of the
/// rollup and health tables 3 months ahead (idempotent).
pub struct RequestLogPartitions<P> {
    pub repo: P,
}

impl<P: PartitionMaintenanceRepo> Job for RequestLogPartitions<P> {
    fn name(&self) -> JobName {
        PARTITIONS
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(Duration::from_secs(86_400))
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        for t in PartitionedTable::REQUEST_LOG {
            let rows = self.repo.default_rows(t).await?;
            if rows > 0 {
                tracing::error!(event = "partition_default_has_rows", table = t.name(), rows);
                self.repo.report_default_rows(lease, t, rows).await?;
            }
        }
        for t in PartitionedTable::REQUEST_LOG {
            let created = self.repo.ensure(lease, t, partitions_ahead(t)).await?;
            if created > 0 {
                tracing::info!(event = "partitions_created", table = t.name(), created);
            }
        }
        Ok(())
    }
}

/// Drops the partitions that ended before each table's retention; the DEFAULT partition is never
/// dropped (the partition function skips it).
pub struct RequestLogRetentionJob<P, C> {
    pub repo: P,
    pub clock: C,
    pub retention: RequestLogRetention,
}

impl<P: PartitionMaintenanceRepo, C: Clock> Job for RequestLogRetentionJob<P, C> {
    fn name(&self) -> JobName {
        RETENTION
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(Duration::from_secs(86_400))
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let now = self.clock.now();
        let r = self.retention;
        let plan = [
            (PartitionedTable::RequestLogs, r.details_days),
            (PartitionedTable::RequestLogBodies, r.bodies_days),
            (PartitionedTable::RequestRollups, r.rollup_days),
            (PartitionedTable::ToolCallRollups, r.rollup_days),
            (PartitionedTable::DeploymentHealthChecks, r.health_days),
        ];
        for (t, days) in plan {
            let dropped = self
                .repo
                .drop_before(lease, t, days_before(now, days)?)
                .await?;
            if dropped > 0 {
                tracing::info!(event = "partitions_dropped", table = t.name(), dropped);
            }
        }
        Ok(())
    }
}

/// Deletes the detail rows of organizations whose retention is shorter than the platform's, and
/// the bodies of teams with a shorter body retention, in batches.
pub struct RequestLogShortRetention<M, C> {
    pub repo: M,
    pub clock: C,
    pub retention: RequestLogRetention,
}

impl<M: RequestLogMaintenance, C: Clock> Job for RequestLogShortRetention<M, C> {
    fn name(&self) -> JobName {
        SHORT_RETENTION
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(Duration::from_secs(3_600))
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let now = self.clock.now();
        for (org, days) in self
            .repo
            .short_retention_orgs(self.retention.details_days)
            .await?
        {
            let cutoff = days_before(now, days)?;
            let mut total = 0u64;
            for _ in 0..MAX_BATCHES_PER_RUN {
                let n = self
                    .repo
                    .delete_org_details(lease, org, cutoff, DELETE_BATCH_ROWS)
                    .await?;
                total += n;
                if n < u64::from(DELETE_BATCH_ROWS) {
                    break;
                }
            }
            if total > 0 {
                tracing::info!(event = "request_log_org_retention", org = %org, deleted = total);
            }
        }
        for (team, days) in self.repo.team_body_retention().await? {
            let cutoff = days_before(now, days.min(self.retention.bodies_days))?;
            for _ in 0..MAX_BATCHES_PER_RUN {
                let n = self
                    .repo
                    .delete_team_bodies(lease, team, cutoff, DELETE_BATCH_ROWS)
                    .await?;
                if n < u64::from(DELETE_BATCH_ROWS) {
                    break;
                }
            }
        }
        Ok(())
    }
}

/// Runs the open erasure requests batch by batch; a crash leaves the request `running` and the
/// next run continues, because a batch removes the rows it matched from the match.
pub struct RequestLogErasure<M, G> {
    pub repo: M,
    pub ids: G,
}

impl<M: RequestLogMaintenance, G: IdGen> Job for RequestLogErasure<M, G> {
    fn name(&self) -> JobName {
        ERASURE
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(Duration::from_secs(60))
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        for work in self.repo.open_erasures().await? {
            let mut batches = 0u32;
            loop {
                let step = self
                    .repo
                    .erase_batch(lease, &work, DELETE_BATCH_ROWS)
                    .await?;
                if step.rows == 0 {
                    let audit = AuditEntry {
                        id: EventId::new(self.ids.ulid()),
                        actor_kind: AuditActorKind::System,
                        actor_id: format!("job:{ERASURE}"),
                    };
                    self.repo.finish_erasure(lease, &work, &audit).await?;
                    break;
                }
                batches += 1;
                if batches >= MAX_BATCHES_PER_RUN {
                    // The request stays `running`; the next run continues where this one stopped.
                    break;
                }
            }
        }
        Ok(())
    }
}
