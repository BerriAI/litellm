//! The daily event log retention job (design §8.19.3, §8.19.8, §8.16 `event_log` retention): it
//! drops event log partitions once every destination is past them or has been marked `stalled`
//! with the skipped range on record, deletes expired dedup entries, and deletes sealed payloads
//! whose own retention ran out.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::civil::Time;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::alerting::AlertType;
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{EventLogRetentionRepo, StalledDestination};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use serde_json::json;

use crate::jobs::{Job, RunFailure, Schedule};

const EVENT_LOG_RETENTION: JobName = JobName("event_log_retention");

const RUNS_AT: Time = Time::constant(3, 30, 0, 0);

/// Rows deleted per transaction of the dedup and payload cleanups.
pub const PURGE_BATCH: u32 = 5_000;

/// Batches one cleanup may run in one pass, so a huge backlog is worked off over several days
/// instead of holding the job for hours.
pub const MAX_PURGE_BATCHES: u32 = 200;

/// Runs daily at 03:30 UTC on the instance leading it (admin roles only).
pub struct EventLogRetention<R> {
    repo: R,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    retention: Duration,
}

impl<R: EventLogRetentionRepo> EventLogRetention<R> {
    /// `retention` is `[integrations] event_log_retention`.
    pub fn new(
        repo: R,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        retention: Duration,
    ) -> Self {
        Self {
            repo,
            ops,
            clock,
            retention,
        }
    }

    async fn enforce(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let cutoff = SignedDuration::try_from(self.retention)
            .map_err(RunFailure::failed)
            .and_then(|retention| {
                self.clock
                    .now()
                    .checked_sub(retention)
                    .map_err(RunFailure::failed)
            })
            .map_err(|e| e.into_job_error("event_log_retention_failed"))?;
        let outcome = self.repo.enforce(lease, cutoff).await?;
        if outcome.dropped_partitions > 0 || outcome.gaps > 0 {
            tracing::info!(
                event = "event_log_partitions_dropped",
                dropped = outcome.dropped_partitions,
                stalled = outcome.stalled,
                gaps = outcome.gaps
            );
        }
        Ok(())
    }

    /// Every destination that is `stalled` gets an alert on every run until an operator resumes
    /// it (the alert writer collapses repeats within an hour), so a lost alert is repeated.
    async fn remind_stalled(&self) -> Result<(), JobError> {
        for destination in self.repo.stalled().await? {
            self.alert(&destination).await;
        }
        Ok(())
    }

    async fn alert(&self, destination: &StalledDestination) {
        let alert = OpsAlert {
            alert_type: AlertType::IntegrationStalled,
            level: AlertType::IntegrationStalled.default_level(),
            org: destination.org,
            summary: format!(
                "integration {} ({}) is stalled: its cursor fell behind the event log retention",
                destination.integration_id, destination.kind
            ),
            detail: json!({
                "integration_id": destination.integration_id.to_string(),
                "kind": destination.kind,
            }),
        };
        if let Err(error) = self.ops.emit(&alert).await {
            tracing::warn!(integration = %destination.integration_id, %error, "stalled alert was not written");
        }
    }

    /// Runs `delete` until a batch comes back short or [`MAX_PURGE_BATCHES`] ran.
    async fn drain<'a, F>(&'a self, event: &'static str, delete: F) -> Result<(), JobError>
    where
        F: Fn(Timestamp) -> BoxFuture<'a, Result<u64, JobError>>,
    {
        let mut total = 0_u64;
        for _ in 0..MAX_PURGE_BATCHES {
            let deleted = delete(self.clock.now()).await?;
            total += deleted;
            if deleted < u64::from(PURGE_BATCH) {
                break;
            }
        }
        if total > 0 {
            tracing::info!(event, deleted = total);
        }
        Ok(())
    }
}

impl<R: EventLogRetentionRepo> Job for EventLogRetention<R> {
    fn name(&self) -> JobName {
        EVENT_LOG_RETENTION
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(RUNS_AT)
    }

    fn admin_only(&self) -> bool {
        true
    }

    /// Each cleanup runs although an earlier one failed, so one broken step (a partition with an
    /// unexpected name, say) does not let dedup entries and sealed payloads pile up. A deposed
    /// leader stops at once, otherwise the first failure is the run's result.
    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let results = [
            self.enforce(lease).await,
            self.remind_stalled().await,
            self.drain("event_dedup_purged", |now| {
                self.repo.purge_dedup(lease, now, PURGE_BATCH)
            })
            .await,
            self.drain("event_payloads_purged", |now| {
                self.repo.purge_payloads(lease, now, PURGE_BATCH)
            })
            .await,
        ];
        let mut first_failure = Ok(());
        for result in results {
            match result {
                Err(fenced @ JobError::Fenced { .. }) => return Err(fenced),
                Err(error) if first_failure.is_ok() => first_failure = Err(error),
                Ok(()) | Err(_) => {}
            }
        }
        first_failure
    }
}
