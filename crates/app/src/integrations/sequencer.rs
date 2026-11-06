//! The outbox sequencer (design §8.16 `outbox_sequencer`): the single leader-elected writer that
//! moves `event_outbox` rows into the ordered `event_log`, batch by batch, each batch fenced by
//! the lease it runs under.

use std::sync::Arc;
use std::time::Duration;

use litellm_ports::integration::{EventLogError, EventLogRepo};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::telemetry::ServiceMetrics;
use tokio::time::Instant;

use crate::jobs::{Job, RunFailure, Schedule};

const OUTBOX_SEQUENCER: JobName = JobName("outbox_sequencer");

/// Outbox rows moved per sequencing transaction.
pub const BATCH_LIMIT: u32 = 5000;

/// Wait after a batch that found the outbox empty.
pub const EMPTY_POLL: Duration = Duration::from_millis(100);

/// Period of the outbox depth report.
pub const DEPTH_REPORT_PERIOD: Duration = Duration::from_secs(10);

impl From<EventLogError> for RunFailure {
    fn from(error: EventLogError) -> Self {
        match error {
            EventLogError::Job(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::failed(other),
        }
    }
}

/// Sequences the outbox while this instance leads `outbox_sequencer` (leader-elected, admin only).
/// A run keeps sequencing until it is cancelled or fails; the scheduler restarts it.
pub struct OutboxSequencer<R> {
    repo: R,
    metrics: Arc<dyn ServiceMetrics>,
    depth_period: Duration,
}

impl<R: EventLogRepo> OutboxSequencer<R> {
    pub fn new(repo: R, metrics: Arc<dyn ServiceMetrics>) -> Self {
        Self {
            repo,
            metrics,
            depth_period: DEPTH_REPORT_PERIOD,
        }
    }

    /// Reports the outbox depth every `period` instead of [`DEPTH_REPORT_PERIOD`].
    pub fn with_depth_period(mut self, period: Duration) -> Self {
        self.depth_period = period;
        self
    }

    async fn report_depth(&self) {
        match self.repo.outbox_depth().await {
            Ok(depth) => self.metrics.outbox_depth(depth),
            Err(error) => tracing::warn!(event = "outbox_depth_unavailable", %error),
        }
    }
}

impl<R: EventLogRepo> Job for OutboxSequencer<R> {
    fn name(&self) -> JobName {
        OUTBOX_SEQUENCER
    }

    fn schedule(&self) -> Schedule {
        Schedule::Continuous
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let mut depth_due = Instant::now();
        loop {
            if Instant::now() >= depth_due {
                self.report_depth().await;
                depth_due = Instant::now() + self.depth_period;
            }
            let batch = self
                .repo
                .sequence_batch(lease, BATCH_LIMIT)
                .await
                .map_err(|error| {
                    RunFailure::from(error).into_job_error("outbox_sequencer_failed")
                })?;
            if batch.moved + batch.deduplicated == 0 {
                tokio::time::sleep(EMPTY_POLL).await;
            }
        }
    }
}
