//! Hourly cleanup of stored Responses (design §8.15, §8.16): removes the resources that were
//! deleted or expired, then the items no live resource references any more, then the events a
//! terminal resource left behind. It never touches the ledger and never releases an uncertain
//! reservation. A response it removed stays removed even if a settlement arrives late: the
//! operation that saved it carries `response_saved`, so the late write is skipped (§8.15).

use std::future::Future;
use std::time::Duration;

use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::responses::{ResponseRepo, ResponseStoreError};

use crate::jobs::{Job, RunFailure, Schedule};

const RESPONSES_CLEANUP: JobName = JobName("responses_cleanup");
const RESPONSES_CLEANUP_PERIOD: Duration = Duration::from_secs(3600);

/// Rows removed per transaction.
pub const DEFAULT_CLEANUP_BATCH: usize = 500;

/// How long an item survives without a reference (§8.15: 24 hours), so that an item a request
/// has just stored cannot be removed before its resource commits.
pub const DEFAULT_ITEM_GRACE: Duration = Duration::from_secs(24 * 3600);

/// The cleanup job (leader-elected, admin only).
#[derive(Debug, Clone)]
pub struct ResponsesCleanup<R, C> {
    pub repo: R,
    pub clock: C,
    pub batch: usize,
    pub item_grace: Duration,
}

impl From<ResponseStoreError> for RunFailure {
    fn from(error: ResponseStoreError) -> Self {
        match error {
            ResponseStoreError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::failed(other),
        }
    }
}

/// Repeats `sweep` until a batch comes back short; the total removed.
async fn drain<F, Fut>(batch: usize, mut sweep: F) -> Result<usize, ResponseStoreError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<usize, ResponseStoreError>>,
{
    let mut total = 0_usize;
    loop {
        let removed = sweep().await?;
        total = total.saturating_add(removed);
        if removed < batch || removed == 0 {
            return Ok(total);
        }
    }
}

impl<R: ResponseRepo, C: Clock> ResponsesCleanup<R, C> {
    async fn sweep(
        &self,
        lease: &LeaderLease,
    ) -> Result<(usize, usize, usize), ResponseStoreError> {
        let now = self.clock.now();
        let batch = self.batch;
        let responses = drain(batch, || self.repo.sweep_expired(lease, batch, now)).await?;
        let items = drain(batch, || {
            self.repo.sweep_items(lease, batch, self.item_grace, now)
        })
        .await?;
        let events = drain(batch, || self.repo.delete_terminal_events(lease, batch)).await?;
        Ok((responses, items, events))
    }
}

impl<R: ResponseRepo, C: Clock> Job for ResponsesCleanup<R, C> {
    fn name(&self) -> JobName {
        RESPONSES_CLEANUP
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(RESPONSES_CLEANUP_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let (responses, items, events) = self
            .sweep(lease)
            .await
            .map_err(|e| RunFailure::from(e).into_job_error("responses_cleanup_failed"))?;
        if responses + items + events > 0 {
            tracing::info!(event = "responses_cleanup", responses, items, events);
        }
        Ok(())
    }
}
