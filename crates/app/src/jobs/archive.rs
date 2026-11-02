//! Billing archive: final operations past the tombstone fence leave the main table (design
//! §8.7.1, §8.16; plan D23, R3).

use std::time::Duration;

use litellm_ports::billing::{BillingError, BillingRepo};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};

use super::{Job, RunFailure, Schedule};

const BILLING_ARCHIVE: JobName = JobName("billing_archive");
const BILLING_ARCHIVE_PERIOD: Duration = Duration::from_secs(86_400);

/// The tombstone fence age `max_lease_ttl × 2 + reconciliation_sla` at its defaults (§8.7.1).
pub const DEFAULT_ARCHIVE_AGE: Duration = Duration::from_secs(30 * 86_400);
/// Operations moved per transaction.
pub const DEFAULT_ARCHIVE_BATCH: u32 = 1000;

/// The tombstone fence age `max_lease_ttl × 2 + reconciliation_sla` (§8.7.1), the archive's
/// `older_than`; `None` when it overflows.
pub fn fence_age(max_lease_ttl: Duration, reconciliation_sla: Duration) -> Option<Duration> {
    max_lease_ttl
        .checked_mul(2)
        .and_then(|leases| leases.checked_add(reconciliation_sla))
}

/// Daily archive (leader-elected, admin only): moves final operations that ended more than
/// `older_than` ago and whose spend-event detail has expired into `billing_operations_archive`
/// with a tombstone, `batch` per transaction until a batch comes back short. `older_than` must
/// be at least `max_lease_ttl × 2 + reconciliation_sla`.
#[derive(Debug, Clone)]
pub struct BillingArchive<B> {
    pub repo: B,
    pub older_than: Duration,
    pub batch: u32,
}

impl From<BillingError> for RunFailure {
    fn from(error: BillingError) -> Self {
        match error {
            BillingError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::failed(other),
        }
    }
}

impl<B: BillingRepo> Job for BillingArchive<B> {
    fn name(&self) -> JobName {
        BILLING_ARCHIVE
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(BILLING_ARCHIVE_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let mut archived = 0_u64;
        loop {
            let moved = self
                .repo
                .archive_batch(lease, self.older_than, self.batch)
                .await
                .map_err(|e| RunFailure::from(e).into_job_error("billing_archive_failed"))?;
            archived = archived.saturating_add(moved);
            if moved < u64::from(self.batch) || moved == 0 {
                break;
            }
        }
        if archived > 0 {
            tracing::info!(event = "billing_archived", archived);
        }
        Ok(())
    }
}
