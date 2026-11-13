//! Price backfill job (design §8.4.2.3, §8.16 "补价重算"; D37): every ten minutes, usage that
//! settled `price_missing` is adjusted under the newest price-override version nobody finished.

use std::num::NonZeroU32;
use std::time::Duration;

use litellm_ports::billing::{PricingError, PricingRepo};
use litellm_ports::clock::IdGen;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};

use super::{Job, RunFailure, Schedule};
use crate::pricing::backfill::{BackfillConfig, BackfillError, run};

const PRICE_BACKFILL: JobName = JobName("price_backfill");
const PRICE_BACKFILL_PERIOD: Duration = Duration::from_secs(600);

impl From<PricingError> for RunFailure {
    fn from(error: PricingError) -> Self {
        match error {
            PricingError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::failed(other),
        }
    }
}

impl From<BackfillError> for RunFailure {
    fn from(error: BackfillError) -> Self {
        match error {
            BackfillError::Pricing(error) => error.into(),
            other => Self::failed(other),
        }
    }
}

/// Backfills `price_missing` usage within `retention` (leader-elected, admin only), `batch`
/// events per transaction.
#[derive(Debug, Clone)]
pub struct PriceBackfill<R, G> {
    pub repo: R,
    pub ids: G,
    pub retention: Duration,
    pub batch: NonZeroU32,
}

impl<R: PricingRepo, G: IdGen> Job for PriceBackfill<R, G> {
    fn name(&self) -> JobName {
        PRICE_BACKFILL
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(PRICE_BACKFILL_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let cfg = BackfillConfig {
            retention: self.retention,
            batch: self.batch,
        };
        match run(&self.repo, &self.ids, lease, cfg).await {
            Ok(Some(report)) if report.applied + report.failed + report.unresolved > 0 => {
                tracing::info!(
                    event = "price_backfill",
                    revision = report.revision,
                    applied = report.applied,
                    already_applied = report.already_applied,
                    unchanged = report.unchanged,
                    unresolved = report.unresolved,
                    failed = report.failed,
                    truncated = report.truncated
                );
                Ok(())
            }
            Ok(_) => Ok(()),
            Err(error) => Err(RunFailure::from(error).into_job_error("price_backfill_failed")),
        }
    }
}
