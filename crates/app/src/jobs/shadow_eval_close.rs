//! The close of the shadow evaluation legs that ended (design §8.24.7, §8.16): once a minute the
//! leader stamps `stopped_at` on every leg past its end or without budget left, which releases its
//! target and direction for a new leg. The staged replay bodies need no cleanup: each expires on
//! its own after at most 10 minutes.

use std::time::Duration;

use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::shadow_evals::{ShadowEvalRunRepo, ShadowEvalStoreError};

use super::{Job, RunFailure, Schedule};

const SHADOW_EVAL_CLOSE: JobName = JobName("shadow_eval_close");
const EVENT: &str = "shadow_eval_close_failed";
const CLOSE_PERIOD: Duration = Duration::from_secs(60);

/// Closes the legs that ended (leader-elected, admin only).
#[derive(Debug, Clone)]
pub struct ShadowEvalCloseJob<R> {
    pub repo: R,
}

impl<R: ShadowEvalRunRepo> Job for ShadowEvalCloseJob<R> {
    fn name(&self) -> JobName {
        SHADOW_EVAL_CLOSE
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(CLOSE_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        match self.repo.close_due(lease).await {
            Ok(closed) => {
                for leg in &closed {
                    tracing::info!(event = "shadow_eval_leg_closed", leg = %leg);
                }
                Ok(())
            }
            Err(ShadowEvalStoreError::Fenced { mine, current }) => {
                Err(JobError::Fenced { mine, current })
            }
            Err(error) => Err(RunFailure::failed(error.to_string()).into_job_error(EVENT)),
        }
    }
}
