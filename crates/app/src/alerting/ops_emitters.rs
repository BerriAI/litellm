//! The write points of the operational alert types (design §8.22.3 ops group, plan Task 65b,
//! D26): a sweeper that replays the cursor states that need an operator, and a watch over the job
//! ledger for a job that keeps failing. Both read the truth in PostgreSQL every pass, so an alert
//! whose write was lost is written again by the next pass.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::alerting::AlertType;
use litellm_ports::alerting::{FailedJobs, OpsAlert, OpsAlertWriter, ProblemCursors, ProblemState};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use serde_json::json;

use super::detectors::emit;
use crate::jobs::{Job, Schedule};

pub const STATE_SWEEP_JOB: JobName = JobName("alert_state_sweeper");
pub const JOB_FAILURE_JOB: JobName = JobName("alert_job_failures");

/// Consecutive failed runs after which a job raises `job_failed`.
pub const JOB_FAILED_AFTER: u32 = 3;

const STATE_SWEEP_EVERY: Duration = Duration::from_secs(3600);
const JOB_FAILURE_EVERY: Duration = Duration::from_secs(60);

/// Ops alert types whose writer lives in a later phase, with the phase that owns it. Every other
/// ops type has a write point in this crate set (see [`WRITTEN_HERE`]).
pub const EXTERNAL_WRITERS: &[(AlertType, &str)] = &[(AlertType::RequestLogWriteFailing, "P10")];

/// Ops alert types and the code that writes each of them.
pub const WRITTEN_HERE: &[(AlertType, &str)] = &[
    (
        AlertType::IntegrationMisconfigured,
        "integrations::delivery and StateAlertSweeper",
    ),
    (
        AlertType::IntegrationStalled,
        "integrations::retention and StateAlertSweeper",
    ),
    (
        AlertType::GuardrailUnavailable,
        "guardrails::runner breaker open",
    ),
    (AlertType::JobFailed, "JobFailureWatch"),
    (
        AlertType::BreakGlassUsed,
        "alert router mapping of master_key.break_glass",
    ),
    (
        AlertType::UncertainBacklog,
        "alert router mapping of the P2 outbox row",
    ),
    (
        AlertType::FailedTrackingSpend,
        "alert router mapping and the spend detectors",
    ),
    (
        AlertType::LicenseExpiring,
        "alert router mapping of the P6 outbox rows",
    ),
    (
        AlertType::LicenseGrace,
        "alert router mapping of the P6 outbox rows",
    ),
    (
        AlertType::LicenseOverLimit,
        "alert router mapping of the P6 outbox rows",
    ),
    (
        AlertType::LicenseLapsed,
        "alert router mapping of the P6 outbox rows",
    ),
    (
        AlertType::LicenseClockRollback,
        "alert router mapping of the P6 outbox rows",
    ),
    (
        AlertType::LicenseFeatureBlocked,
        "alert router mapping of the P6 outbox rows",
    ),
    (
        AlertType::LicenseFeatureSkipped,
        "alert router mapping of the P6 outbox rows",
    ),
    (
        AlertType::LicenseUsageDrift,
        "alert router mapping of the P6 outbox rows",
    ),
    (
        AlertType::ScimChangeGuardTripped,
        "alert router mapping of the P6 outbox rows",
    ),
    (
        AlertType::KekRotationBlocked,
        "secrets::kek rotation refusal",
    ),
    (
        AlertType::OpsAlertChannelDown,
        "alerting::channels breaker open",
    ),
    (
        AlertType::AppendedSpecAttestationBreached,
        "server providers::reload_once, once per breach of a running appended spec",
    ),
];

/// Replays, every hour, the integrations whose cursor is `misconfigured` or `stalled`. The first
/// alert of such a state is written where the state is entered; this pass repeats it from the
/// stored state, so a write that was lost is not lost for good.
pub struct StateAlertSweeper {
    cursors: Arc<dyn ProblemCursors>,
    ops: Arc<dyn OpsAlertWriter>,
}

impl StateAlertSweeper {
    pub fn new(
        cursors: Arc<dyn ProblemCursors>,
        ops: Arc<dyn OpsAlertWriter>,
    ) -> StateAlertSweeper {
        StateAlertSweeper { cursors, ops }
    }

    /// One pass; returns how many alerts it wrote.
    pub async fn sweep(&self) -> usize {
        let problems = match self.cursors.problem_cursors().await {
            Ok(problems) => problems,
            Err(error) => {
                tracing::warn!(%error, "problem cursors could not be read");
                return 0;
            }
        };
        let count = problems.len();
        for problem in problems {
            let alert_type = match problem.state {
                ProblemState::Misconfigured => AlertType::IntegrationMisconfigured,
                ProblemState::Stalled => AlertType::IntegrationStalled,
            };
            emit(
                self.ops.as_ref(),
                OpsAlert {
                    alert_type,
                    level: alert_type.default_level(),
                    org: problem.org,
                    summary: format!(
                        "integration {} ({}) is {}",
                        problem.integration,
                        problem.kind,
                        problem.state.name()
                    ),
                    detail: json!({
                        "integration_id": problem.integration.to_string(),
                        "kind": problem.kind,
                        "state": problem.state.name(),
                    }),
                },
            )
            .await;
        }
        count
    }
}

impl Job for StateAlertSweeper {
    fn name(&self) -> JobName {
        STATE_SWEEP_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(STATE_SWEEP_EVERY)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.sweep().await;
        Ok(())
    }
}

/// Raises `job_failed` for every job whose last [`JOB_FAILED_AFTER`] runs all failed. The job's
/// error text is never part of the alert: it can carry what the failing code was handling.
pub struct JobFailureWatch {
    jobs: Arc<dyn FailedJobs>,
    ops: Arc<dyn OpsAlertWriter>,
}

impl JobFailureWatch {
    pub fn new(jobs: Arc<dyn FailedJobs>, ops: Arc<dyn OpsAlertWriter>) -> JobFailureWatch {
        JobFailureWatch { jobs, ops }
    }

    /// One pass; returns how many jobs are failing.
    pub async fn check(&self) -> usize {
        let failing = match self.jobs.failed_jobs(JOB_FAILED_AFTER).await {
            Ok(failing) => failing,
            Err(error) => {
                tracing::warn!(%error, "failed jobs could not be read");
                return 0;
            }
        };
        let count = failing.len();
        for job in failing {
            emit(
                self.ops.as_ref(),
                OpsAlert {
                    alert_type: AlertType::JobFailed,
                    level: AlertType::JobFailed.default_level(),
                    org: None,
                    summary: format!("job {} keeps failing", job.name),
                    detail: json!({ "job": job.name, "consecutive_failures": job.failures }),
                },
            )
            .await;
        }
        count
    }
}

impl Job for JobFailureWatch {
    fn name(&self) -> JobName {
        JOB_FAILURE_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(JOB_FAILURE_EVERY)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.check().await;
        Ok(())
    }
}
