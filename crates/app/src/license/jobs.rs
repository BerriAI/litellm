//! License background jobs (design §8.16, §8.17.7, §8.17.9, §8.17.10; plan Task 14): the clock
//! tick, the state record with its alerts, and the daily usage reconciliation. Every rule lives in
//! `domain::license` and in the repo; the jobs only schedule, fence and report.

use std::time::Duration;

use jiff::civil::Time;
use litellm_domain::state::license::LicenseState;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::license::{LicenseAlert, LicenseRepo, RecordOutcome, StateRecord};

use super::LicenseHandle;
use crate::jobs::{Job, RunFailure, Schedule};

const CLOCK_TICK: JobName = JobName("license_clock_tick");
const CLOCK_TICK_PERIOD: Duration = Duration::from_secs(300);
const STATE_RECORD: JobName = JobName("license_state_record");
const STATE_RECORD_PERIOD: Duration = Duration::from_secs(60);
const USAGE_RECONCILE: JobName = JobName("license_usage_reconcile");
const USAGE_RECONCILE_AT: Time = Time::constant(0, 30, 0, 0);

/// Raises the license clock's high-water mark every 5 minutes (leader-elected, every role: a
/// data-plane instance evaluates with the same clock).
#[derive(Debug, Clone)]
pub struct LicenseClockTick<R> {
    pub repo: R,
}

impl<R: LicenseRepo> Job for LicenseClockTick<R> {
    fn name(&self) -> JobName {
        CLOCK_TICK
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(CLOCK_TICK_PERIOD)
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        self.repo
            .tick_clock(lease)
            .await
            .map(drop)
            .map_err(|e| RunFailure::from(e).into_job_error("license_clock_tick_failed"))
    }
}

/// Persists the state transition of the latest evaluation and its daily alert every minute
/// (leader-elected, every role). `from` is the recorded state read together with the
/// evaluation (E-T12-1), so a record that lost a race is `Stale` and writes nothing.
#[derive(Clone)]
pub struct LicenseStateRecord<R> {
    pub repo: R,
    pub handle: LicenseHandle,
}

fn daily_alert(from: LicenseState, to: LicenseState) -> Option<LicenseAlert> {
    match to {
        LicenseState::Expiring => Some(LicenseAlert::Expiring),
        LicenseState::Grace => Some(LicenseAlert::Grace),
        LicenseState::OverLimitGrace => Some(LicenseAlert::OverLimit),
        LicenseState::Lapsed if from != LicenseState::Lapsed => Some(LicenseAlert::Lapsed),
        LicenseState::Community
        | LicenseState::Pending
        | LicenseState::Valid
        | LicenseState::Lapsed => None,
    }
}

impl<R: LicenseRepo> Job for LicenseStateRecord<R> {
    fn name(&self) -> JobName {
        STATE_RECORD
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(STATE_RECORD_PERIOD)
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let published = self.handle.published();
        let evaluation = &published.evaluation;
        let from = published.recorded_state;
        let rec = StateRecord {
            from,
            to: evaluation.state,
            effective: evaluation.effective_license,
            t_eval: evaluation.t_eval,
            daily_alert: daily_alert(from, evaluation.state),
        };
        let outcome = self
            .repo
            .record_state(lease, &rec)
            .await
            .map_err(|e| RunFailure::from(e).into_job_error("license_state_record_failed"))?;
        match outcome {
            RecordOutcome::Written => tracing::info!(
                event = "license_state_recorded",
                from = rec.from.name(),
                to = rec.to.name()
            ),
            RecordOutcome::Unchanged => {}
            RecordOutcome::Stale => tracing::debug!(
                event = "license_state_record_stale",
                from = rec.from.name(),
                to = rec.to.name()
            ),
        }
        Ok(())
    }
}

/// Recounts the usage counters daily at 00:30 UTC (leader-elected, admin only), alerts on every
/// drift, then clears `over_limit_since` when no core counter is above the effective license's
/// limits any more (E-T12-1).
#[derive(Clone)]
pub struct LicenseUsageReconcile<R> {
    pub repo: R,
    pub handle: LicenseHandle,
}

impl<R: LicenseRepo> Job for LicenseUsageReconcile<R> {
    fn name(&self) -> JobName {
        USAGE_RECONCILE
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(USAGE_RECONCILE_AT)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let fail = |e| RunFailure::from(e).into_job_error("license_usage_reconcile_failed");
        let drifts = self.repo.reconcile_usage(lease).await.map_err(fail)?;
        if !drifts.is_empty() {
            tracing::warn!(event = "license_usage_reconciled", drifted = drifts.len());
        }
        let evaluation = self.handle.load();
        if evaluation.effective_license.is_none() {
            return Ok(());
        }
        if self
            .repo
            .clear_over_limit(lease, &evaluation.limits)
            .await
            .map_err(fail)?
        {
            tracing::info!(event = "license_over_limit_cleared");
        }
        Ok(())
    }
}
