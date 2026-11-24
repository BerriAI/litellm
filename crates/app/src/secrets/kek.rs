//! KEK rotation (design §8.13, plan D16): the gate on live instance heartbeats and the fenced
//! batch rewrap of every wrapped data key. The check of loaded KEKs is part of instance
//! registration ([`litellm_ports::ops::InstanceRegistry::register`]).
//!
//! Rewrapping changes only `wrapped_dek` and `kek_id`, never the ciphertext or the version, so
//! a `SealedRecord` in an instance's snapshot keeps opening with the old KEK, which every
//! instance must hold until the rotation completes (guarded registration guarantees it).

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::alerting::AlertType;
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::ops::InstanceRegistry;
use litellm_ports::secrets::{
    ActivateOutcome, Envelope, EnvelopeError, FinishOutcome, KekId, KekStore, RewrapPhase,
    WrappedDekRepo,
};

use crate::jobs::{Job, RunFailure, Schedule};

const REWRAP_JOB: JobName = JobName("kek_rewrap");
const REWRAP_PERIOD: Duration = Duration::from_secs(30);

/// Activates a requested KEK once every live instance holds it, then rewraps every data key
/// under it in batches of `batch` and closes the rotation (leader-elected, admin only).
#[derive(Clone)]
pub struct KekRewrapJob<S, D, R, E> {
    pub store: S,
    pub deks: D,
    pub registry: R,
    pub envelope: E,
    /// Heartbeat TTL: instances seen within it count for the gate, ready or not.
    pub ttl: Duration,
    pub batch: u32,
    /// Told when the rotation cannot proceed because a live instance lacks the target KEK.
    pub blocked_alerts: Option<Arc<dyn OpsAlertWriter>>,
}

impl<S: KekStore, D: WrappedDekRepo, R: InstanceRegistry, E: Envelope> KekRewrapJob<S, D, R, E> {
    async fn rotate(&self, lease: &LeaderLease) -> Result<(), RunFailure> {
        let mut state = self.store.state().await?;
        match state.phase {
            RewrapPhase::Idle => return Ok(()),
            RewrapPhase::WaitingForInstances => {
                let Some(target) = state.target.clone() else {
                    return Err(RunFailure::failed(
                        "waiting_for_instances without a target kek",
                    ));
                };
                if !self.gate_open(&target).await? {
                    return Ok(());
                }
                match self.store.activate(lease, &target, self.ttl).await? {
                    ActivateOutcome::Activated(activated) => state = activated,
                    // An instance without the target registered after the gate was read.
                    ActivateOutcome::InstancesMissing => {
                        self.alert_blocked(&target, "an instance without the target appeared")
                            .await;
                        tracing::warn!(
                            event = "kek_rotation_waiting",
                            target = %target.0,
                            "a live instance without the target appeared before activation"
                        );
                        return Ok(());
                    }
                }
                tracing::info!(event = "kek_rotation_activated", active = %target.0);
            }
            RewrapPhase::Rewrapping => {}
        }
        self.rewrap_all(lease, &state.active).await
    }

    async fn alert_blocked(&self, target: &KekId, reason: &str) {
        let Some(alerts) = &self.blocked_alerts else {
            return;
        };
        let alert = OpsAlert {
            alert_type: AlertType::KekRotationBlocked,
            level: AlertType::KekRotationBlocked.default_level(),
            org: None,
            summary: format!("kek rotation to `{}` is blocked", target.0),
            detail: serde_json::json!({ "target": target.0, "reason": reason }),
        };
        if let Err(error) = alerts.emit(&alert).await {
            tracing::warn!(%error, "kek rotation blocked alert was not written");
        }
    }

    /// Whether every live instance holds `target`; logs the ones that do not.
    async fn gate_open(&self, target: &KekId) -> Result<bool, RunFailure> {
        let missing: Vec<String> = self
            .registry
            .live_instances(self.ttl)
            .await?
            .into_iter()
            .filter(|hb| !hb.kek_ids.contains(target))
            .map(|hb| hb.instance.to_string())
            .collect();
        if missing.is_empty() {
            return Ok(true);
        }
        tracing::warn!(
            event = "kek_rotation_waiting",
            target = %target.0,
            missing = %missing.join(",")
        );
        self.alert_blocked(target, "live instances do not hold the target")
            .await;
        Ok(false)
    }

    async fn rewrap_all(&self, lease: &LeaderLease, active: &KekId) -> Result<(), RunFailure> {
        loop {
            let batch = self.deks.next_batch(lease, active, self.batch).await?;
            if batch.is_empty() {
                match self.store.finish(lease).await? {
                    FinishOutcome::Completed => {
                        tracing::info!(event = "kek_rotation_complete", active = %active.0);
                    }
                    // Committed between the last batch and the finish lock; the next run
                    // rewraps it.
                    FinishOutcome::DeksRemaining => {
                        tracing::info!(event = "kek_rotation_rows_remaining", active = %active.0);
                    }
                }
                return Ok(());
            }
            for row in &batch {
                let rewrapped = self
                    .envelope
                    .rewrap(&row.kek_id, &row.wrapped_dek, active)
                    .map_err(|e| rewrap_failure(&row.kek_id, e))?;
                if !self.deks.replace(lease, row, active, &rewrapped).await? {
                    tracing::debug!(
                        event = "kek_rewrap_row_changed",
                        row = ?row.id,
                        "row changed since it was read; a later batch picks it up"
                    );
                }
            }
        }
    }
}

impl<S: KekStore, D: WrappedDekRepo, R: InstanceRegistry, E: Envelope> Job
    for KekRewrapJob<S, D, R, E>
{
    fn name(&self) -> JobName {
        REWRAP_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(REWRAP_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        self.rotate(lease)
            .await
            .map_err(|failure| failure.into_job_error("kek_rewrap_failed"))
    }
}

/// An envelope failure on a row wrapped by `from`; carries only the KEK id.
fn rewrap_failure(from: &KekId, error: EnvelopeError) -> RunFailure {
    RunFailure::failed(format!("rewrap from kek `{}`: {error}", from.0))
}
