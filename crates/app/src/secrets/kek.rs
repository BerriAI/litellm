//! KEK rotation (design §8.13, plan D16): the gate on live instance heartbeats, the fenced
//! batch rewrap of every wrapped data key, and the startup check of loaded KEKs.
//!
//! Rewrapping changes only `wrapped_dek` and `kek_id`, never the ciphertext or the version, so
//! a `SealedRecord` in an instance's snapshot keeps opening with the old KEK, which every
//! instance must hold until the rotation completes (the startup check guarantees it).

use std::collections::BTreeSet;
use std::time::Duration;

use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::ops::{InstanceRegistry, RegistryError};
use litellm_ports::secrets::{
    ActivateOutcome, DekRepoError, Envelope, EnvelopeError, FinishOutcome, KekId, KekState,
    KekStore, KekStoreError, RewrapPhase, WrappedDekRepo,
};

use crate::jobs::{Job, Schedule};

const REWRAP_JOB: JobName = JobName("kek_rewrap");
const REWRAP_PERIOD: Duration = Duration::from_secs(30);

/// Why this instance must not start with its loaded KEKs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KekReadinessError {
    #[error("active kek `{}` is not loaded", .0.0)]
    ActiveNotLoaded(KekId),
    #[error("keks in use are not loaded: {}", kek_list(.0))]
    InUseNotLoaded(BTreeSet<KekId>),
}

fn kek_list(ids: &BTreeSet<KekId>) -> String {
    ids.iter()
        .map(|id| id.0.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Startup check: the active KEK and every KEK still wrapping a stored data key are loaded.
pub fn check_loaded(
    loaded: &BTreeSet<KekId>,
    state: &KekState,
    in_use: &BTreeSet<KekId>,
) -> Result<(), KekReadinessError> {
    if !loaded.contains(&state.active) {
        return Err(KekReadinessError::ActiveNotLoaded(state.active.clone()));
    }
    let missing: BTreeSet<KekId> = in_use.difference(loaded).cloned().collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(KekReadinessError::InUseNotLoaded(missing))
    }
}

/// Activates a requested KEK once every live instance holds it, then rewraps every data key
/// under it in batches of `batch` and closes the rotation (leader-elected, admin only).
#[derive(Debug, Clone)]
pub struct KekRewrapJob<S, D, R, E> {
    pub store: S,
    pub deks: D,
    pub registry: R,
    pub envelope: E,
    /// Heartbeat TTL: instances seen within it count for the gate, ready or not.
    pub ttl: Duration,
    pub batch: u32,
}

impl<S: KekStore, D: WrappedDekRepo, R: InstanceRegistry, E: Envelope> KekRewrapJob<S, D, R, E> {
    async fn rotate(&self, lease: &LeaderLease) -> Result<(), RewrapFailure> {
        let mut state = self.store.state().await?;
        match state.phase {
            RewrapPhase::Idle => return Ok(()),
            RewrapPhase::WaitingForInstances => {
                let Some(target) = state.target.clone() else {
                    return Err(RewrapFailure::Failed(
                        "waiting_for_instances without a target kek".to_owned(),
                    ));
                };
                if !self.gate_open(&target).await? {
                    return Ok(());
                }
                match self.store.activate(lease, &target, self.ttl).await? {
                    ActivateOutcome::Activated(activated) => state = activated,
                    // An instance without the target registered after the gate was read.
                    ActivateOutcome::InstancesMissing => {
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

    /// Whether every live instance holds `target`; logs the ones that do not.
    async fn gate_open(&self, target: &KekId) -> Result<bool, RewrapFailure> {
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
        Ok(false)
    }

    async fn rewrap_all(&self, lease: &LeaderLease, active: &KekId) -> Result<(), RewrapFailure> {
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
                    .map_err(|e| RewrapFailure::envelope(row.kek_id.clone(), e))?;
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
        match self.rotate(lease).await {
            Ok(()) => Ok(()),
            // A deposed leader gives its lease up; that is not a rewrap failure.
            Err(RewrapFailure::Fenced(fenced)) => Err(fenced),
            Err(RewrapFailure::Failed(reason)) => {
                tracing::error!(event = "kek_rewrap_failed", %reason);
                Err(JobError::Job(format!("kek_rewrap_failed: {reason}")))
            }
        }
    }
}

enum RewrapFailure {
    Fenced(JobError),
    Failed(String),
}

impl RewrapFailure {
    /// An envelope failure on a row wrapped by `from`; carries only the KEK id.
    fn envelope(from: KekId, error: EnvelopeError) -> RewrapFailure {
        RewrapFailure::Failed(format!("rewrap from kek `{}`: {error}", from.0))
    }
}

impl From<KekStoreError> for RewrapFailure {
    fn from(error: KekStoreError) -> Self {
        match error {
            KekStoreError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::Failed(other.to_string()),
        }
    }
}

impl From<DekRepoError> for RewrapFailure {
    fn from(error: DekRepoError) -> Self {
        match error {
            DekRepoError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::Failed(other.to_string()),
        }
    }
}

impl From<RegistryError> for RewrapFailure {
    fn from(error: RegistryError) -> Self {
        Self::Failed(error.to_string())
    }
}
