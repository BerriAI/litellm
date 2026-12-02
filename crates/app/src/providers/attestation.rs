//! The review that follows a contract overage (design §7.4.6, plan P5 Task 12 b). The overage
//! itself is settled and paused by billing (R8): the deployment's hard-budget admission stays
//! paused until an admin clears it. Here the attestation of the spec that deployment runs on is
//! flagged too, so the spec is served as unverified until it is attested again. The same leader
//! job disables the deployments whose provider spec is gone.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::DeploymentId;
use litellm_ports::billing::BillingRepo;
use litellm_ports::config::DeploymentRow;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::spec_attestation::{AttestationError, SpecAttestationRepo, SpecDependents};

use crate::config::SnapshotHandle;
use crate::jobs::{Job, RunFailure, Schedule};

const SPEC_REVIEW: JobName = JobName("provider_spec_review");
const SPEC_REVIEW_PERIOD: Duration = Duration::from_secs(60);

/// A served spec that carries an attestation: its id and content hash.
pub type AttestedSpec = (String, [u8; 32]);

/// What the appended specs being served answer, read at each run.
pub trait ServedSpecs: Send + Sync {
    /// The attested spec served under `name`, an id or an alias.
    fn attested(&self, name: &str) -> Option<AttestedSpec>;

    /// Whether `provider` still has its spec: false only for a name that an appended spec served
    /// when the adapters were built and that no loaded spec carries now.
    fn serves(&self, provider: &str) -> bool;
}

/// Flags the attestation of every attested spec that a paused deployment runs on; returns the
/// spec ids newly flagged. `attested` resolves a deployment's provider name (an id or an alias)
/// to the attested spec served under it.
pub async fn flag_breached_attestations<R: SpecAttestationRepo>(
    repo: &R,
    lease: &LeaderLease,
    paused: &BTreeSet<DeploymentId>,
    deployments: &[DeploymentRow],
    attested: &dyn Fn(&str) -> Option<AttestedSpec>,
) -> Result<Vec<String>, AttestationError> {
    let mut flagged = Vec::new();
    let mut seen = BTreeSet::new();
    for row in deployments.iter().filter(|row| paused.contains(&row.id)) {
        let Some((spec_id, hash)) = attested(&row.provider) else {
            continue;
        };
        if !seen.insert((spec_id.clone(), hash)) {
            continue;
        }
        if repo.flag_breach(lease, &spec_id, &hash, row.id).await? {
            tracing::warn!(
                event = "spec_attestation_breach_flagged",
                spec_id,
                deployment = %row.id
            );
            flagged.push(spec_id);
        }
    }
    Ok(flagged)
}

/// The enabled deployments whose provider no spec serves (§7.4.6): they are never routed
/// elsewhere, so they are to be disabled.
pub fn deployments_without_spec(
    rows: &[DeploymentRow],
    served: &dyn Fn(&str) -> bool,
) -> Vec<DeploymentId> {
    rows.iter()
        .filter(|row| row.enabled && !served(&row.provider))
        .map(|row| row.id)
        .collect()
}

/// Every deployment of the snapshot, global and private.
fn snapshot_deployments(snapshot: &SnapshotHandle) -> Vec<DeploymentRow> {
    let snapshot = snapshot.load();
    snapshot
        .global
        .deployments
        .iter()
        .chain(
            snapshot
                .orgs
                .values()
                .flat_map(|org| org.deployments.iter()),
        )
        .cloned()
        .collect()
}

impl From<AttestationError> for RunFailure {
    fn from(error: AttestationError) -> Self {
        match error {
            AttestationError::Fenced { mine, current } => {
                RunFailure::Fenced(JobError::Fenced { mine, current })
            }
            other => RunFailure::failed(other),
        }
    }
}

/// Disables the deployments whose provider spec is gone and flags the attestations that a contract
/// overage breached (leader-elected, admin only; every write is fenced by the lease).
pub struct ProviderSpecReview<A, B> {
    pub attestations: A,
    pub billing: B,
    pub snapshot: SnapshotHandle,
    pub specs: Arc<dyn ServedSpecs>,
}

impl<A, B> ProviderSpecReview<A, B>
where
    A: SpecAttestationRepo + SpecDependents,
    B: BillingRepo,
{
    async fn review(&self, lease: &LeaderLease) -> Result<(), RunFailure> {
        let deployments = snapshot_deployments(&self.snapshot);
        let gone = deployments_without_spec(&deployments, &|provider| self.specs.serves(provider));
        let disabled = self.attestations.disable(lease, &gone).await?;
        for id in &disabled {
            tracing::warn!(event = "deployment_disabled_spec_unavailable", deployment = %id);
        }
        let paused = self
            .billing
            .contract_pauses()
            .await
            .map_err(RunFailure::failed)?;
        flag_breached_attestations(&self.attestations, lease, &paused, &deployments, &|name| {
            self.specs.attested(name)
        })
        .await?;
        Ok(())
    }
}

impl<A, B> Job for ProviderSpecReview<A, B>
where
    A: SpecAttestationRepo + SpecDependents,
    B: BillingRepo,
{
    fn name(&self) -> JobName {
        SPEC_REVIEW
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(SPEC_REVIEW_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        self.review(lease)
            .await
            .map_err(|failure| failure.into_job_error("provider_spec_review_failed"))
    }
}
