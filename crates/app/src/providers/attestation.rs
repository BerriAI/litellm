//! The review that follows a contract overage (design §7.4.6, plan P5 Task 12 b). The overage
//! itself is settled and paused by billing (R8): the deployment's hard-budget admission stays
//! paused until an admin clears it. Here the attestation of the spec that deployment runs on is
//! flagged too, so the spec is served as unverified until it is attested again.

use std::collections::BTreeSet;

use litellm_domain::ids::DeploymentId;
use litellm_ports::config::DeploymentRow;
use litellm_ports::spec_attestation::{AttestationError, SpecAttestationRepo};

/// A served spec that carries an attestation: its id and content hash.
pub type AttestedSpec = (String, [u8; 32]);

/// Flags the attestation of every attested spec that a paused deployment runs on; returns the
/// spec ids newly flagged. `attested` resolves a deployment's provider name (an id or an alias)
/// to the attested spec served under it.
pub async fn flag_breached_attestations<R: SpecAttestationRepo>(
    repo: &R,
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
        if repo.flag_breach(&spec_id, &hash, row.id).await? {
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
