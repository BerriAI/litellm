//! Attestations of appended provider specs (design §7.4.6, plan P5 Task 12 b): a platform admin
//! vouches for the exact content hash of one spec, with the evidence for its contract.

use std::collections::BTreeSet;
use std::future::Future;

use litellm_domain::ids::{DeploymentId, UserId};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AttestationError {
    #[error("an attestation needs contract evidence: a non-empty list of objects")]
    EvidenceMissing,
    #[error("the attesting user does not exist")]
    UnknownUser,
    #[error("database error: {0}")]
    Persistence(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewAttestation {
    pub spec_id: String,
    pub spec_hash: [u8; 32],
    pub attested_by: UserId,
    /// Upstream document links, check dates and quoted text; a non-empty array of objects.
    pub contract_evidence: serde_json::Value,
}

impl NewAttestation {
    pub fn has_evidence(&self) -> bool {
        self.contract_evidence
            .as_array()
            .is_some_and(|items| !items.is_empty() && items.iter().all(|item| item.is_object()))
    }
}

/// Attestations by spec hash. The writes record their audit row in the same transaction.
pub trait SpecAttestationRepo: Send + Sync {
    /// Stores the attestation of `spec_id` at `spec_hash` and clears a breach flag on it: a new
    /// attestation is the review of a breach.
    fn attest(
        &self,
        attestation: NewAttestation,
    ) -> impl Future<Output = Result<(), AttestationError>> + Send;

    /// Whether `spec_hash` of `spec_id` carries an attestation that is not flagged for review.
    fn is_attested(
        &self,
        spec_id: &str,
        spec_hash: &[u8; 32],
    ) -> impl Future<Output = Result<bool, AttestationError>> + Send;

    /// The unflagged attestations as `(spec_id, spec_hash)`: what a spec load asks about, as the
    /// loader's check is synchronous.
    fn attested_hashes(
        &self,
    ) -> impl Future<Output = Result<BTreeSet<(String, [u8; 32])>, AttestationError>> + Send;

    /// Flags the attestation as breached by `deployment`'s overage; returns whether an attestation
    /// that was not flagged yet was flagged.
    fn flag_breach(
        &self,
        spec_id: &str,
        spec_hash: &[u8; 32],
        deployment: DeploymentId,
    ) -> impl Future<Output = Result<bool, AttestationError>> + Send;
}
