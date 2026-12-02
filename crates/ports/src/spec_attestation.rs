//! Attestations of appended provider specs (design §7.4.6, plan P5 Task 12 b): a platform admin
//! vouches for the exact content hash of one spec, with the evidence for its contract.

use std::collections::BTreeSet;
use std::future::Future;

use litellm_domain::ids::{DeploymentId, UserId};

use crate::jobs::{LeaderEpoch, LeaderLease};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AttestationError {
    #[error("an attestation needs contract evidence: a non-empty list of objects")]
    EvidenceMissing,
    #[error("the attesting user does not exist")]
    UnknownUser,
    #[error("leader epoch {mine} is stale, the current epoch is {current}")]
    Fenced {
        mine: LeaderEpoch,
        current: LeaderEpoch,
    },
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

    /// Fenced by `lease`: flags the attestation as breached by `deployment`'s overage; returns
    /// whether an attestation that was not flagged yet was flagged.
    fn flag_breach(
        &self,
        lease: &LeaderLease,
        spec_id: &str,
        spec_hash: &[u8; 32],
        deployment: DeploymentId,
    ) -> impl Future<Output = Result<bool, AttestationError>> + Send;
}

/// Disables the deployments whose provider spec is gone (§7.4.6): they are never routed to
/// another provider.
pub trait SpecDependents: Send + Sync {
    /// Fenced by `lease`: sets every listed deployment that is still live and enabled to disabled,
    /// bumps the configuration revision of its scope and audits it in the same transaction.
    /// Returns the deployments that changed.
    fn disable(
        &self,
        lease: &LeaderLease,
        deployments: &[DeploymentId],
    ) -> impl Future<Output = Result<Vec<DeploymentId>, AttestationError>> + Send;
}

/// How a provider spec declares its trust (§7.4.3): `Builtin` ships with the gateway,
/// `Unverified` is an appended spec nobody vouched for, `Attested` asks for an attestation of
/// its exact hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecTrust {
    Builtin,
    Unverified,
    Attested,
}

impl SpecTrust {
    pub fn name(&self) -> &'static str {
        match self {
            SpecTrust::Builtin => "builtin",
            SpecTrust::Unverified => "unverified",
            SpecTrust::Attested => "attested",
        }
    }
}

/// A provider spec being served: its id, the hash of its canonical text and the trust it declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecInfo {
    pub id: String,
    pub hash: [u8; 32],
    pub trust: SpecTrust,
}

/// The specs in force now: what an attestation must name the hash of.
pub trait ActiveSpecs: Send + Sync {
    fn active(&self) -> impl Future<Output = Result<Vec<SpecInfo>, AttestationError>> + Send;
}

/// Every attestation by `(spec_id, spec_hash)`; the value is whether a contract overage flagged it
/// for review (a flagged attestation no longer counts).
pub trait AttestationStates: Send + Sync {
    fn states(
        &self,
    ) -> impl Future<
        Output = Result<std::collections::BTreeMap<(String, [u8; 32]), bool>, AttestationError>,
    > + Send;
}

/// A served spec that carries an attestation: its id and content hash.
pub type AttestedSpec = (String, [u8; 32]);

/// What the appended specs being served answer, read at each run of the spec review.
pub trait ServedSpecs: Send + Sync {
    /// The attested spec served under `name`, an id or an alias.
    fn attested(&self, name: &str) -> Option<AttestedSpec>;

    /// Whether `provider` still has its spec: false only for a name that an appended spec served
    /// when the adapters were built and that no loaded spec carries now.
    fn serves(&self, provider: &str) -> bool;
}
