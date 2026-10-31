//! Operation roles, charge policy and usage origin (§8.18.1, §8.7.1, §6.4).

use serde::{Deserialize, Serialize};

/// Distinguishes the primary call (slot 0) from attached operations of the
/// same request; assigned deterministically when the plan is frozen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Slot(pub u16);

impl Slot {
    pub const PRIMARY: Slot = Slot(0);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationRole {
    Primary,
    Attached(AttachedRole),
    /// Storage-duration metering (§8.18.7.5).
    StorageAccrual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachedRole {
    GuardrailPre,
    GuardrailDuring,
    GuardrailPost,
    GuardrailLogging,
    RouterClassifier,
    RouterEmbedding,
    CacheEmbedding,
    ToolFilterEmbedding,
    Compaction,
    RagEmbedding,
    RagRerank,
    RagVectorSearch,
}

/// `MeteredOnly` records the usage event and amount but never touches budget
/// accounts or billed spend (§8.7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChargePolicy {
    Billable,
    MeteredOnly,
}

impl ChargePolicy {
    pub fn counts_toward_budget(&self) -> bool {
        matches!(self, Self::Billable)
    }
}

/// Business origin of a usage event (§6.4, §8.24.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageOrigin {
    User,
    RouterClassifier,
    RouterEmbedding,
    Compaction,
    ShadowEval,
    Judge,
    Harness,
    RagSubcall,
    Estimator,
    Probe,
    System,
}

impl UsageOrigin {
    /// Only user-originated usage counts toward the `requests` metric (§6.4).
    pub fn counts_as_request(&self) -> bool {
        matches!(self, Self::User)
    }
}

/// Whose upstream credential served the call (§8.4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CredentialSource {
    Deployment,
    Request,
}
