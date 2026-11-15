//! Operation roles, charge policy and usage origin (§8.18.1, §8.7.1, §6.4).

use serde::{Deserialize, Serialize};

use crate::UnknownVariant;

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
    PolicyTemplateAssist,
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

persisted_names!(AttachedRole, name, {
    GuardrailPre => "guardrail_pre",
    GuardrailDuring => "guardrail_during",
    GuardrailPost => "guardrail_post",
    GuardrailLogging => "guardrail_logging",
    RouterClassifier => "router_classifier",
    RouterEmbedding => "router_embedding",
    CacheEmbedding => "cache_embedding",
    ToolFilterEmbedding => "tool_filter_embedding",
    Compaction => "compaction",
    RagEmbedding => "rag_embedding",
    RagRerank => "rag_rerank",
    RagVectorSearch => "rag_vector_search",
});

persisted_names!(ChargePolicy, name, {
    Billable => "billable",
    MeteredOnly => "metered_only",
});

persisted_names!(UsageOrigin, name, {
    User => "user",
    RouterClassifier => "router_classifier",
    RouterEmbedding => "router_embedding",
    Compaction => "compaction",
    ShadowEval => "shadow_eval",
    Judge => "judge",
    Harness => "harness",
    RagSubcall => "rag_subcall",
    Estimator => "estimator",
    Probe => "probe",
    PolicyTemplateAssist => "policy_template_assist",
    System => "system",
});

persisted_names!(CredentialSource, name, {
    Deployment => "deployment",
    Request => "request",
});

impl OperationRole {
    /// The `role` column value; an attached role's kind is the separate `attached` column.
    pub fn name(&self) -> &'static str {
        match self {
            OperationRole::Primary => "primary",
            OperationRole::Attached(_) => "attached",
            OperationRole::StorageAccrual => "storage_accrual",
        }
    }

    /// The `attached` column value.
    pub fn attached(&self) -> Option<AttachedRole> {
        match self {
            OperationRole::Attached(role) => Some(*role),
            OperationRole::Primary | OperationRole::StorageAccrual => None,
        }
    }

    /// Rebuilds a role from its `role` and `attached` columns; an inconsistent pair is rejected.
    pub fn from_parts(role: &str, attached: Option<&str>) -> Result<OperationRole, UnknownVariant> {
        match (role, attached) {
            ("primary", None) => Ok(OperationRole::Primary),
            ("storage_accrual", None) => Ok(OperationRole::StorageAccrual),
            ("attached", Some(attached)) => attached.parse().map(OperationRole::Attached),
            _ => Err(UnknownVariant(role.to_owned())),
        }
    }
}
