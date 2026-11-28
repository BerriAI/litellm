//! The record of one routing decision (§8.24.1), stored on the usage event.

use serde::{Deserialize, Serialize};

use super::profile::RouterKind;
use crate::ids::{DeploymentId, ModelGroupId};
use crate::money::Money;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cause {
    PromptCacheCost,
    HeuristicScorer,
    HeuristicV2,
    ReasoningOverride,
    LlmClassifier,
    CapabilityClassifier,
    JevClassifier,
    LlmV2Classifier,
    LlmV2Fallback,
    HeuristicFirstShortCircuit,
    HybridShortCircuit,
    ClassifierFallback,
    CapabilityClassifierFallback,
    DefaultModelFallback,
    LiteralKeywordMatch,
    SemanticKeywordMatch,
    PlanMode,
    Housekeeping,
    ModalityEscalation,
    ModalityPinOverride,
    HealthFailover,
    HealthDefaultFallback,
    SessionAffinityPin,
    SessionAffinityEscalation,
    UserTurnContinuation,
    DefaultFallback,
    Keyword,
    QualityTier,
    Bandit,
    SemanticMatch,
    SemanticNoMatch,
    SemanticError,
    EmbeddingsPending,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub router_group_id: ModelGroupId,
    pub router_type: RouterKind,
    pub profile_version: u64,
    pub cause: Cause,
    pub tier: Option<String>,
    pub classifier_model: Option<String>,
    pub classifier_cost: Option<Money>,
    pub savings_baseline_model: Option<String>,
    pub savings_baseline_deployment_id: Option<DeploymentId>,
}

/// Why a router's classifier did not decide (§8.24.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassifierFailureReason {
    Timeout,
    ClassifierError,
}
