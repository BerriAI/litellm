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
    /// Why the classifier gave no answer, when it did not (user ruling 2026-12-03: recorded here, no column).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classifier_failure: Option<ClassifierFailureReason>,
}

/// Why a router's classifier did not decide (§8.24.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassifierFailureReason {
    Timeout,
    ClassifierError,
    BreakerOpen,
    BudgetDenied,
    Cancelled,
}

persisted_names!(Cause, name, {
    PromptCacheCost => "prompt_cache_cost",
    HeuristicScorer => "heuristic_scorer",
    HeuristicV2 => "heuristic_v2",
    ReasoningOverride => "reasoning_override",
    LlmClassifier => "llm_classifier",
    CapabilityClassifier => "capability_classifier",
    JevClassifier => "jev_classifier",
    LlmV2Classifier => "llm_v2_classifier",
    LlmV2Fallback => "llm_v2_fallback",
    HeuristicFirstShortCircuit => "heuristic_first_short_circuit",
    HybridShortCircuit => "hybrid_short_circuit",
    ClassifierFallback => "classifier_fallback",
    CapabilityClassifierFallback => "capability_classifier_fallback",
    DefaultModelFallback => "default_model_fallback",
    LiteralKeywordMatch => "literal_keyword_match",
    SemanticKeywordMatch => "semantic_keyword_match",
    PlanMode => "plan_mode",
    Housekeeping => "housekeeping",
    ModalityEscalation => "modality_escalation",
    ModalityPinOverride => "modality_pin_override",
    HealthFailover => "health_failover",
    HealthDefaultFallback => "health_default_fallback",
    SessionAffinityPin => "session_affinity_pin",
    SessionAffinityEscalation => "session_affinity_escalation",
    UserTurnContinuation => "user_turn_continuation",
    DefaultFallback => "default_fallback",
    Keyword => "keyword",
    QualityTier => "quality_tier",
    Bandit => "bandit",
    SemanticMatch => "semantic_match",
    SemanticNoMatch => "semantic_no_match",
    SemanticError => "semantic_error",
    EmbeddingsPending => "embeddings_pending",
});
