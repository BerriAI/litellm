//! What a guardrail refusal carries to the protocol edge (§8.20.6). Nothing here holds matched
//! text or a vendor response: only names, labels and fixed result words.

use litellm_domain::guardrails::block::GuardrailBlocked;
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepResult {
    Allow,
    Modify,
    Flag,
    Block,
    Skipped,
    Failed,
}

impl StepResult {
    pub fn name(self) -> &'static str {
        match self {
            StepResult::Allow => "allow",
            StepResult::Modify => "modify",
            StepResult::Flag => "flag",
            StepResult::Block => "block",
            StepResult::Skipped => "skipped",
            StepResult::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineStepResult {
    pub step: String,
    pub result: StepResult,
}

/// A guardrail pipeline stopped the request (the P9 pipeline steps reuse this shape).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("content blocked by guardrail pipeline '{pipeline}'")]
pub struct PipelineBlocked {
    pub pipeline: String,
    pub policy: String,
    pub step_results: Vec<PipelineStepResult>,
}

impl PipelineBlocked {
    pub fn message(&self) -> String {
        format!("Content blocked by guardrail pipeline '{}'", self.pipeline)
    }

    pub fn context(&self) -> Value {
        let steps: Vec<Value> = self
            .step_results
            .iter()
            .map(|s| json!({"step": s.step, "result": s.result.name()}))
            .collect();
        json!({"policy": self.policy, "step_results": steps})
    }
}

/// The `guardrail` object of a block body.
pub fn guardrail_field(blocked: &GuardrailBlocked) -> Value {
    json!({
        "name": blocked.guardrail.name,
        "mode": blocked.guardrail.mode.name(),
        "id": blocked.guardrail.id.to_string(),
    })
}

/// The `details` object of an OpenAI-shaped block body.
pub fn details_field(blocked: &GuardrailBlocked) -> Value {
    let categories: Vec<&str> = blocked.categories.iter().map(|c| c.as_str()).collect();
    json!({"categories": categories})
}
