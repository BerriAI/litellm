use serde_json::{Value, json};

/// What one pipeline step ended with, as a refusal's `step_results` shows it.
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

/// A guardrail pipeline stopped the request. It holds names and fixed result words only, never
/// matched text or a vendor response.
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
