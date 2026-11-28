//! What a guardrail refusal carries to the protocol edge (§8.20.6). Nothing here holds matched
//! text or a vendor response: only names, labels and fixed result words.

use litellm_domain::guardrails::block::GuardrailBlocked;
pub use litellm_domain::platform::policy::block::{
    PipelineBlocked, PipelineStepResult, StepResult,
};
use serde_json::{Value, json};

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
