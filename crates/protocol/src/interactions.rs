//! Gemini Interactions (`POST /v1beta/interactions`): one turn against a `model` or a hosted
//! `agent`, optionally continuing `previous_interaction_id` or running in the `background`.

use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

use crate::Extra;

/// Exactly one of `model` and `agent` is set; which one is the upstream's to enforce.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Request {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// A string, a content object, or an array of contents or turns.
    pub input: Box<RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<GenerationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_interaction_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_modalities: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Box<RawValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_config: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environment: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Request {
    /// Every field this type names (§7.4.3 rule 4).
    pub const KNOWN_FIELDS: &'static [&'static str] = &[
        "model",
        "agent",
        "input",
        "system_instruction",
        "tools",
        "generation_config",
        "stream",
        "store",
        "background",
        "previous_interaction_id",
        "response_modalities",
        "response_format",
        "response_mime_type",
        "agent_config",
        "environment",
    ];
}

/// `function` (with `name`, `description`, `parameters`) or a built-in tool such as
/// `google_search`, `code_execution`, `url_context`, `mcp_server`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Box<RawValue>>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// An interaction resource. `outputs` (content items) stays raw; it is rebuilt, not read, when a
/// bridge answers an interactions client.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Response {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outputs: Option<Box<RawValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_interaction_id: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Usage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_cached_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_reasoning_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_thought_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tool_use_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// What an interaction status means to the gateway. A literal outside the list is `Unknown`,
/// never read as a finished interaction: settlement waits for a status it recognises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InteractionStage {
    Active,
    RequiresAction,
    Completed,
    Failed,
    Cancelled,
    Unknown,
}

impl Response {
    pub fn stage(&self) -> InteractionStage {
        match self.status.as_str() {
            "in_progress" | "queued" => InteractionStage::Active,
            "requires_action" => InteractionStage::RequiresAction,
            "completed" | "incomplete" => InteractionStage::Completed,
            "failed" => InteractionStage::Failed,
            "cancelled" | "canceled" => InteractionStage::Cancelled,
            _ => InteractionStage::Unknown,
        }
    }
}

/// The create request under its design name (§8.18.3).
pub type CreateRequest = Request;

/// The interaction resource under its design name (§8.18.3).
pub type Interaction = Response;

/// A streamed interaction event, named by `event_type` (`interaction.created`,
/// `interaction.status_update`, `step.start`, `step.delta`, `step.stop`,
/// `interaction.completed`, `error`). Names added later pass through unchanged.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamEvent {
    #[serde(rename = "event_type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interaction_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(flatten)]
    pub extra: Extra,
}
