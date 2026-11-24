//! The conversation of a check in the shape the chat-style vendors take it: a list of
//! `{role, content}` messages.

use litellm_domain::guardrails::input::{Direction, GuardrailInput, Role};
use serde_json::{Value, json};

fn role_name(role: Role, other: &'static str) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
        Role::Other => other,
    }
}

/// The messages the scan scope left in the call, empty ones dropped. A call without structured
/// messages (the view builds none for embeddings) sends each text as one message of the
/// sender's own role, so no text goes unseen. `other` names a role the vendor has no word for.
pub(crate) fn messages(input: &GuardrailInput, other: &'static str) -> Vec<Value> {
    match input.structured_messages.as_deref() {
        Some(structured) if structured.iter().any(|m| !m.text.is_empty()) => structured
            .iter()
            .filter(|m| !m.text.is_empty())
            .map(|m| json!({ "role": role_name(m.role, other), "content": m.text }))
            .collect(),
        _ => {
            let role = match input.direction {
                Direction::Request => "user",
                Direction::Response => "assistant",
            };
            input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .map(|t| json!({ "role": role, "content": t.text }))
                .collect()
        }
    }
}
