//! What step 0 needs to know of the request's shape: the conversation as the text router sees it,
//! and where a tier's parameter overrides go in each endpoint's body. Only the four whitelisted
//! parameters of [`TierParams`] ever reach a body; connection fields are refused when a profile
//! is parsed and have no path here.

use litellm_domain::smart_routing::text::{Content, ContentPart, Message, Role};
use litellm_domain::smart_routing::tiers::TierParams;
use litellm_ports::provider::Protocol;
use serde_json::{Map, Value, json};

/// The conversation of a chat, Messages or Responses body. A Responses `input` that is a string is
/// one user message; items without a role (tool calls and results) carry no text.
pub fn messages_of(body: &Value) -> Vec<Message> {
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        return messages.iter().map(message_of).collect();
    }
    match body.get("input") {
        Some(Value::String(text)) => vec![Message {
            role: Role::User,
            content: Some(Content::Text(text.clone())),
        }],
        Some(Value::Array(items)) => items.iter().map(message_of).collect(),
        _ => Vec::new(),
    }
}

/// The smallest positive output limit the caller sent under any of its three names.
pub fn callers_output_cap(body: &Value) -> Option<u64> {
    ["max_tokens", "max_completion_tokens", "max_output_tokens"]
        .iter()
        .filter_map(|key| body.get(*key).and_then(Value::as_u64))
        .filter(|cap| *cap > 0)
        .min()
}

fn message_of(item: &Value) -> Message {
    let role = match item.get("role").and_then(Value::as_str) {
        Some("user") => Role::User,
        _ => Role::Other,
    };
    let content = match item.get("content") {
        Some(Value::String(text)) => Some(Content::Text(text.clone())),
        Some(Value::Array(parts)) => Some(Content::Parts(parts.iter().map(part_of).collect())),
        _ => None,
    };
    Message { role, content }
}

fn part_of(part: &Value) -> ContentPart {
    let is_text = matches!(
        part.get("type").and_then(Value::as_str),
        Some("text" | "input_text")
    );
    match part.get("text").and_then(Value::as_str) {
        Some(text) if is_text => ContentPart::Text(text.to_owned()),
        _ => ContentPart::Other,
    }
}

/// Lays the tier's overrides over `body`. A parameter the endpoint has no field for is left out:
/// a tier is configured once for every endpoint that reaches the router.
pub fn overlay(body: &mut Value, params: &TierParams, protocol: Protocol) {
    let Some(object) = body.as_object_mut() else {
        return;
    };
    if let Some(max) = params.max_tokens {
        let field = if protocol == Protocol::Responses {
            "max_output_tokens"
        } else {
            "max_tokens"
        };
        object.insert(field.to_owned(), json!(max));
    }
    if let Some(temperature) = params.temperature {
        object.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(effort) = params.reasoning_effort
        && let Ok(effort) = serde_json::to_value(effort)
    {
        match protocol {
            Protocol::Chat => {
                object.insert("reasoning_effort".to_owned(), effort);
            }
            Protocol::Responses => {
                set_nested(object, "reasoning", "effort", effort);
            }
            _ => {}
        }
    }
    if let Some(thinking) = params.thinking
        && matches!(protocol, Protocol::Chat | Protocol::Messages)
        && let Ok(thinking) = serde_json::to_value(thinking)
    {
        object.insert("thinking".to_owned(), thinking);
    }
}

fn set_nested(object: &mut Map<String, Value>, key: &str, inner: &str, value: Value) {
    let slot = object
        .entry(key.to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    match slot {
        Value::Object(map) => {
            map.insert(inner.to_owned(), value);
        }
        other => *other = json!({ inner: value }),
    }
}
