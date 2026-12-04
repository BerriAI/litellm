//! What the adaptive router reads of a finished turn (§8.24.4) from the endpoint's JSON: the tool
//! results the request carries since the last assistant message, and the text and tool calls of the
//! reply. The three text endpoints (chat, Messages, Responses) are told apart by their shape, and
//! anything else yields nothing, which teaches nothing.

use serde_json::{Value, json};

/// The conversation items of a request body: `messages` of chat and Messages, `input` of Responses.
fn items_of(body: &Value) -> Vec<&Value> {
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        return messages.iter().collect();
    }
    match body.get("input") {
        Some(Value::Array(items)) => items.iter().collect(),
        _ => Vec::new(),
    }
}

fn is_assistant(item: &Value) -> bool {
    item.get("role").and_then(Value::as_str) == Some("assistant")
        || matches!(
            item.get("type").and_then(Value::as_str),
            Some("function_call")
        )
}

/// The tool results the newest turn of the request carries: everything after the last assistant
/// item. A chat `tool` message and a Responses `function_call_output` have no error flag of their
/// own and keep whatever `is_error` the client sent; a Messages `tool_result` block is taken as
/// it is.
pub fn tool_results_of(body: &Value) -> Vec<Value> {
    let items = items_of(body);
    let start = items
        .iter()
        .rposition(|item| is_assistant(item))
        .map_or(0, |at| at + 1);
    let mut results = Vec::new();
    for item in items.get(start..).unwrap_or_default() {
        if item.get("role").and_then(Value::as_str) == Some("tool") {
            results.push(json!({
                "content": item.get("content").cloned().unwrap_or(Value::Null),
                "is_error": item.get("is_error").cloned().unwrap_or(Value::Null),
            }));
        } else if item.get("type").and_then(Value::as_str) == Some("function_call_output") {
            results.push(json!({
                "content": item.get("output").cloned().unwrap_or(Value::Null),
                "is_error": item.get("is_error").cloned().unwrap_or(Value::Null),
            }));
        } else if let Some(blocks) = item.get("content").and_then(Value::as_array) {
            results.extend(
                blocks
                    .iter()
                    .filter(|block| {
                        block.get("type").and_then(Value::as_str) == Some("tool_result")
                    })
                    .cloned(),
            );
        }
    }
    results
}

/// The reply of a call: its text and the tool calls it made.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReplyFacts {
    pub assistant_content: Option<String>,
    pub tool_calls: Vec<Value>,
}

fn joined_text(parts: &[Value], kinds: &[&str]) -> Option<String> {
    let text: Vec<&str> = parts
        .iter()
        .filter(|part| {
            part.get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kinds.contains(&kind))
        })
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect();
    (!text.is_empty()).then(|| text.join(" "))
}

fn content_text(content: Option<&Value>) -> Option<String> {
    match content? {
        Value::String(text) if !text.is_empty() => Some(text.clone()),
        Value::Array(parts) => joined_text(parts, &["text", "output_text"]),
        _ => None,
    }
}

/// The text and tool calls of a complete response.
pub fn reply_of(response: &Value) -> ReplyFacts {
    if let Some(message) = response.pointer("/choices/0/message") {
        return ReplyFacts {
            assistant_content: content_text(message.get("content")),
            tool_calls: message
                .get("tool_calls")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default(),
        };
    }
    if let Some(blocks) = response.get("content").and_then(Value::as_array) {
        return ReplyFacts {
            assistant_content: joined_text(blocks, &["text"]),
            tool_calls: blocks
                .iter()
                .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_use"))
                .map(|block| {
                    json!({
                        "name": block.get("name").cloned().unwrap_or(Value::Null),
                        "arguments": block.get("input").cloned().unwrap_or(Value::Null),
                    })
                })
                .collect(),
        };
    }
    if let Some(output) = response.get("output").and_then(Value::as_array) {
        let text: Vec<String> = output
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
            .filter_map(|item| content_text(item.get("content")))
            .collect();
        return ReplyFacts {
            assistant_content: (!text.is_empty()).then(|| text.join(" ")),
            tool_calls: output
                .iter()
                .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
                .map(|item| {
                    json!({
                        "name": item.get("name").cloned().unwrap_or(Value::Null),
                        "arguments": item.get("arguments").cloned().unwrap_or(Value::Null),
                    })
                })
                .collect(),
        };
    }
    ReplyFacts::default()
}
