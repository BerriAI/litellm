//! The messages of an Anthropic Messages request as the planner reads them, and the new message
//! list a plan produces.

use std::collections::{BTreeMap, BTreeSet};

use litellm_domain::platform::compression::select::{
    Msg, Plan, Role, extract_key, stub_text, truncate_text,
};
use serde_json::{Value, json};

/// Text-bearing parts of a message content, in order: strings, `text` blocks and the nested
/// content of `tool_result` blocks. Other blocks (images, documents, tool use, thinking) carry no
/// text. Iterative, so a hostile nesting cannot exhaust the stack.
pub fn content_to_text(content: &Value) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let mut stack: Vec<&Value> = vec![content];
    while let Some(item) = stack.pop() {
        match item {
            Value::String(text) => parts.push(text),
            Value::Array(items) => stack.extend(items.iter().rev()),
            Value::Object(map) => match map.get("type").and_then(Value::as_str) {
                Some("text") => parts.push(map.get("text").and_then(Value::as_str).unwrap_or("")),
                Some("tool_result") => {
                    if let Some(inner) = map.get("content") {
                        stack.push(inner);
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
    parts.join(" ")
}

fn role_of(message: &Value) -> Role {
    match message.get("role").and_then(Value::as_str) {
        Some("system") => Role::System,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        _ => Role::Other,
    }
}

fn block_ids(content: &Value, kind: &str, field: &str) -> Vec<String> {
    content
        .as_array()
        .into_iter()
        .flatten()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some(kind))
        .filter_map(|block| block.get(field).and_then(Value::as_str))
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .collect()
}

fn has_cache_control(message: &Value) -> bool {
    let set = |v: &Value| v.get("cache_control").is_some_and(|c| !c.is_null());
    set(message)
        || message
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| blocks.iter().any(set))
}

/// The messages of `request` for the planner, with `count` as the token counter. `None` when the
/// request has no message list.
pub(crate) fn parse<E>(
    request: &Value,
    count: impl Fn(&str) -> Result<u64, E>,
) -> Option<Result<Vec<Msg>, E>> {
    let messages = request.get("messages")?.as_array()?;
    Some(
        messages
            .iter()
            .map(|message| {
                let content = message.get("content").unwrap_or(&Value::Null);
                let text = content_to_text(content);
                Ok(Msg {
                    role: role_of(message),
                    tokens: count(&text)?,
                    text,
                    cache_control: has_cache_control(message),
                    tool_use_ids: block_ids(content, "tool_use", "id"),
                    tool_result_ids: block_ids(content, "tool_result", "tool_use_id"),
                })
            })
            .collect(),
    )
}

/// The same message with its content replaced by `text`.
fn with_text(message: &Value, text: String) -> Value {
    let mut copy = message.clone();
    if let Some(map) = copy.as_object_mut() {
        map.insert("content".to_owned(), Value::String(text));
    }
    copy
}

/// What a plan turns a request into.
pub(crate) struct Compressed {
    pub messages: Vec<Value>,
    /// The original text of every stubbed message by retrieval key.
    pub originals: BTreeMap<String, String>,
}

/// Applies `plan` to the messages of a request: kept messages stay (cut when the plan says so),
/// dropped tool exchanges disappear, the rest become stubs.
pub(crate) fn apply(messages: &[Value], texts: &[Msg], plan: &Plan) -> Compressed {
    let mut used = BTreeSet::new();
    let mut originals = BTreeMap::new();
    let mut out = Vec::with_capacity(messages.len());
    for (index, (message, msg)) in messages.iter().zip(texts).enumerate() {
        if plan.dropped.contains(&index) {
            continue;
        }
        if plan.keep.contains(&index) {
            out.push(match plan.truncate.get(&index) {
                Some(max_tokens) => with_text(message, truncate_text(&msg.text, *max_tokens)),
                None => message.clone(),
            });
            continue;
        }
        let key = extract_key(&msg.text, index, &mut used);
        out.push(with_text(message, stub_text(&key, &msg.text)));
        originals.insert(key, msg.text.clone());
    }
    Compressed {
        messages: out,
        originals,
    }
}

/// The entry a compressed call adds to the controls its usage event lists.
pub fn control_entry(saved_tokens: u64) -> Value {
    json!({ "control": "compression", "saved_tokens": saved_tokens })
}
