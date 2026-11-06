//! Whitelist classification of stream chunks (design §8.20.2). A chunk is only called inert,
//! text or tool call when every key and type in it is one this code lists. Anything else,
//! including a chunk that does not parse, is [`ChunkClass::Unknown`], which the stream guard
//! refuses unless the instance accepts unscanned content.

use bytes::Bytes;
use litellm_domain::guardrails::verdict::EditError;
use litellm_ports::provider::Protocol;
use serde_json::{Map, Value, json};

use super::view::{
    ChunkText, Frame, Surface, chunk_error, scan_chunk, spans_several_indexes, text_of,
};

/// One piece of a tool call. `whole` means `text` is a complete call of its own: it is never
/// merged with, and never replaces, any other fragment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolFragment {
    pub key: String,
    pub id: Option<String>,
    pub name: Option<String>,
    pub text: String,
    pub whole: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkClass {
    /// Carries text, or the end of the message.
    Text(ChunkText),
    /// Carries tool-call fragments, which `chunk_text` never exposes, and possibly text too.
    Tool {
        fragments: Vec<ToolFragment>,
        text: Option<ChunkText>,
    },
    /// Repeats output that was already streamed (Responses `*.done` and `response.*` events).
    Aggregate {
        finished: bool,
    },
    /// Closes one content block.
    BlockEnd,
    /// Carries no model output.
    Inert,
    Unknown,
}

enum Shape {
    Content { tools: Vec<ToolFragment> },
    Aggregate { finished: bool },
    BlockEnd,
    Inert,
    Unknown,
}

impl Shape {
    fn text() -> Shape {
        Shape::Content { tools: Vec::new() }
    }
}

pub fn classify_chunk(protocol: Protocol, chunk: &Bytes) -> ChunkClass {
    match Surface::of(protocol) {
        Some(surface) => classify(surface, chunk),
        None => ChunkClass::Unknown,
    }
}

fn classify(surface: Surface, chunk: &Bytes) -> ChunkClass {
    let Some(frame) = Frame::parse(chunk) else {
        return if is_done_marker(chunk) {
            ChunkClass::Inert
        } else {
            ChunkClass::Unknown
        };
    };
    let json = &frame.json;
    let shape = match surface {
        Surface::Chat => chat_shape(json),
        Surface::TextCompletion => completion_shape(json),
        Surface::Messages => messages_shape(json),
        Surface::Responses => responses_shape(json),
        Surface::GenerateContent => gemini_shape(json),
        Surface::Embeddings => Shape::Unknown,
    };
    match shape {
        Shape::Unknown => ChunkClass::Unknown,
        Shape::Inert => ChunkClass::Inert,
        Shape::BlockEnd => ChunkClass::BlockEnd,
        Shape::Aggregate { finished } => ChunkClass::Aggregate { finished },
        Shape::Content { tools } => content_class(surface, json, tools),
    }
}

fn content_class(surface: Surface, json: &Value, tools: Vec<ToolFragment>) -> ChunkClass {
    let scan = scan_chunk(surface, json);
    if spans_several_indexes(&scan) {
        return ChunkClass::Unknown;
    }
    let text = text_of(&scan);
    if tools.is_empty() {
        return text.map_or(ChunkClass::Inert, ChunkClass::Text);
    }
    ChunkClass::Tool {
        fragments: tools,
        text,
    }
}

fn is_done_marker(chunk: &Bytes) -> bool {
    let Ok(text) = std::str::from_utf8(chunk) else {
        return false;
    };
    let payloads: Vec<&str> = text
        .lines()
        .filter_map(|line| line.trim_end_matches('\r').strip_prefix("data:"))
        .map(str::trim)
        .collect();
    text.trim() == "[DONE]" || payloads == ["[DONE]"]
}

fn only_keys(object: &Map<String, Value>, allowed: &[&str]) -> bool {
    object.keys().all(|key| allowed.contains(&key.as_str()))
}

fn text_or_null(value: Option<&Value>) -> bool {
    matches!(value, None | Some(Value::Null | Value::String(_)))
}

fn string_of(value: Option<&Value>) -> Option<String> {
    value.and_then(Value::as_str).map(str::to_owned)
}

fn index_key(value: Option<&Value>) -> Option<String> {
    value.and_then(Value::as_u64).map(|n| n.to_string())
}

const CHAT_CHOICE_KEYS: [&str; 5] = [
    "index",
    "delta",
    "finish_reason",
    "logprobs",
    "content_filter_results",
];
const CHAT_DELTA_KEYS: [&str; 6] = [
    "role",
    "content",
    "refusal",
    "reasoning_content",
    "tool_calls",
    "function_call",
];

fn chat_shape(json: &Value) -> Shape {
    let Some(choices) = json.get("choices") else {
        return if json.get("usage").is_some() {
            Shape::Inert
        } else {
            Shape::Unknown
        };
    };
    let Some(choices) = choices.as_array() else {
        return Shape::Unknown;
    };
    let mut tools = Vec::new();
    for (position, choice) in choices.iter().enumerate() {
        let Some(choice) = choice
            .as_object()
            .filter(|c| only_keys(c, &CHAT_CHOICE_KEYS))
        else {
            return Shape::Unknown;
        };
        let index = index_key(choice.get("index")).unwrap_or_else(|| position.to_string());
        match choice.get("delta") {
            None | Some(Value::Null) => {}
            Some(delta) => {
                if chat_delta(&index, delta, &mut tools).is_none() {
                    return Shape::Unknown;
                }
            }
        }
    }
    Shape::Content { tools }
}

fn chat_delta(choice: &str, delta: &Value, tools: &mut Vec<ToolFragment>) -> Option<()> {
    let delta = delta
        .as_object()
        .filter(|d| only_keys(d, &CHAT_DELTA_KEYS))?;
    for key in ["content", "refusal", "reasoning_content"] {
        text_or_null(delta.get(key)).then_some(())?;
    }
    match delta.get("tool_calls") {
        None | Some(Value::Null) => {}
        Some(Value::Array(calls)) => {
            for (position, call) in calls.iter().enumerate() {
                tools.push(chat_tool(choice, position, call)?);
            }
        }
        Some(_) => return None,
    }
    match delta.get("function_call") {
        None | Some(Value::Null) => {}
        Some(call) => tools.push(function_fragment(
            format!("{choice}/function_call"),
            None,
            Some(call),
        )?),
    }
    Some(())
}

fn chat_tool(choice: &str, position: usize, call: &Value) -> Option<ToolFragment> {
    let call = call
        .as_object()
        .filter(|c| only_keys(c, &["index", "id", "type", "function"]))?;
    let slot = index_key(call.get("index")).unwrap_or_else(|| position.to_string());
    function_fragment(
        format!("{choice}/{slot}"),
        string_of(call.get("id")),
        call.get("function"),
    )
}

fn function_fragment(
    key: String,
    id: Option<String>,
    function: Option<&Value>,
) -> Option<ToolFragment> {
    let (name, text) = match function {
        None | Some(Value::Null) => (None, String::new()),
        Some(Value::Object(f))
            if only_keys(f, &["name", "arguments"])
                && text_or_null(f.get("name"))
                && text_or_null(f.get("arguments")) =>
        {
            (
                string_of(f.get("name")),
                string_of(f.get("arguments")).unwrap_or_default(),
            )
        }
        Some(_) => return None,
    };
    Some(ToolFragment {
        key,
        id,
        name,
        text,
        whole: false,
    })
}

fn completion_shape(json: &Value) -> Shape {
    let Some(choices) = json.get("choices") else {
        return if json.get("usage").is_some() {
            Shape::Inert
        } else {
            Shape::Unknown
        };
    };
    let valid = choices.as_array().is_some_and(|choices| {
        choices.iter().all(|choice| {
            choice.as_object().is_some_and(|c| {
                only_keys(c, &["index", "text", "finish_reason", "logprobs"])
                    && text_or_null(c.get("text"))
            })
        })
    });
    if valid { Shape::text() } else { Shape::Unknown }
}

fn messages_shape(json: &Value) -> Shape {
    match json.get("type").and_then(Value::as_str) {
        Some("ping" | "error") => Shape::Inert,
        Some("message_start") => {
            let empty = json
                .get("message")
                .and_then(|m| m.get("content"))
                .is_none_or(|content| content.as_array().is_some_and(Vec::is_empty));
            if empty { Shape::text() } else { Shape::Unknown }
        }
        Some("content_block_start") => block_start(json),
        Some("content_block_delta") => block_delta(json),
        Some("content_block_stop") => Shape::BlockEnd,
        Some("message_delta") => {
            let known = json
                .get("delta")
                .and_then(Value::as_object)
                .is_some_and(|d| only_keys(d, &["stop_reason", "stop_sequence"]));
            if known { Shape::text() } else { Shape::Unknown }
        }
        Some("message_stop") => Shape::text(),
        _ => Shape::Unknown,
    }
}

fn block_start(json: &Value) -> Shape {
    let Some(block) = json.get("content_block").and_then(Value::as_object) else {
        return Shape::Unknown;
    };
    match block.get("type").and_then(Value::as_str) {
        Some("text" | "thinking" | "redacted_thinking") => Shape::text(),
        Some("tool_use" | "server_tool_use" | "mcp_tool_use") => {
            let empty_input = block
                .get("input")
                .is_none_or(|input| input.as_object().is_some_and(Map::is_empty));
            let Some(key) = index_key(json.get("index")).filter(|_| empty_input) else {
                return Shape::Unknown;
            };
            Shape::Content {
                tools: vec![ToolFragment {
                    key,
                    id: string_of(block.get("id")),
                    name: string_of(block.get("name")),
                    text: String::new(),
                    whole: false,
                }],
            }
        }
        _ => Shape::Unknown,
    }
}

fn block_delta(json: &Value) -> Shape {
    let Some(delta) = json.get("delta").and_then(Value::as_object) else {
        return Shape::Unknown;
    };
    match delta.get("type").and_then(Value::as_str) {
        Some("text_delta" | "thinking_delta" | "signature_delta") => Shape::text(),
        Some("input_json_delta") => {
            let (Some(key), Some(text)) = (
                index_key(json.get("index")),
                string_of(delta.get("partial_json")),
            ) else {
                return Shape::Unknown;
            };
            Shape::Content {
                tools: vec![ToolFragment {
                    key,
                    id: None,
                    name: None,
                    text,
                    whole: false,
                }],
            }
        }
        _ => Shape::Unknown,
    }
}

#[derive(Clone, Copy)]
enum Embedded {
    Response,
    Item,
    Part,
    Text(&'static str),
}

fn embedded(kind: &str) -> Option<Embedded> {
    match kind {
        "response.created"
        | "response.in_progress"
        | "response.queued"
        | "response.completed"
        | "response.incomplete"
        | "response.failed" => Some(Embedded::Response),
        "response.output_item.added" | "response.output_item.done" => Some(Embedded::Item),
        "response.content_part.added"
        | "response.content_part.done"
        | "response.reasoning_summary_part.added"
        | "response.reasoning_summary_part.done" => Some(Embedded::Part),
        "response.output_text.done"
        | "response.reasoning_text.done"
        | "response.reasoning_summary_text.done" => Some(Embedded::Text("text")),
        "response.refusal.done" => Some(Embedded::Text("refusal")),
        _ => None,
    }
}

const VIEWABLE_ITEMS: [&str; 6] = [
    "message",
    "function_call",
    "custom_tool_call",
    "function_call_output",
    "custom_tool_call_output",
    "reasoning",
];
const VIEWABLE_PARTS: [&str; 5] = [
    "text",
    "output_text",
    "refusal",
    "summary_text",
    "reasoning_text",
];

fn typed_in(value: &Value, allowed: &[&str]) -> bool {
    value.as_object().is_some_and(|o| {
        o.get("type")
            .and_then(Value::as_str)
            .is_none_or(|kind| allowed.contains(&kind))
    })
}

/// Whether the guardrail view can extract everything an embedded event carries. An item or
/// part of a kind it cannot read would pass a check unseen.
fn viewable(embedded: Embedded, json: &Value) -> bool {
    match embedded {
        Embedded::Response => json
            .pointer("/response/output")
            .and_then(Value::as_array)
            .is_none_or(|items| items.iter().all(|item| typed_in(item, &VIEWABLE_ITEMS))),
        Embedded::Item => json
            .get("item")
            .is_none_or(|item| typed_in(item, &VIEWABLE_ITEMS)),
        Embedded::Part => json
            .get("part")
            .is_none_or(|part| typed_in(part, &VIEWABLE_PARTS)),
        Embedded::Text(_) => true,
    }
}

fn responses_shape(json: &Value) -> Shape {
    let Some(kind) = json.get("type").and_then(Value::as_str) else {
        return Shape::Unknown;
    };
    if let Some(embedded) = embedded(kind) {
        if !viewable(embedded, json) {
            return Shape::Unknown;
        }
        let finished = matches!(
            kind,
            "response.completed" | "response.incomplete" | "response.failed"
        );
        return Shape::Aggregate { finished };
    }
    match kind {
        "error" => Shape::Inert,
        "response.output_text.delta"
        | "response.refusal.delta"
        | "response.reasoning_text.delta"
        | "response.reasoning_summary_text.delta" => Shape::text(),
        "response.function_call_arguments.delta" => tool_event(json, "delta", false),
        "response.function_call_arguments.done" => tool_event(json, "arguments", true),
        _ => Shape::Unknown,
    }
}

fn tool_event(json: &Value, field: &str, whole: bool) -> Shape {
    let key = string_of(json.get("item_id")).or_else(|| index_key(json.get("output_index")));
    let (Some(key), Some(text)) = (key, string_of(json.get(field))) else {
        return Shape::Unknown;
    };
    Shape::Content {
        tools: vec![ToolFragment {
            key,
            id: None,
            name: string_of(json.get("name")),
            text,
            whole,
        }],
    }
}

fn gemini_shape(json: &Value) -> Shape {
    let candidates = match json.get("candidates") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(candidates)) => candidates.as_slice(),
        Some(_) => return Shape::Unknown,
    };
    let mut tools = Vec::new();
    for (position, candidate) in candidates.iter().enumerate() {
        let Some(candidate) = candidate.as_object() else {
            return Shape::Unknown;
        };
        let index = index_key(candidate.get("index")).unwrap_or_else(|| position.to_string());
        if gemini_candidate(&index, candidate, &mut tools).is_none() {
            return Shape::Unknown;
        }
    }
    Shape::Content { tools }
}

fn gemini_candidate(
    index: &str,
    candidate: &Map<String, Value>,
    tools: &mut Vec<ToolFragment>,
) -> Option<()> {
    let content = match candidate.get("content") {
        None | Some(Value::Null) => return Some(()),
        Some(content) => content.as_object()?,
    };
    match content.get("parts") {
        None | Some(Value::Null) => {}
        Some(Value::Array(parts)) => {
            for (position, part) in parts.iter().enumerate() {
                gemini_part(index, position, part, tools)?;
            }
        }
        Some(_) => return None,
    }
    Some(())
}

fn gemini_part(
    candidate: &str,
    position: usize,
    part: &Value,
    tools: &mut Vec<ToolFragment>,
) -> Option<()> {
    let part = part.as_object().filter(|p| {
        only_keys(
            p,
            &[
                "text",
                "thought",
                "thoughtSignature",
                "thought_signature",
                "functionCall",
                "function_call",
            ],
        )
    })?;
    if part.get("text").is_some_and(|text| !text.is_string()) {
        return None;
    }
    let call = ["functionCall", "function_call"]
        .into_iter()
        .find_map(|key| part.get(key));
    let Some(call) = call else {
        return Some(());
    };
    let call = call
        .as_object()
        .filter(|c| only_keys(c, &["name", "args"]))?;
    tools.push(ToolFragment {
        key: format!("{candidate}/{position}"),
        id: None,
        name: string_of(call.get("name")),
        text: call
            .get("args")
            .map_or_else(|| "{}".to_owned(), Value::to_string),
        whole: true,
    });
    Some(())
}

fn type_of(frame: &Frame) -> Option<Embedded> {
    frame
        .json
        .get("type")
        .and_then(Value::as_str)
        .and_then(embedded)
}

fn wrap_message(content: Value) -> Value {
    json!({"output": [{"type": "message", "role": "assistant", "content": [content]}]})
}

/// The complete output a Responses event repeats, shaped like a response body so a guardrail
/// view can extract it. `None` for any other chunk.
pub fn aggregate_body(chunk: &Bytes) -> Option<Value> {
    let frame = Frame::parse(chunk)?;
    let json = &frame.json;
    match type_of(&frame)? {
        Embedded::Response => json.get("response").cloned(),
        Embedded::Item => json.get("item").map(|item| json!({ "output": [item] })),
        Embedded::Part => json.get("part").map(|part| wrap_message(part.clone())),
        Embedded::Text(field) => json
            .get(field)
            .and_then(Value::as_str)
            .map(|text| wrap_message(json!({"type": "output_text", "text": text}))),
    }
}

/// Writes an edited [`aggregate_body`] back into the chunk it came from.
pub fn replace_aggregate_body(chunk: &Bytes, body: &Value) -> Result<Bytes, EditError> {
    let mut frame = Frame::parse(chunk).ok_or_else(chunk_error)?;
    let kind = type_of(&frame).ok_or_else(chunk_error)?;
    let (field, value) = match kind {
        Embedded::Response => ("response", Some(body)),
        Embedded::Item => ("item", body.pointer("/output/0")),
        Embedded::Part => ("part", body.pointer("/output/0/content/0")),
        Embedded::Text(field) => (field, body.pointer("/output/0/content/0/text")),
    };
    let value = value.ok_or_else(chunk_error)?.clone();
    frame
        .json
        .as_object_mut()
        .ok_or_else(chunk_error)?
        .insert(field.to_owned(), value);
    frame.render()
}
