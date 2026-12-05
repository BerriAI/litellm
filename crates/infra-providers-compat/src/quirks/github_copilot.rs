//! GitHub Copilot (reference `github_copilot/chat/transformation.py`; design §7.3.5, user ruling 28
//! of 2026-12-04): every call carries the calling user's own Copilot token. The API is told who
//! started the turn (`X-Initiator`: `agent` once an assistant or tool turn is in the conversation)
//! and whether it carries images (`Copilot-Vision-Request`); system turns are sent as assistant
//! turns, as the reference does by default; and a Claude model's Anthropic-shaped answer without
//! `choices` gets the one choice its content and `stop_reason` stand for.

use http::{HeaderName, HeaderValue};
use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::responses;
use serde_json::{Map, Value, json};

use super::{
    CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, content_of, part_type,
};

const ID: &str = "github_copilot";
const INITIATOR: HeaderName = HeaderName::from_static("x-initiator");
const VISION: HeaderName = HeaderName::from_static("copilot-vision-request");
/// The client the reference names itself as. Set here rather than as a spec static header: the
/// spec validator refuses a static header value that looks like a secret, and this one does.
const USER_AGENT: &str = "GitHubCopilotChat/0.26.7";

pub struct GithubCopilot;

pub static GITHUB_COPILOT: GithubCopilot = GithubCopilot;

impl CompatQuirks for GithubCopilot {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Responses)
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let mut report = QuirkReport::default();
        let (agent, vision) = match &mut req.body {
            FrozenBody::Chat(body) => {
                let mut vision = false;
                for message in &body.messages {
                    let images = content_of(ID, message)?.is_some_and(|content| match content {
                        litellm_protocol::chat::Content::Parts(parts) => {
                            parts.iter().any(|part| part_type(part) == "image_url")
                        }
                        litellm_protocol::chat::Content::Text(_) => false,
                    });
                    vision |= images;
                }
                let agent = body
                    .messages
                    .iter()
                    .any(|m| m.role == "assistant" || m.role == "tool");
                let mut moved = false;
                for message in body.messages.iter_mut().filter(|m| m.role == "system") {
                    "assistant".clone_into(&mut message.role);
                    moved = true;
                }
                if moved {
                    report.rewritten.push("messages");
                }
                (agent, vision)
            }
            FrozenBody::Responses(body) => responses_turns(body),
            _ => return Ok(QuirkReport::NONE),
        };
        let initiator = if agent { "agent" } else { "user" };
        req.headers
            .insert(INITIATOR, HeaderValue::from_static(initiator));
        req.headers.insert(
            http::header::USER_AGENT,
            HeaderValue::from_static(USER_AGENT),
        );
        if vision {
            req.headers.insert(VISION, HeaderValue::from_static("true"));
        }
        Ok(report)
    }

    fn rewrites_raw(&self, cx: &QuirkCx<'_>) -> bool {
        cx.protocol == Protocol::Chat
    }

    fn rewrite_raw(&self, _cx: &QuirkCx<'_>, body: &mut Value) -> Result<(), QuirkError> {
        let Some(object) = body.as_object_mut() else {
            return Ok(());
        };
        if object.contains_key("choices") || object.get("object").is_some_and(is_chunk) {
            return Ok(());
        }
        if !object.contains_key("content") && !object.contains_key("stop_reason") {
            return Ok(());
        }
        synthesize_choice(object);
        Ok(())
    }
}

fn is_chunk(kind: &Value) -> bool {
    kind.as_str() == Some("chat.completion.chunk")
}

/// Whether a responses input has an assistant turn or a tool result, and whether it has images.
fn responses_turns(body: &responses::Request) -> (bool, bool) {
    let Some(responses::Input::Items(items)) = &body.input else {
        return (false, false);
    };
    let agent = items.iter().any(|item| match item {
        responses::Item::Message(message) => message.role == "assistant",
        responses::Item::FunctionCallOutput(_) | responses::Item::FunctionCall(_) => true,
        responses::Item::Reasoning(_) | responses::Item::Other(_) => false,
    });
    let vision = items.iter().any(|item| match item {
        responses::Item::Message(message) => message
            .content
            .as_ref()
            .is_some_and(|raw| has_input_image(raw.get())),
        _ => false,
    });
    (agent, vision)
}

fn has_input_image(raw: &str) -> bool {
    serde_json::from_str::<Value>(raw).is_ok_and(|content| {
        content.as_array().is_some_and(|parts| {
            parts
                .iter()
                .any(|part| part.get("type").and_then(Value::as_str) == Some("input_image"))
        })
    })
}

/// The chat choice an Anthropic-shaped answer stands for: its text blocks joined, its `tool_use`
/// blocks as tool calls, the finish reason from `stop_reason`, and its usage under the chat names.
fn synthesize_choice(object: &mut Map<String, Value>) {
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    match object.get("content") {
        Some(Value::String(content)) => text.push_str(content),
        Some(Value::Array(blocks)) => {
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        text.push_str(block.get("text").and_then(Value::as_str).unwrap_or(""));
                    }
                    Some("tool_use") => tool_calls.push(json!({
                        "id": block.get("id").cloned().unwrap_or(Value::Null),
                        "type": "function",
                        "function": {
                            "name": block.get("name").cloned().unwrap_or(Value::Null),
                            "arguments": block
                                .get("input")
                                .map_or_else(|| "{}".to_owned(), Value::to_string),
                        },
                    })),
                    _ => {}
                }
            }
        }
        _ => {}
    }
    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else {
        match object.get("stop_reason").and_then(Value::as_str) {
            Some("end_turn" | "stop_sequence") => "stop",
            Some("max_tokens") => "length",
            Some("tool_use") => "tool_calls",
            _ if !text.is_empty() => "stop",
            _ => "length",
        }
    };
    let mut message = Map::new();
    message.insert("role".to_owned(), json!("assistant"));
    let content = if text.is_empty() && !tool_calls.is_empty() {
        Value::Null
    } else {
        Value::String(text)
    };
    message.insert("content".to_owned(), content);
    if !tool_calls.is_empty() {
        message.insert("tool_calls".to_owned(), Value::Array(tool_calls));
    }
    object.insert(
        "choices".to_owned(),
        json!([{ "index": 0, "message": message, "finish_reason": finish_reason }]),
    );
    if let Some(Value::Object(usage)) = object.get_mut("usage") {
        normalize_usage(usage);
    }
}

fn normalize_usage(usage: &mut Map<String, Value>) {
    if let Some(input) = usage.get("input_tokens").cloned()
        && !usage.contains_key("prompt_tokens")
    {
        usage.insert("prompt_tokens".to_owned(), input);
    }
    if let Some(output) = usage.get("output_tokens").cloned()
        && !usage.contains_key("completion_tokens")
    {
        usage.insert("completion_tokens".to_owned(), output);
    }
    if !usage.contains_key("total_tokens") {
        let count = |name: &str| usage.get(name).and_then(Value::as_u64);
        if let (Some(prompt), Some(completion)) =
            (count("prompt_tokens"), count("completion_tokens"))
        {
            usage.insert(
                "total_tokens".to_owned(),
                json!(prompt.saturating_add(completion)),
            );
        }
    }
}
