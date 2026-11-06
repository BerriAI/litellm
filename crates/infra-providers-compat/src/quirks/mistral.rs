//! Mistral AI (https://docs.mistral.ai/api/endpoint/chat): Magistral takes its reasoning
//! instructions as a system prompt rather than a parameter, tool schemas must not carry `$id` or
//! `$schema`, `name` is taken on tool messages only, and a turn with nothing in it is refused.

use std::collections::{BTreeMap, BTreeSet};

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::chat::{self, Content, ContentPart};
use litellm_protocol::{Extra, Nullable};
use serde_json::{Map, Value};

use super::{
    CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut, content_of,
    context_window_class, is_falsy_content, set_content,
};

const ID: &str = "mistral";
const MAGISTRAL: &str = "magistral";
const SCHEMA_REF_KEYS: [&str; 2] = ["$id", "$schema"];
/// Mistral's recommended Magistral system prompt
/// (https://huggingface.co/mistralai/Magistral-Small-2506).
pub const MAGISTRAL_REASONING_PROMPT: &str = "A user will ask you to solve a task. You should \
first draft your thinking process (inner monologue) until you have derived the final answer. \
Afterwards, write a self-contained summary of your thoughts (i.e. your summary should be succinct \
but contain all the critical steps you needed to reach the conclusion). You should use Markdown to \
format your response. Write both your thoughts and summary in the same language as the task posed \
by the user. NEVER use \\boxed{} in your response.\n\nYour thinking process must follow the \
template below:\n<think>\nYour thoughts or/and draft, like working through an exercise on scratch \
paper. Be as casual and as long as you want until you are confident to generate a correct \
answer.\n</think>\n\nHere, provide a concise summary that reflects your reasoning and presents a \
clear final answer to the user. Don't mention that this is a summary.\n\nProblem:\n\n";

pub struct Mistral;

pub static MISTRAL: Mistral = Mistral;

impl CompatQuirks for Mistral {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Embeddings)
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        let mut report = QuirkReport::default();
        if cx.model.to_ascii_lowercase().contains(MAGISTRAL)
            && body.reasoning_effort.take().is_some()
        {
            inject_reasoning_prompt(&mut body.messages)?;
            report.rewritten.extend(["reasoning_effort", "messages"]);
        }
        if clean_tool_schemas(body.tools.as_deref_mut())? {
            report.rewritten.push("tools");
        }
        if drop_names(&mut body.messages) {
            report.rewritten.push("messages.name");
            report.lossy.push("messages.name");
        }
        if drop_empty_messages(&mut body.messages)? {
            report.rewritten.push("messages");
        }
        Ok(report)
    }

    fn classify_error(
        &self,
        _cx: &QuirkCx<'_>,
        status: u16,
        _headers: &HeaderMap,
        body: &[u8],
    ) -> Option<UpstreamErrorClass> {
        context_window_class(status, body)
    }

    fn rewrites_raw(&self, cx: &QuirkCx<'_>) -> bool {
        cx.protocol == Protocol::Chat
    }

    fn rewrite_raw(&self, _cx: &QuirkCx<'_>, body: &mut Value) -> Result<(), QuirkError> {
        let Some(choices) = body.get_mut("choices").and_then(Value::as_array_mut) else {
            return Ok(());
        };
        for choice in choices {
            for key in ["message", "delta"] {
                if let Some(message) = choice.get_mut(key).and_then(Value::as_object_mut) {
                    fold_content_parts(message)?;
                }
            }
        }
        Ok(())
    }
}

/// The API takes `name` only on tool messages, and there only when it is not blank.
fn drop_names(messages: &mut [chat::Message]) -> bool {
    messages
        .iter_mut()
        .filter(|m| {
            m.name
                .as_deref()
                .is_some_and(|name| m.role != "tool" || name.trim().is_empty())
        })
        .map(|m| m.name.take().is_some())
        .filter(|dropped| *dropped)
        .count()
        > 0
}

/// Prepends the prompt to the first system message, or adds one in front.
fn inject_reasoning_prompt(messages: &mut Vec<chat::Message>) -> Result<(), QuirkError> {
    let Some(system) = messages.iter_mut().find(|m| m.role == "system") else {
        let prompt = Content::Text(MAGISTRAL_REASONING_PROMPT.to_owned());
        let message = chat::Message::new("system", &prompt).map_err(|e| encode(&e))?;
        messages.insert(0, message);
        return Ok(());
    };
    let content = match content_of(ID, system)? {
        Some(Content::Parts(parts)) => {
            let prompt = ContentPart::Text {
                text: format!("{MAGISTRAL_REASONING_PROMPT}\n\n"),
                cache_control: None,
                extra: Extra::new(),
            };
            Content::Parts(std::iter::once(prompt).chain(parts).collect())
        }
        Some(Content::Text(text)) => {
            Content::Text(format!("{MAGISTRAL_REASONING_PROMPT}\n\n{text}"))
        }
        None => Content::Text(format!("{MAGISTRAL_REASONING_PROMPT}\n\n")),
    };
    set_content(ID, system, &content)
}

fn encode(err: &serde_json::Error) -> QuirkError {
    QuirkError {
        quirk: ID,
        reason: format!("cannot encode a message: {err}"),
    }
}

/// Removes `$id` and `$schema` at any depth of each function's parameter schema.
fn clean_tool_schemas(tools: Option<&mut [chat::Tool]>) -> Result<bool, QuirkError> {
    let mut changed = false;
    for function in tools
        .into_iter()
        .flatten()
        .filter_map(|t| t.function.as_mut())
    {
        let Some(raw) = function.parameters.as_ref() else {
            continue;
        };
        let mut schema: Value = serde_json::from_str(raw.get()).map_err(|e| QuirkError {
            quirk: ID,
            reason: format!("tool `{}` has an unreadable schema: {e}", function.name),
        })?;
        if strip_schema_refs(&mut schema) {
            function.parameters =
                Some(serde_json::value::to_raw_value(&schema).map_err(|e| encode(&e))?);
            changed = true;
        }
    }
    Ok(changed)
}

fn strip_schema_refs(value: &mut Value) -> bool {
    match value {
        Value::Object(map) => {
            let removed = SCHEMA_REF_KEYS
                .iter()
                .filter(|key| map.remove(**key).is_some())
                .count();
            let nested = map
                .values_mut()
                .map(strip_schema_refs)
                .filter(|changed| *changed)
                .count();
            removed + nested > 0
        }
        Value::Array(items) => {
            items
                .iter_mut()
                .map(strip_schema_refs)
                .filter(|changed| *changed)
                .count()
                > 0
        }
        _ => false,
    }
}

/// A message with no content and no other assistant field (the API refuses an empty turn).
fn is_empty(m: &chat::Message) -> bool {
    let no_content = match &m.content {
        Nullable::Absent | Nullable::Null => true,
        Nullable::Value(raw) => raw.get() == "\"\"",
    };
    no_content
        && m.name.is_none()
        && m.tool_calls.is_none()
        && m.reasoning_content.is_none()
        && m.thinking_blocks.is_none()
        && m.extra.is_empty()
}

/// The (assistant position, tool call id) a tool reply answers: an id of the latest assistant
/// turn with tool calls, reached across tool replies and empty messages only.
fn reply_keys(messages: &[chat::Message], empty: &[bool]) -> Vec<Option<(usize, String)>> {
    let mut turn: Option<(usize, BTreeSet<&str>)> = None;
    messages
        .iter()
        .zip(empty)
        .enumerate()
        .map(
            |(i, (m, is_empty))| match (m.role.as_str(), &m.tool_calls) {
                ("assistant", Some(calls)) => {
                    turn = Some((i, calls.iter().map(|c| c.id.as_str()).collect()));
                    None
                }
                ("tool", _) => turn.as_ref().and_then(|(at, ids)| {
                    m.tool_call_id
                        .as_deref()
                        .filter(|id| ids.contains(id))
                        .map(|id| (*at, id.to_owned()))
                }),
                _ if *is_empty => None,
                _ => {
                    turn = None;
                    None
                }
            },
        )
        .collect()
}

/// Drops empty messages. A tool call still needs one reply, so the first empty reply to a call
/// that no other reply answers is kept, with `""` as its content.
fn drop_empty_messages(messages: &mut Vec<chat::Message>) -> Result<bool, QuirkError> {
    let empty: Vec<bool> = messages.iter().map(is_empty).collect();
    let keys = reply_keys(messages, &empty);
    let mut first_reply: BTreeMap<&(usize, String), usize> = BTreeMap::new();
    for (i, key) in keys.iter().enumerate() {
        if let Some(key) = key {
            first_reply.entry(key).or_insert(i);
        }
    }
    let answered: BTreeSet<&(usize, String)> = keys
        .iter()
        .zip(&empty)
        .filter_map(|(key, is_empty)| key.as_ref().filter(|_| !is_empty))
        .collect();
    let keep: Vec<bool> = keys
        .iter()
        .zip(&empty)
        .enumerate()
        .map(|(i, (key, is_empty))| {
            !is_empty
                || key
                    .as_ref()
                    .is_some_and(|k| first_reply.get(k) == Some(&i) && !answered.contains(k))
        })
        .collect();
    let dropped = keep.iter().any(|kept| !kept);
    let mut index = 0;
    messages.retain(|_| {
        let kept = keep.get(index).copied().unwrap_or(true);
        index += 1;
        kept
    });
    let mut filled = false;
    for reply in messages.iter_mut().filter(|m| m.role == "tool") {
        if is_falsy_content(reply) {
            set_content(ID, reply, &Content::Text(String::new()))?;
            filled = true;
        }
    }
    Ok(dropped || filled)
}

fn raw_error(reason: &str) -> QuirkError {
    QuirkError {
        quirk: ID,
        reason: reason.to_owned(),
    }
}

/// The text of a `{"type": "text", "text": ...}` item.
fn text_of(item: &Value) -> Result<&str, QuirkError> {
    match (item.get("type").and_then(Value::as_str), item.get("text")) {
        (Some("text"), Some(Value::String(text))) => Ok(text),
        _ => Err(raw_error("a text item is not `{type: text, text: string}`")),
    }
}

/// A message whose `content` is a list of parts (Magistral) gets its text parts joined into the
/// content string and its thinking parts into `reasoning_content`. Any other part type, or a part
/// of the wrong shape, is refused.
fn fold_content_parts(message: &mut Map<String, Value>) -> Result<(), QuirkError> {
    let Some(Value::Array(parts)) = message.get("content") else {
        return Ok(());
    };
    let (mut text, mut thinking) = (String::new(), String::new());
    for part in parts {
        match part.get("type").and_then(Value::as_str) {
            Some("text") => text.push_str(text_of(part)?),
            Some("thinking") => {
                let Some(Value::Array(items)) = part.get("thinking") else {
                    return Err(raw_error("a thinking part has no list of text items"));
                };
                for item in items {
                    thinking.push_str(text_of(item)?);
                }
            }
            _ => return Err(raw_error("a content part is neither text nor thinking")),
        }
    }
    message.insert("content".to_owned(), Value::String(text));
    if thinking.is_empty() {
        return Ok(());
    }
    let joined = match message.get("reasoning_content") {
        Some(Value::String(own)) => format!("{own}{thinking}"),
        _ => thinking,
    };
    message.insert("reasoning_content".to_owned(), Value::String(joined));
    Ok(())
}
