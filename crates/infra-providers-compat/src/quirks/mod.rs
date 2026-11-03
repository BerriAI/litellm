//! Difference hooks of the "OpenAI compatible, with differences" providers (§7.4.4). A hook only
//! rewrites the protocol layer; it never touches billing, limits or routing, never adds a
//! parameter outside the support table (the parameter check runs again after it), never changes
//! the meaning of normalized usage and never bypasses `UrlPolicy`. Request rewrites are Task 11b,
//! response rewrites Task 39.

use std::collections::BTreeMap;

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::Endpoint;
use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::{Extra, Nullable, chat, completions, embeddings, messages, responses};
use serde_json::value::RawValue;
use url::Url;

use crate::spec::ValidatedSpec;

mod deepseek;
mod fireworks_ai;
mod groq;
mod mistral;
mod together_ai;
mod xai;

pub use mistral::MAGISTRAL_REASONING_PROMPT;

/// The compile-time hook table, keyed by the id a spec's `quirks` names.
pub type QuirkRegistry = phf::Map<&'static str, &'static dyn CompatQuirks>;

/// What a hook sees of the call.
#[derive(Debug, Clone, Copy)]
pub struct QuirkCx<'a> {
    pub spec: &'a ValidatedSpec,
    pub protocol: Protocol,
    pub model: &'a str,
}

/// The upstream request after the parameter matrix.
pub struct UpstreamRequest {
    pub body: FrozenBody,
    pub headers: HeaderMap,
}

pub enum UpstreamResponse {
    Chat(chat::Response),
    Messages(messages::Response),
    Responses(responses::Response),
    Completions(completions::Response),
    Embeddings(embeddings::Response),
}

pub enum UpstreamChunk {
    Chat(chat::Chunk),
    Messages(messages::StreamEvent),
    Responses(responses::StreamEvent),
    Completions(completions::Chunk),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkAction {
    Keep,
    Drop,
}

/// The fields a hook rewrote, written to the trace; lossy ones feed the lossy counter.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuirkReport {
    pub rewritten: Vec<&'static str>,
    pub lossy: Vec<&'static str>,
}

impl QuirkReport {
    pub const NONE: QuirkReport = QuirkReport {
        rewritten: Vec::new(),
        lossy: Vec::new(),
    };
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("quirk hook `{quirk}` failed: {reason}")]
pub struct QuirkError {
    pub quirk: &'static str,
    pub reason: String,
}

/// Provider-specific usage fields named by the spec's `usage.extras` (ADR-001).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageExtras {
    pub counts: BTreeMap<String, u64>,
}

pub trait CompatQuirks: Send + Sync {
    fn id(&self) -> &'static str;
    fn protocols(&self) -> ProtocolSet;

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        _req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        Ok(QuirkReport::NONE)
    }

    fn rewrite_response(
        &self,
        _cx: &QuirkCx<'_>,
        _resp: &mut UpstreamResponse,
    ) -> Result<QuirkReport, QuirkError> {
        Ok(QuirkReport::NONE)
    }

    fn rewrite_chunk(
        &self,
        _cx: &QuirkCx<'_>,
        _chunk: &mut UpstreamChunk,
    ) -> Result<ChunkAction, QuirkError> {
        Ok(ChunkAction::Keep)
    }

    /// Runs before the spec's `errors.rules`; `None` falls back to them.
    fn classify_error(
        &self,
        _cx: &QuirkCx<'_>,
        _status: u16,
        _headers: &HeaderMap,
        _body: &[u8],
    ) -> Option<UpstreamErrorClass> {
        None
    }

    fn usage_extras(&self, _raw: &RawValue) -> Result<UsageExtras, QuirkError> {
        Ok(UsageExtras::default())
    }

    /// A per-model URL; the result still goes through `UrlPolicy` and the credential origin.
    fn resolve_url(&self, _cx: &QuirkCx<'_>, _endpoint: &Endpoint) -> Option<Url> {
        None
    }
}

/// The hooks of the built-in `compat_quirks` specs (§7.3.8 #8, #10–14).
pub static BUILTIN_QUIRKS: QuirkRegistry = phf::phf_map! {
    "mistral" => &mistral::MISTRAL,
    "deepseek" => &deepseek::DEEPSEEK,
    "xai" => &xai::XAI,
    "groq" => &groq::GROQ,
    "fireworks_ai" => &fireworks_ai::FIREWORKS_AI,
    "together_ai" => &together_ai::TOGETHER_AI,
};

pub fn builtin_registry() -> &'static QuirkRegistry {
    &BUILTIN_QUIRKS
}

fn chat_mut(req: &mut UpstreamRequest) -> Option<&mut chat::Request> {
    match &mut req.body {
        FrozenBody::Chat(body) => Some(body),
        _ => None,
    }
}

fn content_of(quirk: &'static str, m: &chat::Message) -> Result<Option<chat::Content>, QuirkError> {
    m.parsed_content().map_err(|e| QuirkError {
        quirk,
        reason: format!("a {} message has unreadable content: {e}", m.role),
    })
}

fn set_content(
    quirk: &'static str,
    m: &mut chat::Message,
    content: &chat::Content,
) -> Result<(), QuirkError> {
    let raw = serde_json::value::to_raw_value(content).map_err(|e| QuirkError {
        quirk,
        reason: format!("cannot encode a {} message: {e}", m.role),
    })?;
    m.content = Nullable::Value(raw);
    Ok(())
}

/// Absent, `null`, `""` or `[]`.
fn is_falsy_content(m: &chat::Message) -> bool {
    match &m.content {
        Nullable::Absent | Nullable::Null => true,
        Nullable::Value(raw) => matches!(raw.get().trim(), "\"\"" | "[]"),
    }
}

/// The wire `type` of a content part.
fn part_type(part: &chat::ContentPart) -> &str {
    match part {
        chat::ContentPart::Text { .. } => "text",
        chat::ContentPart::ImageUrl { .. } => "image_url",
        chat::ContentPart::VideoUrl { .. } => "video_url",
        chat::ContentPart::InputAudio { .. } => "input_audio",
        chat::ContentPart::File { .. } => "file",
        chat::ContentPart::Document { .. } => "document",
        chat::ContentPart::Refusal { .. } => "refusal",
        chat::ContentPart::Other(value) => value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown"),
    }
}

/// Drops `strict` from every tool and its function; whether any was set.
fn without_strict(tools: Option<&mut [chat::Tool]>) -> bool {
    tools.into_iter().flatten().fold(false, |found, tool| {
        let on_tool = tool.extra.remove("strict").is_some();
        let on_function = tool
            .function
            .as_mut()
            .is_some_and(|function| function.strict.take().is_some());
        on_tool || on_function || found
    })
}

/// The tool a response format is sent as to an upstream that cannot take one (`json_tool_call`,
/// the reference's `RESPONSE_FORMAT_TOOL_NAME`).
const JSON_TOOL: &str = "json_tool_call";

fn json_tool(schema: Box<RawValue>) -> chat::Tool {
    chat::Tool {
        kind: "function".to_owned(),
        function: Some(chat::FunctionDef {
            name: JSON_TOOL.to_owned(),
            description: None,
            parameters: Some(schema),
            strict: None,
            extra: Extra::new(),
        }),
        extra: Extra::new(),
    }
}
