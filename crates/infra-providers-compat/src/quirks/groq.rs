//! Groq (https://console.groq.com/docs/structured-outputs, checked 2026-11-03): only the models
//! listed there take a `json_schema` response format, so for the others the schema becomes a
//! forced function tool; structured output cannot stream, so a streamed request with a response
//! format is sent unstreamed (the adapter streams the complete response back).

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::chat::{self, NamedToolChoice, ToolChoice, ToolChoiceFunction};
use litellm_protocol::{Extra, Nullable};
use serde_json::{Value, json};

use super::{
    ChunkAction, CompatQuirks, JSON_TOOL, QuirkCx, QuirkError, QuirkReport, UpstreamChunk,
    UpstreamRequest, UpstreamResponse, chat_chunk, chat_mut, chat_response, context_window_class,
    json_tool, reasoning_to_content, refuse_reserved_tool, restore_json_tool,
};

const ID: &str = "groq";
const NATIVE_JSON_SCHEMA: [&str; 5] = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-safeguard-20b",
    "qwen/qwen3.8-27b",
    "meta-models/muse-spark-open",
];

pub struct Groq;

pub static GROQ: Groq = Groq;

impl CompatQuirks for Groq {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        refuse_reserved_tool(ID, body.tools.as_deref())?;
        let mut report = QuirkReport::default();
        if body.response_format.is_none() {
            return Ok(report);
        }
        if body.stream == Some(true) {
            body.stream = Some(false);
            body.stream_options = None;
            report.rewritten.push("stream");
        }
        if !NATIVE_JSON_SCHEMA.contains(&cx.model) && schema_as_tool(body)? {
            report
                .rewritten
                .extend(["response_format", "tools", "tool_choice"]);
        }
        Ok(report)
    }

    fn rewrite_response(
        &self,
        _cx: &QuirkCx<'_>,
        resp: &mut UpstreamResponse,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(resp) = chat_response(resp) else {
            return Ok(QuirkReport::NONE);
        };
        let mut report = QuirkReport::default();
        if restore_json_tool(resp) {
            report.rewritten.push("tool_calls");
        }
        let renamed = resp.choices.iter_mut().fold(false, |renamed, choice| {
            let message = &mut choice.message;
            reasoning_to_content(&mut message.extra, &mut message.reasoning_content) || renamed
        });
        if renamed {
            report.rewritten.push("reasoning_content");
        }
        if known_tier(&mut resp.service_tier) {
            report.rewritten.push("service_tier");
        }
        if keep_request_id(&mut resp.extra) {
            report.rewritten.push("x_groq");
        }
        Ok(report)
    }

    fn rewrite_chunk(
        &self,
        _cx: &QuirkCx<'_>,
        chunk: &mut UpstreamChunk,
    ) -> Result<ChunkAction, QuirkError> {
        let Some(chunk) = chat_chunk(chunk) else {
            return Ok(ChunkAction::Keep);
        };
        for choice in &mut chunk.choices {
            let delta = &mut choice.delta;
            reasoning_to_content(&mut delta.extra, &mut delta.reasoning_content);
        }
        known_tier(&mut chunk.service_tier);
        keep_request_id(&mut chunk.extra);
        Ok(ChunkAction::Keep)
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
}

/// A `json_schema` response format becomes the only tool, and the model is made to call it.
fn schema_as_tool(body: &mut chat::Request) -> Result<bool, QuirkError> {
    let Some(schema) = body
        .response_format
        .as_ref()
        .and_then(|format| format.json_schema.as_ref())
        .and_then(|json| json.schema.clone())
    else {
        return Ok(false);
    };
    if body.tools.as_ref().is_some_and(|tools| !tools.is_empty()) {
        return Err(QuirkError {
            quirk: ID,
            reason: "this model takes structured output only through a tool, which cannot be \
                     combined with the request's own tools"
                .to_owned(),
        });
    }
    body.response_format = None;
    body.tools = Some(vec![json_tool(schema)]);
    body.tool_choice = Some(ToolChoice::Named(NamedToolChoice {
        kind: "function".to_owned(),
        function: ToolChoiceFunction {
            name: JSON_TOOL.to_owned(),
            extra: Extra::new(),
        },
        extra: Extra::new(),
    }));
    Ok(true)
}

const SERVICE_TIERS: [&str; 3] = ["auto", "default", "flex"];

/// `x_groq` keeps the request id and nothing else.
fn keep_request_id(extra: &mut Extra) -> bool {
    let Some(original) = extra.remove("x_groq") else {
        return false;
    };
    if let Some(id) = original.get("id").and_then(Value::as_str) {
        extra.insert("x_groq".to_owned(), json!({ "id": id }));
    }
    true
}

/// A tier outside the OpenAI set is `auto`.
fn known_tier(tier: &mut Nullable<String>) -> bool {
    let unknown = tier
        .value()
        .is_some_and(|name| !SERVICE_TIERS.contains(&name.as_str()));
    if unknown {
        *tier = Nullable::Value("auto".to_owned());
    }
    unknown
}
