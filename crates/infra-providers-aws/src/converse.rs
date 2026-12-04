//! Chat over the Converse API (`/converse`, `/converse-stream`): the request each chat request
//! becomes, the reply it reads and the chunks of an event-stream. `cache_control` becomes a
//! `cachePoint` block after the content it marks, system and developer messages become `system`
//! blocks, tool results become `toolResult` blocks of a user message, and neighbouring messages of
//! one role are merged (Converse requires alternating roles). Images and documents must be inline
//! base64: the gateway fetches no URL for the upstream.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::normalize::{BedrockConverseUsage, CacheWriteTtl};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_providers_core::betas::{self, PARAM_ANTHROPIC_BETA};
use litellm_ports::provider::{Call, DeploymentView, Outcome, UpstreamError, upstream_model_of};
use litellm_protocol::{ContentSource, Extra, Nullable, chat};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::event_stream::{Accepted, Dialect, Event, parse};
use crate::transport::{ACCEPT_EVENT_STREAM, ACCEPT_JSON, Attempt, MAX_RESPONSE_BYTES};
use crate::{
    BedrockAdapter, Meta, chat_supported, check_params, default_max_tokens, is_claude, malformed,
    refused, smaller, unexpressible,
};

const ASSISTANT: &str = "assistant";
const USER: &str = "user";
const FUNCTION: &str = "function";
/// The provider of the beta header catalog whose column Converse follows.
const PROVIDER_BEDROCK_CONVERSE: &str = "bedrock_converse";
const OBJECT_COMPLETION: &str = "chat.completion";
const OBJECT_CHUNK: &str = "chat.completion.chunk";
const MAX_TOOL_CALLS: u32 = 1024;
const MAX_TOOL_NAME_BYTES: usize = 64;
const THINKING_LOW: u64 = 1024;
const THINKING_MEDIUM: u64 = 2048;
const THINKING_HIGH: u64 = 4096;
/// Request fields the gateway answers itself; none of them reaches the upstream.
const GATEWAY_LEVEL: [&str; 5] = [
    "stream_options",
    "user",
    "store",
    "metadata",
    "service_tier",
];

#[derive(Serialize)]
struct CachePoint {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    ttl: Option<&'static str>,
}

#[derive(Serialize)]
struct ByteSource {
    bytes: String,
}

#[derive(Serialize)]
struct WireImage {
    format: &'static str,
    source: ByteSource,
}

#[derive(Serialize)]
struct WireDocument {
    format: &'static str,
    name: String,
    source: ByteSource,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireToolUse {
    tool_use_id: String,
    name: String,
    input: Value,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireToolResult {
    tool_use_id: String,
    content: Vec<ToolResultBlock>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum ToolResultBlock {
    Text(String),
    Image(WireImage),
}

#[derive(Serialize)]
struct ReasoningText {
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    signature: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum WireReasoning {
    ReasoningText(ReasoningText),
    RedactedContent(String),
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum WireBlock {
    Text(String),
    Image(WireImage),
    Document(WireDocument),
    ToolUse(WireToolUse),
    ToolResult(WireToolResult),
    ReasoningContent(WireReasoning),
    CachePoint(CachePoint),
}

#[derive(Serialize)]
struct WireMessage {
    role: &'static str,
    content: Vec<WireBlock>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum SystemBlock {
    Text(String),
    CachePoint(CachePoint),
}

#[derive(Serialize, Default)]
#[serde(rename_all = "camelCase")]
struct InferenceConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequences: Option<Vec<String>>,
}

impl InferenceConfig {
    fn is_empty(&self) -> bool {
        self.max_tokens.is_none()
            && self.temperature.is_none()
            && self.top_p.is_none()
            && self.stop_sequences.is_none()
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum Schema {
    Declared(Box<RawValue>),
    Empty(Value),
}

#[derive(Serialize)]
struct InputSchema {
    json: Schema,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolSpec {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    input_schema: InputSchema,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum ToolEntry {
    ToolSpec(ToolSpec),
    CachePoint(CachePoint),
}

#[derive(Serialize)]
struct Empty {}

#[derive(Serialize)]
struct NamedTool {
    name: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum WireToolChoice {
    Auto(Empty),
    Any(Empty),
    Tool(NamedTool),
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolConfig {
    tools: Vec<ToolEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<WireToolChoice>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ConverseBody {
    messages: Vec<WireMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    system: Vec<SystemBlock>,
    #[serde(skip_serializing_if = "InferenceConfig::is_empty")]
    inference_config: InferenceConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_config: Option<ToolConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    additional_model_request_fields: Option<Map<String, Value>>,
}

/// What building a request learns besides the body: the TTL of a `cachePoint` decides which
/// cache-write meter `cacheWriteInputTokens` is counted under.
struct Cx {
    one_hour: bool,
}

fn cache_point(control: &Value, cx: &mut Cx) -> Result<CachePoint, UpstreamError> {
    if control.get("type").and_then(Value::as_str) != Some("ephemeral") {
        return Err(unexpressible("cache_control"));
    }
    let ttl = match control.get("ttl") {
        None | Some(Value::Null) => None,
        Some(Value::String(ttl)) if ttl == "5m" => None,
        Some(Value::String(ttl)) if ttl == "1h" => {
            cx.one_hour = true;
            Some("1h")
        }
        Some(_) => return Err(unexpressible("cache_control_ttl")),
    };
    Ok(CachePoint {
        kind: "default",
        ttl,
    })
}

fn data_url(url: &str) -> Option<(&str, &str)> {
    let (mime, data) = url.strip_prefix("data:")?.split_once(";base64,")?;
    (!data.is_empty()).then_some((mime, data))
}

fn image_format(mime: &str) -> Option<&'static str> {
    match mime {
        "image/png" => Some("png"),
        "image/jpeg" | "image/jpg" => Some("jpeg"),
        "image/gif" => Some("gif"),
        "image/webp" => Some("webp"),
        _ => None,
    }
}

fn document_format(mime: &str) -> Option<&'static str> {
    match mime {
        "application/pdf" => Some("pdf"),
        "text/csv" => Some("csv"),
        "application/msword" => Some("doc"),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => Some("docx"),
        "application/vnd.ms-excel" => Some("xls"),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => Some("xlsx"),
        "text/html" => Some("html"),
        "text/plain" => Some("txt"),
        "text/markdown" => Some("md"),
        _ => None,
    }
}

/// Converse accepts alphanumerics, single spaces, hyphens, parentheses and square brackets in a
/// document name.
fn document_name(name: Option<&str>) -> String {
    let kept: String = name
        .unwrap_or_default()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '(' | ')' | '[' | ']'))
        .collect();
    let name = kept.split_whitespace().collect::<Vec<_>>().join(" ");
    if name.is_empty() {
        "document".to_owned()
    } else {
        name
    }
}

/// Converse accepts `[a-zA-Z0-9_-]{1,64}` as a tool use id; the same rewrite runs on the call
/// and on its result, so the two keep matching.
fn tool_id(id: &str) -> String {
    let id: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(MAX_TOOL_NAME_BYTES)
        .collect();
    if id.is_empty() { "_".to_owned() } else { id }
}

fn valid_tool_name(name: &str) -> bool {
    (1..=MAX_TOOL_NAME_BYTES).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn image_of(url: &chat::MediaUrl) -> Result<WireImage, UpstreamError> {
    let url = match url {
        chat::MediaUrl::Url(url) => url.as_str(),
        chat::MediaUrl::Params(params) => params.url.as_str(),
    };
    let (mime, data) = data_url(url).ok_or_else(|| unexpressible("image_url"))?;
    Ok(WireImage {
        format: image_format(mime).ok_or_else(|| unexpressible("image_media_type"))?,
        source: ByteSource {
            bytes: data.to_owned(),
        },
    })
}

fn document(mime: &str, data: &str, name: Option<&str>) -> Result<WireDocument, UpstreamError> {
    Ok(WireDocument {
        format: document_format(mime).ok_or_else(|| unexpressible("document_media_type"))?,
        name: document_name(name),
        source: ByteSource {
            bytes: data.to_owned(),
        },
    })
}

fn text_block(text: String) -> Vec<WireBlock> {
    if text.is_empty() {
        Vec::new()
    } else {
        vec![WireBlock::Text(text)]
    }
}

fn part_blocks(part: chat::ContentPart, cx: &mut Cx) -> Result<Vec<WireBlock>, UpstreamError> {
    match part {
        chat::ContentPart::Text {
            text,
            cache_control,
            ..
        } => {
            let mut blocks = text_block(text);
            if let Some(control) = cache_control {
                blocks.push(WireBlock::CachePoint(cache_point(&control, cx)?));
            }
            Ok(blocks)
        }
        chat::ContentPart::ImageUrl { image_url, .. } => {
            Ok(vec![WireBlock::Image(image_of(&image_url)?)])
        }
        chat::ContentPart::File { file, .. } => {
            let (mime, data) = file
                .file_data
                .as_deref()
                .and_then(data_url)
                .ok_or_else(|| unexpressible("file_data"))?;
            Ok(vec![WireBlock::Document(document(
                mime,
                data,
                file.filename.as_deref(),
            )?)])
        }
        chat::ContentPart::Document { source, title, .. } => match *source {
            ContentSource::Base64 {
                media_type, data, ..
            } => Ok(vec![WireBlock::Document(document(
                &media_type,
                &data,
                title.as_deref(),
            )?)]),
            _ => Err(unexpressible("document_source")),
        },
        chat::ContentPart::Refusal { refusal, .. } => Ok(text_block(refusal)),
        _ => Err(unexpressible("content_part")),
    }
}

fn parsed_content(
    content: &Nullable<Box<RawValue>>,
) -> Result<Option<chat::Content>, UpstreamError> {
    content
        .value()
        .map(|raw| serde_json::from_str(raw.get()).map_err(|_| unexpressible("content")))
        .transpose()
}

fn content_blocks(
    content: &Nullable<Box<RawValue>>,
    cx: &mut Cx,
) -> Result<Vec<WireBlock>, UpstreamError> {
    match parsed_content(content)? {
        None => Ok(Vec::new()),
        Some(chat::Content::Text(text)) => Ok(text_block(text)),
        Some(chat::Content::Parts(parts)) => {
            let mut blocks = Vec::with_capacity(parts.len());
            for part in parts {
                blocks.extend(part_blocks(part, cx)?);
            }
            Ok(blocks)
        }
    }
}

/// A `cache_control` the client put on the message itself.
fn message_cache(message: &chat::Message, cx: &mut Cx) -> Result<Option<WireBlock>, UpstreamError> {
    message
        .extra
        .get("cache_control")
        .map(|control| cache_point(control, cx).map(WireBlock::CachePoint))
        .transpose()
}

fn tool_input(arguments: &str) -> Result<Value, UpstreamError> {
    if arguments.trim().is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    match serde_json::from_str::<Value>(arguments) {
        Ok(object @ Value::Object(_)) => Ok(object),
        _ => Err(unexpressible("tool_call_arguments")),
    }
}

fn assistant_blocks(message: &chat::Message, cx: &mut Cx) -> Result<Vec<WireBlock>, UpstreamError> {
    let mut blocks = Vec::new();
    for block in message.thinking_blocks.iter().flatten() {
        match block {
            chat::ThinkingBlock::Thinking {
                thinking: Some(text),
                signature,
                ..
            } => blocks.push(WireBlock::ReasoningContent(WireReasoning::ReasoningText(
                ReasoningText {
                    text: text.clone(),
                    signature: signature.clone(),
                },
            ))),
            chat::ThinkingBlock::RedactedThinking {
                data: Some(data), ..
            } => blocks.push(WireBlock::ReasoningContent(WireReasoning::RedactedContent(
                data.clone(),
            ))),
            _ => return Err(unexpressible("thinking_block")),
        }
    }
    blocks.extend(content_blocks(&message.content, cx)?);
    for call in message.tool_calls.iter().flatten() {
        if call.kind != FUNCTION {
            return Err(unexpressible("tool_call_type"));
        }
        blocks.push(WireBlock::ToolUse(WireToolUse {
            tool_use_id: tool_id(&call.id),
            name: call.function.name.clone(),
            input: tool_input(&call.function.arguments)?,
        }));
    }
    blocks.extend(message_cache(message, cx)?);
    Ok(blocks)
}

fn tool_result_content(
    content: &Nullable<Box<RawValue>>,
) -> Result<Vec<ToolResultBlock>, UpstreamError> {
    match parsed_content(content)? {
        None => Ok(vec![ToolResultBlock::Text(String::new())]),
        Some(chat::Content::Text(text)) => Ok(vec![ToolResultBlock::Text(text)]),
        Some(chat::Content::Parts(parts)) => parts
            .into_iter()
            .map(|part| match part {
                chat::ContentPart::Text { text, .. } => Ok(ToolResultBlock::Text(text)),
                chat::ContentPart::ImageUrl { image_url, .. } => {
                    Ok(ToolResultBlock::Image(image_of(&image_url)?))
                }
                _ => Err(unexpressible("tool_result_part")),
            })
            .collect(),
    }
}

fn tool_result_blocks(
    message: &chat::Message,
    cx: &mut Cx,
) -> Result<Vec<WireBlock>, UpstreamError> {
    let id = message
        .tool_call_id
        .as_deref()
        .ok_or_else(|| unexpressible("tool_call_id"))?;
    let mut blocks = vec![WireBlock::ToolResult(WireToolResult {
        tool_use_id: tool_id(id),
        content: tool_result_content(&message.content)?,
    })];
    blocks.extend(message_cache(message, cx)?);
    Ok(blocks)
}

fn system_blocks(blocks: Vec<WireBlock>) -> Result<Vec<SystemBlock>, UpstreamError> {
    blocks
        .into_iter()
        .map(|block| match block {
            WireBlock::Text(text) => Ok(SystemBlock::Text(text)),
            WireBlock::CachePoint(point) => Ok(SystemBlock::CachePoint(point)),
            _ => Err(unexpressible("system_content")),
        })
        .collect()
}

fn push(messages: &mut Vec<WireMessage>, role: &'static str, blocks: Vec<WireBlock>) {
    if blocks.is_empty() {
        return;
    }
    match messages.last_mut() {
        Some(last) if last.role == role => last.content.extend(blocks),
        _ => messages.push(WireMessage {
            role,
            content: blocks,
        }),
    }
}

fn convert_messages(
    messages: &[chat::Message],
    cx: &mut Cx,
) -> Result<(Vec<SystemBlock>, Vec<WireMessage>), UpstreamError> {
    let mut system = Vec::new();
    let mut wire = Vec::new();
    for message in messages {
        match message.role.as_str() {
            "system" | "developer" => {
                system.extend(system_blocks(content_blocks(&message.content, cx)?)?);
            }
            USER => {
                let mut blocks = content_blocks(&message.content, cx)?;
                blocks.extend(message_cache(message, cx)?);
                push(&mut wire, USER, blocks);
            }
            ASSISTANT => push(&mut wire, ASSISTANT, assistant_blocks(message, cx)?),
            "tool" => push(&mut wire, USER, tool_result_blocks(message, cx)?),
            _ => return Err(unexpressible("role")),
        }
    }
    Ok((system, wire))
}

fn wire_tool_choice(
    choice: Option<&chat::ToolChoice>,
) -> Result<Option<WireToolChoice>, UpstreamError> {
    match choice {
        None => Ok(None),
        Some(chat::ToolChoice::Mode(mode)) => match mode.as_str() {
            "auto" => Ok(Some(WireToolChoice::Auto(Empty {}))),
            "required" => Ok(Some(WireToolChoice::Any(Empty {}))),
            _ => Err(unexpressible("tool_choice")),
        },
        Some(chat::ToolChoice::Named(named)) => Ok(Some(WireToolChoice::Tool(NamedTool {
            name: named.function.name.clone(),
        }))),
        Some(chat::ToolChoice::Other(_)) => Err(unexpressible("tool_choice")),
    }
}

fn tool_config(req: &chat::Request, cx: &mut Cx) -> Result<Option<ToolConfig>, UpstreamError> {
    let choice = req.tool_choice.as_ref();
    if matches!(choice, Some(chat::ToolChoice::Mode(mode)) if mode == "none") {
        return Ok(None);
    }
    let Some(tools) = req.tools.as_deref().filter(|tools| !tools.is_empty()) else {
        return Ok(None);
    };
    let mut entries = Vec::with_capacity(tools.len());
    for tool in tools {
        let function = tool
            .function
            .as_ref()
            .filter(|_| tool.kind == FUNCTION)
            .ok_or_else(|| unexpressible("tools"))?;
        if !valid_tool_name(&function.name) {
            return Err(unexpressible("tool_name"));
        }
        entries.push(ToolEntry::ToolSpec(ToolSpec {
            name: function.name.clone(),
            description: function.description.clone().filter(|text| !text.is_empty()),
            input_schema: InputSchema {
                json: function.parameters.clone().map_or_else(
                    || Schema::Empty(json!({ "type": "object", "properties": {} })),
                    Schema::Declared,
                ),
            },
        }));
        if let Some(control) = tool.extra.get("cache_control") {
            entries.push(ToolEntry::CachePoint(cache_point(control, cx)?));
        }
    }
    Ok(Some(ToolConfig {
        tools: entries,
        tool_choice: wire_tool_choice(choice)?,
    }))
}

fn thinking_of(req: &chat::Request, cap: Option<u64>) -> Result<Option<Value>, UpstreamError> {
    if let Some(thinking) = req.extra.get("thinking") {
        return if thinking.is_object() {
            Ok(Some(thinking.clone()))
        } else {
            Err(unexpressible("thinking"))
        };
    }
    let budget = match req.reasoning_effort.as_deref() {
        None | Some("none") => return Ok(None),
        Some("minimal" | "low") => THINKING_LOW,
        Some("medium") => THINKING_MEDIUM,
        Some("high") => THINKING_HIGH,
        Some(_) => return Err(unexpressible("reasoning_effort")),
    };
    if cap.is_some_and(|cap| budget >= cap) {
        return Err(unexpressible("thinking_budget"));
    }
    Ok(Some(json!({ "type": "enabled", "budget_tokens": budget })))
}

/// `top_k` and `thinking` have no Converse field: they are model-specific request fields, which
/// only Claude's are known.
fn additional_fields(
    req: &chat::Request,
    claude: bool,
    cap: Option<u64>,
    betas: &[String],
) -> Result<Option<Map<String, Value>>, UpstreamError> {
    if !claude {
        return Ok(None);
    }
    let mut fields = Map::new();
    if let Some(top_k) = req.extra.get("top_k") {
        let top_k = top_k.as_u64().ok_or_else(|| unexpressible("top_k"))?;
        fields.insert("top_k".to_owned(), Value::from(top_k));
    }
    if let Some(thinking) = thinking_of(req, cap)? {
        fields.insert("thinking".to_owned(), thinking);
    }
    if !betas.is_empty() {
        fields.insert(PARAM_ANTHROPIC_BETA.to_owned(), Value::from(betas));
    }
    Ok((!fields.is_empty()).then_some(fields))
}

fn stop_list(stop: Option<&chat::Stop>) -> Option<Vec<String>> {
    stop.map(|stop| match stop {
        chat::Stop::One(one) => vec![one.clone()],
        chat::Stop::Many(many) => many.clone(),
    })
}

/// The names of the parameters of a request that reach the upstream or ask for something the
/// adapter cannot do; the gateway-level fields are left out and `n = 1` is the default.
fn chat_params(req: &chat::Request) -> Vec<String> {
    let named = [
        ("temperature", req.temperature.is_some()),
        ("top_p", req.top_p.is_some()),
        ("max_tokens", req.max_tokens.is_some()),
        ("max_completion_tokens", req.max_completion_tokens.is_some()),
        ("stop", req.stop.is_some()),
        ("tools", req.tools.is_some()),
        ("tool_choice", req.tool_choice.is_some()),
        ("parallel_tool_calls", req.parallel_tool_calls.is_some()),
        ("response_format", req.response_format.is_some()),
        ("seed", req.seed.is_some()),
        ("reasoning_effort", req.reasoning_effort.is_some()),
        ("logprobs", req.logprobs.is_some()),
        ("top_logprobs", req.top_logprobs.is_some()),
        ("logit_bias", req.logit_bias.is_some()),
        ("presence_penalty", req.presence_penalty.is_some()),
        ("frequency_penalty", req.frequency_penalty.is_some()),
        ("modalities", req.modalities.is_some()),
        ("audio", req.audio.is_some()),
        ("prediction", req.prediction.is_some()),
        ("web_search_options", req.web_search_options.is_some()),
    ];
    named
        .iter()
        .filter(|(_, set)| *set)
        .map(|(name, _)| (*name).to_owned())
        .chain(req.extra.keys().cloned())
        .chain(req.n.filter(|n| *n != 1).map(|_| "n".to_owned()))
        .filter(|name| !GATEWAY_LEVEL.contains(&name.as_str()))
        .collect()
}

/// The Converse body of `req` and the TTL its cache points write under.
pub(crate) fn build(
    req: &chat::Request,
    d: &DeploymentView<'_>,
    betas: &[String],
) -> Result<(ConverseBody, CacheWriteTtl), UpstreamError> {
    let claude = is_claude(d);
    check_params(&chat_supported(claude), &chat_params(req), d)?;
    let mut cx = Cx { one_hour: false };
    let (system, messages) = convert_messages(&req.messages, &mut cx)?;
    if messages.is_empty() {
        return Err(unexpressible("messages"));
    }
    let cap = smaller(req.max_completion_tokens, req.max_tokens).or_else(|| default_max_tokens(d));
    let body = ConverseBody {
        messages,
        system,
        inference_config: InferenceConfig {
            max_tokens: cap,
            temperature: req.temperature,
            top_p: req.top_p,
            stop_sequences: stop_list(req.stop.as_ref()),
        },
        tool_config: tool_config(req, &mut cx)?,
        additional_model_request_fields: additional_fields(req, claude, cap, betas)?,
    };
    let ttl = if cx.one_hour {
        CacheWriteTtl::OneHour
    } else {
        CacheWriteTtl::FiveMinutes
    };
    Ok((body, ttl))
}

// ---------------------------------------------------------------------------------------------
// The response direction
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Reply {
    output: ReplyOutput,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    usage: Option<BedrockConverseUsage>,
}

#[derive(Deserialize)]
struct ReplyOutput {
    message: ReplyMessage,
}

#[derive(Deserialize)]
struct ReplyMessage {
    #[serde(default)]
    content: Vec<ReplyBlock>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct ReplyBlock {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    tool_use: Option<ReplyToolUse>,
    #[serde(default)]
    reasoning_content: Option<ReplyReasoning>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReplyToolUse {
    tool_use_id: String,
    name: String,
    #[serde(default)]
    input: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReplyReasoning {
    #[serde(default)]
    reasoning_text: Option<ReplyReasoningText>,
    #[serde(default)]
    redacted_content: Option<String>,
}

#[derive(Deserialize)]
struct ReplyReasoningText {
    text: String,
    #[serde(default)]
    signature: Option<String>,
}

/// How Converse stops, as a chat `finish_reason`.
pub(crate) fn finish_reason(stop: Option<&str>) -> &'static str {
    match stop {
        Some("max_tokens" | "model_context_window_exceeded") => "length",
        Some("tool_use") => "tool_calls",
        Some("guardrail_intervened" | "content_filtered") => "content_filter",
        _ => "stop",
    }
}

/// The usage a reply reports; counts the upstream left out settle on the gateway's estimate.
fn domain_usage(usage: Option<&BedrockConverseUsage>, ttl: CacheWriteTtl) -> Usage {
    match usage.map(|usage| usage.normalize(ttl)) {
        Some(Ok(usage)) => usage,
        Some(Err(error)) => {
            tracing::warn!(%error, "bedrock_usage_is_not_normalizable");
            Usage::estimated()
        }
        None => {
            tracing::warn!("bedrock_reply_without_usage");
            Usage::estimated()
        }
    }
}

/// OpenAI-style counts: the prompt includes what the cache served and wrote.
fn wire_usage(usage: &Usage) -> Option<chat::Usage> {
    if usage.usage_source != UsageSource::Upstream {
        return None;
    }
    let prompt = [
        usage.input_uncached,
        usage.cache_read,
        usage.cache_write_5m,
        usage.cache_write_1h,
    ]
    .into_iter()
    .try_fold(0u64, u64::checked_add)?;
    Some(chat::Usage {
        prompt_tokens: Some(prompt),
        completion_tokens: Some(usage.output_text),
        total_tokens: prompt.checked_add(usage.output_text),
        prompt_tokens_details: Some(chat::PromptTokensDetails {
            cached_tokens: Some(usage.cache_read),
            ..chat::PromptTokensDetails::default()
        }),
        ..chat::Usage::default()
    })
}

fn tool_call_of(call: ReplyToolUse) -> chat::ToolCall {
    let arguments = if call.input.is_null() {
        "{}".to_owned()
    } else {
        call.input.to_string()
    };
    chat::ToolCall {
        id: call.tool_use_id,
        kind: FUNCTION.to_owned(),
        function: chat::FunctionCall {
            name: call.name,
            arguments,
            extra: Extra::new(),
        },
        extra: Extra::new(),
    }
}

/// The text of a Converse reply that may hold text blocks only, as a transcription's is: a tool
/// call or reasoning block is a malformed reply, never dropped.
pub(crate) fn transcript_text(bytes: &[u8]) -> Result<String, UpstreamError> {
    let reply: Reply = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let mut text = String::new();
    for block in reply.output.message.content {
        if block.tool_use.is_some() || block.reasoning_content.is_some() {
            return Err(malformed());
        }
        text.push_str(&block.text.ok_or_else(malformed)?);
    }
    Ok(text)
}

/// The chat response of a Converse reply body and the usage it reports.
pub(crate) fn response(
    bytes: &[u8],
    meta: &Meta,
    ttl: CacheWriteTtl,
) -> Result<(chat::Response, Usage), UpstreamError> {
    let reply: Reply = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let usage = domain_usage(reply.usage.as_ref(), ttl);
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut thinking_blocks = Vec::new();
    for block in reply.output.message.content {
        text.push_str(&block.text.unwrap_or_default());
        calls.extend(block.tool_use.map(tool_call_of));
        let Some(reason) = block.reasoning_content else {
            continue;
        };
        match (reason.reasoning_text, reason.redacted_content) {
            (Some(part), _) => {
                reasoning.push_str(&part.text);
                thinking_blocks.push(chat::ThinkingBlock::Thinking {
                    thinking: Some(part.text),
                    signature: part.signature,
                    cache_control: None,
                    extra: Extra::new(),
                });
            }
            (None, Some(data)) => thinking_blocks.push(chat::ThinkingBlock::RedactedThinking {
                data: Some(data),
                cache_control: None,
                extra: Extra::new(),
            }),
            (None, None) => {}
        }
    }
    let content = if text.is_empty() && !calls.is_empty() {
        Nullable::Null
    } else {
        Nullable::Value(text)
    };
    let response = chat::Response {
        id: format!("chatcmpl-{}", meta.id),
        object: OBJECT_COMPLETION.to_owned(),
        created: meta.created,
        model: meta.model.clone(),
        choices: vec![chat::Choice {
            index: 0,
            message: chat::AssistantMessage {
                role: ASSISTANT.to_owned(),
                content,
                refusal: Nullable::Absent,
                tool_calls: (!calls.is_empty()).then_some(calls),
                reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                thinking_blocks: (!thinking_blocks.is_empty()).then_some(thinking_blocks),
                extra: Extra::new(),
            },
            finish_reason: Nullable::Value(finish_reason(reply.stop_reason.as_deref()).to_owned()),
            logprobs: Nullable::Absent,
            extra: Extra::new(),
        }],
        usage: wire_usage(&usage).map_or(Nullable::Absent, Nullable::Value),
        system_fingerprint: Nullable::Absent,
        service_tier: Nullable::Absent,
        extra: Extra::new(),
    };
    Ok((response, usage))
}

// ---------------------------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BlockStart {
    content_block_index: u64,
    #[serde(default)]
    start: Option<StartBody>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StartBody {
    #[serde(default)]
    tool_use: Option<StartToolUse>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StartToolUse {
    tool_use_id: String,
    name: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BlockDelta {
    content_block_index: u64,
    delta: DeltaBody,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DeltaBody {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    tool_use: Option<DeltaToolUse>,
    #[serde(default)]
    reasoning_content: Option<DeltaReasoning>,
}

#[derive(Deserialize)]
struct DeltaToolUse {
    input: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DeltaReasoning {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    signature: Option<String>,
    #[serde(default)]
    redacted_content: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MessageStop {
    #[serde(default)]
    stop_reason: Option<String>,
}

#[derive(Deserialize)]
struct Metadata {
    #[serde(default)]
    usage: Option<BedrockConverseUsage>,
}

/// The chunks of a `/converse-stream` response. Tool call deltas name the tool call by its
/// position, so only the block that is open is remembered.
pub(crate) struct ConverseStream {
    meta: Meta,
    ttl: CacheWriteTtl,
    tool_calls: u32,
    open_tool: Option<(u64, u32)>,
}

impl ConverseStream {
    pub(crate) fn new(meta: Meta, ttl: CacheWriteTtl) -> ConverseStream {
        ConverseStream {
            meta,
            ttl,
            tool_calls: 0,
            open_tool: None,
        }
    }

    fn chunk(&self, delta: chat::Delta, finish: Option<&'static str>) -> chat::Chunk {
        chat::Chunk {
            id: Some(format!("chatcmpl-{}", self.meta.id)),
            object: Some(OBJECT_CHUNK.to_owned()),
            created: Some(self.meta.created),
            model: Some(self.meta.model.clone()),
            choices: vec![chat::ChunkChoice {
                index: 0,
                delta,
                finish_reason: finish
                    .map_or(Nullable::Null, |reason| Nullable::Value(reason.to_owned())),
                logprobs: Nullable::Absent,
                extra: Extra::new(),
            }],
            usage: Nullable::Absent,
            system_fingerprint: Nullable::Absent,
            service_tier: Nullable::Absent,
            extra: Extra::new(),
        }
    }

    fn tool_delta(
        &self,
        index: u32,
        id: Option<String>,
        name: Option<String>,
        arguments: String,
    ) -> chat::Chunk {
        let call = chat::ToolCallDelta {
            index,
            kind: id.is_some().then(|| FUNCTION.to_owned()),
            id,
            function: Some(chat::FunctionCallDelta {
                name,
                arguments: Some(arguments),
                extra: Extra::new(),
            }),
            extra: Extra::new(),
        };
        self.chunk(
            chat::Delta {
                tool_calls: Some(vec![call]),
                ..chat::Delta::default()
            },
            None,
        )
    }

    fn block_start(&mut self, start: BlockStart) -> Result<Accepted<chat::Chunk>, UpstreamError> {
        let Some(tool) = start.start.and_then(|body| body.tool_use) else {
            return Ok(Accepted::nothing());
        };
        if self.tool_calls >= MAX_TOOL_CALLS {
            return Err(malformed());
        }
        let index = self.tool_calls;
        self.tool_calls += 1;
        self.open_tool = Some((start.content_block_index, index));
        Ok(Accepted::one(self.tool_delta(
            index,
            Some(tool.tool_use_id),
            Some(tool.name),
            String::new(),
        )))
    }

    fn block_delta(&mut self, delta: BlockDelta) -> Result<Accepted<chat::Chunk>, UpstreamError> {
        let body = delta.delta;
        if let Some(text) = body.text.filter(|text| !text.is_empty()) {
            return Ok(Accepted::one(self.chunk(
                chat::Delta {
                    content: Nullable::Value(text),
                    ..chat::Delta::default()
                },
                None,
            )));
        }
        if let Some(tool) = body.tool_use {
            let (block, index) = self.open_tool.ok_or_else(malformed)?;
            if block != delta.content_block_index {
                return Err(malformed());
            }
            return Ok(Accepted::one(
                self.tool_delta(index, None, None, tool.input),
            ));
        }
        let Some(reason) = body.reasoning_content else {
            return Ok(Accepted::nothing());
        };
        let reasoning_delta = match (reason.text, reason.signature, reason.redacted_content) {
            (Some(text), _, _) => chat::Delta {
                reasoning_content: Some(text.clone()),
                thinking_blocks: Some(vec![chat::ThinkingBlock::Thinking {
                    thinking: Some(text),
                    signature: None,
                    cache_control: None,
                    extra: Extra::new(),
                }]),
                ..chat::Delta::default()
            },
            (None, Some(signature), _) => chat::Delta {
                thinking_blocks: Some(vec![chat::ThinkingBlock::Thinking {
                    thinking: None,
                    signature: Some(signature),
                    cache_control: None,
                    extra: Extra::new(),
                }]),
                ..chat::Delta::default()
            },
            (None, None, Some(data)) => chat::Delta {
                thinking_blocks: Some(vec![chat::ThinkingBlock::RedactedThinking {
                    data: Some(data),
                    cache_control: None,
                    extra: Extra::new(),
                }]),
                ..chat::Delta::default()
            },
            (None, None, None) => return Ok(Accepted::nothing()),
        };
        Ok(Accepted::one(self.chunk(reasoning_delta, None)))
    }
}

impl Dialect for ConverseStream {
    type Chunk = chat::Chunk;

    fn accept(&mut self, event: &Event) -> Result<Accepted<chat::Chunk>, UpstreamError> {
        match event.name.as_str() {
            "messageStart" => Ok(Accepted::one(self.chunk(
                chat::Delta {
                    role: Nullable::Value(ASSISTANT.to_owned()),
                    ..chat::Delta::default()
                },
                None,
            ))),
            "contentBlockStart" => self.block_start(parse(&event.payload)?),
            "contentBlockDelta" => self.block_delta(parse(&event.payload)?),
            "contentBlockStop" => {
                self.open_tool = None;
                Ok(Accepted::nothing())
            }
            "messageStop" => {
                let stop: MessageStop = parse(&event.payload)?;
                Ok(Accepted::one(self.chunk(
                    chat::Delta::default(),
                    Some(finish_reason(stop.stop_reason.as_deref())),
                )))
            }
            "metadata" => {
                let metadata: Metadata = parse(&event.payload)?;
                Ok(Accepted {
                    items: Vec::new(),
                    done: Some(domain_usage(metadata.usage.as_ref(), self.ttl)),
                })
            }
            _ => Ok(Accepted::nothing()),
        }
    }

    fn carries_content(chunk: &chat::Chunk) -> bool {
        chunk.carries_content()
    }
}

// ---------------------------------------------------------------------------------------------
// The call
// ---------------------------------------------------------------------------------------------

impl BedrockAdapter {
    pub(crate) async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let requested = betas::requested(
            call.deployment,
            call.client_headers.anthropic_beta.as_deref(),
        );
        let placed = betas::place(&*self.betas, PROVIDER_BEDROCK_CONVERSE, &requested);
        let (body, ttl) = build(&call.request, call.deployment, &placed.body)?;
        let streaming = call.request.stream == Some(true);
        let bytes = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let (action, accept) = if streaming {
            ("converse-stream", ACCEPT_EVENT_STREAM)
        } else {
            ("converse", ACCEPT_JSON)
        };
        let out = self
            .outbound(&attempt, &model, action, Bytes::from(bytes), accept)
            .await?;
        let meta = Meta::new(&self.deps, &model);
        if streaming {
            let stream = self
                .open_stream(out, &attempt, ConverseStream::new(meta, ttl))
                .await?;
            return Ok(Outcome::Stream(stream));
        }
        let bytes = self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        let (response, usage) = response(&bytes, &meta, ttl)?;
        Ok(Outcome::Complete(response, usage))
    }
}
