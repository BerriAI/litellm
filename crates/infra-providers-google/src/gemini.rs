//! The Gemini `generateContent` conversion both adapters share, and `GeminiAdapter`: the Gemini
//! API of Google AI Studio (design §7.3.8 #7). Chat is `POST /v1beta/models/{model}:generateContent`
//! and `:streamGenerateContent?alt=sse`, embeddings `:batchEmbedContents`, authenticated with the
//! API key in `x-goog-api-key`.
//!
//! Google speaks proto JSON: responses are read in either spelling (`finishReason` and
//! `finish_reason`). A `thoughtSignature` is replayable only to Gemini: it leaves the adapter
//! tagged `gemini1:` (on the tool call that carries it, in Google's `extra_content.google` shape,
//! or in a `thinking` block when it rides on text) and is sent back only when the tag is there.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::HeaderName;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{SearchTier, ServerToolKind, Usage, UsageSource};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CostBoundProvider, DeploymentView,
    EmbeddingsProvider, FrozenRequest, Outcome, ParamMatrix, Protocol, ProtocolSet, Provider,
    ProviderId, ProviderPorts, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::generate_content::{
    Blob, Content, FunctionCall, GenerationConfig, Part, ThinkingConfig, Tool,
};
use litellm_protocol::{Extra, Nullable, chat, embeddings, generate_content};
use litellm_util::framer::sse::SseEvent;
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::{
    Attempt, BoundRules, Decoder, GoogleDeps, MAX_RESPONSE_BYTES, Sender, endpoint, error_in_body,
    is_path_token, malformed, refused, smaller, unexpressible,
};

pub const PROVIDER_ID: &str = "gemini";
/// The header that carries the API key.
pub const API_KEY_HEADER: &str = "x-goog-api-key";
/// What a Gemini thought signature leaves the adapter with; one without it is never replayed.
pub const SIGNATURE_PREFIX: &str = "gemini1:";
const ASSISTANT: &str = "assistant";
const OBJECT_COMPLETION: &str = "chat.completion";
const OBJECT_CHUNK: &str = "chat.completion.chunk";
const MODEL_ROLE: &str = "model";
const USER_ROLE: &str = "user";
const GATEWAY_LEVEL: [&str; 5] = [
    "stream_options",
    "user",
    "store",
    "metadata",
    "service_tier",
];
/// The names of the request parameters the conversion forwards.
const FORWARDED: [&str; 18] = [
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "n",
    "stream",
    "tools",
    "tool_choice",
    "response_format",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "reasoning_effort",
    "web_search_options",
    "safety_settings",
    "safetySettings",
];
/// Statuses the Gemini API declares as not billed when received before generation (G5).
pub const PROVEN_ZERO_STATUSES: [u16; 5] = [400, 402, 403, 404, 429];
/// `finishReason` values that stand for a blocked or filtered answer.
const CONTENT_FILTER_REASONS: [&str; 8] = [
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
];
const SAFETY_FIELDS: [&str; 3] = ["category", "threshold", "method"];
const BLOCKED_PROMPT: &str = "content_filter";

/// The parameters a deployment of Gemini accepts.
pub fn param_matrix() -> ParamMatrix {
    ParamMatrix {
        supported: FORWARDED.iter().map(|name| (*name).to_owned()).collect(),
    }
}

/// A Gemini signature as it leaves the adapter.
pub fn tag_signature(signature: &str) -> String {
    format!("{SIGNATURE_PREFIX}{signature}")
}

/// The Gemini signature inside a tagged value; `None` for anything this adapter did not issue.
pub fn untag_signature(value: &str) -> Option<&str> {
    value
        .strip_prefix(SIGNATURE_PREFIX)
        .filter(|signature| !signature.is_empty())
}

// ---------------------------------------------------------------------------------------------
// The request direction
// ---------------------------------------------------------------------------------------------

fn param_names(req: &chat::Request) -> Vec<String> {
    [
        ("temperature", req.temperature.is_some()),
        ("top_p", req.top_p.is_some()),
        ("max_tokens", req.max_tokens.is_some()),
        ("max_completion_tokens", req.max_completion_tokens.is_some()),
        ("stop", req.stop.is_some()),
        ("stream", req.stream.is_some()),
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
    ]
    .into_iter()
    .filter(|(_, set)| *set)
    .map(|(name, _)| name.to_owned())
    .chain(req.extra.keys().cloned())
    .chain(req.n.filter(|n| *n != 1).map(|_| "n".to_owned()))
    .filter(|name| !GATEWAY_LEVEL.contains(&name.as_str()))
    .collect()
}

/// Refuses an unsupported parameter under the `reject` policy; under `drop` it is not forwarded,
/// since the conversion never reads it.
pub fn check_params(req: &chat::Request, d: &DeploymentView<'_>) -> Result<(), UpstreamError> {
    let names = param_names(req);
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    param_matrix()
        .check(&names, d.row.params.unsupported_params)
        .map(drop)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "google_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })
}

fn text_part(text: String) -> Part {
    Part {
        text: Some(text),
        ..Part::default()
    }
}

/// The base64 payload and media type of a `data:<media type>;base64,<payload>` URL.
fn data_url(url: &str) -> Option<(&str, &str)> {
    url.strip_prefix("data:")
        .and_then(|rest| rest.split_once(";base64,"))
        .filter(|(mime, data)| !mime.is_empty() && !data.is_empty())
}

/// An inline `data:` URL as `inlineData`. Any other URL is refused: the call carries the gateway's
/// own credential, so a `gs://` or `https://` URI a client names would be read with the gateway's
/// access (design §7.3.8 #6 and #7 do not allow a pass-through).
fn media_part(url: &chat::MediaUrl) -> Result<Part, UpstreamError> {
    let url = match url {
        chat::MediaUrl::Url(url) => url.as_str(),
        chat::MediaUrl::Params(params) => params.url.as_str(),
    };
    if !url.starts_with("data:") {
        return Err(unexpressible("media_url_scheme"));
    }
    let (mime, data) = data_url(url).ok_or_else(|| unexpressible("data_url"))?;
    Ok(Part {
        inline_data: Some(Blob {
            mime_type: mime.to_owned(),
            data: data.to_owned(),
            extra: Extra::new(),
        }),
        ..Part::default()
    })
}

fn file_part(file: &chat::FileRef) -> Result<Part, UpstreamError> {
    match (&file.file_data, &file.file_id) {
        (Some(data), None) => {
            let (mime, data) = data_url(data).ok_or_else(|| unexpressible("file_data"))?;
            Ok(Part {
                inline_data: Some(Blob {
                    mime_type: mime.to_owned(),
                    data: data.to_owned(),
                    extra: Extra::new(),
                }),
                ..Part::default()
            })
        }
        (None, Some(_)) => Err(unexpressible("file_id")),
        _ => Err(unexpressible("file")),
    }
}

fn user_parts(content: Option<chat::Content>) -> Result<Vec<Part>, UpstreamError> {
    let parts = match content {
        None => return Ok(Vec::new()),
        Some(chat::Content::Text(text)) => {
            return Ok(if text.is_empty() {
                Vec::new()
            } else {
                vec![text_part(text)]
            });
        }
        Some(chat::Content::Parts(parts)) => parts,
    };
    parts
        .into_iter()
        .map(|part| match part {
            chat::ContentPart::Text { text, .. } => Ok(text_part(text)),
            chat::ContentPart::ImageUrl { image_url, .. } => media_part(&image_url),
            chat::ContentPart::VideoUrl { video_url, .. } => media_part(&video_url),
            chat::ContentPart::InputAudio { input_audio, .. } => Ok(Part {
                inline_data: Some(Blob {
                    mime_type: format!("audio/{}", input_audio.format),
                    data: input_audio.data,
                    extra: Extra::new(),
                }),
                ..Part::default()
            }),
            chat::ContentPart::File { file, .. } => file_part(&file),
            _ => Err(unexpressible("content_part")),
        })
        .collect()
}

/// The text of a content that may only be text.
fn plain_text(content: Option<chat::Content>) -> Result<String, UpstreamError> {
    match content {
        None => Ok(String::new()),
        Some(chat::Content::Text(text)) => Ok(text),
        Some(chat::Content::Parts(parts)) => parts
            .into_iter()
            .map(|part| match part {
                chat::ContentPart::Text { text, .. } => Ok(text),
                chat::ContentPart::Refusal { .. } => Ok(String::new()),
                _ => Err(unexpressible("content_part")),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|texts| texts.concat()),
    }
}

/// The Gemini signature a tool call carries in Google's `extra_content.google` shape.
fn call_signature(call: &chat::ToolCall) -> Option<String> {
    call.extra
        .get("extra_content")
        .and_then(|extra| extra.get("google"))
        .and_then(|google| google.get("thought_signature"))
        .and_then(Value::as_str)
        .and_then(untag_signature)
        .map(str::to_owned)
}

/// The first Gemini signature a message's `thinking` blocks carry.
fn thinking_signature(blocks: Option<&[chat::ThinkingBlock]>) -> Option<String> {
    blocks.into_iter().flatten().find_map(|block| match block {
        chat::ThinkingBlock::Thinking {
            signature: Some(signature),
            ..
        } => untag_signature(signature).map(str::to_owned),
        _ => None,
    })
}

fn arguments_of(arguments: &str) -> Result<Option<Box<RawValue>>, UpstreamError> {
    if arguments.trim().is_empty() {
        return Ok(None);
    }
    match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(_)) => RawValue::from_string(arguments.to_owned())
            .map(Some)
            .map_err(|_| unexpressible("tool_call_arguments")),
        _ => Err(unexpressible("tool_call_arguments")),
    }
}

fn model_parts(message: &chat::Message) -> Result<Vec<Part>, UpstreamError> {
    let text = plain_text(
        message
            .parsed_content()
            .map_err(|_| unexpressible("content"))?,
    )?;
    let mut parts = Vec::new();
    if !text.is_empty() {
        parts.push(Part {
            thought_signature: thinking_signature(message.thinking_blocks.as_deref()),
            ..text_part(text)
        });
    }
    for call in message.tool_calls.iter().flatten() {
        parts.push(Part {
            function_call: Some(FunctionCall {
                id: None,
                name: call.function.name.clone(),
                args: arguments_of(&call.function.arguments)?,
                extra: Extra::new(),
            }),
            thought_signature: call_signature(call),
            ..Part::default()
        });
    }
    Ok(parts)
}

/// A tool result as the `functionResponse` of the call it answers; a result that is not a JSON
/// object is wrapped in one.
fn response_part(name: &str, content: Option<chat::Content>) -> Result<Part, UpstreamError> {
    let text = plain_text(content)?;
    let response = match serde_json::from_str::<Value>(&text) {
        Ok(object @ Value::Object(_)) => object,
        _ => json!({ "content": text }),
    };
    let raw = serde_json::to_string(&json!({ "name": name, "response": response }))
        .and_then(RawValue::from_string)
        .map_err(|_| unexpressible("tool_result"))?;
    Ok(Part {
        function_response: Some(raw),
        ..Part::default()
    })
}

/// Adds `parts` to `contents` as one turn of `role`; a turn that follows one of the same role
/// joins it.
fn push_turn(contents: &mut Vec<Content>, role: &'static str, parts: Vec<Part>) {
    if parts.is_empty() {
        return;
    }
    match contents.last_mut() {
        Some(last) if last.role.as_deref() == Some(role) => {
            last.parts.get_or_insert_with(Vec::new).extend(parts);
        }
        _ => contents.push(Content {
            role: Some(role.to_owned()),
            parts: Some(parts),
            extra: Extra::new(),
        }),
    }
}

/// The `systemInstruction` of the system and developer messages, and the turns of the others.
fn split_messages(
    messages: &[chat::Message],
) -> Result<(Option<Content>, Vec<Content>), UpstreamError> {
    let mut names: BTreeMap<&str, &str> = BTreeMap::new();
    let mut system = Vec::new();
    let mut contents = Vec::new();
    for message in messages {
        let content = message
            .parsed_content()
            .map_err(|_| unexpressible("content"))?;
        match message.role.as_str() {
            "system" | "developer" => {
                let text = plain_text(content)?;
                if !text.is_empty() {
                    system.push(text_part(text));
                }
            }
            "user" => push_turn(&mut contents, USER_ROLE, user_parts(content)?),
            ASSISTANT => {
                for call in message.tool_calls.iter().flatten() {
                    names.insert(&call.id, &call.function.name);
                }
                push_turn(&mut contents, MODEL_ROLE, model_parts(message)?);
            }
            "tool" => {
                let name = message
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| names.get(id).copied())
                    .or(message.name.as_deref())
                    .ok_or_else(|| unexpressible("tool_result_without_call"))?;
                push_turn(
                    &mut contents,
                    USER_ROLE,
                    vec![response_part(name, content)?],
                );
            }
            _ => return Err(unexpressible("role")),
        }
    }
    let system = (!system.is_empty()).then(|| Content {
        role: None,
        parts: Some(system),
        extra: Extra::new(),
    });
    Ok((system, contents))
}

fn top_k(extra: &Extra) -> Result<Option<u64>, UpstreamError> {
    extra
        .get("top_k")
        .map(|value| value.as_u64().ok_or_else(|| unexpressible("top_k")))
        .transpose()
}

/// `reasoning_effort` as a thinking budget in tokens.
fn thinking_of(effort: Option<&str>) -> Result<Option<ThinkingConfig>, UpstreamError> {
    let budget = match effort {
        None => return Ok(None),
        Some("none") => {
            return Ok(Some(ThinkingConfig {
                thinking_budget: Some(0),
                ..ThinkingConfig::default()
            }));
        }
        Some("minimal") => 128,
        Some("low") => 1024,
        Some("medium") => 2048,
        Some("high") => 4096,
        Some("xhigh") => 8192,
        Some(_) => return Err(unexpressible("reasoning_effort")),
    };
    Ok(Some(ThinkingConfig {
        thinking_budget: Some(budget),
        include_thoughts: Some(true),
        ..ThinkingConfig::default()
    }))
}

fn stop_sequences(stop: Option<&chat::Stop>) -> Option<Vec<String>> {
    stop.map(|stop| match stop {
        chat::Stop::One(one) => vec![one.clone()],
        chat::Stop::Many(many) => many.clone(),
    })
}

fn generation_config(req: &chat::Request) -> Result<Option<GenerationConfig>, UpstreamError> {
    let mut extra = Extra::new();
    if let Some(penalty) = req.presence_penalty {
        extra.insert("presencePenalty".to_owned(), json!(penalty));
    }
    if let Some(penalty) = req.frequency_penalty {
        extra.insert("frequencyPenalty".to_owned(), json!(penalty));
    }
    let mut config = GenerationConfig {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: top_k(&req.extra)?,
        candidate_count: req.n.filter(|n| *n != 1),
        max_output_tokens: smaller(req.max_completion_tokens, req.max_tokens),
        stop_sequences: stop_sequences(req.stop.as_ref()),
        seed: req.seed,
        thinking_config: thinking_of(req.reasoning_effort.as_deref())?,
        extra,
        ..GenerationConfig::default()
    };
    apply_response_format(&mut config, req.response_format.as_ref())?;
    let empty = serde_json::to_value(&config)
        .ok()
        .and_then(|value| value.as_object().map(Map::is_empty))
        .unwrap_or(false);
    Ok((!empty).then_some(config))
}

fn apply_response_format(
    config: &mut GenerationConfig,
    format: Option<&chat::ResponseFormat>,
) -> Result<(), UpstreamError> {
    let Some(format) = format else {
        return Ok(());
    };
    match format.kind.as_str() {
        "text" => Ok(()),
        "json_object" => {
            config.response_mime_type = Some("application/json".to_owned());
            Ok(())
        }
        "json_schema" => {
            let schema = format
                .json_schema
                .as_ref()
                .and_then(|schema| schema.schema.as_deref())
                .and_then(|schema| serde_json::from_str::<Value>(schema.get()).ok())
                .ok_or_else(|| unexpressible("response_format"))?;
            config.response_mime_type = Some("application/json".to_owned());
            config.extra.insert("responseJsonSchema".to_owned(), schema);
            Ok(())
        }
        _ => Err(unexpressible("response_format")),
    }
}

/// `safety_settings` (or `safetySettings`): a list of `{category, threshold}` objects, forwarded
/// as it is once every entry has only the fields Google defines and string values.
fn safety_settings(extra: &Extra) -> Result<Option<Value>, UpstreamError> {
    let settings = match (extra.get("safety_settings"), extra.get("safetySettings")) {
        (None, None) => return Ok(None),
        (Some(settings), None) | (None, Some(settings)) => settings,
        (Some(_), Some(_)) => return Err(unexpressible("safety_settings")),
    };
    let valid = settings.as_array().is_some_and(|entries| {
        entries.iter().all(|entry| {
            entry.as_object().is_some_and(|fields| {
                fields.contains_key("category")
                    && fields.contains_key("threshold")
                    && fields.iter().all(|(name, value)| {
                        SAFETY_FIELDS.contains(&name.as_str()) && value.is_string()
                    })
            })
        })
    });
    if !valid {
        return Err(unexpressible("safety_settings"));
    }
    Ok(Some(settings.clone()))
}

#[derive(Serialize)]
struct Declaration<'a> {
    name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    #[serde(
        rename = "parametersJsonSchema",
        skip_serializing_if = "Option::is_none"
    )]
    parameters: Option<&'a RawValue>,
}

fn declarations(tools: &[chat::Tool]) -> Result<Vec<Declaration<'_>>, UpstreamError> {
    tools
        .iter()
        .map(|tool| {
            let function = tool
                .function
                .as_ref()
                .filter(|_| tool.kind == "function")
                .ok_or_else(|| unexpressible("tools"))?;
            Ok(Declaration {
                name: &function.name,
                description: function.description.as_deref(),
                parameters: function.parameters.as_deref(),
            })
        })
        .collect()
}

/// The function declarations as one tool, and Google Search grounding when the request asks
/// for web search.
fn tools_of(req: &chat::Request) -> Result<Option<Vec<Tool>>, UpstreamError> {
    let mut tools = Vec::new();
    let declared = declarations(req.tools.as_deref().unwrap_or_default())?;
    if !declared.is_empty() {
        let raw = serde_json::to_string(&declared)
            .and_then(RawValue::from_string)
            .map_err(|_| unexpressible("tools"))?;
        tools.push(Tool {
            function_declarations: Some(raw),
            extra: Extra::new(),
        });
    }
    if req.web_search_options.is_some() {
        tools.push(Tool {
            function_declarations: None,
            extra: Extra::from([("googleSearch".to_owned(), json!({}))]),
        });
    }
    Ok((!tools.is_empty()).then_some(tools))
}

fn tool_config(req: &chat::Request, has_functions: bool) -> Result<Option<Value>, UpstreamError> {
    let calling = |mode: &str, allowed: Option<&str>| {
        let mut config = json!({ "mode": mode });
        if let (Some(name), Some(object)) = (allowed, config.as_object_mut()) {
            object.insert("allowedFunctionNames".to_owned(), json!([name]));
        }
        Some(json!({ "functionCallingConfig": config }))
    };
    match &req.tool_choice {
        None => Ok(None),
        Some(chat::ToolChoice::Mode(mode)) => match (mode.as_str(), has_functions) {
            ("none", true) => Ok(calling("NONE", None)),
            ("auto", true) => Ok(calling("AUTO", None)),
            ("required", true) => Ok(calling("ANY", None)),
            ("none" | "auto", false) => Ok(None),
            _ => Err(unexpressible("tool_choice")),
        },
        Some(chat::ToolChoice::Named(named)) if has_functions => {
            Ok(calling("ANY", Some(named.function.name.as_str())))
        }
        Some(_) => Err(unexpressible("tool_choice")),
    }
}

/// The `generateContent` request a chat request stands for. The model is not in the body; the
/// caller puts it in the path.
pub fn to_generate_content(
    req: &chat::Request,
) -> Result<generate_content::Request, UpstreamError> {
    let (system_instruction, contents) = split_messages(&req.messages)?;
    if contents.is_empty() {
        return Err(unexpressible("messages"));
    }
    let tools = tools_of(req)?;
    let has_functions = tools
        .iter()
        .flatten()
        .any(|tool| tool.function_declarations.is_some());
    Ok(generate_content::Request {
        contents,
        system_instruction,
        generation_config: generation_config(req)?,
        safety_settings: safety_settings(&req.extra)?,
        tools,
        tool_config: tool_config(req, has_functions)?,
        cached_content: None,
        labels: None,
        service_tier: None,
        store: None,
        extra: Extra::new(),
    })
}

// ---------------------------------------------------------------------------------------------
// The response direction
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct WireCall {
    #[serde(default)]
    id: Option<String>,
    name: String,
    #[serde(default)]
    args: Option<Box<RawValue>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WirePart {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thought: Option<bool>,
    #[serde(default, alias = "thought_signature")]
    thought_signature: Option<String>,
    #[serde(default, alias = "function_call")]
    function_call: Option<WireCall>,
}

#[derive(Deserialize)]
struct WireContent {
    #[serde(default)]
    parts: Option<Vec<WirePart>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireGrounding {
    #[serde(default, alias = "web_search_queries")]
    web_search_queries: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireCandidate {
    #[serde(default)]
    content: Option<WireContent>,
    #[serde(default, alias = "finish_reason")]
    finish_reason: Option<String>,
    #[serde(default)]
    index: Option<u32>,
    #[serde(default, alias = "grounding_metadata")]
    grounding_metadata: Option<WireGrounding>,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct WireUsage {
    #[serde(default, alias = "prompt_token_count")]
    prompt_token_count: Option<u64>,
    #[serde(default, alias = "cached_content_token_count")]
    cached_content_token_count: Option<u64>,
    #[serde(default, alias = "candidates_token_count")]
    candidates_token_count: Option<u64>,
    #[serde(default, alias = "thoughts_token_count")]
    thoughts_token_count: Option<u64>,
    #[serde(default, alias = "tool_use_prompt_token_count")]
    tool_use_prompt_token_count: Option<u64>,
    #[serde(default, alias = "total_token_count")]
    total_token_count: Option<u64>,
    #[serde(default, alias = "prompt_tokens_details")]
    prompt_tokens_details: Option<Vec<WireModality>>,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireModality {
    modality: String,
    #[serde(default, alias = "token_count")]
    token_count: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireFeedback {
    #[serde(default, alias = "block_reason")]
    block_reason: Option<String>,
}

/// One `generateContent` response, or one frame of `streamGenerateContent`.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct WireResponse {
    #[serde(default)]
    candidates: Option<Vec<WireCandidate>>,
    #[serde(default, alias = "usage_metadata")]
    usage_metadata: Option<WireUsage>,
    #[serde(default, alias = "model_version")]
    model_version: Option<String>,
    #[serde(default, alias = "response_id")]
    response_id: Option<String>,
    #[serde(default, alias = "prompt_feedback")]
    prompt_feedback: Option<WireFeedback>,
    #[serde(default)]
    error: Option<Value>,
}

impl WireResponse {
    pub(crate) fn parse(text: &str) -> Result<WireResponse, UpstreamError> {
        let response: WireResponse = serde_json::from_str(text).map_err(|_| malformed())?;
        match &response.error {
            Some(Value::Null) | None => Ok(response),
            Some(error) => Err(error_in_body(error)),
        }
    }

    fn blocked(&self) -> bool {
        self.prompt_feedback
            .as_ref()
            .is_some_and(|feedback| feedback.block_reason.is_some())
    }
}

/// Facts of one call that every chunk of its answer repeats.
pub(crate) struct Meta {
    id: String,
    created: u64,
    model: String,
}

impl Meta {
    pub(crate) fn new(clock: &dyn Clock, ids: &dyn IdGen, model: &str) -> Meta {
        Meta {
            id: ids.ulid().to_string().to_lowercase(),
            created: u64::try_from(clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }

    fn model_of(&self, response: &WireResponse) -> String {
        response
            .model_version
            .clone()
            .unwrap_or_else(|| self.model.clone())
    }
}

/// How many Google Search queries a candidate's grounding metadata lists.
fn grounding_queries(candidate: &WireCandidate) -> u64 {
    candidate
        .grounding_metadata
        .as_ref()
        .and_then(|grounding| grounding.web_search_queries.as_ref())
        .map_or(0, |queries| {
            u64::try_from(queries.len()).unwrap_or(u64::MAX)
        })
}

/// Disjoint usage from `usageMetadata` (design §6.4): cached tokens are `cache_read`, thoughts
/// are reasoning output, tool-use prompt tokens are input (E-T10-1 5), and every counted Google
/// Search query is a server tool call. Inconsistent counts settle on the gateway's estimate.
fn usage_of(meta: Option<&WireUsage>, searches: u64) -> Usage {
    let Some(meta) = meta else {
        return Usage::estimated();
    };
    let reading = || -> Option<Usage> {
        let prompt = meta.prompt_token_count?;
        let cached = meta.cached_content_token_count.unwrap_or(0);
        let mut usage = Usage {
            requests: 1,
            usage_source: UsageSource::Upstream,
            cache_read: cached,
            output_text: meta.candidates_token_count.unwrap_or(0),
            output_reasoning: meta.thoughts_token_count.unwrap_or(0),
            ..Usage::default()
        };
        let mut text = prompt.checked_sub(cached)?;
        if cached == 0 {
            for detail in meta.prompt_tokens_details.iter().flatten() {
                let field = match detail.modality.as_str() {
                    "IMAGE" => &mut usage.image_in,
                    "AUDIO" => &mut usage.audio_in,
                    "VIDEO" => &mut usage.video_in,
                    _ => continue,
                };
                *field = field.checked_add(detail.token_count)?;
                text = text.checked_sub(detail.token_count)?;
            }
        }
        usage.input_uncached = text.checked_add(meta.tool_use_prompt_token_count.unwrap_or(0))?;
        if searches > 0 {
            usage.server_tool_calls.insert(
                ServerToolKind::WebSearch {
                    tier: SearchTier::Medium,
                },
                searches,
            );
        }
        Some(usage)
    };
    reading().unwrap_or_else(|| {
        tracing::warn!("google_usage_metadata_is_inconsistent");
        Usage::estimated()
    })
}

fn wire_usage(meta: Option<&WireUsage>) -> Option<chat::Usage> {
    let meta = meta?;
    let prompt = meta
        .prompt_token_count?
        .checked_add(meta.tool_use_prompt_token_count.unwrap_or(0))?;
    let completion = meta
        .candidates_token_count
        .unwrap_or(0)
        .checked_add(meta.thoughts_token_count.unwrap_or(0))?;
    Some(chat::Usage {
        prompt_tokens: Some(prompt),
        completion_tokens: Some(completion),
        total_tokens: meta
            .total_token_count
            .or_else(|| prompt.checked_add(completion)),
        prompt_tokens_details: meta.cached_content_token_count.map(|cached| {
            chat::PromptTokensDetails {
                cached_tokens: Some(cached),
                ..chat::PromptTokensDetails::default()
            }
        }),
        completion_tokens_details: meta.thoughts_token_count.map(|reasoning| {
            chat::CompletionTokensDetails {
                reasoning_tokens: Some(reasoning),
                ..chat::CompletionTokensDetails::default()
            }
        }),
        ..chat::Usage::default()
    })
}

/// A chat `finish_reason` from Google's: filtered answers are `content_filter`, a cut by the
/// output cap is `length`, and anything else is a stop, or the end of a turn that called tools.
pub fn finish_reason(reason: Option<&str>, tool_calls: bool) -> &'static str {
    match reason {
        Some("MAX_TOKENS") => "length",
        Some(reason) if CONTENT_FILTER_REASONS.contains(&reason) => "content_filter",
        _ if tool_calls => "tool_calls",
        _ => "stop",
    }
}

/// What one candidate's parts hold, in the chat shape.
#[derive(Default)]
struct Parts {
    text: String,
    thought: String,
    calls: Vec<chat::ToolCall>,
    signatures: Vec<chat::ThinkingBlock>,
}

fn tool_call(call: WireCall, signature: Option<&str>, ids: &dyn IdGen) -> chat::ToolCall {
    let id = call
        .id
        .filter(|id| !id.is_empty())
        .unwrap_or_else(|| format!("call_{}", ids.ulid().to_string().to_lowercase()));
    let arguments = call
        .args
        .map(|args| args.get().to_owned())
        .filter(|args| args != "null")
        .unwrap_or_else(|| "{}".to_owned());
    let extra = signature
        .map(|signature| {
            Extra::from([(
                "extra_content".to_owned(),
                json!({ "google": { "thought_signature": tag_signature(signature) } }),
            )])
        })
        .unwrap_or_default();
    chat::ToolCall {
        id,
        kind: "function".to_owned(),
        function: chat::FunctionCall {
            name: call.name,
            arguments,
            extra: Extra::new(),
        },
        extra,
    }
}

fn thinking_block(thinking: Option<String>, signature: &str) -> chat::ThinkingBlock {
    chat::ThinkingBlock::Thinking {
        thinking,
        signature: Some(tag_signature(signature)),
        cache_control: None,
        extra: Extra::new(),
    }
}

fn parts_of(content: Option<WireContent>, ids: &dyn IdGen) -> Parts {
    let mut parts = Parts::default();
    for part in content
        .and_then(|content| content.parts)
        .unwrap_or_default()
    {
        if let Some(call) = part.function_call {
            parts
                .calls
                .push(tool_call(call, part.thought_signature.as_deref(), ids));
            continue;
        }
        let text = part.text.filter(|text| !text.is_empty());
        let is_thought = part.thought == Some(true);
        if let Some(signature) = part.thought_signature.as_deref().filter(|s| !s.is_empty()) {
            let shown = text.clone().filter(|_| is_thought);
            parts.signatures.push(thinking_block(shown, signature));
        }
        match (text, is_thought) {
            (Some(text), true) => parts.thought.push_str(&text),
            (Some(text), false) => parts.text.push_str(&text),
            (None, _) => {}
        }
    }
    parts
}

fn non_empty(text: String) -> Option<String> {
    (!text.is_empty()).then_some(text)
}

/// The answer of a non-streaming `generateContent` call and its usage.
pub fn from_response(
    bytes: &[u8],
    model: &str,
    clock: &dyn Clock,
    ids: &dyn IdGen,
) -> Result<(chat::Response, Usage), UpstreamError> {
    let text = std::str::from_utf8(bytes).map_err(|_| malformed())?;
    let meta = Meta::new(clock, ids, model);
    chat_response(WireResponse::parse(text)?, &meta, ids)
}

fn chat_response(
    response: WireResponse,
    meta: &Meta,
    ids: &dyn IdGen,
) -> Result<(chat::Response, Usage), UpstreamError> {
    let blocked = response.blocked();
    let model = meta.model_of(&response);
    let id = response
        .response_id
        .clone()
        .unwrap_or_else(|| meta.id.clone());
    let usage_meta = response.usage_metadata.clone();
    let candidates = response.candidates.unwrap_or_default();
    if candidates.is_empty() && !blocked {
        return Err(malformed());
    }
    let searches: u64 = candidates.iter().map(grounding_queries).sum();
    let mut choices: Vec<chat::Choice> = candidates
        .into_iter()
        .zip(0u32..)
        .map(|(candidate, position)| {
            let index = candidate.index.unwrap_or(position);
            let reason = candidate.finish_reason;
            let parts = parts_of(candidate.content, ids);
            let finish = finish_reason(reason.as_deref(), !parts.calls.is_empty());
            let content = match (non_empty(parts.text), parts.calls.is_empty()) {
                (Some(text), _) => Nullable::Value(text),
                (None, true) => Nullable::Value(String::new()),
                (None, false) => Nullable::Null,
            };
            chat::Choice {
                index,
                message: chat::AssistantMessage {
                    role: ASSISTANT.to_owned(),
                    content,
                    refusal: Nullable::Absent,
                    tool_calls: (!parts.calls.is_empty()).then_some(parts.calls),
                    reasoning_content: non_empty(parts.thought),
                    thinking_blocks: (!parts.signatures.is_empty()).then_some(parts.signatures),
                    extra: Extra::new(),
                },
                finish_reason: Nullable::Value(finish.to_owned()),
                logprobs: Nullable::Absent,
                extra: Extra::new(),
            }
        })
        .collect();
    if choices.is_empty() {
        choices.push(blocked_choice());
    }
    let usage = usage_of(usage_meta.as_ref(), searches);
    let wire = wire_usage(usage_meta.as_ref());
    Ok((
        chat::Response {
            id: format!("chatcmpl-{id}"),
            object: OBJECT_COMPLETION.to_owned(),
            created: meta.created,
            model,
            choices,
            usage: wire.map_or(Nullable::Absent, Nullable::Value),
            system_fingerprint: Nullable::Absent,
            service_tier: Nullable::Absent,
            extra: Extra::new(),
        },
        usage,
    ))
}

/// The one empty choice of a prompt Google blocked before generating.
fn blocked_choice() -> chat::Choice {
    chat::Choice {
        index: 0,
        message: chat::AssistantMessage {
            role: ASSISTANT.to_owned(),
            content: Nullable::Value(String::new()),
            refusal: Nullable::Absent,
            tool_calls: None,
            reasoning_content: None,
            thinking_blocks: None,
            extra: Extra::new(),
        },
        finish_reason: Nullable::Value(BLOCKED_PROMPT.to_owned()),
        logprobs: Nullable::Absent,
        extra: Extra::new(),
    }
}

// ---------------------------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------------------------

/// Reads the frames of `streamGenerateContent?alt=sse`: each frame is a full response holding
/// the next parts, the latest `usageMetadata` is the stream's usage, and a stream is complete once
/// a candidate finished.
pub(crate) struct GeminiDecoder {
    meta: Meta,
    ids: Arc<dyn IdGen>,
    id: Option<String>,
    started: BTreeSet<u32>,
    calls: BTreeMap<u32, u32>,
    finished: BTreeSet<u32>,
    searches: BTreeMap<u32, u64>,
    usage: Option<WireUsage>,
}

impl GeminiDecoder {
    pub(crate) fn new(meta: Meta, ids: Arc<dyn IdGen>) -> GeminiDecoder {
        GeminiDecoder {
            meta,
            ids,
            id: None,
            started: BTreeSet::new(),
            calls: BTreeMap::new(),
            finished: BTreeSet::new(),
            searches: BTreeMap::new(),
            usage: None,
        }
    }

    fn choice(&mut self, candidate: WireCandidate, position: u32) -> chat::ChunkChoice {
        let index = candidate.index.unwrap_or(position);
        let queries = grounding_queries(&candidate);
        let seen = self.searches.entry(index).or_default();
        *seen = (*seen).max(queries);
        let reason = candidate.finish_reason;
        let parts = parts_of(candidate.content, self.ids.as_ref());
        let first_call = self.calls.get(&index).copied().unwrap_or(0);
        let total_calls =
            first_call.saturating_add(u32::try_from(parts.calls.len()).unwrap_or(u32::MAX));
        self.calls.insert(index, total_calls);
        let role = if self.started.insert(index) {
            Nullable::Value(ASSISTANT.to_owned())
        } else {
            Nullable::Absent
        };
        let deltas: Vec<chat::ToolCallDelta> = parts
            .calls
            .into_iter()
            .zip(first_call..)
            .map(|(call, call_index)| chat::ToolCallDelta {
                index: call_index,
                id: Some(call.id),
                kind: Some(call.kind),
                function: Some(chat::FunctionCallDelta {
                    name: Some(call.function.name),
                    arguments: Some(call.function.arguments),
                    extra: Extra::new(),
                }),
                extra: call.extra,
            })
            .collect();
        let finish = match reason {
            Some(reason) => {
                self.finished.insert(index);
                Nullable::Value(finish_reason(Some(reason.as_str()), total_calls > 0).to_owned())
            }
            None => Nullable::Null,
        };
        chat::ChunkChoice {
            index,
            delta: chat::Delta {
                role,
                content: non_empty(parts.text).map_or(Nullable::Absent, Nullable::Value),
                reasoning_content: non_empty(parts.thought),
                tool_calls: (!deltas.is_empty()).then_some(deltas),
                thinking_blocks: (!parts.signatures.is_empty()).then_some(parts.signatures),
                ..chat::Delta::default()
            },
            finish_reason: finish,
            logprobs: Nullable::Absent,
            extra: Extra::new(),
        }
    }
}

impl Decoder for GeminiDecoder {
    type Chunk = chat::Chunk;

    fn decode(&mut self, event: &SseEvent) -> Result<Option<chat::Chunk>, UpstreamError> {
        let data = event.data.trim();
        if data.is_empty() {
            return Ok(None);
        }
        let response = WireResponse::parse(data)?;
        if response.usage_metadata.is_some() {
            self.usage = response.usage_metadata.clone();
        }
        let blocked = response.blocked();
        let model = self.meta.model_of(&response);
        let id = self
            .id
            .get_or_insert_with(|| {
                response
                    .response_id
                    .clone()
                    .unwrap_or_else(|| self.meta.id.clone())
            })
            .clone();
        let candidates = response.candidates.unwrap_or_default();
        let mut choices: Vec<chat::ChunkChoice> = candidates
            .into_iter()
            .zip(0u32..)
            .map(|(candidate, position)| self.choice(candidate, position))
            .collect();
        if choices.is_empty() && blocked {
            self.finished.insert(0);
            choices.push(chat::ChunkChoice {
                index: 0,
                delta: chat::Delta {
                    role: Nullable::Value(ASSISTANT.to_owned()),
                    ..chat::Delta::default()
                },
                finish_reason: Nullable::Value(BLOCKED_PROMPT.to_owned()),
                logprobs: Nullable::Absent,
                extra: Extra::new(),
            });
        }
        Ok(Some(chat::Chunk {
            id: Some(format!("chatcmpl-{id}")),
            object: Some(OBJECT_CHUNK.to_owned()),
            created: Some(self.meta.created),
            model: Some(model),
            choices,
            usage: Nullable::Absent,
            system_fingerprint: Nullable::Absent,
            service_tier: Nullable::Absent,
            extra: Extra::new(),
        }))
    }

    fn terminal(&self) -> bool {
        false
    }

    fn complete(&self) -> bool {
        !self.finished.is_empty()
    }

    fn usage(&self) -> Usage {
        usage_of(self.usage.as_ref(), self.searches.values().sum())
    }

    fn carries_content(chunk: &chat::Chunk) -> bool {
        chunk.carries_content()
    }
}

// ---------------------------------------------------------------------------------------------
// Sending
// ---------------------------------------------------------------------------------------------

/// A model name as it goes into a URL path.
pub(crate) fn model_token(model: &str) -> Result<&str, UpstreamError> {
    if is_path_token(model) {
        Ok(model)
    } else {
        Err(unexpressible("model_name"))
    }
}

impl Sender {
    /// A `generateContent` call on `url`: the request is converted, then answered as one response
    /// or as the chunks of a stream.
    pub(crate) async fn generate_chat(
        &self,
        attempt: &Attempt<'_>,
        request: &chat::Request,
        url: &url::Url,
        streaming: bool,
        model: &str,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        check_params(request, attempt.deployment)?;
        let body = to_generate_content(request)?;
        let bytes = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let accept = if streaming {
            crate::EVENT_STREAM
        } else {
            crate::JSON
        };
        let out = self.post(attempt, url, Bytes::from(bytes), accept)?;
        let deps = &self.deps;
        let meta = Meta::new(deps.clock.as_ref(), deps.ids.as_ref(), model);
        if streaming {
            let decoder = GeminiDecoder::new(meta, Arc::clone(&deps.ids));
            return Ok(Outcome::Stream(
                self.open_stream(out, attempt, decoder).await?,
            ));
        }
        let bytes = self.exchange(out, attempt, MAX_RESPONSE_BYTES).await?;
        let text = std::str::from_utf8(&bytes).map_err(|_| malformed())?;
        let (response, usage) =
            chat_response(WireResponse::parse(text)?, &meta, deps.ids.as_ref())?;
        Ok(Outcome::Complete(response, usage))
    }
}

pub(crate) fn chat_capabilities(native: ProtocolSet, max_batch: Option<u32>) -> Capabilities {
    Capabilities {
        native,
        params: param_matrix(),
        usage_source: native
            .iter()
            .map(|protocol| (protocol, UsageSource::Upstream))
            .collect(),
        max_batch,
        tokenizer: None,
        count_tokens_native: false,
        assistant_prefill: false,
    }
}

/// Embeddings inputs one `batchEmbedContents` call may carry.
pub const MAX_EMBEDDINGS_BATCH: u32 = 100;

#[derive(Clone)]
pub struct GeminiAdapter {
    pub(crate) sender: Sender,
}

impl GeminiAdapter {
    pub fn new(deps: GoogleDeps) -> GeminiAdapter {
        GeminiAdapter {
            sender: Sender::new(deps),
        }
    }

    /// Chat, embeddings, model listing, files, batches, interactions, transcriptions, File Search
    /// stores and managed agents; Messages and Responses calls reach the adapter through the bridges.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: None,
            responses: None,
            completions: None,
            embeddings: Some(Arc::clone(&adapter) as Arc<dyn EmbeddingsProvider>),
            count_tokens: None,
            models: Some(
                Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::ModelListingProvider>
            ),
            families: litellm_ports::provider::FamilyPorts {
                files: Some(Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::FilesProvider>),
                batches: Some(
                    Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::BatchesProvider>
                ),
                interactions: Some(
                    Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::InteractionsProvider>
                ),
                audio: Some(
                    Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::AudioProvider>
                ),
                vector_stores: Some(
                    Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::VectorStoresProvider>
                ),
                gemini_agents: Some(
                    Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::GeminiAgentsProvider>
                ),
                ..litellm_ports::provider::FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    /// The credentials of an API key: the `x-goog-api-key` header.
    pub fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: HeaderName::from_static(API_KEY_HEADER),
            value: SecretValue::new(key.expose()),
        })
    }

    /// The `generateContent` URL of `model`.
    pub fn generate_url(
        base: &url::Url,
        model: &str,
        streaming: bool,
    ) -> Result<url::Url, UpstreamError> {
        let model = model_token(model)?;
        Ok(if streaming {
            endpoint(
                base,
                &format!("/v1beta/models/{model}:streamGenerateContent"),
                Some("alt=sse"),
            )
        } else {
            endpoint(
                base,
                &format!("/v1beta/models/{model}:generateContent"),
                None,
            )
        })
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let streaming = call.request.stream == Some(true);
        let url = Self::generate_url(call.deployment.base_url, &model, streaming)?;
        self.sender
            .generate_chat(&attempt, &call.request, &url, streaming, &model)
            .await
    }

    async fn embed_call(
        &self,
        call: Call<'_, embeddings::Request>,
    ) -> Result<(embeddings::Response, Usage), UpstreamError> {
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let token = model_token(&model)?;
        let url = endpoint(
            call.deployment.base_url,
            &format!("/v1beta/models/{token}:batchEmbedContents"),
            None,
        );
        crate::embeddings::run(
            &self.sender,
            &attempt,
            crate::embeddings::Flavor::Gemini,
            &url,
            &call.request,
            &model,
        )
        .await
    }
}

impl Provider for GeminiAdapter {
    fn credentials_for(
        &self,
        key: &litellm_util::secret::SecretValue,
    ) -> Option<litellm_ports::provider::ResolvedCredentials> {
        Self::credentials_for(self, key)
    }

    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    /// A transcription model serves transcriptions (through the Interactions API) only.
    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        let model = upstream_model_of(d.row, d.captured_model);
        if crate::gemini_transcription::serves(&model) {
            return chat_capabilities(ProtocolSet::EMPTY.with(Protocol::Transcription), None);
        }
        let native = ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Embeddings)
            .with(Protocol::Interactions);
        chat_capabilities(native, Some(MAX_EMBEDDINGS_BATCH))
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        PROVEN_ZERO_STATUSES.into_iter().collect()
    }
}

impl ChatProvider for GeminiAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl EmbeddingsProvider for GeminiAdapter {
    fn embed<'a>(
        &'a self,
        call: Call<'a, embeddings::Request>,
    ) -> BoxFuture<'a, Result<(embeddings::Response, Usage), UpstreamError>> {
        Box::pin(self.embed_call(call))
    }
}

impl CostBoundProvider for GeminiAdapter {
    /// The Gemini API counts thinking tokens in `maxOutputTokens` (G2), so a reasoning call is
    /// bounded by its cap.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        crate::bound(
            &self.sender.deps,
            &self.id(),
            BoundRules {
                reasoning_in_cap: true,
                serves_messages: false,
            },
            d,
            req,
            price,
        )
    }
}
