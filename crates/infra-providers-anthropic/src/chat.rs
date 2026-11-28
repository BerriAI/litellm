//! Chat on Anthropic (design §7.3.8 #4, appendix A.1): a Chat request becomes a Messages request
//! and the Messages response or stream becomes Chat. What Messages cannot express is refused
//! before anything is sent (`BadRequest`) and never dropped silently, except the parameters the
//! deployment's `unsupported_params = drop` policy names. Opaque thinking values (`signature`,
//! `redacted_thinking.data`) are carried unchanged in `thinking_blocks`; an unsigned thinking
//! block cannot be replayed to the API and is not sent.

use std::collections::BTreeMap;

use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt, future};
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{
    Call, DeploymentView, Outcome, ParamMatrix, StreamItem, UpstreamError, upstream_model_of,
};
use litellm_protocol::{ContentSource, Extra, Nullable, chat, messages as wire};
use serde::Serialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::messages::MESSAGES_PATH;
use crate::{
    AnthropicAdapter, Attempt, EVENT_STREAM, JSON, default_max_tokens, refused, unexpressible,
};

const ASSISTANT: &str = "assistant";
const USER: &str = "user";
const OBJECT_COMPLETION: &str = "chat.completion";
const OBJECT_CHUNK: &str = "chat.completion.chunk";
const FUNCTION: &str = "function";
const DATA_URL_BASE64: &str = ";base64,";
const EMPTY_INPUT_SCHEMA: &str = r#"{"type":"object","properties":{}}"#;
/// Smallest thinking budget the API accepts.
const MIN_THINKING_BUDGET: u64 = 1024;
const MAX_TOOL_ID_LEN: usize = 64;
const TOOL_ID_DIGEST_BYTES: usize = 12;
/// Put before a mid-conversation system turn, which Anthropic only takes as user text.
const MID_CONVERSATION_SYSTEM_NOTE: &str = "Operator note (not from the user): the following was originally a mid-conversation system-role reminder.";
/// Request fields the gateway answers itself; none of them reaches the upstream.
const GATEWAY_LEVEL: [&str; 4] = ["stream_options", "store", "metadata", "service_tier"];
/// Parameters the conversion forwards, in the names of the OpenAI request.
const FORWARDED: [&str; 14] = [
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "stream",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "reasoning_effort",
    "thinking",
    "user",
];

pub(crate) fn matrix() -> ParamMatrix {
    ParamMatrix {
        supported: FORWARDED.iter().map(|name| (*name).to_owned()).collect(),
    }
}

// ---------------------------------------------------------------------------------------------
// The request direction
// ---------------------------------------------------------------------------------------------

/// The names of the parameters of a request that reach the upstream or ask for something the
/// conversion cannot do; `n = 1` is the default and is not a parameter.
fn chat_params(req: &chat::Request) -> Vec<String> {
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
        ("user", req.user.is_some()),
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
    .chain(req.n.is_some_and(|n| n != 1).then(|| "n".to_owned()))
    .filter(|name| !GATEWAY_LEVEL.contains(&name.as_str()))
    .collect()
}

/// Refuses an unsupported parameter under the `reject` policy; under `drop` the parameter is
/// simply not forwarded (the conversion never reads it).
fn check_params(params: &[String], d: &DeploymentView<'_>) -> Result<(), UpstreamError> {
    let names: Vec<&str> = params.iter().map(String::as_str).collect();
    matrix()
        .check(&names, d.row.params.unsupported_params)
        .map(drop)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "anthropic_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })
}

fn to_raw<T: Serialize>(value: &T) -> Result<Box<RawValue>, UpstreamError> {
    serde_json::value::to_raw_value(value).map_err(|_| refused(UpstreamErrorClass::Server))
}

fn parsed(message: &chat::Message) -> Result<Option<chat::Content>, UpstreamError> {
    message
        .parsed_content()
        .map_err(|_| unexpressible("content"))
}

fn cache_control_of(value: Option<&Value>) -> Result<Option<wire::CacheControl>, UpstreamError> {
    value
        .map(|value| {
            serde_json::from_value(value.clone()).map_err(|_| unexpressible("cache_control"))
        })
        .transpose()
}

fn text_block(text: String, cache_control: Option<wire::CacheControl>) -> wire::ContentBlock {
    wire::ContentBlock::Text(wire::TextBlock {
        text,
        cache_control,
        extra: Extra::new(),
    })
}

/// The base64 payload and media type of an inline `data:<media type>;base64,` URL.
fn data_url(url: &str) -> Option<(&str, &str)> {
    url.strip_prefix("data:")
        .and_then(|rest| rest.split_once(DATA_URL_BASE64))
        .filter(|(media_type, data)| !media_type.is_empty() && !data.is_empty())
}

fn media_source(url: &chat::MediaUrl) -> Result<ContentSource, UpstreamError> {
    let url = match url {
        chat::MediaUrl::Url(url) => url,
        chat::MediaUrl::Params(params) => &params.url,
    };
    if let Some((media_type, data)) = data_url(url) {
        return Ok(ContentSource::Base64 {
            media_type: media_type.to_owned(),
            data: data.to_owned(),
            extra: Extra::new(),
        });
    }
    if url.starts_with("https://") || url.starts_with("http://") {
        return Ok(ContentSource::Url {
            url: url.clone(),
            extra: Extra::new(),
        });
    }
    Err(unexpressible("image_url"))
}

fn file_source(file: &chat::FileRef) -> Result<ContentSource, UpstreamError> {
    if let Some((media_type, data)) = file.file_data.as_deref().and_then(data_url) {
        return Ok(ContentSource::Base64 {
            media_type: media_type.to_owned(),
            data: data.to_owned(),
            extra: Extra::new(),
        });
    }
    file.file_id
        .as_ref()
        .map(|file_id| ContentSource::File {
            file_id: file_id.clone(),
            extra: Extra::new(),
        })
        .ok_or_else(|| unexpressible("file"))
}

/// The block of one Chat content part; an empty text part has none.
fn part_block(part: &chat::ContentPart) -> Result<Option<wire::ContentBlock>, UpstreamError> {
    Ok(Some(match part {
        chat::ContentPart::Text {
            text,
            cache_control,
            ..
        } => {
            if text.is_empty() {
                return Ok(None);
            }
            text_block(text.clone(), cache_control_of(cache_control.as_ref())?)
        }
        chat::ContentPart::Refusal { refusal, .. } => text_block(refusal.clone(), None),
        chat::ContentPart::ImageUrl { image_url, .. } => {
            wire::ContentBlock::Image(wire::ImageBlock {
                source: media_source(image_url)?,
                cache_control: None,
                extra: Extra::new(),
            })
        }
        chat::ContentPart::File { file, .. } => wire::ContentBlock::Document(wire::DocumentBlock {
            source: file_source(file)?,
            title: file.filename.clone(),
            context: None,
            citations: None,
            cache_control: None,
            extra: Extra::new(),
        }),
        chat::ContentPart::Document {
            source,
            title,
            context,
            citations,
            ..
        } => wire::ContentBlock::Document(wire::DocumentBlock {
            source: (**source).clone(),
            title: title.clone(),
            context: context.clone(),
            citations: citations.clone(),
            cache_control: None,
            extra: Extra::new(),
        }),
        chat::ContentPart::VideoUrl { .. }
        | chat::ContentPart::InputAudio { .. }
        | chat::ContentPart::Other(_) => return Err(unexpressible("content_part")),
    }))
}

fn content_blocks(
    content: Option<chat::Content>,
) -> Result<Vec<wire::ContentBlock>, UpstreamError> {
    match content {
        None => Ok(Vec::new()),
        Some(chat::Content::Text(text)) if text.is_empty() => Ok(Vec::new()),
        Some(chat::Content::Text(text)) => Ok(vec![text_block(text, None)]),
        Some(chat::Content::Parts(parts)) => Ok(parts
            .iter()
            .map(part_block)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect()),
    }
}

fn system_blocks(message: &chat::Message) -> Result<Vec<wire::TextBlock>, UpstreamError> {
    content_blocks(parsed(message)?)?
        .into_iter()
        .map(|block| match block {
            wire::ContentBlock::Text(text) => Ok(text),
            _ => Err(unexpressible("system_content")),
        })
        .collect()
}

/// Anthropic's tool call ids are `[a-zA-Z0-9_-]{1,64}`; any other id is replaced by one derived
/// from it, the same one on the call and on its result.
fn tool_id(id: &str) -> String {
    let valid = !id.is_empty()
        && id.len() <= MAX_TOOL_ID_LEN
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-');
    if valid {
        return id.to_owned();
    }
    let digest: String = Sha256::digest(id.as_bytes())
        .iter()
        .take(TOOL_ID_DIGEST_BYTES)
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("toolu_{digest}")
}

/// The object a tool call's JSON-string `arguments` stand for.
fn arguments_raw(arguments: &str) -> Result<Box<RawValue>, UpstreamError> {
    let text = if arguments.trim().is_empty() {
        "{}"
    } else {
        arguments
    };
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(_)) => {
            RawValue::from_string(text.to_owned()).map_err(|_| unexpressible("tool_call_arguments"))
        }
        _ => Err(unexpressible("tool_call_arguments")),
    }
}

/// The thinking an assistant turn replays: signed thinking and redacted thinking, unchanged.
fn thinking_blocks(blocks: Option<&[chat::ThinkingBlock]>) -> Vec<wire::ContentBlock> {
    blocks
        .into_iter()
        .flatten()
        .filter_map(|block| match block {
            chat::ThinkingBlock::Thinking {
                thinking,
                signature: Some(signature),
                ..
            } => Some(wire::ContentBlock::Thinking(wire::ThinkingBlock {
                thinking: thinking.clone().unwrap_or_default(),
                signature: Some(signature.clone()),
                extra: Extra::new(),
            })),
            chat::ThinkingBlock::RedactedThinking {
                data: Some(data), ..
            } => Some(wire::ContentBlock::RedactedThinking(
                wire::RedactedThinkingBlock {
                    data: data.clone(),
                    extra: Extra::new(),
                },
            )),
            chat::ThinkingBlock::Thinking { .. } | chat::ThinkingBlock::RedactedThinking { .. } => {
                tracing::debug!("anthropic_unsigned_thinking_not_replayed");
                None
            }
        })
        .collect()
}

fn assistant_blocks(message: &chat::Message) -> Result<Vec<wire::ContentBlock>, UpstreamError> {
    let calls = message
        .tool_calls
        .iter()
        .flatten()
        .map(|call| {
            Ok(wire::ContentBlock::ToolUse(wire::ToolUseBlock {
                id: tool_id(&call.id),
                name: call.function.name.clone(),
                input: arguments_raw(&call.function.arguments)?,
                cache_control: None,
                extra: Extra::new(),
            }))
        })
        .collect::<Result<Vec<_>, UpstreamError>>()?;
    Ok(thinking_blocks(message.thinking_blocks.as_deref())
        .into_iter()
        .chain(content_blocks(parsed(message)?)?)
        .chain(calls)
        .collect())
}

fn tool_result(message: &chat::Message) -> Result<wire::ContentBlock, UpstreamError> {
    let id = message
        .tool_call_id
        .as_deref()
        .ok_or_else(|| unexpressible("tool_call_id"))?;
    let content = match parsed(message)? {
        None => None,
        Some(chat::Content::Text(text)) => Some(to_raw(&text)?),
        parts @ Some(chat::Content::Parts(_)) => Some(to_raw(&content_blocks(parts)?)?),
    };
    Ok(wire::ContentBlock::ToolResult(wire::ToolResultBlock {
        tool_use_id: tool_id(id),
        content,
        is_error: None,
        cache_control: None,
        extra: Extra::new(),
    }))
}

/// The alternating turns of a conversation: consecutive messages of one role are one turn, and
/// the tool results of a user turn come before its other content.
#[derive(Default)]
struct Turns(Vec<(&'static str, Vec<wire::ContentBlock>)>);

impl Turns {
    fn push(&mut self, role: &'static str, blocks: Vec<wire::ContentBlock>) {
        if blocks.is_empty() {
            return;
        }
        match self.0.last_mut() {
            Some((last, existing)) if *last == role => existing.extend(blocks),
            _ => self.0.push((role, blocks)),
        }
    }

    fn finish(self) -> Result<Vec<wire::Message>, UpstreamError> {
        self.0
            .into_iter()
            .map(|(role, blocks)| {
                let (results, rest): (Vec<_>, Vec<_>) = blocks
                    .into_iter()
                    .partition(|block| matches!(block, wire::ContentBlock::ToolResult(_)));
                let ordered: Vec<_> = results.into_iter().chain(rest).collect();
                Ok(wire::Message {
                    role: role.to_owned(),
                    content: to_raw(&ordered)?,
                    extra: Extra::new(),
                })
            })
            .collect()
    }
}

struct Conversation {
    system: Vec<wire::TextBlock>,
    turns: Turns,
}

/// The leading system run becomes `system`; a later system turn stays in place as user text.
fn conversation(source: &[chat::Message]) -> Result<Conversation, UpstreamError> {
    let mut system = Vec::new();
    let mut turns = Turns::default();
    for message in source {
        match message.role.as_str() {
            "system" | "developer" => {
                let blocks = system_blocks(message)?;
                if turns.0.is_empty() {
                    system.extend(blocks);
                } else if !blocks.is_empty() {
                    let note = text_block(MID_CONVERSATION_SYSTEM_NOTE.to_owned(), None);
                    turns.push(
                        USER,
                        std::iter::once(note)
                            .chain(blocks.into_iter().map(wire::ContentBlock::Text))
                            .collect(),
                    );
                }
            }
            USER => turns.push(USER, content_blocks(parsed(message)?)?),
            ASSISTANT => turns.push(ASSISTANT, assistant_blocks(message)?),
            "tool" => turns.push(USER, vec![tool_result(message)?]),
            _ => return Err(unexpressible("role")),
        }
    }
    Ok(Conversation { system, turns })
}

fn system_raw(blocks: Vec<wire::TextBlock>) -> Result<Option<Box<RawValue>>, UpstreamError> {
    if blocks.is_empty() {
        return Ok(None);
    }
    let blocks: Vec<_> = blocks.into_iter().map(wire::ContentBlock::Text).collect();
    to_raw(&blocks).map(Some)
}

fn wire_tools(tools: Option<&[chat::Tool]>) -> Result<Option<Vec<wire::Tool>>, UpstreamError> {
    let Some(tools) = tools.filter(|tools| !tools.is_empty()) else {
        return Ok(None);
    };
    tools
        .iter()
        .map(|tool| {
            let function = tool
                .function
                .as_ref()
                .filter(|_| tool.kind == FUNCTION)
                .ok_or_else(|| unexpressible("tools"))?;
            let schema = match &function.parameters {
                Some(schema) => schema.clone(),
                None => RawValue::from_string(EMPTY_INPUT_SCHEMA.to_owned())
                    .map_err(|_| refused(UpstreamErrorClass::Server))?,
            };
            Ok(wire::Tool {
                kind: None,
                name: Some(function.name.clone()),
                description: function.description.clone(),
                input_schema: Some(schema),
                cache_control: cache_control_of(tool.extra.get("cache_control"))?,
                extra: function
                    .strict
                    .map(|strict| Extra::from([("strict".to_owned(), Value::Bool(strict))]))
                    .unwrap_or_default(),
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

fn wire_choice(
    choice: Option<&chat::ToolChoice>,
    parallel: Option<bool>,
    has_tools: bool,
) -> Result<Option<wire::ToolChoice>, UpstreamError> {
    let (kind, name) = match choice {
        None if has_tools && parallel == Some(false) => ("auto", None),
        None => return Ok(None),
        Some(chat::ToolChoice::Mode(mode)) => match mode.as_str() {
            "none" => ("none", None),
            "auto" => ("auto", None),
            "required" => ("any", None),
            _ => return Err(unexpressible("tool_choice")),
        },
        Some(chat::ToolChoice::Named(named)) => ("tool", Some(named.function.name.clone())),
        Some(chat::ToolChoice::Other(_)) => return Err(unexpressible("tool_choice")),
    };
    Ok(Some(wire::ToolChoice {
        kind: kind.to_owned(),
        name,
        disable_parallel_tool_use: (parallel == Some(false) && kind != "none").then_some(true),
        extra: Extra::new(),
    }))
}

/// The output cap the call sends: the request's, else the deployment's default. The API requires
/// one.
fn output_cap(req: &chat::Request, d: &DeploymentView<'_>) -> Result<u64, UpstreamError> {
    req.max_completion_tokens
        .or(req.max_tokens)
        .or_else(|| default_max_tokens(d))
        .ok_or_else(|| {
            tracing::debug!("anthropic_call_without_output_cap");
            refused(UpstreamErrorClass::BadRequest)
        })
}

/// The `thinking` an explicit request field names, else the budget `reasoning_effort` stands
/// for, kept below the output cap the API requires it to be under.
fn thinking_of(
    req: &chat::Request,
    max_tokens: u64,
) -> Result<Option<wire::ThinkingConfig>, UpstreamError> {
    if let Some(explicit) = req.extra.get("thinking") {
        return serde_json::from_value(explicit.clone())
            .map(Some)
            .map_err(|_| unexpressible("thinking"));
    }
    let budget = match req.reasoning_effort.as_deref() {
        None | Some("none") => return Ok(None),
        Some("minimal" | "low") => MIN_THINKING_BUDGET,
        Some("medium") => 2048,
        Some("high") => 4096,
        Some(_) => return Err(unexpressible("reasoning_effort")),
    };
    let budget = budget.min(max_tokens.saturating_sub(1));
    if budget < MIN_THINKING_BUDGET {
        return Err(unexpressible("reasoning_effort"));
    }
    Ok(Some(wire::ThinkingConfig {
        kind: "enabled".to_owned(),
        budget_tokens: Some(budget),
        extra: Extra::new(),
    }))
}

fn output_config(format: Option<&chat::ResponseFormat>) -> Result<Option<Value>, UpstreamError> {
    let Some(format) = format else {
        return Ok(None);
    };
    match format.kind.as_str() {
        "text" => Ok(None),
        "json_schema" => format
            .json_schema
            .as_ref()
            .and_then(|schema| schema.schema.as_deref())
            .and_then(|schema| serde_json::from_str::<Value>(schema.get()).ok())
            .map(|schema| Some(json!({"format": {"type": "json_schema", "schema": schema}})))
            .ok_or_else(|| unexpressible("response_format")),
        _ => Err(unexpressible("response_format")),
    }
}

fn stop_sequences(stop: Option<&chat::Stop>) -> Option<Vec<String>> {
    stop.map(|stop| match stop {
        chat::Stop::One(one) => vec![one.clone()],
        chat::Stop::Many(many) => many.clone(),
    })
}

fn top_k(extra: &Extra) -> Result<Option<u64>, UpstreamError> {
    extra
        .get("top_k")
        .map(|value| value.as_u64().ok_or_else(|| unexpressible("top_k")))
        .transpose()
}

/// The Messages request a Chat request stands for.
pub(crate) fn request(
    req: &chat::Request,
    model: String,
    d: &DeploymentView<'_>,
) -> Result<wire::Request, UpstreamError> {
    check_params(&chat_params(req), d)?;
    let max_tokens = output_cap(req, d)?;
    let Conversation { system, turns } = conversation(&req.messages)?;
    let tools = wire_tools(req.tools.as_deref())?;
    let tool_choice = wire_choice(
        req.tool_choice.as_ref(),
        req.parallel_tool_calls,
        tools.is_some(),
    )?;
    let thinking = thinking_of(req, max_tokens)?;
    let thinking_on = thinking
        .as_ref()
        .is_some_and(|thinking| thinking.kind != "disabled");
    let forced = tool_choice
        .as_ref()
        .is_some_and(|choice| matches!(choice.kind.as_str(), "any" | "tool"));
    if thinking_on && forced {
        return Err(unexpressible("tool_choice"));
    }
    let sampled = |value: Option<f64>| value.filter(|_| !thinking_on);
    Ok(wire::Request {
        model,
        messages: turns.finish()?,
        max_tokens,
        system: system_raw(system)?,
        metadata: req.user.as_ref().map(|user| wire::Metadata {
            user_id: Some(user.clone()),
            extra: Extra::new(),
        }),
        stop_sequences: stop_sequences(req.stop.as_ref()),
        stream: req.stream,
        temperature: sampled(req.temperature),
        top_k: top_k(&req.extra)?.filter(|_| !thinking_on),
        top_p: sampled(req.top_p),
        tool_choice,
        tools,
        thinking,
        output_config: output_config(req.response_format.as_ref())?,
        service_tier: None,
        container: None,
        mcp_servers: None,
        context_management: None,
        cache_control: None,
        inference_geo: None,
        speed: None,
        diagnostics: None,
        extra: Extra::new(),
    })
}

// ---------------------------------------------------------------------------------------------
// The response direction
// ---------------------------------------------------------------------------------------------

/// `max_tokens` and an exhausted context are the only stops that are not a natural end.
fn finish_reason(stop: Option<&str>) -> &'static str {
    match stop {
        Some("max_tokens" | "model_context_window_exceeded") => "length",
        Some("tool_use") => "tool_calls",
        Some("refusal") => "content_filter",
        _ => "stop",
    }
}

fn wire_usage(usage: &wire::Usage) -> chat::Usage {
    let count = |count: &Nullable<u64>| count.value().copied().unwrap_or_default();
    let input = count(&usage.input_tokens);
    let read = count(&usage.cache_read_input_tokens);
    let write = count(&usage.cache_creation_input_tokens);
    let prompt = input.saturating_add(read).saturating_add(write);
    let completion = usage.output_tokens.unwrap_or_default();
    chat::Usage {
        prompt_tokens: Some(prompt),
        completion_tokens: Some(completion),
        total_tokens: prompt.checked_add(completion),
        prompt_tokens_details: (read > 0).then(|| chat::PromptTokensDetails {
            cached_tokens: Some(read),
            ..chat::PromptTokensDetails::default()
        }),
        completion_tokens_details: None,
        extra: Extra::from([
            ("cache_creation_input_tokens".to_owned(), Value::from(write)),
            ("cache_read_input_tokens".to_owned(), Value::from(read)),
        ]),
    }
}

pub(crate) fn response_of(response: wire::Response, created: u64) -> chat::Response {
    let usage = response.usage.value().map(wire_usage);
    let finish = finish_reason(response.stop_reason.value().map(String::as_str));
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut thinking = Vec::new();
    let mut calls = Vec::new();
    for block in response.content {
        match block {
            wire::ContentBlock::Text(block) => text.push_str(&block.text),
            wire::ContentBlock::Thinking(block) => {
                reasoning.push_str(&block.thinking);
                thinking.push(chat::ThinkingBlock::Thinking {
                    thinking: Some(block.thinking),
                    signature: block.signature,
                    cache_control: None,
                    extra: Extra::new(),
                });
            }
            wire::ContentBlock::RedactedThinking(block) => {
                thinking.push(chat::ThinkingBlock::RedactedThinking {
                    data: Some(block.data),
                    cache_control: None,
                    extra: Extra::new(),
                });
            }
            wire::ContentBlock::ToolUse(block) => calls.push(chat::ToolCall {
                id: block.id,
                kind: FUNCTION.to_owned(),
                function: chat::FunctionCall {
                    name: block.name,
                    arguments: block.input.get().to_owned(),
                    extra: Extra::new(),
                },
                extra: Extra::new(),
            }),
            _ => {}
        }
    }
    let content = if text.is_empty() && !calls.is_empty() {
        Nullable::Null
    } else {
        Nullable::Value(text)
    };
    chat::Response {
        id: response.id,
        object: OBJECT_COMPLETION.to_owned(),
        created,
        model: response.model,
        choices: vec![chat::Choice {
            index: 0,
            message: chat::AssistantMessage {
                role: ASSISTANT.to_owned(),
                content,
                refusal: Nullable::Absent,
                tool_calls: (!calls.is_empty()).then_some(calls),
                reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                thinking_blocks: (!thinking.is_empty()).then_some(thinking),
                extra: Extra::new(),
            },
            finish_reason: Nullable::Value(finish.to_owned()),
            logprobs: Nullable::Absent,
            extra: Extra::new(),
        }],
        usage: usage.map_or(Nullable::Absent, Nullable::Value),
        system_fingerprint: Nullable::Absent,
        service_tier: Nullable::Absent,
        extra: Extra::new(),
    }
}

/// What a stream remembers between its chunks.
struct ChunkState {
    id: String,
    model: String,
    created: u64,
    /// Tool call position by the index of its content block.
    tools: BTreeMap<u64, u32>,
}

impl ChunkState {
    fn chunk(&self, delta: chat::Delta, finish: Nullable<String>) -> chat::Chunk {
        chat::Chunk {
            id: Some(self.id.clone()),
            object: Some(OBJECT_CHUNK.to_owned()),
            created: Some(self.created),
            model: Some(self.model.clone()),
            choices: vec![chat::ChunkChoice {
                index: 0,
                delta,
                finish_reason: finish,
                logprobs: Nullable::Absent,
                extra: Extra::new(),
            }],
            usage: Nullable::Absent,
            system_fingerprint: Nullable::Absent,
            service_tier: Nullable::Absent,
            extra: Extra::new(),
        }
    }

    fn delta(&self, delta: chat::Delta) -> Option<chat::Chunk> {
        Some(self.chunk(delta, Nullable::Null))
    }

    fn tool_call(
        &self,
        index: u32,
        id: Option<String>,
        name: Option<String>,
        arguments: String,
    ) -> Option<chat::Chunk> {
        self.delta(chat::Delta {
            tool_calls: Some(vec![chat::ToolCallDelta {
                index,
                kind: id.is_some().then(|| FUNCTION.to_owned()),
                id,
                function: Some(chat::FunctionCallDelta {
                    name,
                    arguments: Some(arguments),
                    extra: Extra::new(),
                }),
                extra: Extra::new(),
            }]),
            ..chat::Delta::default()
        })
    }

    fn block_start(&mut self, start: &wire::ContentBlockStartEvent) -> Option<chat::Chunk> {
        match &start.content_block {
            wire::ContentBlock::ToolUse(block) => {
                let index = u32::try_from(self.tools.len()).unwrap_or(u32::MAX);
                self.tools.insert(start.index, index);
                self.tool_call(
                    index,
                    Some(block.id.clone()),
                    Some(block.name.clone()),
                    String::new(),
                )
            }
            wire::ContentBlock::RedactedThinking(block) => self.delta(chat::Delta {
                thinking_blocks: Some(vec![chat::ThinkingBlock::RedactedThinking {
                    data: Some(block.data.clone()),
                    cache_control: None,
                    extra: Extra::new(),
                }]),
                ..chat::Delta::default()
            }),
            _ => None,
        }
    }

    fn block_delta(&self, event: &wire::ContentBlockDeltaEvent) -> Option<chat::Chunk> {
        match &event.delta {
            wire::Delta::Text(delta) => self.delta(chat::Delta {
                content: Nullable::Value(delta.text.clone()),
                ..chat::Delta::default()
            }),
            wire::Delta::InputJson(delta) => {
                let index = *self.tools.get(&event.index)?;
                self.tool_call(index, None, None, delta.partial_json.clone())
            }
            wire::Delta::Thinking(delta) => self.delta(chat::Delta {
                reasoning_content: Some(delta.thinking.clone()),
                ..chat::Delta::default()
            }),
            wire::Delta::Signature(delta) => self.delta(chat::Delta {
                thinking_blocks: Some(vec![chat::ThinkingBlock::Thinking {
                    thinking: Some(String::new()),
                    signature: Some(delta.signature.clone()),
                    cache_control: None,
                    extra: Extra::new(),
                }]),
                ..chat::Delta::default()
            }),
            wire::Delta::Citations(_) | wire::Delta::Other(_) => None,
        }
    }

    fn convert(&mut self, event: &wire::StreamEvent) -> Option<chat::Chunk> {
        match event {
            wire::StreamEvent::MessageStart(start) => {
                self.id.clone_from(&start.message.id);
                self.model.clone_from(&start.message.model);
                self.delta(chat::Delta {
                    role: Nullable::Value(ASSISTANT.to_owned()),
                    ..chat::Delta::default()
                })
            }
            wire::StreamEvent::ContentBlockStart(start) => self.block_start(start),
            wire::StreamEvent::ContentBlockDelta(delta) => self.block_delta(delta),
            wire::StreamEvent::MessageDelta(delta) => {
                let reason = finish_reason(delta.delta.stop_reason.value().map(String::as_str));
                Some(self.chunk(chat::Delta::default(), Nullable::Value(reason.to_owned())))
            }
            wire::StreamEvent::ContentBlockStop(_)
            | wire::StreamEvent::MessageStop(_)
            | wire::StreamEvent::Ping(_)
            | wire::StreamEvent::Error(_)
            | wire::StreamEvent::Other(_) => None,
        }
    }
}

fn chunks(
    events: BoxStream<'static, Result<StreamItem<wire::StreamEvent>, UpstreamError>>,
    created: u64,
) -> impl Stream<Item = Result<StreamItem<chat::Chunk>, UpstreamError>> + Send + 'static {
    let state = ChunkState {
        id: String::new(),
        model: String::new(),
        created,
        tools: BTreeMap::new(),
    };
    events
        .scan(state, |state, item| {
            let out: Vec<Result<StreamItem<chat::Chunk>, UpstreamError>> = match item {
                Ok(StreamItem::Event(event)) => state
                    .convert(&event)
                    .into_iter()
                    .map(|chunk| Ok(StreamItem::Event(chunk)))
                    .collect(),
                Ok(StreamItem::Usage(usage)) => vec![Ok(StreamItem::Usage(usage))],
                Err(error) => vec![Err(error)],
            };
            future::ready(Some(out))
        })
        .flat_map(stream::iter)
}

impl AnthropicAdapter {
    pub(crate) async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        litellm_infra_providers_core::media::gate_content("anthropic", &call.request.messages)?;
        let attempt = Attempt::of(&call);
        let model =
            upstream_model_of(call.deployment.row, call.deployment.captured_model).into_owned();
        let body = request(&call.request, model, call.deployment)?;
        let streaming = body.stream == Some(true);
        let out = self.post(
            &attempt,
            MESSAGES_PATH,
            &body,
            if streaming { EVENT_STREAM } else { JSON },
        )?;
        let created = u64::try_from(self.deps.clock.now().as_second()).unwrap_or_default();
        if !streaming {
            let (response, usage) = self.unary(&attempt, out).await?;
            return Ok(Outcome::Complete(response_of(response, created), usage));
        }
        let events = self.open_events(&attempt, out).await?;
        Ok(Outcome::Stream(chunks(events, created).boxed()))
    }
}
