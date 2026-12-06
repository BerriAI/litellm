//! B7: text completion → chat / messages / responses (§7.5.3). Also the source-neutral dialog
//! that B7–B9 read their requests into, and its three target emitters, each built from the
//! B1/B2 target pieces.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::pin::Pin;

use futures_util::{Stream, StreamExt};
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_protocol::{ContentSource, Extra, Nullable, chat, completions, messages, responses};
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Number, Value, json};

use super::{
    BridgeCx, BridgeError, Effort, LossyReport, Recorder, SchemaFormat,
    b1::{
        self, Choice, MIN_THINKING_BUDGET, Sampling, ToolIds, Turns, capped_stop, custom_tool,
        image_source, metadata, sendable_thinking, system_raw, text_block, thinking, tool_input,
    },
    b2::{message_item, output_text, text_format},
    b3::usage_in_stream,
    b5::chat_message,
    b6::web_search_tool,
    data_url_of, from_raw, from_value, gated_effort, malformed, required_output_cap, to_raw,
    type_name,
};

/// A source field as the lossy report names it, with its value.
pub(super) struct Named<T> {
    pub(super) field: &'static str,
    pub(super) value: T,
}

impl<T> Named<T> {
    pub(super) fn new(field: &'static str, value: T) -> Named<T> {
        Named { field, value }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    User,
    Assistant,
}

pub(super) struct Turn {
    pub(super) role: Role,
    pub(super) pieces: Vec<Piece>,
}

/// One unit of turn content. Tool calls and results are placed by kind, text and media by role.
pub(super) enum Piece {
    Text(String),
    Media(Media),
    ToolCall {
        id: String,
        name: String,
        /// The arguments object as JSON text.
        arguments: String,
    },
    ToolResult {
        id: String,
        output: String,
        /// The source field that marked the result an error.
        error: Option<&'static str>,
    },
}

pub(super) struct Media {
    pub(super) field: &'static str,
    pub(super) media_type: String,
    pub(super) data: MediaData,
    pub(super) name: Option<String>,
}

pub(super) enum MediaData {
    Base64(String),
    Url(String),
}

enum MediaKind {
    Image,
    Pdf,
    Other,
}

impl Media {
    fn kind(&self) -> MediaKind {
        if self.media_type.starts_with("image/") {
            MediaKind::Image
        } else if self.media_type == "application/pdf" {
            MediaKind::Pdf
        } else {
            MediaKind::Other
        }
    }

    fn url(&self) -> String {
        match &self.data {
            MediaData::Base64(data) => data_url_of(&self.media_type, data),
            MediaData::Url(url) => url.clone(),
        }
    }

    fn source(&self) -> ContentSource {
        match &self.data {
            MediaData::Base64(data) => ContentSource::Base64 {
                media_type: self.media_type.clone(),
                data: data.clone(),
                extra: Extra::new(),
            },
            MediaData::Url(url) => ContentSource::Url {
                url: url.clone(),
                extra: Extra::new(),
            },
        }
    }
}

pub(super) struct FunctionTool {
    pub(super) name: String,
    pub(super) description: Option<String>,
    pub(super) parameters: Option<Box<RawValue>>,
}

pub(super) enum ToolMode {
    Auto,
    Required,
    None,
    Named(String),
}

pub(super) enum Format {
    JsonObject,
    Schema(SchemaFormat),
}

pub(super) enum Reasoning {
    Effort(String),
    Budget(u64),
    /// The model picks its own budget.
    Dynamic,
    Off,
}

/// A request as B7–B9 read it, before it takes a target's shape.
#[derive(Default)]
pub(super) struct Dialog {
    pub(super) model: String,
    pub(super) system: Vec<String>,
    pub(super) turns: Vec<Turn>,
    pub(super) tools: Vec<FunctionTool>,
    /// The source field that asked for the built-in web search tool.
    pub(super) web_search: Option<&'static str>,
    pub(super) tool_choice: Option<Named<ToolMode>>,
    pub(super) format: Option<Named<Format>>,
    pub(super) reasoning: Option<Named<Reasoning>>,
    pub(super) max_tokens: Option<Named<u64>>,
    pub(super) n: Option<Named<u32>>,
    pub(super) temperature: Option<f64>,
    pub(super) top_p: Option<f64>,
    pub(super) top_k: Option<Named<u64>>,
    pub(super) stop: Option<Named<Vec<String>>>,
    pub(super) seed: Option<Named<i64>>,
    pub(super) presence_penalty: Option<Named<f64>>,
    pub(super) frequency_penalty: Option<Named<f64>>,
    pub(super) logit_bias: Option<Named<BTreeMap<String, Number>>>,
    pub(super) user: Option<String>,
    pub(super) stream: Option<bool>,
}

/// The value under the target's own name; a source field of another name is Mapped.
fn renamed<T>(named: Option<Named<T>>, target: &str, rec: &mut Recorder) -> Option<T> {
    let named = named?;
    if named.field != target {
        rec.mapped(named.field);
    }
    Some(named.value)
}

fn refuse<T>(named: Option<&Named<T>>, rec: &mut Recorder) -> Result<(), BridgeError> {
    match named {
        Some(named) => rec.unsupported(named.field),
        None => Ok(()),
    }
}

fn single_choice(n: Option<&Named<u32>>) -> Result<(), BridgeError> {
    match n.is_some_and(|n| n.value > 1) {
        true => Err(BridgeError::NGreaterThanOne),
        false => Ok(()),
    }
}

/// Tool results lead a turn: chat wants them right after the calling turn, and Anthropic
/// refuses a user turn whose text comes before its `tool_result` blocks.
fn results_first(pieces: Vec<Piece>) -> impl Iterator<Item = Piece> {
    let (results, rest): (Vec<_>, Vec<_>) = pieces
        .into_iter()
        .partition(|piece| matches!(piece, Piece::ToolResult { .. }));
    results.into_iter().chain(rest)
}

/// The tool choice a target can be sent: none when no tool remains (Lossy), and a named tool
/// must be one of the declared functions (a built-in tool cannot be named).
fn usable_choice(
    choice: Option<Named<ToolMode>>,
    functions: &[FunctionTool],
    built_in_tool: bool,
    rec: &mut Recorder,
) -> Result<Option<ToolMode>, BridgeError> {
    let Some(Named { field, value }) = choice else {
        return Ok(None);
    };
    match &value {
        ToolMode::Named(name) if !functions.iter().any(|tool| tool.name == *name) => {
            Err(malformed(field))
        }
        _ if functions.is_empty() && !built_in_tool => {
            rec.lossy(field);
            Ok(None)
        }
        _ => {
            rec.mapped(field);
            Ok(Some(value))
        }
    }
}

/// The effort tier a chat or Responses target is sent.
fn effort(
    reasoning: Named<Reasoning>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<String>, BridgeError> {
    let Named { field, value } = reasoning;
    let tier = match value {
        Reasoning::Effort(effort) => return gated_effort(&effort, field, cx, rec),
        Reasoning::Off => "none",
        Reasoning::Dynamic => Effort::Medium.as_str(),
        Reasoning::Budget(budget) => cx
            .effort_table
            .budget_to_effort(cx.target_model, budget)
            .as_str(),
    };
    gated_effort(tier, field, cx, rec)
}

pub(super) fn chat_request(
    dialog: Dialog,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<chat::Request, BridgeError> {
    let mut out = Vec::new();
    for text in dialog.system {
        out.push(chat_message("system", &chat::Content::Text(text))?);
    }
    for turn in dialog.turns {
        chat_turn(turn, cx, rec, &mut out)?;
    }
    if let Some(field) = dialog.web_search {
        rec.unsupported(field)?;
    }
    refuse(dialog.top_k.as_ref(), rec)?;
    let mode = usable_choice(dialog.tool_choice, &dialog.tools, false, rec)?;
    let tools = (!dialog.tools.is_empty()).then(|| {
        dialog
            .tools
            .into_iter()
            .map(|tool| chat::Tool {
                kind: "function".to_owned(),
                function: Some(chat::FunctionDef {
                    name: tool.name,
                    description: tool.description,
                    parameters: tool.parameters,
                    strict: None,
                    extra: Extra::new(),
                }),
                extra: Extra::new(),
            })
            .collect()
    });
    let tool_choice = mode.map(|mode| match mode {
        ToolMode::Auto => chat::ToolChoice::Mode("auto".to_owned()),
        ToolMode::Required => chat::ToolChoice::Mode("required".to_owned()),
        ToolMode::None => chat::ToolChoice::Mode("none".to_owned()),
        ToolMode::Named(name) => chat::ToolChoice::Named(chat::NamedToolChoice {
            kind: "function".to_owned(),
            function: chat::ToolChoiceFunction {
                name,
                extra: Extra::new(),
            },
            extra: Extra::new(),
        }),
    });
    let response_format = dialog.format.map(|format| {
        rec.mapped(format.field);
        match format.value {
            Format::JsonObject => chat::ResponseFormat {
                kind: "json_object".to_owned(),
                json_schema: None,
                extra: Extra::new(),
            },
            Format::Schema(schema) => chat::ResponseFormat {
                kind: "json_schema".to_owned(),
                json_schema: Some(chat::JsonSchema {
                    name: schema.name,
                    description: schema.description,
                    schema: schema.schema,
                    strict: schema.strict,
                    extra: Extra::new(),
                }),
                extra: Extra::new(),
            },
        }
    });
    let reasoning_effort = match dialog.reasoning {
        Some(reasoning) => effort(reasoning, cx, rec)?,
        None => None,
    };
    Ok(chat::Request {
        model: dialog.model,
        messages: out,
        temperature: dialog.temperature,
        top_p: dialog.top_p,
        max_tokens: None,
        max_completion_tokens: renamed(dialog.max_tokens, "max_completion_tokens", rec),
        stop: renamed(dialog.stop, "stop", rec).map(chat::Stop::Many),
        n: renamed(dialog.n, "n", rec),
        stream: dialog.stream,
        stream_options: usage_in_stream(dialog.stream),
        tools,
        tool_choice,
        parallel_tool_calls: None,
        response_format,
        seed: renamed(dialog.seed, "seed", rec),
        user: dialog.user,
        reasoning_effort,
        logprobs: None,
        top_logprobs: None,
        logit_bias: renamed(dialog.logit_bias, "logit_bias", rec),
        presence_penalty: renamed(dialog.presence_penalty, "presence_penalty", rec),
        frequency_penalty: renamed(dialog.frequency_penalty, "frequency_penalty", rec),
        metadata: None,
        store: None,
        service_tier: None,
        modalities: None,
        audio: None,
        prediction: None,
        web_search_options: None,
        extra: Extra::new(),
    })
}

fn chat_turn(
    turn: Turn,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    out: &mut Vec<chat::Message>,
) -> Result<(), BridgeError> {
    let mut parts = Vec::new();
    let mut text = String::new();
    let mut calls = Vec::new();
    for piece in results_first(turn.pieces) {
        match piece {
            Piece::ToolResult { id, output, error } => {
                if let Some(field) = error {
                    rec.lossy(field);
                }
                let mut message = chat_message("tool", &chat::Content::Text(output))?;
                message.tool_call_id = Some(id);
                out.push(message);
            }
            Piece::ToolCall {
                id,
                name,
                arguments,
            } => calls.push(chat::ToolCall {
                id,
                kind: "function".to_owned(),
                function: chat::FunctionCall {
                    name,
                    arguments,
                    extra: Extra::new(),
                },
                extra: Extra::new(),
            }),
            Piece::Text(piece) if turn.role == Role::Assistant => text.push_str(&piece),
            Piece::Text(piece) => parts.push(chat::ContentPart::Text {
                text: piece,
                cache_control: None,
                extra: Extra::new(),
            }),
            Piece::Media(media) if turn.role == Role::Assistant => rec.unsupported(media.field)?,
            Piece::Media(media) => parts.extend(chat_media(&media, cx, rec)?),
        }
    }
    if turn.role == Role::User && !parts.is_empty() {
        let content = match parts.as_slice() {
            [chat::ContentPart::Text { text, .. }] => chat::Content::Text(text.clone()),
            _ => chat::Content::Parts(parts),
        };
        out.push(chat_message("user", &content)?);
    }
    if turn.role == Role::Assistant && (!text.is_empty() || !calls.is_empty()) {
        let mut message = match text.is_empty() {
            true => chat::Message {
                content: Nullable::Null,
                ..chat_message("assistant", &chat::Content::Text(String::new()))?
            },
            false => chat_message("assistant", &chat::Content::Text(text))?,
        };
        message.tool_calls = (!calls.is_empty()).then_some(calls);
        out.push(message);
    }
    Ok(())
}

fn chat_media(
    media: &Media,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<chat::ContentPart>, BridgeError> {
    let part = match (media.kind(), &media.data) {
        (MediaKind::Image, _) => chat::ContentPart::ImageUrl {
            image_url: chat::MediaUrl::Url(media.url()),
            extra: Extra::new(),
        },
        (MediaKind::Pdf, MediaData::Base64(_)) if cx.target_model_caps.file_input => {
            chat::ContentPart::File {
                file: chat::FileRef {
                    file_data: Some(media.url()),
                    file_id: None,
                    filename: media.name.clone(),
                    extra: Extra::new(),
                },
                extra: Extra::new(),
            }
        }
        _ => {
            rec.unsupported(media.field)?;
            return Ok(None);
        }
    };
    rec.mapped(media.field);
    Ok(Some(part))
}

pub(super) fn messages_request(
    dialog: Dialog,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<messages::Request, BridgeError> {
    single_choice(dialog.n.as_ref())?;
    let ids = dialog
        .turns
        .iter()
        .flat_map(|turn| turn.pieces.iter())
        .filter_map(|piece| match piece {
            Piece::ToolCall { id, .. } | Piece::ToolResult { id, .. } => Some(id.as_str()),
            Piece::Text(_) | Piece::Media(_) => None,
        });
    let mut turns = Turns::new(ToolIds::new(ids)?);
    for turn in dialog.turns {
        messages_turn(turn, cx, rec, &mut turns)?;
    }
    let (system, blank): (Vec<_>, Vec<_>) = dialog
        .system
        .into_iter()
        .partition(|text| !text.trim().is_empty());
    if !blank.is_empty() {
        rec.lossy("system");
    }
    let system = system_raw(
        system
            .into_iter()
            .map(|text| text_block(text, None))
            .collect(),
    )?;
    let max_tokens = required_output_cap(renamed(dialog.max_tokens, "max_tokens", rec), cx, rec)?;
    let built_in_tool = dialog.web_search.is_some() && cx.target_model_caps.web_search;
    let mode = usable_choice(dialog.tool_choice, &dialog.tools, built_in_tool, rec)?;
    let mut tools = Vec::new();
    for tool in dialog.tools {
        tools.push(custom_tool(
            &tool.name,
            tool.description,
            tool.parameters.as_deref(),
            None,
            &Extra::new(),
            cx,
            rec,
        )?);
    }
    if let Some(field) = dialog.web_search {
        if built_in_tool {
            rec.mapped(field);
            tools.push(web_search_tool());
        } else {
            rec.unsupported(field)?;
        }
    }
    let mut choice = match mode {
        None => Choice::Unset,
        Some(ToolMode::Auto) => Choice::of("auto", None),
        Some(ToolMode::Required) => Choice::of("any", None),
        Some(ToolMode::None) => Choice::NoTools,
        Some(ToolMode::Named(name)) => Choice::of("tool", Some(name)),
    };
    let output_config = match dialog.format {
        None => None,
        Some(Named {
            field,
            value: Format::JsonObject,
        }) => {
            rec.unsupported(field)?;
            None
        }
        Some(Named {
            field,
            value: Format::Schema(schema),
        }) => b1::structured_output(schema, field, cx, rec, &mut tools, &mut choice)?,
    };
    let (tools, tool_choice) = choice.finish(tools);
    let top_k = match dialog.top_k {
        Some(top_k) if cx.target_model_caps.top_k => Some(top_k),
        other => {
            refuse(other.as_ref(), rec)?;
            None
        }
    };
    let reasoning_field = dialog.reasoning.as_ref().map_or("reasoning", |r| r.field);
    let requested = match dialog.reasoning {
        Some(reasoning) => messages_thinking(reasoning, max_tokens, cx, rec)?,
        None => None,
    };
    let sampling = sendable_thinking(
        Sampling {
            thinking: requested,
            temperature: dialog.temperature,
            top_k,
            top_p: dialog.top_p,
        },
        reasoning_field,
        max_tokens,
        tool_choice.as_ref(),
        &turns,
        rec,
    );
    let top_k = renamed(sampling.top_k, "top_k", rec);
    let messages = turns.finish(cx, rec)?;
    refuse(dialog.seed.as_ref(), rec)?;
    refuse(dialog.presence_penalty.as_ref(), rec)?;
    refuse(dialog.frequency_penalty.as_ref(), rec)?;
    refuse(dialog.logit_bias.as_ref(), rec)?;
    Ok(messages::Request {
        model: dialog.model,
        messages,
        max_tokens,
        system,
        metadata: metadata(dialog.user.as_deref(), rec),
        stop_sequences: dialog
            .stop
            .map(|stop| capped_stop(stop.value, stop.field, rec)),
        stream: dialog.stream,
        temperature: sampling.temperature,
        top_k,
        top_p: sampling.top_p,
        tool_choice,
        tools,
        thinking: sampling.thinking,
        output_config,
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

/// A budget below Anthropic's minimum is raised to it (Lossy); a tier goes through the table. A
/// budget the client states at or above `max_tokens` is refused with the limit named, never
/// lowered (ruling 125).
fn messages_thinking(
    reasoning: Named<Reasoning>,
    max_tokens: u64,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<messages::ThinkingConfig>, BridgeError> {
    let Named { field, value } = reasoning;
    match value {
        Reasoning::Effort(effort) => thinking(Some(&effort), field, cx, rec),
        Reasoning::Off => thinking(Some("none"), field, cx, rec),
        Reasoning::Dynamic => thinking(Some(Effort::Medium.as_str()), field, cx, rec),
        Reasoning::Budget(_) if !cx.target_model_caps.reasoning => {
            rec.unsupported(field)?;
            Ok(None)
        }
        Reasoning::Budget(budget) if budget >= max_tokens => {
            Err(BridgeError::ThinkingBudgetNotBelowOutputCap {
                field: field.to_owned(),
                budget,
                max_tokens,
            })
        }
        Reasoning::Budget(budget) => {
            match budget < MIN_THINKING_BUDGET {
                true => rec.lossy(field),
                false => rec.mapped(field),
            }
            Ok(Some(messages::ThinkingConfig {
                kind: "enabled".to_owned(),
                budget_tokens: Some(budget.max(MIN_THINKING_BUDGET)),
                extra: Extra::new(),
            }))
        }
    }
}

fn messages_turn(
    turn: Turn,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    turns: &mut Turns,
) -> Result<(), BridgeError> {
    let mut blocks = Vec::new();
    for piece in results_first(turn.pieces) {
        match piece {
            Piece::ToolResult { id, output, error } => {
                turns.push_tool_result(messages::ContentBlock::ToolResult(
                    messages::ToolResultBlock {
                        tool_use_id: turns.tool_id(&id, rec),
                        content: Some(to_raw(&output, "tool_result.content")?),
                        is_error: error.map(|_| true),
                        cache_control: None,
                        extra: Extra::new(),
                    },
                ));
            }
            Piece::ToolCall {
                id,
                name,
                arguments,
            } => {
                turns.push_assistant_block(messages::ContentBlock::ToolUse(
                    messages::ToolUseBlock {
                        id: turns.tool_id(&id, rec),
                        name,
                        input: tool_input(&arguments)?,
                        cache_control: None,
                        extra: Extra::new(),
                    },
                ));
            }
            Piece::Text(text) if text.trim().is_empty() => rec.lossy("messages.content"),
            Piece::Text(text) if turn.role == Role::Assistant => {
                turns.push_assistant_block(messages::ContentBlock::Text(text_block(text, None)));
            }
            Piece::Text(text) => blocks.push(messages::ContentBlock::Text(text_block(text, None))),
            Piece::Media(media) if turn.role == Role::Assistant => rec.unsupported(media.field)?,
            Piece::Media(media) => blocks.extend(messages_media(&media, cx, rec)?),
        }
    }
    if !blocks.is_empty() {
        turns.push(b1::Turn::new("user", messages::Content::Blocks(blocks)));
    }
    Ok(())
}

fn messages_media(
    media: &Media,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<messages::ContentBlock>, BridgeError> {
    match media.kind() {
        MediaKind::Image => {
            let source = match &media.data {
                MediaData::Url(url) => image_source(url, media.field, cx, rec)?,
                MediaData::Base64(_) => {
                    rec.mapped(media.field);
                    Some(media.source())
                }
            };
            Ok(source.map(|source| {
                messages::ContentBlock::Image(messages::ImageBlock {
                    source,
                    cache_control: None,
                    extra: Extra::new(),
                })
            }))
        }
        MediaKind::Pdf if cx.target_model_caps.file_input => {
            rec.mapped(media.field);
            Ok(Some(messages::ContentBlock::Document(
                messages::DocumentBlock {
                    source: media.source(),
                    title: media.name.clone(),
                    context: None,
                    citations: None,
                    cache_control: None,
                    extra: Extra::new(),
                },
            )))
        }
        MediaKind::Pdf | MediaKind::Other => {
            rec.unsupported(media.field)?;
            Ok(None)
        }
    }
}

pub(super) fn responses_request(
    dialog: Dialog,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<responses::Request, BridgeError> {
    single_choice(dialog.n.as_ref())?;
    let mut items = Vec::new();
    for text in dialog.system {
        items.push(message_item("system", &Value::String(text))?);
    }
    for turn in dialog.turns {
        responses_turn(turn, cx, rec, &mut items)?;
    }
    let built_in_tool = dialog.web_search.is_some() && cx.target_model_caps.web_search;
    let mode = usable_choice(dialog.tool_choice, &dialog.tools, built_in_tool, rec)?;
    let mut tools: Vec<responses::Tool> = dialog
        .tools
        .into_iter()
        .map(|tool| responses::Tool {
            kind: "function".to_owned(),
            name: Some(tool.name),
            description: tool.description,
            parameters: tool.parameters,
            strict: None,
            extra: Extra::new(),
        })
        .collect();
    if let Some(field) = dialog.web_search {
        if cx.target_model_caps.web_search {
            rec.mapped(field);
            tools.push(responses::Tool {
                kind: "web_search".to_owned(),
                name: None,
                description: None,
                parameters: None,
                strict: None,
                extra: Extra::new(),
            });
        } else {
            rec.unsupported(field)?;
        }
    }
    let tool_choice = mode.map(|mode| match mode {
        ToolMode::Auto => json!("auto"),
        ToolMode::Required => json!("required"),
        ToolMode::None => json!("none"),
        ToolMode::Named(name) => json!({"type": "function", "name": name}),
    });
    let text = match dialog.format {
        None => None,
        Some(format) => {
            rec.mapped(format.field);
            Some(match format.value {
                Format::JsonObject => json!({"format": {"type": "json_object"}}),
                Format::Schema(schema) => json!({"format": text_format(&schema)?}),
            })
        }
    };
    let reasoning = match dialog.reasoning {
        Some(reasoning) => effort(reasoning, cx, rec)?.map(|effort| responses::ReasoningConfig {
            effort: Some(effort),
            summary: None,
            extra: Extra::new(),
        }),
        None => None,
    };
    for field in [
        dialog.top_k.as_ref().map(|named| named.field),
        dialog.stop.as_ref().map(|named| named.field),
        dialog.seed.as_ref().map(|named| named.field),
        dialog.presence_penalty.as_ref().map(|named| named.field),
        dialog.frequency_penalty.as_ref().map(|named| named.field),
        dialog.logit_bias.as_ref().map(|named| named.field),
    ]
    .into_iter()
    .flatten()
    {
        rec.unsupported(field)?;
    }
    Ok(responses::Request {
        model: dialog.model,
        input: Some(responses::Input::Items(items)),
        instructions: None,
        previous_response_id: None,
        tools: (!tools.is_empty()).then_some(tools),
        tool_choice,
        parallel_tool_calls: None,
        temperature: dialog.temperature,
        top_p: dialog.top_p,
        max_output_tokens: renamed(dialog.max_tokens, "max_output_tokens", rec),
        max_tool_calls: None,
        stream: dialog.stream,
        stream_options: None,
        store: Some(false),
        metadata: None,
        reasoning,
        text,
        truncation: None,
        include: None,
        user: dialog.user,
        service_tier: None,
        background: None,
        conversation: None,
        prompt_cache_key: None,
        safety_identifier: None,
        extra: Extra::new(),
    })
}

fn responses_turn(
    turn: Turn,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    items: &mut Vec<responses::Item>,
) -> Result<(), BridgeError> {
    let role = match turn.role {
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    let mut parts = Vec::new();
    for piece in results_first(turn.pieces) {
        match piece {
            Piece::ToolResult { id, output, error } => {
                if let Some(field) = error {
                    rec.lossy(field);
                }
                items.push(responses::Item::FunctionCallOutput(
                    responses::FunctionCallOutput {
                        call_id: id,
                        output: to_raw(&output, "function_call_output.output")?,
                        id: None,
                        status: None,
                        extra: Extra::new(),
                    },
                ));
            }
            Piece::ToolCall {
                id,
                name,
                arguments,
            } => {
                flush_parts(role, &mut parts, items)?;
                items.push(responses::Item::FunctionCall(responses::FunctionCall {
                    call_id: id,
                    name,
                    arguments,
                    id: None,
                    status: None,
                    extra: Extra::new(),
                }));
            }
            Piece::Text(text) if turn.role == Role::Assistant => parts.push(output_text(&text)),
            Piece::Text(text) => parts.push(json!({"type": "input_text", "text": text})),
            Piece::Media(media) if turn.role == Role::Assistant => rec.unsupported(media.field)?,
            Piece::Media(media) => parts.extend(responses_media(&media, cx, rec)?),
        }
    }
    flush_parts(role, &mut parts, items)
}

fn flush_parts(
    role: &str,
    parts: &mut Vec<Value>,
    items: &mut Vec<responses::Item>,
) -> Result<(), BridgeError> {
    if parts.is_empty() {
        return Ok(());
    }
    items.push(message_item(role, &Value::Array(std::mem::take(parts)))?);
    Ok(())
}

/// OpenAI requires a `filename` beside inline `file_data`.
const DEFAULT_PDF_NAME: &str = "document.pdf";

fn responses_media(
    media: &Media,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<Value>, BridgeError> {
    let part = match (media.kind(), &media.data) {
        (MediaKind::Image, _) => {
            json!({"type": "input_image", "image_url": media.url(), "detail": "auto"})
        }
        (MediaKind::Pdf, MediaData::Base64(_)) if cx.target_model_caps.file_input => json!({
            "type": "input_file",
            "file_data": media.url(),
            "filename": media.name.as_deref().unwrap_or(DEFAULT_PDF_NAME),
        }),
        (MediaKind::Pdf, MediaData::Url(url)) if cx.target_model_caps.file_input => {
            json!({"type": "input_file", "file_url": url})
        }
        _ => {
            rec.unsupported(media.field)?;
            return Ok(None);
        }
    };
    rec.mapped(media.field);
    Ok(Some(part))
}

/// One element of a string-array prompt, bridged as its own call (§8.7, D32).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FanOutPart {
    pub part_index: u32,
    pub prompt: String,
}

impl FanOutPart {
    /// The part's request: the source request with this element as its only prompt.
    pub fn request(&self, src: &completions::Request) -> completions::Request {
        completions::Request {
            model: src.model.clone(),
            prompt: completions::Prompt::Text(self.prompt.clone()),
            suffix: src.suffix.clone(),
            max_tokens: src.max_tokens,
            temperature: src.temperature,
            top_p: src.top_p,
            n: src.n,
            stream: src.stream,
            stream_options: src.stream_options.clone(),
            logprobs: src.logprobs,
            echo: src.echo,
            stop: src.stop.clone(),
            presence_penalty: src.presence_penalty,
            frequency_penalty: src.frequency_penalty,
            best_of: src.best_of,
            logit_bias: src.logit_bias.clone(),
            seed: src.seed,
            user: src.user.clone(),
            extra: src.extra.clone(),
        }
    }
}

/// A string-array prompt as one part per element, in order; the responses are merged into
/// `choices` in `part_index` order.
pub fn fan_out(prompts: &[String]) -> Vec<FanOutPart> {
    (0u32..)
        .zip(prompts)
        .map(|(part_index, prompt)| FanOutPart {
            part_index,
            prompt: prompt.clone(),
        })
        .collect()
}

/// `n > 1` is Mapped on chat; the other targets refuse it.
pub fn to_chat(
    src: &completions::Request,
    cx: &BridgeCx<'_>,
) -> Result<(chat::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, &mut rec)?;
    Ok((chat_request(dialog, cx, &mut rec)?, rec.finish()))
}

pub fn to_messages(
    src: &completions::Request,
    cx: &BridgeCx<'_>,
) -> Result<(messages::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, &mut rec)?;
    Ok((messages_request(dialog, cx, &mut rec)?, rec.finish()))
}

pub fn to_responses(
    src: &completions::Request,
    cx: &BridgeCx<'_>,
) -> Result<(responses::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, &mut rec)?;
    Ok((responses_request(dialog, cx, &mut rec)?, rec.finish()))
}

fn dialog(src: &completions::Request, rec: &mut Recorder) -> Result<Dialog, BridgeError> {
    rec.unknown("", &src.extra, &[])?;
    let prompt = prompt(&src.prompt)?;
    rec.mapped("prompt");
    rec.unsupported_if(src.suffix.is_some(), "suffix")?;
    rec.unsupported_if(src.echo == Some(true), "echo")?;
    rec.unsupported_if(src.best_of.is_some_and(|best| best > 1), "best_of")?;
    rec.unsupported_if(src.logprobs.is_some(), "logprobs")?;
    if let Some(options) = &src.stream_options {
        rec.unknown("stream_options", &options.extra, &[])?;
        rec.mapped("stream_options");
    }
    let stop = src.stop.as_ref().map(|stop| match stop {
        chat::Stop::One(one) => vec![one.clone()],
        chat::Stop::Many(many) => many.clone(),
    });
    Ok(Dialog {
        model: src.model.clone(),
        turns: vec![Turn {
            role: Role::User,
            pieces: vec![Piece::Text(prompt)],
        }],
        max_tokens: src.max_tokens.map(|cap| Named::new("max_tokens", cap)),
        n: src.n.map(|n| Named::new("n", n)),
        temperature: src.temperature,
        top_p: src.top_p,
        stop: stop.map(|stop| Named::new("stop", stop)),
        seed: src.seed.map(|seed| Named::new("seed", seed)),
        presence_penalty: src
            .presence_penalty
            .map(|p| Named::new("presence_penalty", p)),
        frequency_penalty: src
            .frequency_penalty
            .map(|p| Named::new("frequency_penalty", p)),
        logit_bias: src
            .logit_bias
            .clone()
            .map(|bias| Named::new("logit_bias", bias)),
        user: src.user.clone(),
        stream: src.stream,
        ..Dialog::default()
    })
}

/// A token prompt cannot be dropped and still leave a request, so it is refused under every
/// policy. A batch of strings reaches a bridge only through [`fan_out`].
fn prompt(prompt: &completions::Prompt) -> Result<String, BridgeError> {
    match prompt {
        completions::Prompt::Text(text) => Ok(text.clone()),
        completions::Prompt::Texts(texts) => match texts.as_slice() {
            [one] => Ok(one.clone()),
            _ => Err(malformed("prompt")),
        },
        completions::Prompt::Tokens(_) | completions::Prompt::TokenArrays(_) => {
            Err(BridgeError::Unsupported {
                field: "prompt".to_owned(),
            })
        }
    }
}

/// Maps tool call ids a request direction rewrote (E-T12-1 ③) back to the ids the client sent.
/// Built from the ids of the source request, with the same algorithm the request direction
/// used, so the two cannot drift apart.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IdRestore(BTreeMap<String, String>);

impl IdRestore {
    pub fn new<'a>(
        request_ids: impl IntoIterator<Item = &'a str>,
    ) -> Result<IdRestore, BridgeError> {
        let ids: Vec<&str> = request_ids.into_iter().collect();
        let turns = Turns::new(ToolIds::new(ids.iter().copied())?);
        let mut rec = Recorder::new(UnsupportedPolicy::Drop);
        let mut restore = BTreeMap::new();
        for id in ids {
            let rewritten = turns.tool_id(id, &mut rec);
            if rewritten != id {
                restore.insert(rewritten, id.to_owned());
            }
        }
        Ok(IdRestore(restore))
    }

    pub(super) fn restore(&self, id: &str) -> String {
        self.0.get(id).cloned().unwrap_or_else(|| id.to_owned())
    }
}

/// Everything a response direction reads besides the upstream body.
#[derive(Clone, Copy)]
pub struct ReplyCx<'a> {
    pub bridge: &'a BridgeCx<'a>,
    pub ids: &'a IdRestore,
    /// Unix seconds stamped on the source envelope; the upstream bodies of some targets carry none.
    pub created: u64,
    /// Whether the client asked for the model's reasoning back. Only B8 reads it: generateContent
    /// carries `thought` parts only when `thinkingConfig.includeThoughts` was set.
    pub reasoning_requested: bool,
    /// Whether the request direction carried a JSON-schema `response_format` on the forced tool.
    /// Only B1 reads it: its response direction turns that tool call back into content.
    pub json_answer: b1::JsonAnswer,
}

/// Why a streamed upstream cannot be continued. Every message is fixed text: the upstream error
/// body never reaches the client (§8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StreamFault {
    #[error("the upstream provider is overloaded")]
    Overloaded,
    #[error("the upstream provider rate limited the request")]
    RateLimited,
    #[error("the upstream provider rejected the request")]
    InvalidRequest,
    #[error("the upstream provider returned an error")]
    Upstream,
    #[error("the upstream stream ended before it completed")]
    Truncated,
    #[error("the upstream stream carried content the client protocol cannot represent")]
    Unsupported,
    #[error("the upstream stream could not be read")]
    Malformed,
}

impl StreamFault {
    /// Only the class of an upstream error survives, read from an allow-list of type names.
    pub(super) fn classify(kind: &str) -> StreamFault {
        match kind {
            "overloaded_error" | "overloaded" | "server_is_overloaded" | "service_unavailable" => {
                StreamFault::Overloaded
            }
            "rate_limit_error" | "rate_limit_exceeded" | "too_many_requests" => {
                StreamFault::RateLimited
            }
            "invalid_request_error" | "invalid_prompt" | "context_length_exceeded" => {
                StreamFault::InvalidRequest
            }
            _ => StreamFault::Upstream,
        }
    }

    fn of_error(error: &Value) -> StreamFault {
        ["type", "code"]
            .iter()
            .find_map(|key| error.get(key).and_then(Value::as_str))
            .map_or(StreamFault::Upstream, StreamFault::classify)
    }
}

/// A non-streamed response that cannot be bridged: a bridge limit, or a failed upstream.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResponseError {
    #[error(transparent)]
    Bridge(#[from] BridgeError),
    #[error(transparent)]
    Upstream(#[from] StreamFault),
}

/// An item of a bridged stream: an event of the client protocol, or, once, the lossy report of
/// the whole stream (emitted before the last item, also when the stream ends in a fault).
#[derive(Debug, Clone)]
pub enum Streamed<T> {
    Event(T),
    Lossy(LossyReport),
}

/// How a response field the client protocol cannot carry is treated: refused under `reject`,
/// counted as lossy under `drop`, never silent.
pub(super) fn unrepresentable(rec: &mut Recorder, field: &str) -> Result<(), BridgeError> {
    rec.unsupported(field)?;
    rec.lossy(field);
    Ok(())
}

pub(super) fn refuse_stream(rec: &mut Recorder, field: &str) -> Result<(), StreamFault> {
    unrepresentable(rec, field).map_err(|_| StreamFault::Unsupported)
}

/// Keys the typed response does not name are reported, never dropped without a trace.
/// Metadata of the exchange that no source protocol carries and that no client or ledger reads;
/// the only keys a response may leave out without a Lossy record.
const UNTRACKED_METADATA: &[&str] = &["system_fingerprint"];

pub(super) fn lossy_unknown(rec: &mut Recorder, prefix: &str, extra: &Extra, allowed: &[&str]) {
    extra
        .keys()
        .filter(|key| {
            !allowed.contains(&key.as_str()) && !UNTRACKED_METADATA.contains(&key.as_str())
        })
        .for_each(|key| rec.lossy(&format!("{prefix}.{key}")));
}

fn nonzero(count: u64) -> Option<u64> {
    (count > 0).then_some(count)
}

/// How a generation ended, in the vocabulary all targets share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Finish {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Other,
}

/// Opaque reasoning state of the upstream that follows the `Thought` it belongs to. It only
/// replays to the provider family that issued it (§7.1, §8.3), so a source that cannot hold it
/// reports it with [`Sealed::lost`] and never shows it as a field of another protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Sealed {
    Signature(String),
    Redacted(String),
    Encrypted { id: Option<String>, value: String },
}

impl Sealed {
    pub(super) fn lost(&self) -> &'static str {
        match self {
            Sealed::Signature(_) => "reasoning.signature",
            Sealed::Redacted(_) => "reasoning.redacted",
            Sealed::Encrypted { .. } => "reasoning.encrypted_content",
        }
    }
}

/// One unit of assistant output. Tool call ids are already restored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Out {
    Text(String),
    Thought(String),
    Sealed(Sealed),
    Refusal(String),
    Call {
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ReplyChoice {
    pub(super) index: u32,
    pub(super) parts: Vec<Out>,
    pub(super) finish: Finish,
}

/// An upstream response in the form every source protocol is rendered from. Reasoning
/// signatures and encrypted contents are reported and not carried (§7.5.3: they only replay to
/// the provider that issued them, and no source of B6 to B9 can hold them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Reply {
    pub(super) id: String,
    pub(super) model: String,
    pub(super) choices: Vec<ReplyChoice>,
    pub(super) usage: Option<Tokens>,
}

/// The price tier an upstream served a request on. It changes the price per token, so a bridge
/// never drops it without a record, and an unknown tier is refused rather than billed as standard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Tier {
    Standard,
    Priority,
    Batch,
    Flex,
}

impl Tier {
    fn parse(name: &str) -> Result<Tier, BridgeError> {
        match name {
            "standard" | "default" => Ok(Tier::Standard),
            "priority" => Ok(Tier::Priority),
            "batch" => Ok(Tier::Batch),
            "flex" => Ok(Tier::Flex),
            _ => Err(malformed("service_tier")),
        }
    }

    pub(super) fn anthropic_name(self) -> Option<&'static str> {
        match self {
            Tier::Standard => Some("standard"),
            Tier::Priority => Some("priority"),
            Tier::Batch => Some("batch"),
            Tier::Flex => None,
        }
    }

    pub(super) fn openai_name(self) -> Option<&'static str> {
        match self {
            Tier::Standard => Some("default"),
            Tier::Priority => Some("priority"),
            Tier::Flex => Some("flex"),
            Tier::Batch => None,
        }
    }
}

fn tier_of(name: Option<&str>) -> Result<Option<Tier>, BridgeError> {
    name.map(Tier::parse).transpose()
}

/// The tier name a source protocol carries, or a Lossy record when its vocabulary lacks the tier.
pub(super) fn carry_tier(
    tokens: &Tokens,
    name: fn(Tier) -> Option<&'static str>,
    rec: &mut Recorder,
) -> Option<&'static str> {
    let tier = tokens.tier?;
    let carried = name(tier);
    if carried.is_none() {
        rec.lossy("service_tier");
    }
    carried
}

/// A source protocol with no field for the tier records that the tier was lost.
pub(super) fn lose_tier(tokens: &Tokens, rec: &mut Recorder) {
    if tokens.tier.is_some() {
        rec.lossy("service_tier");
    }
}

/// Token counts with the OpenAI convention: `input` holds every prompt token (cached, written
/// to the cache, audio), `output` every generated token (reasoning, audio). The detail counts
/// are subsets, so converting between protocols never changes `input + output` (§6.4).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Tokens {
    pub(super) input: u64,
    pub(super) output: u64,
    pub(super) cache_read: u64,
    pub(super) cache_write: u64,
    pub(super) reasoning: u64,
    pub(super) audio_in: u64,
    pub(super) audio_out: u64,
    pub(super) tier: Option<Tier>,
}

impl Tokens {
    pub(super) fn total(&self) -> u64 {
        self.input.saturating_add(self.output)
    }

    fn checked(self) -> Result<Tokens, BridgeError> {
        let sound = self.cache_read.saturating_add(self.cache_write) <= self.input
            && self.audio_in <= self.input
            && self.reasoning.saturating_add(self.audio_out) <= self.output;
        sound.then_some(self).ok_or_else(|| malformed("usage"))
    }
}

/// Fills the missing one of prompt and completion from the total, never inventing a count.
fn counts(
    input: Option<u64>,
    output: Option<u64>,
    total: Option<u64>,
) -> Result<(u64, u64), BridgeError> {
    let missing = || malformed("usage.total_tokens");
    Ok(match (input, output, total) {
        (Some(input), Some(output), _) => (input, output),
        (Some(input), None, Some(total)) => (input, total.checked_sub(input).ok_or_else(missing)?),
        (None, Some(output), Some(total)) => {
            (total.checked_sub(output).ok_or_else(missing)?, output)
        }
        (input, output, _) => (input.unwrap_or(0), output.unwrap_or(0)),
    })
}

fn tokens_of_chat(usage: &chat::Usage, rec: &mut Recorder) -> Result<Tokens, BridgeError> {
    lossy_unknown(rec, "usage", &usage.extra, &[]);
    let (input, output) = counts(
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
    )?;
    let prompt = usage.prompt_tokens_details.as_ref();
    let completion = usage.completion_tokens_details.as_ref();
    if let Some(details) = prompt {
        lossy_unknown(rec, "usage.prompt_tokens_details", &details.extra, &[]);
    }
    if let Some(details) = completion {
        lossy_unknown(rec, "usage.completion_tokens_details", &details.extra, &[]);
        let predicted = details
            .accepted_prediction_tokens
            .unwrap_or(0)
            .max(details.rejected_prediction_tokens.unwrap_or(0));
        if predicted > 0 {
            rec.lossy("usage.prediction_tokens");
        }
    }
    Tokens {
        input,
        output,
        cache_read: prompt.and_then(|d| d.cached_tokens).unwrap_or(0),
        cache_write: 0,
        reasoning: completion.and_then(|d| d.reasoning_tokens).unwrap_or(0),
        audio_in: prompt.and_then(|d| d.audio_tokens).unwrap_or(0),
        audio_out: completion.and_then(|d| d.audio_tokens).unwrap_or(0),
        tier: None,
    }
    .checked()
}

/// `service_tier` and the cache breakdown are not token counts; every other extra key is
/// reported.
const MESSAGES_USAGE_NAMED: &[&str] = &["cache_creation", "service_tier"];

/// The one reader of a tier held as an untyped value: a value of any other type than a string is
/// refused, never read as "no tier".
fn extra_tier(value: Option<&Value>) -> Result<Option<Tier>, BridgeError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => tier_of(Some(name)),
        Some(_) => Err(malformed("service_tier")),
    }
}

fn messages_tier(extra: &Extra) -> Result<Option<Tier>, BridgeError> {
    extra_tier(extra.get("service_tier"))
}

fn tokens_of_messages(usage: &messages::Usage, rec: &mut Recorder) -> Result<Tokens, BridgeError> {
    lossy_unknown(rec, "usage", &usage.extra, MESSAGES_USAGE_NAMED);
    let read = usage.cache_read_input_tokens.value().copied().unwrap_or(0);
    let write = usage
        .cache_creation_input_tokens
        .value()
        .copied()
        .unwrap_or(0);
    let fresh = usage.input_tokens.value().copied().unwrap_or(0);
    Tokens {
        input: fresh.saturating_add(read).saturating_add(write),
        output: usage.output_tokens.unwrap_or(0),
        cache_read: read,
        cache_write: write,
        tier: messages_tier(&usage.extra)?,
        ..Tokens::default()
    }
    .checked()
}

fn tokens_of_responses(
    usage: &responses::Usage,
    rec: &mut Recorder,
) -> Result<Tokens, BridgeError> {
    lossy_unknown(rec, "usage", &usage.extra, &[]);
    let (input, output) = counts(usage.input_tokens, usage.output_tokens, usage.total_tokens)?;
    let cached = usage.input_tokens_details.as_ref();
    let reasoning = usage.output_tokens_details.as_ref();
    if let Some(details) = cached {
        lossy_unknown(rec, "usage.input_tokens_details", &details.extra, &[]);
    }
    if let Some(details) = reasoning {
        lossy_unknown(rec, "usage.output_tokens_details", &details.extra, &[]);
    }
    Tokens {
        input,
        output,
        cache_read: cached.and_then(|d| d.cached_tokens).unwrap_or(0),
        reasoning: reasoning.and_then(|d| d.reasoning_tokens).unwrap_or(0),
        ..Tokens::default()
    }
    .checked()
}

/// A chat-shaped usage, as a text completion carries it. The cache write count has no field
/// there; it stays inside `prompt_tokens`.
pub(super) fn chat_usage(tokens: &Tokens, rec: &mut Recorder) -> chat::Usage {
    if tokens.cache_write > 0 {
        rec.lossy("usage.cache_creation_input_tokens");
    }
    chat::Usage {
        prompt_tokens: Some(tokens.input),
        completion_tokens: Some(tokens.output),
        total_tokens: Some(tokens.total()),
        prompt_tokens_details: (tokens.cache_read > 0 || tokens.audio_in > 0).then(|| {
            chat::PromptTokensDetails {
                cached_tokens: nonzero(tokens.cache_read),
                audio_tokens: nonzero(tokens.audio_in),
                extra: Extra::new(),
            }
        }),
        completion_tokens_details: (tokens.reasoning > 0 || tokens.audio_out > 0).then(|| {
            chat::CompletionTokensDetails {
                reasoning_tokens: nonzero(tokens.reasoning),
                audio_tokens: nonzero(tokens.audio_out),
                accepted_prediction_tokens: None,
                rejected_prediction_tokens: None,
                extra: Extra::new(),
            }
        }),
        extra: Extra::new(),
    }
}

pub(super) fn responses_usage(tokens: &Tokens, rec: &mut Recorder) -> responses::Usage {
    if tokens.cache_write > 0 {
        rec.lossy("usage.cache_creation_input_tokens");
    }
    if tokens.audio_in > 0 || tokens.audio_out > 0 {
        rec.lossy("usage.audio_tokens");
    }
    responses::Usage {
        input_tokens: Some(tokens.input),
        output_tokens: Some(tokens.output),
        total_tokens: Some(tokens.total()),
        input_tokens_details: Some(responses::InputTokensDetails {
            cached_tokens: Some(tokens.cache_read),
            extra: Extra::new(),
        }),
        output_tokens_details: Some(responses::OutputTokensDetails {
            reasoning_tokens: Some(tokens.reasoning),
            extra: Extra::new(),
        }),
        extra: Extra::new(),
    }
}

// ---- readers of non-streamed targets ------------------------------------------------------

type Respond<S> = Result<(S, LossyReport), ResponseError>;

/// One response direction: read the target body, render the source body, report what was lost.
pub(super) fn respond<D, S>(
    dst: D,
    cx: &ReplyCx<'_>,
    read: impl FnOnce(D, &ReplyCx<'_>, &mut Recorder) -> Result<Reply, ResponseError>,
    write: impl FnOnce(Reply, &ReplyCx<'_>, &mut Recorder) -> Result<S, ResponseError>,
) -> Respond<S> {
    let mut rec = Recorder::new(cx.bridge.unsupported);
    let reply = read(dst, cx, &mut rec)?;
    let out = write(reply, cx, &mut rec)?;
    Ok((out, rec.finish()))
}

fn chat_thinking(blocks: &[chat::ThinkingBlock]) -> (String, Vec<Sealed>) {
    let mut text = String::new();
    let mut sealed = Vec::new();
    for block in blocks {
        match block {
            chat::ThinkingBlock::Thinking {
                thinking,
                signature,
                ..
            } => {
                text.push_str(thinking.as_deref().unwrap_or_default());
                sealed.extend(signature.clone().map(Sealed::Signature));
            }
            chat::ThinkingBlock::RedactedThinking { data, .. } => {
                sealed.push(Sealed::Redacted(data.clone().unwrap_or_default()));
            }
        }
    }
    (text, sealed)
}

fn chat_finish(reason: Option<&str>, rec: &mut Recorder) -> Finish {
    match reason {
        Some("stop") => Finish::Stop,
        Some("length") => Finish::Length,
        Some("tool_calls" | "function_call") => Finish::ToolCalls,
        Some("content_filter") => Finish::ContentFilter,
        Some(_) | None => {
            rec.lossy("finish_reason");
            Finish::Other
        }
    }
}

/// The tier belongs to the usage the ledger reads; with no usage to carry it, it is reported lost.
fn with_tier(usage: Option<Tokens>, tier: Option<Tier>, rec: &mut Recorder) -> Option<Tokens> {
    match (usage, tier) {
        (Some(tokens), Some(tier)) => Some(Tokens {
            tier: Some(tier),
            ..tokens
        }),
        (usage, Some(_)) => {
            rec.lossy("service_tier");
            usage
        }
        (usage, None) => usage,
    }
}

pub(super) fn reply_from_chat(
    resp: chat::Response,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<Reply, ResponseError> {
    lossy_unknown(rec, "response", &resp.extra, &[]);
    let tier = tier_of(resp.service_tier.value().map(String::as_str))?;
    let usage = with_tier(
        resp.usage
            .into_value()
            .map(|usage| tokens_of_chat(&usage, rec))
            .transpose()?,
        tier,
        rec,
    );
    let choices = resp
        .choices
        .into_iter()
        .map(|choice| chat_choice(choice, cx, rec))
        .collect::<Result<_, _>>()?;
    Ok(Reply {
        id: resp.id,
        model: resp.model,
        choices,
        usage,
    })
}

fn chat_choice(
    choice: chat::Choice,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<ReplyChoice, BridgeError> {
    lossy_unknown(rec, "choice", &choice.extra, &[]);
    if choice.logprobs.value().is_some() {
        rec.lossy("logprobs");
    }
    let finish = chat_finish(choice.finish_reason.value().map(String::as_str), rec);
    let message = choice.message;
    if message.role != "assistant" {
        return Err(malformed("choices.message.role"));
    }
    lossy_unknown(rec, "message", &message.extra, &[]);
    let (blocks, sealed) = message
        .thinking_blocks
        .as_deref()
        .map(chat_thinking)
        .unwrap_or_default();
    let thought = message.reasoning_content.unwrap_or(blocks);
    let mut parts = Vec::new();
    parts.extend((!thought.is_empty()).then_some(Out::Thought(thought)));
    parts.extend(sealed.into_iter().map(Out::Sealed));
    parts.extend(
        message
            .content
            .into_value()
            .filter(|text| !text.is_empty())
            .map(Out::Text),
    );
    parts.extend(
        message
            .refusal
            .into_value()
            .filter(|text| !text.is_empty())
            .map(Out::Refusal),
    );
    for call in message.tool_calls.unwrap_or_default() {
        if call.kind != "function" {
            unrepresentable(rec, "tool_calls.type")?;
            continue;
        }
        lossy_unknown(rec, "tool_calls", &call.extra, &[]);
        parts.push(Out::Call {
            id: cx.ids.restore(&call.id),
            name: call.function.name,
            arguments: call.function.arguments,
        });
    }
    Ok(ReplyChoice {
        index: choice.index,
        parts,
        finish,
    })
}

fn messages_finish(reason: Option<&str>, rec: &mut Recorder) -> Finish {
    match reason {
        Some("end_turn" | "stop_sequence") => Finish::Stop,
        Some("max_tokens" | "model_context_window_exceeded") => Finish::Length,
        Some("tool_use") => Finish::ToolCalls,
        Some("refusal") => Finish::ContentFilter,
        Some(_) | None => {
            rec.lossy("stop_reason");
            Finish::Other
        }
    }
}

pub(super) fn reply_from_messages(
    resp: messages::Response,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<Reply, ResponseError> {
    lossy_unknown(rec, "response", &resp.extra, &[]);
    if resp.stop_sequence.value().is_some() {
        rec.lossy("stop_sequence");
    }
    let finish = messages_finish(resp.stop_reason.value().map(String::as_str), rec);
    let usage = resp
        .usage
        .into_value()
        .map(|usage| tokens_of_messages(&usage, rec))
        .transpose()?;
    let mut parts = Vec::new();
    for block in resp.content {
        parts.extend(messages_block(block, cx, rec)?);
    }
    Ok(Reply {
        id: resp.id,
        model: resp.model,
        choices: vec![ReplyChoice {
            index: 0,
            parts,
            finish,
        }],
        usage,
    })
}

fn messages_block(
    block: messages::ContentBlock,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<Out>, BridgeError> {
    use messages::ContentBlock;
    Ok(match block {
        ContentBlock::Text(text) => {
            let cited = text.extra.get("citations").is_some_and(|c| !c.is_null());
            if cited {
                rec.lossy("citations");
            }
            vec![Out::Text(text.text)]
        }
        ContentBlock::Thinking(thinking) => {
            let signature = thinking
                .signature
                .map(|s| Out::Sealed(Sealed::Signature(s)));
            std::iter::once(Out::Thought(thinking.thinking))
                .chain(signature)
                .collect()
        }
        ContentBlock::RedactedThinking(redacted) => vec![
            Out::Thought(String::new()),
            Out::Sealed(Sealed::Redacted(redacted.data)),
        ],
        ContentBlock::ToolUse(call) => vec![Out::Call {
            id: cx.ids.restore(&call.id),
            name: call.name,
            arguments: call.input.get().to_owned(),
        }],
        ContentBlock::ServerToolUse(_) => {
            unrepresentable(rec, "server_tool_use")?;
            Vec::new()
        }
        ContentBlock::Other(raw) => {
            let kind = serde_json::from_str::<Value>(raw.get()).ok();
            unrepresentable(
                rec,
                kind.as_ref().and_then(type_name).unwrap_or("content_block"),
            )?;
            Vec::new()
        }
        ContentBlock::Image(_)
        | ContentBlock::Document(_)
        | ContentBlock::SearchResult(_)
        | ContentBlock::ToolResult(_) => {
            unrepresentable(rec, "content_block")?;
            Vec::new()
        }
    })
}

#[derive(Deserialize)]
struct OutputPart {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    refusal: Option<String>,
    annotations: Option<Vec<Value>>,
    logprobs: Option<Vec<Value>>,
    #[serde(flatten)]
    extra: Extra,
}

fn output_parts(content: Option<&RawValue>, rec: &mut Recorder) -> Result<Vec<Out>, BridgeError> {
    let Some(raw) = content else {
        return Ok(Vec::new());
    };
    let parts: Vec<OutputPart> = from_raw(raw, "output.content")?;
    let mut out = Vec::new();
    for part in parts {
        if part.annotations.is_some_and(|a| !a.is_empty()) {
            rec.lossy("annotations");
        }
        if part.logprobs.is_some_and(|l| !l.is_empty()) {
            rec.lossy("logprobs");
        }
        lossy_unknown(rec, "output.content", &part.extra, &[]);
        match (part.kind.as_str(), part.text, part.refusal) {
            ("output_text", Some(text), _) => out.push(Out::Text(text)),
            ("refusal", _, Some(refusal)) => out.push(Out::Refusal(refusal)),
            (kind, _, _) => unrepresentable(rec, &format!("output.content.{kind}"))?,
        }
    }
    Ok(out)
}

fn reasoning_text(item: &responses::Reasoning) -> Result<String, BridgeError> {
    #[derive(Deserialize)]
    struct SummaryText {
        text: String,
    }
    [item.summary.as_deref(), item.content.as_deref()]
        .into_iter()
        .flatten()
        .try_fold(String::new(), |text, raw| {
            let pieces: Vec<SummaryText> = from_raw(raw, "reasoning")?;
            Ok(pieces
                .into_iter()
                .fold(text, |joined, piece| joined + &piece.text))
        })
}

pub(super) fn reply_from_responses(
    resp: responses::Response,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<Reply, ResponseError> {
    lossy_unknown(rec, "response", &resp.extra, RESPONSES_NAMED);
    let tier = extra_tier(resp.extra.get("service_tier"))?;
    let finish = match resp.status.as_ref().map(responses::Status::as_str) {
        Some("completed") | None => None,
        Some("incomplete") => Some(responses_incomplete(&resp.incomplete_details, rec)),
        Some("failed") => {
            let error = resp.error.value().cloned().unwrap_or(Value::Null);
            return Err(StreamFault::of_error(&error).into());
        }
        Some(_) => return Err(malformed("status").into()),
    };
    let usage = with_tier(
        resp.usage
            .into_value()
            .map(|usage| tokens_of_responses(&usage, rec))
            .transpose()?,
        tier,
        rec,
    );
    let mut parts = Vec::new();
    for item in resp.output {
        parts.extend(responses_item(item, cx, rec)?);
    }
    let calls = parts.iter().any(|part| matches!(part, Out::Call { .. }));
    let finish = finish.unwrap_or(if calls {
        Finish::ToolCalls
    } else {
        Finish::Stop
    });
    Ok(Reply {
        id: resp.id,
        model: resp.model,
        choices: vec![ReplyChoice {
            index: 0,
            parts,
            finish,
        }],
        usage,
    })
}

/// Named by the typed response and carried by the reply, or telemetry of the exchange itself.
const RESPONSES_NAMED: &[&str] = &[
    "object",
    "created_at",
    "parallel_tool_calls",
    "store",
    "tools",
    "tool_choice",
    "temperature",
    "top_p",
    "max_output_tokens",
    "instructions",
    "metadata",
    "truncation",
    "text",
    "reasoning",
    "previous_response_id",
    "user",
    "background",
    "service_tier",
    "output_text",
];

fn responses_incomplete(details: &Nullable<Value>, rec: &mut Recorder) -> Finish {
    let reason = details
        .value()
        .and_then(|details| details.get("reason"))
        .and_then(Value::as_str);
    match reason {
        Some("max_output_tokens") => Finish::Length,
        Some("content_filter") => Finish::ContentFilter,
        _ => {
            rec.lossy("incomplete_details");
            Finish::Other
        }
    }
}

fn responses_item(
    item: responses::Item,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<Out>, BridgeError> {
    match item {
        responses::Item::Message(message) => output_parts(message.content.as_deref(), rec),
        responses::Item::FunctionCall(call) => Ok(vec![Out::Call {
            id: cx.ids.restore(&call.call_id),
            name: call.name,
            arguments: call.arguments,
        }]),
        responses::Item::Reasoning(item) => {
            let sealed = item.encrypted_content.clone().map(|value| {
                Out::Sealed(Sealed::Encrypted {
                    id: item.id.clone(),
                    value,
                })
            });
            Ok(std::iter::once(Out::Thought(reasoning_text(&item)?))
                .chain(sealed)
                .collect())
        }
        responses::Item::FunctionCallOutput(_) => {
            unrepresentable(rec, "function_call_output")?;
            Ok(Vec::new())
        }
        responses::Item::Other(raw) => {
            let kind = serde_json::from_str::<Value>(raw.get()).ok();
            unrepresentable(
                rec,
                kind.as_ref().and_then(type_name).unwrap_or("output_item"),
            )?;
            Ok(Vec::new())
        }
    }
}

// ---- streams ------------------------------------------------------------------------------

/// One step of a target stream in the form every source stream is rendered from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Ev {
    Start {
        id: String,
        model: String,
    },
    Text {
        choice: u32,
        text: String,
    },
    Thought {
        choice: u32,
        text: String,
    },
    Sealed {
        choice: u32,
        state: Sealed,
    },
    Refusal {
        choice: u32,
        text: String,
    },
    ToolStart {
        choice: u32,
        slot: u32,
        id: String,
        name: String,
    },
    ToolArgs {
        choice: u32,
        slot: u32,
        json: String,
    },
    Finish {
        choice: u32,
        finish: Finish,
    },
    Usage(Tokens),
    /// The upstream finished: every choice is closed and no further event follows.
    End,
}

pub(super) trait Reader {
    type Event;

    fn push(&mut self, event: Self::Event, rec: &mut Recorder) -> Result<Vec<Ev>, StreamFault>;

    /// The upstream ended; `Truncated` unless it ended the way its protocol says it does.
    fn finish(&mut self) -> Result<Vec<Ev>, StreamFault>;
}

pub(super) trait Writer {
    type Event;

    fn push(&mut self, ev: Ev, rec: &mut Recorder) -> Result<Vec<Self::Event>, StreamFault>;
}

struct Driver<S, R, W: Writer> {
    input: Pin<Box<S>>,
    reader: R,
    writer: W,
    policy: UnsupportedPolicy,
    rec: Recorder,
    queue: VecDeque<Result<Streamed<W::Event>, StreamFault>>,
    ended: bool,
}

impl<S, R, W> Driver<S, R, W>
where
    S: Stream<Item = Result<R::Event, StreamFault>>,
    R: Reader,
    W: Writer,
{
    async fn advance(&mut self) {
        let step = match self.input.next().await {
            Some(Ok(event)) => self
                .reader
                .push(event, &mut self.rec)
                .and_then(|evs| self.write(evs))
                .map(|out| (out, false)),
            Some(Err(fault)) => Err(fault),
            None => self
                .reader
                .finish()
                .and_then(|evs| self.write(evs))
                .map(|out| (out, true)),
        };
        match step {
            Ok((events, ended)) => {
                self.queue
                    .extend(events.into_iter().map(|event| Ok(Streamed::Event(event))));
                if ended {
                    self.report();
                }
            }
            Err(fault) => self.fail(fault),
        }
    }

    fn write(&mut self, evs: Vec<Ev>) -> Result<Vec<W::Event>, StreamFault> {
        let mut out = Vec::new();
        for ev in evs {
            out.extend(self.writer.push(ev, &mut self.rec)?);
        }
        Ok(out)
    }

    fn fail(&mut self, fault: StreamFault) {
        self.report();
        self.queue.push_back(Err(fault));
    }

    fn report(&mut self) {
        let rec = std::mem::replace(&mut self.rec, Recorder::new(self.policy));
        self.queue.push_back(Ok(Streamed::Lossy(rec.finish())));
        self.ended = true;
    }
}

/// Reads the target stream event by event, renders the source stream, and ends it with the
/// lossy report. A fault, an in-band upstream error or a stream that stops early ends it with
/// `Err`, after the report.
pub(super) fn drive<S, R, W>(
    input: S,
    reader: R,
    writer: W,
    policy: UnsupportedPolicy,
) -> impl Stream<Item = Result<Streamed<W::Event>, StreamFault>>
where
    S: Stream<Item = Result<R::Event, StreamFault>>,
    R: Reader,
    W: Writer,
{
    let driver = Driver {
        input: Box::pin(input),
        reader,
        writer,
        policy,
        rec: Recorder::new(policy),
        queue: VecDeque::new(),
        ended: false,
    };
    futures_util::stream::unfold(driver, |mut driver| async move {
        loop {
            if let Some(item) = driver.queue.pop_front() {
                return Some((item, driver));
            }
            if driver.ended {
                return None;
            }
            driver.advance().await;
        }
    })
}

#[derive(Default)]
struct ChatChoiceState {
    finished: bool,
    tools: BTreeSet<u32>,
    skipped: BTreeSet<u32>,
}

pub(super) struct ChatReader {
    ids: IdRestore,
    tier: Option<Tier>,
    started: bool,
    choices: BTreeMap<u32, ChatChoiceState>,
}

impl ChatReader {
    pub(super) fn new(ids: &IdRestore) -> ChatReader {
        ChatReader {
            ids: ids.clone(),
            tier: None,
            started: false,
            choices: BTreeMap::new(),
        }
    }

    fn choice(
        &mut self,
        choice: chat::ChunkChoice,
        rec: &mut Recorder,
        out: &mut Vec<Ev>,
    ) -> Result<(), StreamFault> {
        let index = choice.index;
        lossy_unknown(rec, "choice", &choice.extra, &[]);
        if choice.logprobs.value().is_some() {
            rec.lossy("logprobs");
        }
        let delta = choice.delta;
        lossy_unknown(rec, "delta", &delta.extra, &[]);
        let (blocks, sealed) = delta
            .thinking_blocks
            .as_deref()
            .map(chat_thinking)
            .unwrap_or_default();
        let thought = delta.reasoning_content.unwrap_or(blocks);
        let events = [(!thought.is_empty()).then_some(Ev::Thought {
            choice: index,
            text: thought,
        })];
        out.extend(events.into_iter().flatten());
        out.extend(sealed.into_iter().map(|state| Ev::Sealed {
            choice: index,
            state,
        }));
        let events = [
            delta
                .content
                .into_value()
                .filter(|text| !text.is_empty())
                .map(|text| Ev::Text {
                    choice: index,
                    text,
                }),
            delta
                .refusal
                .into_value()
                .filter(|text| !text.is_empty())
                .map(|text| Ev::Refusal {
                    choice: index,
                    text,
                }),
        ];
        out.extend(events.into_iter().flatten());
        for call in delta.tool_calls.unwrap_or_default() {
            self.tool(index, call, rec, out)?;
        }
        if let Some(reason) = choice.finish_reason.value() {
            self.choices.entry(index).or_default().finished = true;
            out.push(Ev::Finish {
                choice: index,
                finish: chat_finish(Some(reason), rec),
            });
        }
        Ok(())
    }

    fn tool(
        &mut self,
        choice: u32,
        call: chat::ToolCallDelta,
        rec: &mut Recorder,
        out: &mut Vec<Ev>,
    ) -> Result<(), StreamFault> {
        let state = self.choices.entry(choice).or_default();
        if call.kind.as_deref().is_some_and(|kind| kind != "function") {
            refuse_stream(rec, "tool_calls.type")?;
            state.skipped.insert(call.index);
            return Ok(());
        }
        if state.skipped.contains(&call.index) {
            return Ok(());
        }
        lossy_unknown(rec, "tool_calls", &call.extra, &[]);
        let function = call.function;
        if state.tools.insert(call.index) {
            let id = match call.id {
                Some(id) => self.ids.restore(&id),
                None => {
                    rec.mapped("tool_calls.id");
                    format!("call_{choice}_{}", call.index)
                }
            };
            let name = function
                .as_ref()
                .and_then(|function| function.name.clone())
                .unwrap_or_default();
            out.push(Ev::ToolStart {
                choice,
                slot: call.index,
                id,
                name,
            });
        }
        let json = function
            .and_then(|function| function.arguments)
            .filter(|json| !json.is_empty());
        out.extend(json.map(|json| Ev::ToolArgs {
            choice,
            slot: call.index,
            json,
        }));
        Ok(())
    }
}

impl Reader for ChatReader {
    type Event = chat::Chunk;

    fn push(&mut self, chunk: chat::Chunk, rec: &mut Recorder) -> Result<Vec<Ev>, StreamFault> {
        if let Some(error) = chunk.extra.get("error") {
            return Err(StreamFault::of_error(error));
        }
        lossy_unknown(rec, "chunk", &chunk.extra, &[]);
        let tier = tier_of(chunk.service_tier.value().map(String::as_str))
            .map_err(|_| StreamFault::Malformed)?;
        self.tier = tier.or(self.tier);
        let mut out = Vec::new();
        if !self.started {
            self.started = true;
            out.push(Ev::Start {
                id: chunk.id.unwrap_or_default(),
                model: chunk.model.unwrap_or_default(),
            });
        }
        for choice in chunk.choices {
            self.choice(choice, rec, &mut out)?;
        }
        if let Some(usage) = chunk.usage.into_value() {
            let tokens = tokens_of_chat(&usage, rec).map_err(|_| StreamFault::Malformed)?;
            out.push(Ev::Usage(Tokens {
                tier: self.tier,
                ..tokens
            }));
        }
        Ok(out)
    }

    fn finish(&mut self) -> Result<Vec<Ev>, StreamFault> {
        let done = !self.choices.is_empty() && self.choices.values().all(|state| state.finished);
        if done {
            return Ok(vec![Ev::End]);
        }
        Err(StreamFault::Truncated)
    }
}

#[derive(Clone, Copy)]
enum Block {
    Text,
    Thought,
    Tool(u32),
    Skipped,
}

#[derive(Default)]
struct MessagesUsage {
    input: Option<u64>,
    output: Option<u64>,
    cache_read: Option<u64>,
    cache_write: Option<u64>,
    tier: Option<Tier>,
}

impl MessagesUsage {
    fn merge(&mut self, usage: &messages::Usage, rec: &mut Recorder) -> Result<(), StreamFault> {
        lossy_unknown(rec, "usage", &usage.extra, MESSAGES_USAGE_NAMED);
        let tier = messages_tier(&usage.extra).map_err(|_| StreamFault::Malformed)?;
        self.tier = tier.or(self.tier);
        self.input = usage.input_tokens.value().copied().or(self.input);
        self.output = usage.output_tokens.or(self.output);
        self.cache_read = usage
            .cache_read_input_tokens
            .value()
            .copied()
            .or(self.cache_read);
        self.cache_write = usage
            .cache_creation_input_tokens
            .value()
            .copied()
            .or(self.cache_write);
        Ok(())
    }

    fn tokens(&self) -> Option<Tokens> {
        let reported = [self.input, self.output, self.cache_read, self.cache_write];
        if reported.iter().all(Option::is_none) {
            return None;
        }
        let read = self.cache_read.unwrap_or(0);
        let write = self.cache_write.unwrap_or(0);
        Some(Tokens {
            input: self
                .input
                .unwrap_or(0)
                .saturating_add(read)
                .saturating_add(write),
            output: self.output.unwrap_or(0),
            cache_read: read,
            cache_write: write,
            tier: self.tier,
            ..Tokens::default()
        })
    }
}

pub(super) struct MessagesReader {
    ids: IdRestore,
    started: bool,
    complete: bool,
    blocks: BTreeMap<u64, Block>,
    tools: u32,
    usage: MessagesUsage,
}

impl MessagesReader {
    pub(super) fn new(ids: &IdRestore) -> MessagesReader {
        MessagesReader {
            ids: ids.clone(),
            started: false,
            complete: false,
            blocks: BTreeMap::new(),
            tools: 0,
            usage: MessagesUsage::default(),
        }
    }

    fn block_start(
        &mut self,
        event: messages::ContentBlockStartEvent,
        rec: &mut Recorder,
    ) -> Result<Vec<Ev>, StreamFault> {
        use messages::ContentBlock;
        let (block, events) = match event.content_block {
            ContentBlock::Text(text) => (
                Block::Text,
                (!text.text.is_empty())
                    .then_some(Ev::Text {
                        choice: 0,
                        text: text.text,
                    })
                    .into_iter()
                    .collect(),
            ),
            ContentBlock::Thinking(thinking) => (
                Block::Thought,
                (!thinking.thinking.is_empty())
                    .then_some(Ev::Thought {
                        choice: 0,
                        text: thinking.thinking,
                    })
                    .into_iter()
                    .collect(),
            ),
            ContentBlock::RedactedThinking(redacted) => (
                Block::Thought,
                vec![Ev::Sealed {
                    choice: 0,
                    state: Sealed::Redacted(redacted.data),
                }],
            ),
            ContentBlock::ToolUse(call) => {
                let slot = self.tools;
                self.tools += 1;
                let start = Ev::ToolStart {
                    choice: 0,
                    slot,
                    id: self.ids.restore(&call.id),
                    name: call.name,
                };
                (Block::Tool(slot), vec![start])
            }
            other => {
                refuse_stream(rec, &block_name(&other))?;
                (Block::Skipped, Vec::new())
            }
        };
        self.blocks.insert(event.index, block);
        Ok(events)
    }

    fn block_delta(
        &mut self,
        event: messages::ContentBlockDeltaEvent,
        rec: &mut Recorder,
    ) -> Result<Vec<Ev>, StreamFault> {
        use messages::Delta;
        let block = self.blocks.get(&event.index).copied();
        let block = block.ok_or(StreamFault::Malformed)?;
        Ok(match (event.delta, block) {
            (_, Block::Skipped) => Vec::new(),
            (Delta::Text(delta), Block::Text) => vec![Ev::Text {
                choice: 0,
                text: delta.text,
            }],
            (Delta::Thinking(delta), Block::Thought) => {
                vec![Ev::Thought {
                    choice: 0,
                    text: delta.thinking,
                }]
            }
            (Delta::InputJson(delta), Block::Tool(slot)) => vec![Ev::ToolArgs {
                choice: 0,
                slot,
                json: delta.partial_json,
            }],
            (Delta::Signature(delta), Block::Thought) => vec![Ev::Sealed {
                choice: 0,
                state: Sealed::Signature(delta.signature),
            }],
            (Delta::Citations(_), Block::Text) => {
                rec.lossy("citations");
                Vec::new()
            }
            (Delta::Other(_), _) => {
                refuse_stream(rec, "delta")?;
                Vec::new()
            }
            _ => return Err(StreamFault::Malformed),
        })
    }
}

fn block_name(block: &messages::ContentBlock) -> String {
    use messages::ContentBlock;
    match block {
        ContentBlock::ServerToolUse(_) => "server_tool_use".to_owned(),
        ContentBlock::Other(raw) => serde_json::from_str::<Value>(raw.get())
            .ok()
            .as_ref()
            .and_then(type_name)
            .unwrap_or("content_block")
            .to_owned(),
        _ => "content_block".to_owned(),
    }
}

impl Reader for MessagesReader {
    type Event = messages::StreamEvent;

    fn push(
        &mut self,
        event: messages::StreamEvent,
        rec: &mut Recorder,
    ) -> Result<Vec<Ev>, StreamFault> {
        use messages::StreamEvent;
        if self.complete {
            return Ok(Vec::new());
        }
        match event {
            StreamEvent::MessageStart(start) => {
                self.started = true;
                if let Some(usage) = start.message.usage.value() {
                    self.usage.merge(usage, rec)?;
                }
                Ok(vec![Ev::Start {
                    id: start.message.id,
                    model: start.message.model,
                }])
            }
            StreamEvent::ContentBlockStart(start) => self.block_start(start, rec),
            StreamEvent::ContentBlockDelta(delta) => self.block_delta(delta, rec),
            StreamEvent::ContentBlockStop(_) | StreamEvent::Ping(_) => Ok(Vec::new()),
            StreamEvent::MessageDelta(delta) => {
                if let Some(usage) = &delta.usage {
                    self.usage.merge(usage, rec)?;
                }
                if delta.delta.stop_sequence.value().is_some() {
                    rec.lossy("stop_sequence");
                }
                let reason = delta.delta.stop_reason.value().map(String::as_str);
                Ok(reason
                    .map(|_| Ev::Finish {
                        choice: 0,
                        finish: messages_finish(reason, rec),
                    })
                    .into_iter()
                    .collect())
            }
            StreamEvent::MessageStop(_) => {
                self.complete = true;
                Ok(Vec::new())
            }
            StreamEvent::Error(error) => Err(StreamFault::classify(&error.error.kind)),
            StreamEvent::Other(raw) => {
                let kind = serde_json::from_str::<Value>(raw.get()).ok();
                refuse_stream(rec, kind.as_ref().and_then(type_name).unwrap_or("event"))?;
                Ok(Vec::new())
            }
        }
    }

    fn finish(&mut self) -> Result<Vec<Ev>, StreamFault> {
        if !(self.started && self.complete) {
            return Err(StreamFault::Truncated);
        }
        Ok(self
            .usage
            .tokens()
            .map(Ev::Usage)
            .into_iter()
            .chain(std::iter::once(Ev::End))
            .collect())
    }
}

/// Events of a Responses stream that carry no content of their own.
const RESPONSES_QUIET: &[&str] = &[
    "response.in_progress",
    "response.queued",
    "response.content_part.added",
    "response.content_part.done",
    "response.output_text.done",
    "response.refusal.done",
    "response.function_call_arguments.done",
    "response.reasoning_summary_part.added",
    "response.reasoning_summary_part.done",
    "response.reasoning_summary_text.done",
    "response.reasoning_text.done",
];

pub(super) struct ResponsesReader {
    ids: IdRestore,
    started: bool,
    complete: bool,
    items: BTreeMap<u64, Block>,
    args_seen: BTreeSet<u32>,
    tools: u32,
}

impl ResponsesReader {
    pub(super) fn new(ids: &IdRestore) -> ResponsesReader {
        ResponsesReader {
            ids: ids.clone(),
            started: false,
            complete: false,
            items: BTreeMap::new(),
            args_seen: BTreeSet::new(),
            tools: 0,
        }
    }

    fn item_added(&mut self, data: &Extra, rec: &mut Recorder) -> Result<Vec<Ev>, StreamFault> {
        let index = data
            .get("output_index")
            .and_then(Value::as_u64)
            .ok_or(StreamFault::Malformed)?;
        let item = data.get("item").ok_or(StreamFault::Malformed)?;
        let (block, events) = match type_name(item) {
            Some("message") => (Block::Text, Vec::new()),
            Some("reasoning") => (Block::Thought, Vec::new()),
            Some("function_call") => {
                let slot = self.tools;
                self.tools += 1;
                let call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .ok_or(StreamFault::Malformed)?;
                let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
                let start = Ev::ToolStart {
                    choice: 0,
                    slot,
                    id: self.ids.restore(call_id),
                    name: name.to_owned(),
                };
                (Block::Tool(slot), vec![start])
            }
            other => {
                refuse_stream(rec, other.unwrap_or("output_item"))?;
                (Block::Skipped, Vec::new())
            }
        };
        self.items.insert(index, block);
        Ok(events)
    }

    fn item_done(&mut self, data: &Extra) -> Vec<Ev> {
        let index = data.get("output_index").and_then(Value::as_u64);
        let item = data.get("item");
        let block = index.and_then(|index| self.items.get(&index)).copied();
        match (block, item) {
            (Some(Block::Thought), Some(item)) => item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .map(|value| Ev::Sealed {
                    choice: 0,
                    state: Sealed::Encrypted {
                        id: item.get("id").and_then(Value::as_str).map(str::to_owned),
                        value: value.to_owned(),
                    },
                })
                .into_iter()
                .collect(),
            (Some(Block::Tool(slot)), Some(item)) if !self.args_seen.contains(&slot) => item
                .get("arguments")
                .and_then(Value::as_str)
                .filter(|json| !json.is_empty())
                .map(|json| Ev::ToolArgs {
                    choice: 0,
                    slot,
                    json: json.to_owned(),
                })
                .into_iter()
                .collect(),
            _ => Vec::new(),
        }
    }

    fn delta(
        &mut self,
        kind: &str,
        data: &Extra,
        rec: &mut Recorder,
    ) -> Result<Vec<Ev>, StreamFault> {
        let text = data
            .get("delta")
            .and_then(Value::as_str)
            .ok_or(StreamFault::Malformed)?;
        let text = text.to_owned();
        Ok(match kind {
            "response.output_text.delta" => {
                if data
                    .get("logprobs")
                    .and_then(Value::as_array)
                    .is_some_and(|l| !l.is_empty())
                {
                    rec.lossy("logprobs");
                }
                vec![Ev::Text { choice: 0, text }]
            }
            "response.refusal.delta" => vec![Ev::Refusal { choice: 0, text }],
            "response.function_call_arguments.delta" => {
                let index = data
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .ok_or(StreamFault::Malformed)?;
                match self.items.get(&index) {
                    Some(Block::Tool(slot)) => {
                        self.args_seen.insert(*slot);
                        vec![Ev::ToolArgs {
                            choice: 0,
                            slot: *slot,
                            json: text,
                        }]
                    }
                    Some(Block::Skipped) => Vec::new(),
                    _ => return Err(StreamFault::Malformed),
                }
            }
            _ => vec![Ev::Thought { choice: 0, text }],
        })
    }

    fn terminal(
        &mut self,
        kind: &str,
        data: &Extra,
        rec: &mut Recorder,
    ) -> Result<Vec<Ev>, StreamFault> {
        let response = data.get("response").ok_or(StreamFault::Malformed)?;
        if kind == "response.failed" {
            return Err(response
                .get("error")
                .map_or(StreamFault::Upstream, StreamFault::of_error));
        }
        self.complete = true;
        let usage = match response.get("usage").filter(|usage| !usage.is_null()) {
            Some(usage) => {
                let usage: responses::Usage =
                    from_value(usage, "usage").map_err(|_| StreamFault::Malformed)?;
                let tier =
                    extra_tier(response.get("service_tier")).map_err(|_| StreamFault::Malformed)?;
                let tokens =
                    tokens_of_responses(&usage, rec).map_err(|_| StreamFault::Malformed)?;
                Some(Ev::Usage(Tokens { tier, ..tokens }))
            }
            None => None,
        };
        let finish = if kind == "response.incomplete" {
            let details = response
                .get("incomplete_details")
                .cloned()
                .map_or(Nullable::Null, Nullable::Value);
            responses_incomplete(&details, rec)
        } else if self.tools > 0 {
            Finish::ToolCalls
        } else {
            Finish::Stop
        };
        Ok(std::iter::once(Ev::Finish { choice: 0, finish })
            .chain(usage)
            .collect())
    }
}

impl Reader for ResponsesReader {
    type Event = responses::StreamEvent;

    fn push(
        &mut self,
        event: responses::StreamEvent,
        rec: &mut Recorder,
    ) -> Result<Vec<Ev>, StreamFault> {
        let kind = event.kind.as_str();
        if self.complete {
            return Ok(Vec::new());
        }
        match kind {
            "response.created" => {
                self.started = true;
                let response = event.data.get("response");
                let text = |key: &str| {
                    response
                        .and_then(|response| response.get(key))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned()
                };
                Ok(vec![Ev::Start {
                    id: text("id"),
                    model: text("model"),
                }])
            }
            "response.output_item.added" => self.item_added(&event.data, rec),
            "response.output_item.done" => Ok(self.item_done(&event.data)),
            "response.output_text.delta"
            | "response.refusal.delta"
            | "response.function_call_arguments.delta"
            | "response.reasoning_summary_text.delta"
            | "response.reasoning_text.delta" => self.delta(kind, &event.data, rec),
            "response.output_text.annotation.added" => {
                rec.lossy("annotations");
                Ok(Vec::new())
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                self.terminal(kind, &event.data, rec)
            }
            "error" => Err(StreamFault::of_error(&Value::Object(
                event.data.into_iter().collect(),
            ))),
            quiet if RESPONSES_QUIET.contains(&quiet) => Ok(Vec::new()),
            unknown => {
                refuse_stream(rec, unknown)?;
                Ok(Vec::new())
            }
        }
    }

    fn finish(&mut self) -> Result<Vec<Ev>, StreamFault> {
        if self.started && self.complete {
            return Ok(vec![Ev::End]);
        }
        Err(StreamFault::Truncated)
    }
}

/// A source that has one output, as B6 and B9 answer: a second choice cannot be carried.
pub(super) fn only_choice(
    choices: Vec<ReplyChoice>,
    rec: &mut Recorder,
) -> Result<ReplyChoice, ResponseError> {
    let mut choices = choices.into_iter();
    let first = choices.next().ok_or_else(|| malformed("choices"))?;
    if choices.next().is_some() {
        unrepresentable(rec, "choices")?;
    }
    Ok(first)
}

// ---- source: text completions --------------------------------------------------------------

fn completion_finish(finish: Finish, rec: &mut Recorder) -> &'static str {
    match finish {
        Finish::Stop | Finish::Other => "stop",
        Finish::Length => "length",
        Finish::ContentFilter => "content_filter",
        Finish::ToolCalls => {
            rec.lossy("finish_reason");
            "stop"
        }
    }
}

fn completion_choice(
    choice: ReplyChoice,
    rec: &mut Recorder,
) -> Result<completions::Choice, BridgeError> {
    let mut text = String::new();
    for part in choice.parts {
        match part {
            Out::Text(piece) => text.push_str(&piece),
            Out::Refusal(piece) => {
                rec.lossy("refusal");
                text.push_str(&piece);
            }
            Out::Thought(_) => rec.lossy("reasoning"),
            Out::Sealed(state) => rec.lossy(state.lost()),
            Out::Call { .. } => unrepresentable(rec, "tool_calls")?,
        }
    }
    Ok(completions::Choice {
        text,
        index: choice.index,
        logprobs: Nullable::Null,
        finish_reason: Nullable::Value(completion_finish(choice.finish, rec).to_owned()),
        extra: Extra::new(),
    })
}

fn completions_response(
    reply: Reply,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<completions::Response, ResponseError> {
    let usage = reply.usage.as_ref().map(|tokens| chat_usage(tokens, rec));
    if let Some(tokens) = &reply.usage {
        lose_tier(tokens, rec);
    }
    let choices = reply
        .choices
        .into_iter()
        .map(|choice| completion_choice(choice, rec))
        .collect::<Result<_, _>>()?;
    Ok(completions::Response {
        id: reply.id,
        object: "text_completion".to_owned(),
        created: cx.created,
        model: reply.model,
        choices,
        usage,
        system_fingerprint: Nullable::Absent,
        extra: Extra::new(),
    })
}

pub fn from_chat(
    dst: chat::Response,
    cx: &ReplyCx<'_>,
) -> Result<(completions::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_chat, completions_response)
}

pub fn from_messages(
    dst: messages::Response,
    cx: &ReplyCx<'_>,
) -> Result<(completions::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_messages, completions_response)
}

pub fn from_responses(
    dst: responses::Response,
    cx: &ReplyCx<'_>,
) -> Result<(completions::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_responses, completions_response)
}

fn sum(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    match (left, right) {
        (None, None) => None,
        (left, right) => Some(left.unwrap_or(0).saturating_add(right.unwrap_or(0))),
    }
}

fn with_total(usage: &chat::Usage) -> chat::Usage {
    let total = usage
        .total_tokens
        .or_else(|| sum(usage.prompt_tokens, usage.completion_tokens));
    chat::Usage {
        total_tokens: total,
        ..usage.clone()
    }
}

fn add_usage(left: &chat::Usage, right: &chat::Usage) -> chat::Usage {
    let (left, right) = (with_total(left), with_total(right));
    let prompt = [
        left.prompt_tokens_details.as_ref(),
        right.prompt_tokens_details.as_ref(),
    ];
    let completion = [
        left.completion_tokens_details.as_ref(),
        right.completion_tokens_details.as_ref(),
    ];
    let pick_prompt = |field: fn(&chat::PromptTokensDetails) -> Option<u64>| {
        prompt
            .iter()
            .flatten()
            .fold(None, |acc, details| sum(acc, field(details)))
    };
    let pick_completion = |field: fn(&chat::CompletionTokensDetails) -> Option<u64>| {
        completion
            .iter()
            .flatten()
            .fold(None, |acc, details| sum(acc, field(details)))
    };
    chat::Usage {
        prompt_tokens: sum(left.prompt_tokens, right.prompt_tokens),
        completion_tokens: sum(left.completion_tokens, right.completion_tokens),
        total_tokens: sum(left.total_tokens, right.total_tokens),
        prompt_tokens_details: prompt.iter().any(Option::is_some).then(|| {
            chat::PromptTokensDetails {
                cached_tokens: pick_prompt(|d| d.cached_tokens),
                audio_tokens: pick_prompt(|d| d.audio_tokens),
                extra: Extra::new(),
            }
        }),
        completion_tokens_details: completion.iter().any(Option::is_some).then(|| {
            chat::CompletionTokensDetails {
                reasoning_tokens: pick_completion(|d| d.reasoning_tokens),
                audio_tokens: pick_completion(|d| d.audio_tokens),
                accepted_prediction_tokens: pick_completion(|d| d.accepted_prediction_tokens),
                rejected_prediction_tokens: pick_completion(|d| d.rejected_prediction_tokens),
                extra: Extra::new(),
            }
        }),
        extra: Extra::new(),
    }
}

/// Merges the responses of a string-array prompt's parts into one, `choices` in `part_index`
/// order and re-indexed, `usage` the sum of the parts (§8.7, D32). The parts must be exactly
/// `0..n`. A part without usage leaves the merged usage out and says so: a partial sum would
/// pass for the total.
pub fn merge_fan_out(
    parts: Vec<(u32, completions::Response)>,
) -> Result<(completions::Response, LossyReport), BridgeError> {
    let mut parts = parts;
    parts.sort_by_key(|(part_index, _)| *part_index);
    let contiguous = (0u32..)
        .zip(&parts)
        .all(|(expected, (part_index, _))| expected == *part_index);
    if !contiguous {
        return Err(malformed("part_index"));
    }
    let mut rec = Recorder::new(UnsupportedPolicy::Drop);
    let responses: Vec<completions::Response> = parts.into_iter().map(|(_, resp)| resp).collect();
    let usage = responses.iter().map(|resp| resp.usage.as_ref()).try_fold(
        None::<chat::Usage>,
        |total, usage| {
            usage
                .map(|usage| match total {
                    Some(total) => add_usage(&total, usage),
                    None => with_total(usage),
                })
                .map(Some)
        },
    );
    if usage.is_none() {
        rec.lossy("usage");
    }
    let mut responses = responses.into_iter();
    let first = responses.next().ok_or_else(|| malformed("part_index"))?;
    let mut choices = first.choices;
    for resp in responses {
        choices.extend(resp.choices);
    }
    let mut position = 0u32;
    for choice in &mut choices {
        choice.index = position;
        position = position.saturating_add(1);
    }
    let merged = completions::Response {
        choices,
        usage: usage.flatten(),
        ..first
    };
    Ok((merged, rec.finish()))
}

/// Why the merge of the streams of a string-array prompt's parts cannot go on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanOutStreamError {
    /// A part later than the one being forwarded produced more chunks than the buffer bound: the
    /// merged stream ends with a protocol error rather than hold an unbounded buffer.
    BufferExceeded { part: u32 },
    /// A chunk or an end named a part the request does not have.
    UnknownPart { part: u32 },
}

/// Merges the streams of a string-array prompt's parts into the one stream the client reads
/// (§8.7, D32, UD-36): the parts run at once, but the client gets them in part order. The events of
/// part `k` are held until part `k - 1` has ended, within `bound` chunks per part; choices are
/// numbered `part_index * n + i`; the stream carries one identity (the first chunk's); the usage of
/// the parts is summed into one closing chunk, and only for a client that asked for it. The one
/// terminal `[DONE]` is the pipeline's.
#[derive(Debug)]
pub struct FanOutStreamMerge {
    n: u32,
    bound: usize,
    include_usage: bool,
    current: usize,
    held: Vec<VecDeque<completions::Chunk>>,
    ended: Vec<bool>,
    usage: Option<chat::Usage>,
    usage_missing: bool,
    reported: Vec<bool>,
    shape: Option<(String, u64, String)>,
}

impl FanOutStreamMerge {
    pub fn new(parts: u32, n: u32, bound: usize, include_usage: bool) -> FanOutStreamMerge {
        let count = usize::try_from(parts).unwrap_or(usize::MAX);
        FanOutStreamMerge {
            n: n.max(1),
            bound,
            include_usage,
            current: 0,
            held: (0..count).map(|_| VecDeque::new()).collect(),
            ended: vec![false; count],
            usage: None,
            usage_missing: false,
            reported: vec![false; count],
            shape: None,
        }
    }

    fn slot(&self, part: u32) -> Result<usize, FanOutStreamError> {
        usize::try_from(part)
            .ok()
            .filter(|slot| *slot < self.held.len())
            .ok_or(FanOutStreamError::UnknownPart { part })
    }

    /// The chunk as the merged stream carries it: the stream's identity, the usage taken out
    /// (it is counted once, at the end) and the choices numbered across the parts. `None` when
    /// nothing is left of it.
    fn shaped(&mut self, slot: usize, mut chunk: completions::Chunk) -> Option<completions::Chunk> {
        if let Some(usage) = chunk.usage.take() {
            if let Some(flag) = self.reported.get_mut(slot) {
                *flag = true;
            }
            self.usage = Some(match self.usage.take() {
                Some(total) => add_usage(&total, &usage),
                None => with_total(&usage),
            });
        }
        let (id, created, model) = self
            .shape
            .get_or_insert_with(|| (chunk.id.clone(), chunk.created, chunk.model.clone()))
            .clone();
        chunk.id = id;
        chunk.created = created;
        chunk.model = model;
        let base = u32::try_from(slot)
            .unwrap_or(u32::MAX)
            .saturating_mul(self.n);
        for choice in &mut chunk.choices {
            choice.index = choice.index.saturating_add(base);
        }
        (!chunk.choices.is_empty()).then_some(chunk)
    }

    /// A chunk of part `part` arrived: the chunks that can go to the client now.
    pub fn push(
        &mut self,
        part: u32,
        chunk: completions::Chunk,
    ) -> Result<Vec<completions::Chunk>, FanOutStreamError> {
        let slot = self.slot(part)?;
        let Some(shaped) = self.shaped(slot, chunk) else {
            return Ok(Vec::new());
        };
        if slot == self.current {
            return Ok(vec![shaped]);
        }
        let held = self
            .held
            .get_mut(slot)
            .ok_or(FanOutStreamError::UnknownPart { part })?;
        if held.len() >= self.bound {
            return Err(FanOutStreamError::BufferExceeded { part });
        }
        held.push_back(shaped);
        Ok(Vec::new())
    }

    /// The stream of part `part` ended: the held chunks of the parts behind it that are now due.
    pub fn end(&mut self, part: u32) -> Result<Vec<completions::Chunk>, FanOutStreamError> {
        let slot = self.slot(part)?;
        if let Some(flag) = self.ended.get_mut(slot) {
            *flag = true;
        }
        if !self.reported.get(slot).copied().unwrap_or(false) {
            self.usage_missing = true;
        }
        let mut out = Vec::new();
        while self.ended.get(self.current).copied().unwrap_or(false) {
            self.current += 1;
            if let Some(held) = self.held.get_mut(self.current) {
                out.extend(held.drain(..));
            }
        }
        Ok(out)
    }

    /// Every part has ended: the closing chunk with the usage of all of them, for a client that
    /// asked for usage and when every part reported its own (a partial sum would pass for the
    /// total).
    pub fn finish(&mut self) -> Option<completions::Chunk> {
        if !self.include_usage || self.usage_missing {
            return None;
        }
        let (id, created, model) = self.shape.clone()?;
        Some(completions::Chunk {
            id,
            object: "text_completion".to_owned(),
            created,
            model,
            choices: Vec::new(),
            usage: self.usage.take(),
            system_fingerprint: Nullable::Absent,
            extra: Extra::new(),
        })
    }
}

pub(super) struct CompletionsWriter {
    created: u64,
    id: String,
    model: String,
    finishes: BTreeMap<u32, Finish>,
    usage: Option<Tokens>,
}

impl CompletionsWriter {
    pub(super) fn new(created: u64) -> CompletionsWriter {
        CompletionsWriter {
            created,
            id: String::new(),
            model: String::new(),
            finishes: BTreeMap::new(),
            usage: None,
        }
    }

    fn chunk(
        &self,
        choices: Vec<completions::Choice>,
        usage: Option<chat::Usage>,
    ) -> completions::Chunk {
        completions::Chunk {
            id: self.id.clone(),
            object: "text_completion".to_owned(),
            created: self.created,
            model: self.model.clone(),
            choices,
            usage,
            system_fingerprint: Nullable::Absent,
            extra: Extra::new(),
        }
    }

    fn piece(index: u32, text: String, finish: Nullable<String>) -> completions::Choice {
        completions::Choice {
            text,
            index,
            logprobs: Nullable::Null,
            finish_reason: finish,
            extra: Extra::new(),
        }
    }
}

impl Writer for CompletionsWriter {
    type Event = completions::Chunk;

    fn push(&mut self, ev: Ev, rec: &mut Recorder) -> Result<Vec<completions::Chunk>, StreamFault> {
        match ev {
            Ev::Start { id, model } => {
                self.id = id;
                self.model = model;
                Ok(Vec::new())
            }
            Ev::Text { choice, text } => {
                Ok(vec![self.chunk(
                    vec![Self::piece(choice, text, Nullable::Null)],
                    None,
                )])
            }
            Ev::Refusal { choice, text } => {
                rec.lossy("refusal");
                Ok(vec![self.chunk(
                    vec![Self::piece(choice, text, Nullable::Null)],
                    None,
                )])
            }
            Ev::Thought { .. } => {
                rec.lossy("reasoning");
                Ok(Vec::new())
            }
            Ev::Sealed { state, .. } => {
                rec.lossy(state.lost());
                Ok(Vec::new())
            }
            Ev::ToolStart { .. } => {
                refuse_stream(rec, "tool_calls")?;
                Ok(Vec::new())
            }
            Ev::ToolArgs { .. } => Ok(Vec::new()),
            Ev::Finish { choice, finish } => {
                self.finishes.insert(choice, finish);
                Ok(Vec::new())
            }
            Ev::Usage(tokens) => {
                self.usage = Some(tokens);
                Ok(Vec::new())
            }
            Ev::End => {
                let finishes = std::mem::take(&mut self.finishes);
                let mut chunks: Vec<completions::Chunk> = finishes
                    .into_iter()
                    .map(|(choice, finish)| {
                        let reason = completion_finish(finish, rec).to_owned();
                        let piece = Self::piece(choice, String::new(), Nullable::Value(reason));
                        self.chunk(vec![piece], None)
                    })
                    .collect();
                if let Some(tokens) = self.usage.take() {
                    lose_tier(&tokens, rec);
                    chunks.push(self.chunk(Vec::new(), Some(chat_usage(&tokens, rec))));
                }
                Ok(chunks)
            }
        }
    }
}

pub fn stream_from_chat<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<completions::Chunk>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<chat::Chunk, StreamFault>>,
{
    drive(
        dst,
        ChatReader::new(cx.ids),
        CompletionsWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}

pub fn stream_from_messages<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<completions::Chunk>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<messages::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        MessagesReader::new(cx.ids),
        CompletionsWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}

pub fn stream_from_responses<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<completions::Chunk>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<responses::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        ResponsesReader::new(cx.ids),
        CompletionsWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}
