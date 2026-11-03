//! B7: text completion → chat / messages / responses (§7.5.3). Also the source-neutral dialog
//! that B7–B10 read their requests into, and its three target emitters, each built from the
//! B1/B2 target pieces.

use std::collections::BTreeMap;

use litellm_protocol::{ContentSource, Extra, Nullable, chat, completions, messages, responses};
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
    data_url_of, gated_effort, malformed, required_output_cap, to_raw,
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

/// A request as B7–B10 read it, before it takes a target's shape.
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
        Some(reasoning) => messages_thinking(reasoning, cx, rec)?,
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

/// A budget below Anthropic's minimum is raised to it (Lossy); a tier goes through the table.
fn messages_thinking(
    reasoning: Named<Reasoning>,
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
