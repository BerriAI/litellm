//! B9: Gemini Interactions → chat / messages / responses (§7.5.3).

use std::collections::BTreeMap;

use futures_util::Stream;
use litellm_protocol::{Extra, chat, interactions, messages, responses};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    BridgeCx, BridgeError, LossyReport, Recorder, SchemaFormat,
    b7::{
        ChatReader, Dialog, Ev, Finish, Format, FunctionTool, Media, MediaData, MessagesReader,
        Named, Out, Piece, Reasoning, Reply, ReplyCx, ResponseError, ResponsesReader, Role,
        StreamFault, Streamed, Tokens, ToolMode, Turn, Writer, chat_request, drive, lose_tier,
        messages_request, only_choice, reply_from_chat, reply_from_messages, reply_from_responses,
        respond, responses_request,
    },
    from_raw, from_value, is_http_url, malformed, to_raw, type_name,
};

/// The `response_format` name an interactions schema carries on targets that require one.
const SCHEMA_NAME: &str = "response";

pub fn to_chat(
    src: &interactions::Request,
    cx: &BridgeCx<'_>,
) -> Result<(chat::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, cx, &mut rec)?;
    Ok((chat_request(dialog, cx, &mut rec)?, rec.finish()))
}

pub fn to_messages(
    src: &interactions::Request,
    cx: &BridgeCx<'_>,
) -> Result<(messages::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, cx, &mut rec)?;
    Ok((messages_request(dialog, cx, &mut rec)?, rec.finish()))
}

pub fn to_responses(
    src: &interactions::Request,
    cx: &BridgeCx<'_>,
) -> Result<(responses::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, cx, &mut rec)?;
    Ok((responses_request(dialog, cx, &mut rec)?, rec.finish()))
}

fn dialog(
    src: &interactions::Request,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Dialog, BridgeError> {
    rec.unknown("", &src.extra, &[])?;
    // A hosted agent and a background job only run on a native interactions target.
    rec.unsupported_if(src.agent.is_some(), "agent")?;
    rec.unsupported_if(src.agent_config.is_some(), "agent_config")?;
    rec.unsupported_if(src.background == Some(true), "background")?;
    rec.unsupported_if(src.environment.is_some(), "environment")?;
    // Expanded into `input` before routing (§4.2 step 2); still present means unexpanded.
    rec.unsupported_if(
        src.previous_interaction_id.is_some(),
        "previous_interaction_id",
    )?;
    rec.unsupported_if(
        src.response_modalities
            .as_ref()
            .is_some_and(|modalities| modalities.iter().any(|m| !m.eq_ignore_ascii_case("text"))),
        "response_modalities",
    )?;
    if src.store.is_some() {
        rec.lossy("store");
    }
    let (tools, web_search) = tools(src.tools.as_deref(), rec)?;
    let config = src.generation_config.clone().unwrap_or_default();
    let params = generation(config, rec)?;
    rec.mapped("input");
    Ok(Dialog {
        model: cx.target_model.to_owned(),
        system: src.system_instruction.iter().cloned().collect(),
        turns: turns(&from_raw::<Value>(&src.input, "input")?, rec)?,
        tools,
        web_search,
        format: format(src, rec)?,
        stream: src.stream,
        ..params
    })
}

#[derive(Deserialize)]
struct TurnIn {
    role: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    content: Option<Value>,
    #[serde(flatten)]
    extra: Extra,
}

fn is_turn(value: &Value) -> bool {
    value.get("role").is_some() || matches!(type_name(value), Some("user_input" | "model_output"))
}

/// A string, one content, a list of contents (one user turn), or a list of turns or steps.
fn turns(input: &Value, rec: &mut Recorder) -> Result<Vec<Turn>, BridgeError> {
    match input {
        Value::String(text) => Ok(vec![Turn {
            role: Role::User,
            pieces: vec![Piece::Text(text.clone())],
        }]),
        Value::Array(items) if items.iter().any(is_turn) => {
            if !items.iter().all(is_turn) {
                return Err(malformed("input"));
            }
            items
                .iter()
                .filter_map(|item| turn(item, rec).transpose())
                .collect()
        }
        Value::Array(items) => Ok(vec![Turn {
            role: Role::User,
            pieces: pieces(items, rec)?,
        }]),
        Value::Object(_) if is_turn(input) => Ok(turn(input, rec)?.into_iter().collect()),
        Value::Object(_) => Ok(vec![Turn {
            role: Role::User,
            pieces: pieces(std::slice::from_ref(input), rec)?,
        }]),
        _ => Err(malformed("input")),
    }
}

fn turn(value: &Value, rec: &mut Recorder) -> Result<Option<Turn>, BridgeError> {
    let turn: TurnIn = from_value(value, "input")?;
    rec.unknown("input", &turn.extra, &[])?;
    let role = match (turn.kind.as_deref(), turn.role.as_deref()) {
        (Some("user_input"), _) | (None, Some("user")) => Role::User,
        (Some("model_output"), _) | (None, Some("model")) => Role::Assistant,
        _ => {
            rec.unsupported("input.role")?;
            return Ok(None);
        }
    };
    let pieces = match turn.content {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(text)) => vec![Piece::Text(text)],
        Some(Value::Array(items)) => pieces(&items, rec)?,
        Some(item @ Value::Object(_)) => pieces(std::slice::from_ref(&item), rec)?,
        Some(_) => return Err(malformed("input.content")),
    };
    Ok(Some(Turn { role, pieces }))
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Content {
    Text {
        text: Option<String>,
        #[serde(flatten)]
        extra: Extra,
    },
    Image(MediaIn),
    Document(MediaIn),
    Thought,
    FunctionCall {
        id: String,
        name: String,
        arguments: Value,
        #[serde(flatten)]
        extra: Extra,
    },
    FunctionResult {
        call_id: String,
        result: Value,
        is_error: Option<bool>,
        #[serde(flatten)]
        extra: Extra,
    },
    #[serde(untagged)]
    Other(Value),
}

#[derive(Deserialize)]
struct MediaIn {
    data: Option<String>,
    uri: Option<String>,
    mime_type: Option<String>,
    #[serde(flatten)]
    extra: Extra,
}

/// Citation annotations describe the earlier output only.
const TEXT_ARTIFACTS: &[&str] = &["annotations"];

fn pieces(items: &[Value], rec: &mut Recorder) -> Result<Vec<Piece>, BridgeError> {
    let mut pieces = Vec::new();
    for item in items {
        if let Value::String(text) = item {
            pieces.push(Piece::Text(text.clone()));
            continue;
        }
        let piece = match from_value::<Content>(item, "input.content")? {
            Content::Text { text, extra } => {
                rec.unknown("input.text", &extra, TEXT_ARTIFACTS)?;
                Some(Piece::Text(text.unwrap_or_default()))
            }
            Content::Image(media) => media_piece(media, "input.image", rec)?,
            Content::Document(media) => media_piece(media, "input.document", rec)?,
            Content::Thought => {
                rec.lossy("input.thought");
                None
            }
            Content::FunctionCall {
                id,
                name,
                arguments,
                extra,
            } => {
                rec.unknown("input.function_call", &extra, &[])?;
                Some(Piece::ToolCall {
                    id,
                    name,
                    arguments: to_raw(&arguments, "input.function_call.arguments")?
                        .get()
                        .to_owned(),
                })
            }
            Content::FunctionResult {
                call_id,
                result,
                is_error,
                extra,
            } => {
                rec.unknown("input.function_result", &extra, &["name"])?;
                let output = match result {
                    Value::String(text) => text,
                    other => to_raw(&other, "input.function_result.result")?
                        .get()
                        .to_owned(),
                };
                Some(Piece::ToolResult {
                    id: call_id,
                    output,
                    error: (is_error == Some(true)).then_some("input.function_result.is_error"),
                })
            }
            Content::Other(value) => {
                match type_name(&value) {
                    Some(kind) => rec.unsupported(&format!("input.{kind}"))?,
                    None => return Err(malformed("input.content")),
                }
                None
            }
        };
        pieces.extend(piece);
    }
    Ok(pieces)
}

/// Inline data needs its media type; a URI must be one the gateway may fetch (§8.4).
fn media_piece(
    media: MediaIn,
    field: &'static str,
    rec: &mut Recorder,
) -> Result<Option<Piece>, BridgeError> {
    rec.unknown(field, &media.extra, &[])?;
    let data = match (media.data, media.uri) {
        (Some(data), None) => MediaData::Base64(data),
        (None, Some(uri)) if is_http_url(&uri) => MediaData::Url(uri),
        (None, Some(_)) => {
            rec.unsupported(field)?;
            return Ok(None);
        }
        _ => return Err(malformed(field)),
    };
    let Some(media_type) = media.mime_type else {
        rec.unsupported(field)?;
        return Ok(None);
    };
    Ok(Some(Piece::Media(Media {
        field,
        media_type,
        data,
        name: None,
    })))
}

fn tools(
    source: Option<&[interactions::Tool]>,
    rec: &mut Recorder,
) -> Result<(Vec<FunctionTool>, Option<&'static str>), BridgeError> {
    let mut functions = Vec::new();
    let mut web_search = None;
    for tool in source.unwrap_or_default() {
        match tool.kind.as_str() {
            "function" => {
                rec.unknown("tools", &tool.extra, &[])?;
                functions.push(FunctionTool {
                    name: tool.name.clone().ok_or_else(|| malformed("tools.name"))?,
                    description: tool.description.clone(),
                    parameters: tool.parameters.clone(),
                });
            }
            "google_search" => {
                rec.unknown("tools", &tool.extra, &[])?;
                web_search = Some("tools.google_search");
            }
            kind => rec.unsupported(&format!("tools.{kind}"))?,
        }
    }
    Ok((functions, web_search))
}

fn generation(
    config: interactions::GenerationConfig,
    rec: &mut Recorder,
) -> Result<Dialog, BridgeError> {
    rec.unknown("generation_config", &config.extra, &["thinking_summaries"])?;
    if config.extra.contains_key("thinking_summaries") {
        rec.lossy("generation_config.thinking_summaries");
    }
    let tool_choice = match &config.tool_choice {
        Some(choice) => Some(Named::new(
            "generation_config.tool_choice",
            tool_choice(choice, rec)?,
        )),
        None => None,
    };
    Ok(Dialog {
        temperature: config.temperature,
        top_p: config.top_p,
        seed: config
            .seed
            .map(|seed| Named::new("generation_config.seed", seed)),
        stop: config
            .stop_sequences
            .map(|stop| Named::new("generation_config.stop_sequences", stop)),
        max_tokens: config
            .max_output_tokens
            .map(|cap| Named::new("generation_config.max_output_tokens", cap)),
        reasoning: config.thinking_level.map(|level| {
            Named::new(
                "generation_config.thinking_level",
                Reasoning::Effort(level.to_lowercase()),
            )
        }),
        tool_choice,
        ..Dialog::default()
    })
}

#[derive(Deserialize)]
struct ChoiceConfig {
    allowed_tools: AllowedTools,
    #[serde(flatten)]
    extra: Extra,
}

#[derive(Deserialize)]
struct AllowedTools {
    mode: Option<String>,
    tools: Option<Vec<String>>,
    #[serde(flatten)]
    extra: Extra,
}

/// `auto`, `any`, `none`, `validated`, or `allowed_tools` with a mode and tool names; a mode
/// that must call one of exactly one allowed tool names it.
fn tool_choice(choice: &Value, rec: &mut Recorder) -> Result<ToolMode, BridgeError> {
    const FIELD: &str = "generation_config.tool_choice";
    let (mode, allowed) = match choice {
        Value::String(mode) => (Some(mode.clone()), None),
        other => {
            let config: ChoiceConfig = from_value(other, FIELD)?;
            rec.unknown(FIELD, &config.extra, &[])?;
            rec.unknown(FIELD, &config.allowed_tools.extra, &[])?;
            (config.allowed_tools.mode, config.allowed_tools.tools)
        }
    };
    match (mode.as_deref(), allowed.as_deref()) {
        (Some("any"), Some([only])) => Ok(ToolMode::Named(only.clone())),
        (_, Some(_)) => {
            rec.unsupported("generation_config.tool_choice.allowed_tools")?;
            mode_of(mode.as_deref(), rec)
        }
        (mode, None) => mode_of(mode, rec),
    }
}

fn mode_of(mode: Option<&str>, rec: &mut Recorder) -> Result<ToolMode, BridgeError> {
    match mode {
        None | Some("auto") => Ok(ToolMode::Auto),
        Some("validated") => {
            rec.lossy("generation_config.tool_choice");
            Ok(ToolMode::Auto)
        }
        Some("any") => Ok(ToolMode::Required),
        Some("none") => Ok(ToolMode::None),
        Some(_) => Err(malformed("generation_config.tool_choice")),
    }
}

/// `response_format` is a JSON Schema; `response_mime_type` alone asks for JSON text.
fn format(
    src: &interactions::Request,
    rec: &mut Recorder,
) -> Result<Option<Named<Format>>, BridgeError> {
    match (src.response_mime_type.as_deref(), &src.response_format) {
        (None | Some("application/json"), Some(schema)) => Ok(Some(Named::new(
            "response_format",
            Format::Schema(SchemaFormat {
                name: SCHEMA_NAME.to_owned(),
                description: None,
                schema: Some(schema.clone()),
                strict: None,
            }),
        ))),
        (Some("application/json"), None) => {
            Ok(Some(Named::new("response_mime_type", Format::JsonObject)))
        }
        (None | Some("text/plain"), None) => Ok(None),
        (Some(_), _) => {
            rec.unsupported("response_mime_type")?;
            Ok(None)
        }
    }
}

fn interaction_status(finish: Finish) -> &'static str {
    match finish {
        Finish::Stop | Finish::Other => "completed",
        Finish::ToolCalls => "requires_action",
        Finish::Length => "incomplete",
        Finish::ContentFilter => "failed",
    }
}

/// `total_output_tokens` leaves out thoughts, which `total_thought_tokens` carries, so the
/// counts add up to `total_tokens`.
fn interactions_usage(tokens: &Tokens, rec: &mut Recorder) -> interactions::Usage {
    lose_tier(tokens, rec);
    if tokens.cache_write > 0 {
        rec.lossy("usage.cache_creation_input_tokens");
    }
    if tokens.audio_in > 0 || tokens.audio_out > 0 {
        rec.lossy("usage.audio_tokens");
    }
    interactions::Usage {
        total_input_tokens: Some(tokens.input),
        total_output_tokens: Some(tokens.output.saturating_sub(tokens.reasoning)),
        total_cached_tokens: Some(tokens.cache_read),
        total_reasoning_tokens: None,
        total_thought_tokens: Some(tokens.reasoning),
        total_tool_use_tokens: None,
        total_tokens: Some(tokens.total()),
        extra: Extra::new(),
    }
}

fn arguments_value(arguments: &str) -> Result<Value, BridgeError> {
    match arguments.trim() {
        "" => Ok(json!({})),
        text => serde_json::from_str(text).map_err(|_| malformed("tool_calls.arguments")),
    }
}

fn output_content(parts: Vec<Out>, rec: &mut Recorder) -> Result<Vec<Value>, BridgeError> {
    let mut out = Vec::new();
    for part in parts {
        match part {
            Out::Text(text) => out.push(json!({"type": "text", "text": text})),
            Out::Refusal(text) => {
                rec.lossy("refusal");
                out.push(json!({"type": "text", "text": text}));
            }
            Out::Thought(text) if text.is_empty() => {}
            Out::Thought(text) => {
                out.push(json!({"type": "thought", "summary": [{"type": "text", "text": text}]}));
            }
            Out::Sealed(state) => rec.lossy(state.lost()),
            Out::Call { id, name, arguments } => out.push(
                json!({"type": "function_call", "id": id, "name": name, "arguments": arguments_value(&arguments)?}),
            ),
        }
    }
    Ok(out)
}

fn iso(created: u64) -> Option<String> {
    let seconds = i64::try_from(created).ok()?;
    jiff::Timestamp::from_second(seconds)
        .ok()
        .map(|at| at.to_string())
}

fn interactions_response(
    reply: Reply,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<interactions::Response, ResponseError> {
    let usage = reply
        .usage
        .as_ref()
        .map(|tokens| interactions_usage(tokens, rec));
    let choice = only_choice(reply.choices, rec)?;
    let outputs = output_content(choice.parts, rec)?;
    Ok(interactions::Response {
        id: reply.id,
        object: Some("interaction".to_owned()),
        model: Some(reply.model),
        agent: None,
        status: interaction_status(choice.finish).to_owned(),
        created: iso(cx.created),
        updated: None,
        outputs: Some(to_raw(&outputs, "outputs")?),
        usage,
        previous_interaction_id: None,
        extra: Extra::new(),
    })
}

pub fn from_chat(
    dst: chat::Response,
    cx: &ReplyCx<'_>,
) -> Result<(interactions::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_chat, interactions_response)
}

pub fn from_messages(
    dst: messages::Response,
    cx: &ReplyCx<'_>,
) -> Result<(interactions::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_messages, interactions_response)
}

pub fn from_responses(
    dst: responses::Response,
    cx: &ReplyCx<'_>,
) -> Result<(interactions::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_responses, interactions_response)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StepKind {
    Text,
    Thought,
}

struct PendingCall {
    id: String,
    name: String,
    arguments: String,
}

/// Renders a stream as interaction events: `step.*` for text and thoughts, with function calls
/// whole at the end (an interaction names a call by its complete arguments).
pub(super) struct InteractionsWriter {
    created: u64,
    id: String,
    model: String,
    step: Option<StepKind>,
    index: u64,
    calls: BTreeMap<(u32, u32), PendingCall>,
    finish: Finish,
    usage: Option<Tokens>,
}

impl InteractionsWriter {
    pub(super) fn new(created: u64) -> InteractionsWriter {
        InteractionsWriter {
            created,
            id: String::new(),
            model: String::new(),
            step: None,
            index: 0,
            calls: BTreeMap::new(),
            finish: Finish::Stop,
            usage: None,
        }
    }

    fn event(&self, kind: &str, status: Option<&str>, body: Value) -> interactions::StreamEvent {
        let extra: Extra = match body {
            Value::Object(map) => map.into_iter().collect(),
            _ => Extra::new(),
        };
        interactions::StreamEvent {
            kind: kind.to_owned(),
            event_id: None,
            interaction_id: Some(self.id.clone()),
            status: status.map(str::to_owned),
            usage: None,
            extra,
        }
    }

    fn close_step(&mut self, out: &mut Vec<interactions::StreamEvent>) {
        if self.step.take().is_some() {
            out.push(self.event("step.stop", None, json!({"index": self.index})));
            self.index += 1;
        }
    }

    fn step(&mut self, kind: StepKind, delta: Value, out: &mut Vec<interactions::StreamEvent>) {
        if self.step != Some(kind) {
            self.close_step(out);
            let name = if kind == StepKind::Text {
                "text"
            } else {
                "thought"
            };
            out.push(self.event(
                "step.start",
                None,
                json!({"index": self.index, "step": {"type": name}}),
            ));
            self.step = Some(kind);
        }
        out.push(self.event(
            "step.delta",
            None,
            json!({"index": self.index, "delta": delta}),
        ));
    }

    fn finish_events(
        &mut self,
        out: &mut Vec<interactions::StreamEvent>,
        rec: &mut Recorder,
    ) -> Result<(), StreamFault> {
        self.close_step(out);
        let calls = std::mem::take(&mut self.calls);
        for call in calls.into_values() {
            let arguments = arguments_value(&call.arguments).map_err(|_| StreamFault::Malformed)?;
            let step = json!({"type": "function_call", "id": call.id, "name": call.name, "arguments": arguments});
            out.push(self.event(
                "step.start",
                None,
                json!({"index": self.index, "step": step}),
            ));
            out.push(self.event("step.stop", None, json!({"index": self.index})));
            self.index += 1;
        }
        let status = interaction_status(self.finish);
        let usage = self
            .usage
            .take()
            .map(|tokens| interactions_usage(&tokens, rec));
        let interaction =
            json!({"id": self.id, "object": "interaction", "status": status, "model": self.model});
        let mut done = self.event(
            "interaction.completed",
            Some(status),
            json!({"interaction": interaction}),
        );
        done.usage = usage;
        out.push(done);
        Ok(())
    }
}

impl Writer for InteractionsWriter {
    type Event = interactions::StreamEvent;

    fn push(
        &mut self,
        ev: Ev,
        rec: &mut Recorder,
    ) -> Result<Vec<interactions::StreamEvent>, StreamFault> {
        let mut out = Vec::new();
        match ev {
            Ev::Start { id, model } => {
                self.id = id;
                self.model = model;
                let interaction = json!({
                    "id": self.id, "object": "interaction", "status": "in_progress",
                    "model": self.model, "created": iso(self.created),
                });
                out.push(self.event(
                    "interaction.created",
                    Some("in_progress"),
                    json!({"interaction": interaction}),
                ));
            }
            Ev::Text { text, .. } => self.step(
                StepKind::Text,
                json!({"type": "text", "text": text}),
                &mut out,
            ),
            Ev::Refusal { text, .. } => {
                rec.lossy("refusal");
                self.step(
                    StepKind::Text,
                    json!({"type": "text", "text": text}),
                    &mut out,
                );
            }
            Ev::Thought { text, .. } if text.is_empty() => {}
            Ev::Thought { text, .. } => self.step(
                StepKind::Thought,
                json!({"type": "thought_summary", "content": {"type": "text", "text": text}}),
                &mut out,
            ),
            Ev::Sealed { state, .. } => rec.lossy(state.lost()),
            Ev::ToolStart {
                choice,
                slot,
                id,
                name,
            } => {
                let call = PendingCall {
                    id,
                    name,
                    arguments: String::new(),
                };
                self.calls.insert((choice, slot), call);
            }
            Ev::ToolArgs { choice, slot, json } => {
                let call = self
                    .calls
                    .get_mut(&(choice, slot))
                    .ok_or(StreamFault::Malformed)?;
                call.arguments.push_str(&json);
            }
            Ev::Finish { finish, .. } => self.finish = finish,
            Ev::Usage(tokens) => self.usage = Some(tokens),
            Ev::End => self.finish_events(&mut out, rec)?,
        }
        Ok(out)
    }
}

pub fn stream_from_chat<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<interactions::StreamEvent>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<chat::Chunk, StreamFault>>,
{
    drive(
        dst,
        ChatReader::new(cx.ids),
        InteractionsWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}

pub fn stream_from_messages<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<interactions::StreamEvent>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<messages::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        MessagesReader::new(cx.ids),
        InteractionsWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}

pub fn stream_from_responses<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<interactions::StreamEvent>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<responses::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        ResponsesReader::new(cx.ids),
        InteractionsWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}
