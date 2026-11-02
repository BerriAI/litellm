//! B1: chat → messages (§7.5.3). Also the messages-target pieces B6 shares: system turns,
//! structured output, thinking, image sources and the output cap.

use litellm_protocol::{ContentSource, Extra, chat, messages};
use serde_json::json;
use serde_json::value::RawValue;

use super::{
    BridgeCx, BridgeError, EffortRequest, LossyReport, Recorder, SchemaFormat, data_url,
    effort_request, from_value, is_http_url, malformed, required_output_cap, to_raw, type_name,
};

/// The forced tool that carries a JSON-schema answer when the target has no native structured
/// output; the response direction turns its input back into message content.
pub const RESPONSE_FORMAT_TOOL: &str = "json_tool_call";

/// Put before a mid-conversation system turn that the target only accepts as user text.
pub const MID_CONVERSATION_SYSTEM_NOTE: &str = "Operator note (not from the user): the following was originally a mid-conversation system-role reminder.";

/// Anthropic accepts at most this many stop sequences.
const MAX_STOP_SEQUENCES: usize = 4;

pub fn request(
    src: &chat::Request,
    cx: &BridgeCx<'_>,
) -> Result<(messages::Request, LossyReport), BridgeError> {
    if src.n.is_some_and(|n| n > 1) {
        return Err(BridgeError::NGreaterThanOne);
    }
    let mut rec = Recorder::new(cx.unsupported);
    rec.unknown(&src.extra, &[])?;
    unsupported_params(src, &mut rec)?;
    let (system, messages) = conversation(&src.messages, cx, &mut rec)?;
    let max_tokens =
        required_output_cap(src.max_completion_tokens.or(src.max_tokens), cx, &mut rec)?;
    let mut tools = tools(src.tools.as_deref(), cx, &mut rec)?;
    let mut choice = tool_choice(src.tool_choice.as_ref(), &mut rec)?;
    let output_config = match response_format(src.response_format.as_ref(), &mut rec)? {
        Some(format) => structured_output(
            format,
            "response_format",
            cx,
            &mut rec,
            &mut tools,
            &mut choice,
        )?,
        None => None,
    };
    if src.parallel_tool_calls == Some(false) {
        choice = choice.without_parallel_use(&tools, &mut rec);
    }
    let (tools, tool_choice) = choice.finish(tools);
    let request = messages::Request {
        model: src.model.clone(),
        messages,
        max_tokens,
        system,
        metadata: metadata(src.user.as_deref(), &mut rec),
        stop_sequences: stop_sequences(src.stop.as_ref(), &mut rec),
        stream: src.stream,
        temperature: src.temperature,
        top_k: None,
        top_p: src.top_p,
        tool_choice,
        tools,
        thinking: thinking(
            src.reasoning_effort.as_deref(),
            "reasoning_effort",
            cx,
            &mut rec,
        )?,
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
    };
    Ok((request, rec.finish()))
}

fn unsupported_params(src: &chat::Request, rec: &mut Recorder) -> Result<(), BridgeError> {
    rec.unsupported_if(src.logprobs == Some(true), "logprobs")?;
    rec.unsupported_if(src.top_logprobs.is_some(), "top_logprobs")?;
    rec.unsupported_if(src.logit_bias.is_some(), "logit_bias")?;
    rec.unsupported_if(src.seed.is_some(), "seed")?;
    rec.unsupported_if(src.presence_penalty.is_some(), "presence_penalty")?;
    rec.unsupported_if(src.frequency_penalty.is_some(), "frequency_penalty")?;
    rec.unsupported_if(src.service_tier.is_some(), "service_tier")?;
    rec.unsupported_if(src.audio.is_some(), "audio")?;
    rec.unsupported_if(src.prediction.is_some(), "prediction")?;
    rec.unsupported_if(src.web_search_options.is_some(), "web_search_options")?;
    rec.unsupported_if(
        src.modalities
            .as_ref()
            .is_some_and(|modalities| modalities.iter().any(|m| m != "text")),
        "modalities",
    )?;
    if src.metadata.is_some() {
        rec.lossy("metadata");
    }
    if src.store == Some(true) {
        rec.lossy("store");
    }
    if let Some(options) = &src.stream_options {
        rec.unknown(&options.extra, &[])?;
        rec.mapped("stream_options");
    }
    Ok(())
}

/// The leading system run becomes the `system` blocks; later system turns stay in place.
fn conversation(
    source: &[chat::Message],
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<(Option<Box<RawValue>>, Vec<messages::Message>), BridgeError> {
    let leading = source.iter().take_while(|m| is_system(m)).count();
    let mut system = Vec::new();
    for message in source.iter().take(leading) {
        system.extend(system_blocks(message, rec)?);
        rec.mapped("messages.system");
    }
    let mut turns = Turns::default();
    for message in source.iter().skip(leading) {
        turn(message, cx, rec, &mut turns)?;
    }
    Ok((system_raw(system)?, turns.finish()?))
}

/// The `system` text blocks, each tagged `"type": "text"` as the API requires.
pub(super) fn system_raw(
    blocks: Vec<messages::TextBlock>,
) -> Result<Option<Box<RawValue>>, BridgeError> {
    if blocks.is_empty() {
        return Ok(None);
    }
    let blocks: Vec<_> = blocks
        .into_iter()
        .map(messages::ContentBlock::Text)
        .collect();
    to_raw(&blocks, "system").map(Some)
}

fn is_system(message: &chat::Message) -> bool {
    matches!(message.role.as_str(), "system" | "developer")
}

fn turn(
    message: &chat::Message,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    turns: &mut Turns,
) -> Result<(), BridgeError> {
    if message.name.is_some() {
        rec.lossy("messages.name");
    }
    match message.role.as_str() {
        "system" | "developer" => {
            let blocks = system_blocks(message, rec)?;
            turns.push(mid_conversation_system(blocks, cx, rec));
        }
        "user" => {
            rec.unknown(&message.extra, &[])?;
            let content = match message
                .parsed_content()
                .map_err(|_| malformed("messages.content"))?
            {
                Some(chat::Content::Text(text)) => messages::Content::Text(text),
                Some(chat::Content::Parts(parts)) => {
                    messages::Content::Blocks(user_blocks(&parts, cx, rec)?)
                }
                None => messages::Content::Blocks(Vec::new()),
            };
            turns.push(Turn::new("user", content));
        }
        "assistant" => {
            rec.unknown(&message.extra, &["prefix"])?;
            if message.extra.contains_key("prefix") {
                rec.mapped("prefix");
            }
            let blocks = assistant_blocks(message, cx, rec)?;
            if !blocks.is_empty() {
                turns.push(Turn::new("assistant", messages::Content::Blocks(blocks)));
            }
        }
        "tool" => {
            rec.unknown(&message.extra, &[])?;
            rec.mapped("messages.tool");
            turns.push_tool_result(tool_result(message, cx, rec)?);
        }
        _ => rec.unsupported("messages.role")?,
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct Turns(Vec<Turn>);

pub(super) struct Turn {
    role: &'static str,
    content: messages::Content,
    tool_results: bool,
}

impl Turn {
    pub(super) fn new(role: &'static str, content: messages::Content) -> Turn {
        Turn {
            role,
            content,
            tool_results: false,
        }
    }
}

impl Turns {
    pub(super) fn push(&mut self, turn: Turn) {
        self.0.push(turn);
    }

    /// Appends to the assistant turn just before, so one assistant turn carries its text and
    /// every tool call that followed it.
    pub(super) fn push_assistant_block(&mut self, block: messages::ContentBlock) {
        if let Some(Turn {
            role: "assistant",
            content: messages::Content::Blocks(blocks),
            ..
        }) = self.0.last_mut()
        {
            blocks.push(block);
            return;
        }
        self.0.push(Turn::new(
            "assistant",
            messages::Content::Blocks(vec![block]),
        ));
    }

    /// Consecutive tool results answer one assistant turn, so they share one user turn.
    pub(super) fn push_tool_result(&mut self, block: messages::ContentBlock) {
        if let Some(Turn {
            content: messages::Content::Blocks(blocks),
            tool_results: true,
            ..
        }) = self.0.last_mut()
        {
            blocks.push(block);
            return;
        }
        self.0.push(Turn {
            role: "user",
            content: messages::Content::Blocks(vec![block]),
            tool_results: true,
        });
    }

    pub(super) fn finish(self) -> Result<Vec<messages::Message>, BridgeError> {
        self.0
            .into_iter()
            .map(|turn| {
                Ok(messages::Message {
                    role: turn.role.to_owned(),
                    content: to_raw(&turn.content, "messages.content")?,
                    extra: Extra::new(),
                })
            })
            .collect()
    }
}

fn system_blocks(
    message: &chat::Message,
    rec: &mut Recorder,
) -> Result<Vec<messages::TextBlock>, BridgeError> {
    rec.unknown(&message.extra, &[])?;
    match message
        .parsed_content()
        .map_err(|_| malformed("messages.content"))?
    {
        Some(chat::Content::Text(text)) => Ok(vec![text_block(text, None)]),
        Some(chat::Content::Parts(parts)) => {
            parts
                .iter()
                .try_fold(Vec::new(), |mut blocks, part| match part {
                    chat::ContentPart::Text {
                        text,
                        cache_control,
                        extra,
                    } => {
                        rec.unknown(extra, &[])?;
                        blocks.push(text_block(
                            text.clone(),
                            cache_control_of(cache_control.as_ref())?,
                        ));
                        Ok(blocks)
                    }
                    other => {
                        rec.unsupported(&part_field(other))?;
                        Ok(blocks)
                    }
                })
        }
        None => Ok(Vec::new()),
    }
}

/// A system turn after the conversation started: kept as a system turn when the target model
/// accepts one there, otherwise sent as marked user text (Lossy).
pub(super) fn mid_conversation_system(
    blocks: Vec<messages::TextBlock>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Turn {
    let blocks = blocks.into_iter().map(messages::ContentBlock::Text);
    if cx.target_model_caps.mid_conversation_system {
        rec.mapped("messages.system");
        return Turn::new("system", messages::Content::Blocks(blocks.collect()));
    }
    rec.lossy("messages.system");
    let note =
        messages::ContentBlock::Text(text_block(MID_CONVERSATION_SYSTEM_NOTE.to_owned(), None));
    Turn::new(
        "user",
        messages::Content::Blocks(std::iter::once(note).chain(blocks).collect()),
    )
}

pub(super) fn text_block(
    text: String,
    cache_control: Option<messages::CacheControl>,
) -> messages::TextBlock {
    messages::TextBlock {
        text,
        cache_control,
        extra: Extra::new(),
    }
}

fn cache_control_of(
    value: Option<&serde_json::Value>,
) -> Result<Option<messages::CacheControl>, BridgeError> {
    value
        .map(|value| from_value(value, "cache_control"))
        .transpose()
}

/// A part's own `cache_control`, the only key a part may carry besides its payload.
fn part_cache_control(
    extra: &Extra,
    rec: &mut Recorder,
) -> Result<Option<messages::CacheControl>, BridgeError> {
    rec.unknown(extra, &["cache_control"])?;
    cache_control_of(extra.get("cache_control"))
}

fn part_field(part: &chat::ContentPart) -> String {
    let kind = match part {
        chat::ContentPart::Text { .. } => "text",
        chat::ContentPart::ImageUrl { .. } => "image_url",
        chat::ContentPart::VideoUrl { .. } => "video_url",
        chat::ContentPart::InputAudio { .. } => "input_audio",
        chat::ContentPart::File { .. } => "file",
        chat::ContentPart::Document { .. } => "document",
        chat::ContentPart::Refusal { .. } => "refusal",
        chat::ContentPart::Other(value) => return other_field(value),
    };
    kind.to_owned()
}

/// A part or block this gateway does not name (or a malformed known one, E-T4-2) is never
/// converted: it is `Unsupported` under its `type`.
pub(super) fn other_field(value: &serde_json::Value) -> String {
    type_name(value).map_or_else(|| "content".to_owned(), |kind| format!("content.{kind}"))
}

fn user_blocks(
    parts: &[chat::ContentPart],
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<messages::ContentBlock>, BridgeError> {
    parts
        .iter()
        .map(|part| user_block(part, cx, rec))
        .filter_map(Result::transpose)
        .collect()
}

fn user_block(
    part: &chat::ContentPart,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<messages::ContentBlock>, BridgeError> {
    match part {
        chat::ContentPart::Text {
            text,
            cache_control,
            extra,
        } => {
            rec.unknown(extra, &[])?;
            Ok(Some(messages::ContentBlock::Text(text_block(
                text.clone(),
                cache_control_of(cache_control.as_ref())?,
            ))))
        }
        chat::ContentPart::ImageUrl { image_url, extra } => {
            let cache_control = part_cache_control(extra, rec)?;
            let url = match image_url {
                chat::MediaUrl::Url(url) => url,
                chat::MediaUrl::Params(params) => {
                    rec.unknown(&params.extra, &[])?;
                    if params.detail.is_some() {
                        rec.lossy("image_url.detail");
                    }
                    rec.unsupported_if(params.format.is_some(), "image_url.format")?;
                    &params.url
                }
            };
            Ok(image_source(url, "image_url", cx, rec)?.map(|source| {
                messages::ContentBlock::Image(messages::ImageBlock {
                    source,
                    cache_control,
                    extra: Extra::new(),
                })
            }))
        }
        chat::ContentPart::File { file, extra } => {
            let cache_control = part_cache_control(extra, rec)?;
            if !cx.target_model_caps.file_input {
                rec.unsupported("file")?;
                return Ok(None);
            }
            rec.unknown(&file.extra, &[])?;
            let source = match (&file.file_data, &file.file_id) {
                (Some(data), _) => base64_source(data, "file.file_data")?,
                (None, Some(file_id)) => ContentSource::File {
                    file_id: file_id.clone(),
                    extra: Extra::new(),
                },
                (None, None) => return Err(malformed("file")),
            };
            rec.mapped("file");
            Ok(Some(messages::ContentBlock::Document(
                messages::DocumentBlock {
                    source,
                    title: file.filename.clone(),
                    context: None,
                    citations: None,
                    cache_control,
                    extra: Extra::new(),
                },
            )))
        }
        chat::ContentPart::Document {
            source,
            title,
            context,
            citations,
            extra,
        } => {
            let cache_control = part_cache_control(extra, rec)?;
            Ok(Some(messages::ContentBlock::Document(
                messages::DocumentBlock {
                    source: (**source).clone(),
                    title: title.clone(),
                    context: context.clone(),
                    citations: citations.clone(),
                    cache_control,
                    extra: Extra::new(),
                },
            )))
        }
        other => {
            rec.unsupported(&part_field(other))?;
            Ok(None)
        }
    }
}

fn base64_source(url: &str, field: &str) -> Result<ContentSource, BridgeError> {
    let (media_type, data) = data_url(url).ok_or_else(|| malformed(field))?;
    Ok(ContentSource::Base64 {
        media_type: media_type.to_owned(),
        data: data.to_owned(),
        extra: Extra::new(),
    })
}

/// A `data:` URL is inlined; an `http(s)` URL is passed only to a model that fetches URL
/// sources itself.
pub(super) fn image_source(
    url: &str,
    field: &str,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<ContentSource>, BridgeError> {
    if url.starts_with("data:") {
        return base64_source(url, field).map(Some);
    }
    if is_http_url(url) && cx.target_model_caps.image_url_source {
        rec.mapped(field);
        return Ok(Some(ContentSource::Url {
            url: url.to_owned(),
            extra: Extra::new(),
        }));
    }
    rec.unsupported(field)?;
    Ok(None)
}

fn assistant_blocks(
    message: &chat::Message,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<messages::ContentBlock>, BridgeError> {
    let mut blocks = thinking_history(message, cx, rec)?;
    match message
        .parsed_content()
        .map_err(|_| malformed("messages.content"))?
    {
        Some(chat::Content::Text(text)) if !text.is_empty() => {
            blocks.push(messages::ContentBlock::Text(text_block(text, None)));
        }
        Some(chat::Content::Parts(parts)) => {
            for part in &parts {
                match part {
                    chat::ContentPart::Text {
                        text,
                        cache_control,
                        extra,
                    } => {
                        rec.unknown(extra, &[])?;
                        blocks.push(messages::ContentBlock::Text(text_block(
                            text.clone(),
                            cache_control_of(cache_control.as_ref())?,
                        )));
                    }
                    chat::ContentPart::Refusal { refusal, extra } => {
                        rec.unknown(extra, &[])?;
                        rec.lossy("refusal");
                        blocks.push(messages::ContentBlock::Text(text_block(
                            refusal.clone(),
                            None,
                        )));
                    }
                    other => rec.unsupported(&part_field(other))?,
                }
            }
        }
        Some(chat::Content::Text(_)) | None => {}
    }
    for call in message.tool_calls.iter().flatten() {
        if call.kind != "function" {
            rec.unsupported("tool_calls")?;
            continue;
        }
        rec.unknown(&call.extra, &[])?;
        rec.unknown(&call.function.extra, &[])?;
        blocks.push(messages::ContentBlock::ToolUse(messages::ToolUseBlock {
            id: call.id.clone(),
            name: call.function.name.clone(),
            input: tool_input(&call.function.arguments)?,
            cache_control: None,
            extra: Extra::new(),
        }));
    }
    Ok(blocks)
}

/// Thinking blocks replay only to the provider family that signed them (§7.1); elsewhere they
/// are stripped, as is a bare `reasoning_content`, which has no signature to replay.
fn thinking_history(
    message: &chat::Message,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<messages::ContentBlock>, BridgeError> {
    let thinking = message.thinking_blocks.as_deref().unwrap_or_default();
    if thinking.is_empty() {
        if message.reasoning_content.is_some() {
            rec.lossy("reasoning_content");
        }
        return Ok(Vec::new());
    }
    if !cx.same_provider_family {
        rec.lossy("thinking_blocks");
        return Ok(Vec::new());
    }
    rec.mapped("thinking_blocks");
    thinking
        .iter()
        .map(|block| match block {
            chat::ThinkingBlock::Thinking {
                thinking,
                signature,
                cache_control,
                extra,
            } => {
                rec.unknown(extra, &[])?;
                if cache_control.is_some() {
                    rec.lossy("cache_control");
                }
                Ok(messages::ContentBlock::Thinking(messages::ThinkingBlock {
                    thinking: thinking.clone().unwrap_or_default(),
                    signature: signature.clone(),
                    extra: Extra::new(),
                }))
            }
            chat::ThinkingBlock::RedactedThinking {
                data,
                cache_control,
                extra,
            } => {
                rec.unknown(extra, &[])?;
                if cache_control.is_some() {
                    rec.lossy("cache_control");
                }
                let data = data.clone().ok_or_else(|| malformed("thinking_blocks"))?;
                Ok(messages::ContentBlock::RedactedThinking(
                    messages::RedactedThinkingBlock {
                        data,
                        extra: Extra::new(),
                    },
                ))
            }
        })
        .collect()
}

/// Function-call arguments are a JSON text; an empty one is an empty object.
pub(super) fn tool_input(arguments: &str) -> Result<Box<RawValue>, BridgeError> {
    let arguments = match arguments.trim() {
        "" => "{}",
        _ => arguments,
    };
    RawValue::from_string(arguments.to_owned())
        .map_err(|_| malformed("tool_calls.function.arguments"))
}

fn tool_result(
    message: &chat::Message,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<messages::ContentBlock, BridgeError> {
    let tool_use_id = message
        .tool_call_id
        .clone()
        .ok_or_else(|| malformed("messages.tool_call_id"))?;
    let content = match message
        .parsed_content()
        .map_err(|_| malformed("messages.content"))?
    {
        Some(chat::Content::Text(text)) => Some(to_raw(&text, "messages.content")?),
        Some(chat::Content::Parts(parts)) => {
            Some(to_raw(&user_blocks(&parts, cx, rec)?, "messages.content")?)
        }
        None => None,
    };
    Ok(messages::ContentBlock::ToolResult(
        messages::ToolResultBlock {
            tool_use_id,
            content,
            is_error: None,
            cache_control: None,
            extra: Extra::new(),
        },
    ))
}

fn tools(
    source: Option<&[chat::Tool]>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<messages::Tool>, BridgeError> {
    let mut tools = Vec::new();
    for tool in source.unwrap_or_default() {
        if tool.kind != "function" {
            rec.unsupported(&format!("tools.{}", tool.kind))?;
            continue;
        }
        let cache_control = part_cache_control(&tool.extra, rec)?;
        let function = tool
            .function
            .as_ref()
            .ok_or_else(|| malformed("tools.function"))?;
        let mut converted = custom_tool(
            &function.name,
            function.description.clone(),
            function.parameters.as_deref(),
            function.strict,
            &function.extra,
            cx,
            rec,
        )?;
        converted.cache_control = cache_control;
        tools.push(converted);
    }
    Ok(tools)
}

/// A function tool as a messages custom tool; Anthropic requires an `input_schema`.
pub(super) fn custom_tool(
    name: &str,
    description: Option<String>,
    parameters: Option<&RawValue>,
    strict: Option<bool>,
    extra: &Extra,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<messages::Tool, BridgeError> {
    rec.unknown(extra, &[])?;
    let input_schema = match parameters {
        Some(schema) => schema.to_owned(),
        None => to_raw(
            &json!({"type": "object", "properties": {}}),
            "tools.parameters",
        )?,
    };
    let mut tool_extra = Extra::new();
    if let Some(strict) = strict {
        if cx.target_model_caps.structured_output {
            rec.mapped("tools.strict");
            tool_extra.insert("strict".to_owned(), strict.into());
        } else {
            rec.lossy("tools.strict");
        }
    }
    Ok(messages::Tool {
        kind: None,
        name: Some(name.to_owned()),
        description,
        input_schema: Some(input_schema),
        cache_control: None,
        extra: tool_extra,
    })
}

/// A messages `tool_choice` under construction; `NoTools` is chat's `none`, sent by leaving the
/// tools out.
pub(super) enum Choice {
    Unset,
    NoTools,
    Set(messages::ToolChoice),
}

impl Choice {
    pub(super) fn of(kind: &str, name: Option<String>) -> Choice {
        Choice::Set(messages::ToolChoice {
            kind: kind.to_owned(),
            name,
            disable_parallel_tool_use: None,
            extra: Extra::new(),
        })
    }

    /// Whether the client already pins how tools are chosen (anything but `auto`).
    fn forced(&self) -> bool {
        match self {
            Choice::Unset => false,
            Choice::NoTools => true,
            Choice::Set(choice) => choice.kind != "auto",
        }
    }

    pub(super) fn without_parallel_use(
        self,
        tools: &[messages::Tool],
        rec: &mut Recorder,
    ) -> Choice {
        if tools.is_empty() {
            return self;
        }
        let mut choice = match self {
            Choice::NoTools => return Choice::NoTools,
            Choice::Unset => messages::ToolChoice {
                kind: "auto".to_owned(),
                name: None,
                disable_parallel_tool_use: None,
                extra: Extra::new(),
            },
            Choice::Set(choice) => choice,
        };
        rec.mapped("parallel_tool_calls");
        choice.disable_parallel_tool_use = Some(true);
        Choice::Set(choice)
    }

    pub(super) fn finish(
        self,
        tools: Vec<messages::Tool>,
    ) -> (Option<Vec<messages::Tool>>, Option<messages::ToolChoice>) {
        let tools = (!tools.is_empty()).then_some(tools);
        match self {
            Choice::Unset => (tools, None),
            Choice::NoTools => (None, None),
            Choice::Set(choice) => (tools, Some(choice)),
        }
    }
}

fn tool_choice(
    source: Option<&chat::ToolChoice>,
    rec: &mut Recorder,
) -> Result<Choice, BridgeError> {
    match source {
        None => Ok(Choice::Unset),
        Some(chat::ToolChoice::Mode(mode)) => match mode.as_str() {
            "auto" => Ok(Choice::of("auto", None)),
            "required" => {
                rec.mapped("tool_choice");
                Ok(Choice::of("any", None))
            }
            "none" => {
                rec.mapped("tool_choice");
                Ok(Choice::NoTools)
            }
            _ => {
                rec.unsupported("tool_choice")?;
                Ok(Choice::Unset)
            }
        },
        Some(chat::ToolChoice::Named(named)) if named.kind == "function" => {
            rec.unknown(&named.extra, &[])?;
            rec.unknown(&named.function.extra, &[])?;
            Ok(Choice::of("tool", Some(named.function.name.clone())))
        }
        Some(chat::ToolChoice::Named(_) | chat::ToolChoice::Other(_)) => {
            rec.unsupported("tool_choice")?;
            Ok(Choice::Unset)
        }
    }
}

fn response_format(
    source: Option<&chat::ResponseFormat>,
    rec: &mut Recorder,
) -> Result<Option<SchemaFormat>, BridgeError> {
    let Some(format) = source else {
        return Ok(None);
    };
    rec.unknown(&format.extra, &[])?;
    match (format.kind.as_str(), &format.json_schema) {
        ("text", _) => Ok(None),
        ("json_schema", Some(schema)) => {
            rec.unknown(&schema.extra, &[])?;
            Ok(Some(SchemaFormat {
                name: schema.name.clone(),
                description: schema.description.clone(),
                schema: schema.schema.clone(),
                strict: schema.strict,
            }))
        }
        _ => {
            rec.unsupported("response_format")?;
            Ok(None)
        }
    }
}

/// A JSON-schema answer: native `output_config.format` when the model has structured output,
/// otherwise one forced tool call whose input is the answer (Lossy).
pub(super) fn structured_output(
    format: SchemaFormat,
    field: &str,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    tools: &mut Vec<messages::Tool>,
    choice: &mut Choice,
) -> Result<Option<serde_json::Value>, BridgeError> {
    let schema: serde_json::Value = match &format.schema {
        Some(schema) => serde_json::from_str(schema.get()).map_err(|_| malformed(field))?,
        None => json!({"type": "object"}),
    };
    if cx.target_model_caps.structured_output {
        rec.mapped(field);
        return Ok(Some(
            json!({"format": {"type": "json_schema", "schema": schema}}),
        ));
    }
    if choice.forced() {
        rec.unsupported(field)?;
        return Ok(None);
    }
    rec.lossy(field);
    tools.push(messages::Tool {
        kind: None,
        name: Some(RESPONSE_FORMAT_TOOL.to_owned()),
        description: format.description,
        input_schema: Some(to_raw(&schema, field)?),
        cache_control: None,
        extra: Extra::new(),
    });
    *choice = Choice::of("tool", Some(RESPONSE_FORMAT_TOOL.to_owned()));
    Ok(None)
}

/// An effort tier as an enabled thinking budget from the target model's tier table.
pub(super) fn thinking(
    effort: Option<&str>,
    field: &str,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<messages::ThinkingConfig>, BridgeError> {
    let Some(effort) = effort else {
        return Ok(None);
    };
    match effort_request(effort) {
        Some(EffortRequest::Off) => {
            rec.mapped(field);
            Ok(None)
        }
        Some(EffortRequest::Tier(tier)) if cx.target_model_caps.reasoning => {
            rec.mapped(field);
            Ok(Some(messages::ThinkingConfig {
                kind: "enabled".to_owned(),
                budget_tokens: Some(u64::from(
                    cx.effort_table.effort_to_budget(cx.target_model, tier),
                )),
                extra: Extra::new(),
            }))
        }
        Some(EffortRequest::Tier(_)) | None => {
            rec.unsupported(field)?;
            Ok(None)
        }
    }
}

pub(super) fn metadata(user: Option<&str>, rec: &mut Recorder) -> Option<messages::Metadata> {
    let user = user?;
    rec.mapped("user");
    Some(messages::Metadata {
        user_id: Some(user.to_owned()),
        extra: Extra::new(),
    })
}

fn stop_sequences(stop: Option<&chat::Stop>, rec: &mut Recorder) -> Option<Vec<String>> {
    let sequences = match stop? {
        chat::Stop::One(one) => vec![one.clone()],
        chat::Stop::Many(many) => many.clone(),
    };
    if sequences.len() > MAX_STOP_SEQUENCES {
        rec.lossy("stop");
        return Some(sequences.into_iter().take(MAX_STOP_SEQUENCES).collect());
    }
    rec.mapped("stop");
    Some(sequences)
}
