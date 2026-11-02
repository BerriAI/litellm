//! B3: messages → chat (§7.5.3). Also the messages-source pieces B4 shares.

use litellm_protocol::{ContentSource, Extra, Nullable, chat, messages};
use serde_json::Value;
use serde_json::value::RawValue;

use super::{
    BridgeCx, BridgeError, LossyReport, Recorder, data_url_of, from_raw, malformed, to_raw,
    type_name,
};

pub fn request(
    src: &messages::Request,
    cx: &BridgeCx<'_>,
) -> Result<(chat::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    rec.unknown("", &src.extra, &[])?;
    unsupported_params(src, &mut rec)?;
    if src.cache_control.is_some() {
        rec.lossy("cache_control");
    }
    let mut messages = system(src.system.as_deref(), cx, &mut rec)?;
    for message in &src.messages {
        turn(message, cx, &mut rec, &mut messages)?;
    }
    let (tool_choice, parallel_tool_calls) = tool_choice(src.tool_choice.as_ref(), &mut rec)?;
    let mut extra = Extra::new();
    if let Some(top_k) = src.top_k {
        if cx.target_model_caps.top_k {
            rec.mapped("top_k");
            extra.insert("top_k".to_owned(), Value::from(top_k));
        } else {
            rec.unsupported("top_k")?;
        }
    }
    let request = chat::Request {
        model: src.model.clone(),
        messages,
        temperature: src.temperature,
        top_p: src.top_p,
        max_tokens: Some(src.max_tokens),
        max_completion_tokens: None,
        stop: stop(src.stop_sequences.as_ref(), &mut rec),
        n: None,
        stream: src.stream,
        stream_options: usage_in_stream(src.stream),
        tools: tools(src.tools.as_deref(), cx, &mut rec)?,
        tool_choice,
        parallel_tool_calls,
        response_format: None,
        seed: None,
        user: user_id(src.metadata.as_ref(), &mut rec)?,
        reasoning_effort: reasoning_effort(src.thinking.as_ref(), cx, &mut rec)?,
        logprobs: None,
        top_logprobs: None,
        logit_bias: None,
        presence_penalty: None,
        frequency_penalty: None,
        metadata: None,
        store: None,
        service_tier: None,
        modalities: None,
        audio: None,
        prediction: None,
        web_search_options: None,
        extra,
    };
    Ok((request, rec.finish()))
}

/// Fields without a counterpart on either non-messages target.
pub(super) fn unsupported_params(
    src: &messages::Request,
    rec: &mut Recorder,
) -> Result<(), BridgeError> {
    rec.unsupported_if(src.mcp_servers.is_some(), "mcp_servers")?;
    rec.unsupported_if(src.container.is_some(), "container")?;
    rec.unsupported_if(src.context_management.is_some(), "context_management")?;
    rec.unsupported_if(src.output_config.is_some(), "output_config")?;
    rec.unsupported_if(src.service_tier.is_some(), "service_tier")?;
    rec.unsupported_if(src.inference_geo.is_some(), "inference_geo")?;
    rec.unsupported_if(src.speed.is_some(), "speed")?;
    rec.unsupported_if(src.diagnostics.is_some(), "diagnostics")
}

/// Streams carry usage only when asked; the gateway always needs it (§6.4).
pub(super) fn usage_in_stream(stream: Option<bool>) -> Option<chat::StreamOptions> {
    (stream == Some(true)).then(|| chat::StreamOptions {
        include_usage: Some(true),
        extra: Extra::new(),
    })
}

/// The `system` string or text blocks, as read from a messages request.
pub(super) fn system_texts(
    system: Option<&RawValue>,
    rec: &mut Recorder,
) -> Result<Vec<messages::TextBlock>, BridgeError> {
    let Some(system) = system else {
        return Ok(Vec::new());
    };
    match from_raw::<messages::Content>(system, "system")? {
        messages::Content::Text(text) => Ok(vec![messages::TextBlock {
            text,
            cache_control: None,
            extra: Extra::new(),
        }]),
        messages::Content::Blocks(blocks) => {
            blocks.into_iter().try_fold(Vec::new(), |mut texts, block| {
                match block {
                    messages::ContentBlock::Text(text) => {
                        rec.unknown("content", &text.extra, &[])?;
                        texts.push(text);
                    }
                    other => rec.unsupported(&block_field(&other))?,
                }
                Ok(texts)
            })
        }
    }
}

fn system(
    system: Option<&RawValue>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<chat::Message>, BridgeError> {
    let texts = system_texts(system, rec)?;
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let parts = texts
        .into_iter()
        .map(|text| text_part(text.text, text.cache_control.as_ref(), cx, rec))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(vec![chat_message(
        "system",
        Some(&chat::Content::Parts(parts)),
    )?])
}

fn chat_message(role: &str, content: Option<&chat::Content>) -> Result<chat::Message, BridgeError> {
    Ok(chat::Message {
        role: role.to_owned(),
        content: match content {
            Some(content) => Nullable::Value(to_raw(content, "messages.content")?),
            None => Nullable::Null,
        },
        name: None,
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
        thinking_blocks: None,
        extra: Extra::new(),
    })
}

/// `cache_control` survives only when the target spec preserves it.
fn kept_cache_control(
    cache_control: Option<&messages::CacheControl>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<Value>, BridgeError> {
    let Some(cache_control) = cache_control else {
        return Ok(None);
    };
    if !cx.target_model_caps.cache_control {
        rec.lossy("cache_control");
        return Ok(None);
    }
    rec.mapped("cache_control");
    serde_json::to_value(cache_control)
        .map(Some)
        .map_err(|_| malformed("cache_control"))
}

fn text_part(
    text: String,
    cache_control: Option<&messages::CacheControl>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<chat::ContentPart, BridgeError> {
    Ok(chat::ContentPart::Text {
        text,
        cache_control: kept_cache_control(cache_control, cx, rec)?,
        extra: Extra::new(),
    })
}

/// Part-level `cache_control` for parts whose chat type has no field of its own.
fn cache_control_extra(
    cache_control: Option<&messages::CacheControl>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Extra, BridgeError> {
    Ok(kept_cache_control(cache_control, cx, rec)?
        .map(|value| ("cache_control".to_owned(), value))
        .into_iter()
        .collect())
}

/// The `type` a block is reported under when it is not supported.
pub(super) fn block_field(block: &messages::ContentBlock) -> String {
    match block {
        messages::ContentBlock::Text(_) => "text".to_owned(),
        messages::ContentBlock::Image(_) => "image".to_owned(),
        messages::ContentBlock::Document(_) => "document".to_owned(),
        messages::ContentBlock::SearchResult(_) => "search_result".to_owned(),
        messages::ContentBlock::ToolUse(_) => "tool_use".to_owned(),
        messages::ContentBlock::ToolResult(_) => "tool_result".to_owned(),
        messages::ContentBlock::ServerToolUse(_) => "server_tool_use".to_owned(),
        messages::ContentBlock::Thinking(_) => "thinking".to_owned(),
        messages::ContentBlock::RedactedThinking(_) => "redacted_thinking".to_owned(),
        messages::ContentBlock::Other(raw) => serde_json::from_str::<Value>(raw.get())
            .ok()
            .and_then(|value| type_name(&value).map(|kind| format!("content.{kind}")))
            .unwrap_or_else(|| "content".to_owned()),
    }
}

/// Response text blocks replayed in history may carry `citations`; they describe the earlier
/// response and are dropped (Lossy).
pub(super) fn text_extra(extra: &Extra, rec: &mut Recorder) -> Result<(), BridgeError> {
    rec.unknown("content", extra, &["citations"])?;
    if extra.contains_key("citations") {
        rec.lossy("citations");
    }
    Ok(())
}

/// A `search_result` block as plain text: title, source, then its text blocks (Lossy).
pub(super) fn search_result_text(
    block: &messages::SearchResultBlock,
    rec: &mut Recorder,
) -> Result<String, BridgeError> {
    rec.lossy("search_result");
    if block.citations.is_some() {
        rec.lossy("citations");
    }
    let texts = match from_raw::<messages::Content>(&block.content, "search_result.content")? {
        messages::Content::Text(text) => vec![text],
        messages::Content::Blocks(blocks) => blocks
            .into_iter()
            .filter_map(|block| match block {
                messages::ContentBlock::Text(text) => Some(text.text),
                _ => None,
            })
            .collect(),
    };
    Ok(format!(
        "{} ({})\n{}",
        block.title,
        block.source,
        texts.join("\n")
    ))
}

fn turn(
    message: &messages::Message,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    out: &mut Vec<chat::Message>,
) -> Result<(), BridgeError> {
    rec.unknown("messages", &message.extra, &[])?;
    let content = message
        .parsed_content()
        .map_err(|_| malformed("messages.content"))?;
    match (message.role.as_str(), content) {
        ("user", messages::Content::Text(text)) => {
            out.push(chat_message("user", Some(&chat::Content::Text(text)))?);
        }
        ("user", messages::Content::Blocks(blocks)) => user(blocks, cx, rec, out)?,
        ("assistant", messages::Content::Text(text)) => {
            out.push(chat_message("assistant", Some(&chat::Content::Text(text)))?);
        }
        ("assistant", messages::Content::Blocks(blocks)) => {
            out.push(assistant(blocks, cx, rec)?);
        }
        _ => rec.unsupported("messages.role")?,
    }
    Ok(())
}

/// Tool results become `tool` messages first (they answer the preceding assistant turn); the
/// other blocks follow as one user message.
fn user(
    blocks: Vec<messages::ContentBlock>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    out: &mut Vec<chat::Message>,
) -> Result<(), BridgeError> {
    let mut parts = Vec::new();
    let mut tool_images = Vec::new();
    for block in blocks {
        match block {
            messages::ContentBlock::ToolResult(result) => {
                out.push(tool_message(&result, cx, rec, &mut tool_images)?);
            }
            other => parts.extend(user_part(other, cx, rec)?),
        }
    }
    if !tool_images.is_empty() {
        rec.lossy("tool_result.image");
        out.push(chat_message(
            "user",
            Some(&chat::Content::Parts(tool_images)),
        )?);
    }
    if !parts.is_empty() {
        out.push(chat_message("user", Some(&chat::Content::Parts(parts)))?);
    }
    Ok(())
}

fn user_part(
    block: messages::ContentBlock,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<chat::ContentPart>, BridgeError> {
    match block {
        messages::ContentBlock::Text(text) => {
            text_extra(&text.extra, rec)?;
            text_part(text.text, text.cache_control.as_ref(), cx, rec).map(Some)
        }
        messages::ContentBlock::Image(image) => image_part(&image, cx, rec),
        messages::ContentBlock::Document(document) => document_part(&document, cx, rec),
        messages::ContentBlock::SearchResult(result) => {
            let text = search_result_text(&result, rec)?;
            text_part(text, result.cache_control.as_ref(), cx, rec).map(Some)
        }
        other => {
            rec.unsupported(&block_field(&other))?;
            Ok(None)
        }
    }
}

fn image_part(
    image: &messages::ImageBlock,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<chat::ContentPart>, BridgeError> {
    rec.unknown("content", &image.extra, &[])?;
    let url = match &image.source {
        ContentSource::Base64 {
            media_type, data, ..
        } => data_url_of(media_type, data),
        ContentSource::Url { url, .. } => url.clone(),
        ContentSource::File { .. } | ContentSource::Text { .. } | ContentSource::Content { .. } => {
            rec.unsupported("image.source")?;
            return Ok(None);
        }
    };
    Ok(Some(chat::ContentPart::ImageUrl {
        image_url: chat::MediaUrl::Url(url),
        extra: cache_control_extra(image.cache_control.as_ref(), cx, rec)?,
    }))
}

fn document_part(
    document: &messages::DocumentBlock,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<chat::ContentPart>, BridgeError> {
    rec.unknown("content", &document.extra, &[])?;
    if document.citations.is_some() {
        rec.lossy("citations");
    }
    if document.context.is_some() {
        rec.lossy("document.context");
    }
    if let ContentSource::Text { data, .. } = &document.source {
        rec.lossy("document");
        return text_part(data.clone(), document.cache_control.as_ref(), cx, rec).map(Some);
    }
    let file = match &document.source {
        ContentSource::Base64 {
            media_type, data, ..
        } if cx.target_model_caps.file_input => chat::FileRef {
            file_data: Some(data_url_of(media_type, data)),
            file_id: None,
            filename: document.title.clone(),
            extra: Extra::new(),
        },
        ContentSource::File { .. } if !cx.same_provider_family => {
            rec.unsupported("document.file_id")?;
            return Ok(None);
        }
        ContentSource::File { file_id, .. } if cx.target_model_caps.file_input => chat::FileRef {
            file_data: None,
            file_id: Some(file_id.clone()),
            filename: document.title.clone(),
            extra: Extra::new(),
        },
        _ => {
            rec.unsupported("document")?;
            return Ok(None);
        }
    };
    rec.mapped("document");
    Ok(Some(chat::ContentPart::File {
        file,
        extra: cache_control_extra(document.cache_control.as_ref(), cx, rec)?,
    }))
}

/// A `tool_result`'s images cannot sit in a chat tool message; they are collected into a user
/// message after the tool messages (Lossy: their position inside the result is lost).
fn tool_message(
    result: &messages::ToolResultBlock,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    images: &mut Vec<chat::ContentPart>,
) -> Result<chat::Message, BridgeError> {
    rec.unknown("tool_result", &result.extra, &[])?;
    if result.is_error == Some(true) {
        rec.lossy("tool_result.is_error");
    }
    if result.cache_control.is_some() {
        rec.lossy("cache_control");
    }
    let content = match &result.content {
        None => chat::Content::Text(String::new()),
        Some(raw) => match from_raw::<messages::Content>(raw, "tool_result.content")? {
            messages::Content::Text(text) => chat::Content::Text(text),
            messages::Content::Blocks(blocks) => {
                let mut parts = Vec::new();
                for block in blocks {
                    match block {
                        messages::ContentBlock::Text(text) => {
                            text_extra(&text.extra, rec)?;
                            parts.push(text_part(text.text, text.cache_control.as_ref(), cx, rec)?);
                        }
                        messages::ContentBlock::Image(image) => {
                            images.extend(image_part(&image, cx, rec)?)
                        }
                        other => rec.unsupported(&block_field(&other))?,
                    }
                }
                chat::Content::Parts(parts)
            }
        },
    };
    let mut message = chat_message("tool", Some(&content))?;
    message.tool_call_id = Some(result.tool_use_id.clone());
    Ok(message)
}

fn assistant(
    blocks: Vec<messages::ContentBlock>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<chat::Message, BridgeError> {
    let mut parts = Vec::new();
    let mut calls = Vec::new();
    let mut thinking = Vec::new();
    for block in blocks {
        match block {
            messages::ContentBlock::Text(text) => {
                text_extra(&text.extra, rec)?;
                parts.push(text_part(text.text, text.cache_control.as_ref(), cx, rec)?);
            }
            messages::ContentBlock::ToolUse(call) => {
                rec.unknown("tool_calls", &call.extra, &[])?;
                if call.cache_control.is_some() {
                    rec.lossy("cache_control");
                }
                calls.push(chat::ToolCall {
                    id: call.id,
                    kind: "function".to_owned(),
                    function: chat::FunctionCall {
                        name: call.name,
                        arguments: call.input.get().to_owned(),
                        extra: Extra::new(),
                    },
                    extra: Extra::new(),
                });
            }
            messages::ContentBlock::Thinking(block) if cx.same_provider_family => {
                rec.unknown("content", &block.extra, &[])?;
                rec.mapped("thinking");
                thinking.push(chat::ThinkingBlock::Thinking {
                    thinking: Some(block.thinking),
                    signature: block.signature,
                    cache_control: None,
                    extra: Extra::new(),
                });
            }
            messages::ContentBlock::RedactedThinking(block) if cx.same_provider_family => {
                rec.unknown("content", &block.extra, &[])?;
                rec.mapped("thinking");
                thinking.push(chat::ThinkingBlock::RedactedThinking {
                    data: Some(block.data),
                    cache_control: None,
                    extra: Extra::new(),
                });
            }
            messages::ContentBlock::Thinking(_) | messages::ContentBlock::RedactedThinking(_) => {
                rec.lossy("thinking");
            }
            other => rec.unsupported(&block_field(&other))?,
        }
    }
    let content = (!parts.is_empty()).then_some(chat::Content::Parts(parts));
    let mut message = chat_message("assistant", content.as_ref())?;
    message.tool_calls = (!calls.is_empty()).then_some(calls);
    message.thinking_blocks = (!thinking.is_empty()).then_some(thinking);
    Ok(message)
}

fn tools(
    source: Option<&[messages::Tool]>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<Vec<chat::Tool>>, BridgeError> {
    let Some(source) = source else {
        return Ok(None);
    };
    let mut tools = Vec::new();
    for tool in source {
        if !tool.is_custom() {
            rec.unsupported(tool.kind.as_deref().unwrap_or("tools"))?;
            continue;
        }
        let (name, strict) = custom_tool_parts(tool, rec)?;
        tools.push(chat::Tool {
            kind: "function".to_owned(),
            function: Some(chat::FunctionDef {
                name,
                description: tool.description.clone(),
                parameters: tool.input_schema.clone(),
                strict,
                extra: Extra::new(),
            }),
            extra: cache_control_extra(tool.cache_control.as_ref(), cx, rec)?,
        });
    }
    Ok(Some(tools))
}

/// A custom tool's name and `strict` flag; `strict` is the only other key it may carry.
pub(super) fn custom_tool_parts(
    tool: &messages::Tool,
    rec: &mut Recorder,
) -> Result<(String, Option<bool>), BridgeError> {
    rec.unknown("tools", &tool.extra, &["strict"])?;
    let name = tool.name.clone().ok_or_else(|| malformed("tools.name"))?;
    let strict = tool.extra.get("strict").map(Value::as_bool);
    match strict {
        Some(None) => Err(malformed("tools.strict")),
        Some(Some(strict)) => Ok((name, Some(strict))),
        None => Ok((name, None)),
    }
}

fn tool_choice(
    source: Option<&messages::ToolChoice>,
    rec: &mut Recorder,
) -> Result<(Option<chat::ToolChoice>, Option<bool>), BridgeError> {
    let Some(choice) = source else {
        return Ok((None, None));
    };
    rec.unknown("tool_choice", &choice.extra, &[])?;
    let parallel = parallel_tool_calls(choice, rec);
    let mode = |mode: &str| Some(chat::ToolChoice::Mode(mode.to_owned()));
    let converted = match (choice.kind.as_str(), &choice.name) {
        ("auto", _) => mode("auto"),
        ("none", _) => mode("none"),
        ("any", _) => {
            rec.mapped("tool_choice");
            mode("required")
        }
        ("tool", Some(name)) => {
            rec.mapped("tool_choice");
            Some(chat::ToolChoice::Named(chat::NamedToolChoice {
                kind: "function".to_owned(),
                function: chat::ToolChoiceFunction {
                    name: name.clone(),
                    extra: Extra::new(),
                },
                extra: Extra::new(),
            }))
        }
        _ => {
            rec.unsupported("tool_choice")?;
            None
        }
    };
    Ok((converted, parallel))
}

pub(super) fn parallel_tool_calls(
    choice: &messages::ToolChoice,
    rec: &mut Recorder,
) -> Option<bool> {
    (choice.disable_parallel_tool_use == Some(true)).then(|| {
        rec.mapped("disable_parallel_tool_use");
        false
    })
}

fn stop(sequences: Option<&Vec<String>>, rec: &mut Recorder) -> Option<chat::Stop> {
    let sequences = sequences?;
    rec.mapped("stop_sequences");
    Some(chat::Stop::Many(sequences.clone()))
}

pub(super) fn user_id(
    metadata: Option<&messages::Metadata>,
    rec: &mut Recorder,
) -> Result<Option<String>, BridgeError> {
    let Some(metadata) = metadata else {
        return Ok(None);
    };
    rec.unknown("metadata", &metadata.extra, &[])?;
    let user = metadata.user_id.clone();
    if user.is_some() {
        rec.mapped("metadata.user_id");
    }
    Ok(user)
}

/// The requested thinking as an effort tier, by the target model's tier table.
pub(super) fn thinking_effort(
    thinking: Option<&messages::ThinkingConfig>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<&'static str>, BridgeError> {
    let Some(thinking) = thinking else {
        return Ok(None);
    };
    rec.unknown("thinking", &thinking.extra, &["display"])?;
    let effort = match (thinking.kind.as_str(), thinking.budget_tokens) {
        ("disabled", _) => return Ok(None),
        ("enabled", Some(budget)) if cx.target_model_caps.reasoning => cx
            .effort_table
            .budget_to_effort(cx.target_model, budget)
            .as_str(),
        ("adaptive", _) if cx.target_model_caps.reasoning => super::Effort::Medium.as_str(),
        _ => {
            rec.unsupported("thinking")?;
            return Ok(None);
        }
    };
    rec.mapped("thinking");
    Ok(Some(effort))
}

fn reasoning_effort(
    thinking: Option<&messages::ThinkingConfig>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<String>, BridgeError> {
    Ok(thinking_effort(thinking, cx, rec)?.map(str::to_owned))
}
