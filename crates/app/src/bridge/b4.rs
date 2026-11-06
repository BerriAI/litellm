//! B4: messages → responses (§7.5.3).

use futures_util::Stream;
use litellm_protocol::{ContentSource, Extra, messages, responses};
use serde_json::{Value, json};

use super::{
    BridgeCx, BridgeError, LossyReport, Recorder,
    b3::{
        MessagesWriter, block_field, custom_tool_parts, messages_response, parallel_tool_calls,
        search_result_text, system_texts, text_extra, thinking_effort, unsupported_params, user_id,
    },
    b7::{
        ReplyCx, ResponseError, ResponsesReader, StreamFault, Streamed, drive,
        reply_from_responses, respond,
    },
    data_url_of, from_raw, malformed, to_raw,
};

/// Prefix of Anthropic's versioned web search server tool types (`web_search_20250305`).
const WEB_SEARCH_TOOL_PREFIX: &str = "web_search_";

pub fn request(
    src: &messages::Request,
    cx: &BridgeCx<'_>,
) -> Result<(responses::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    rec.unknown("", &src.extra, &[])?;
    unsupported_params(src, &mut rec)?;
    rec.unsupported_if(src.top_k.is_some(), "top_k")?;
    rec.unsupported_if(src.stop_sequences.is_some(), "stop_sequences")?;
    if src.cache_control.is_some() {
        rec.lossy("cache_control");
    }
    let mut items = system(src.system.as_deref(), &mut rec)?;
    for message in &src.messages {
        turn(message, cx, &mut rec, &mut items)?;
    }
    let (tool_choice, parallel_tool_calls) = tool_choice(src.tool_choice.as_ref(), &mut rec)?;
    let request = responses::Request {
        model: src.model.clone(),
        input: Some(responses::Input::Items(items)),
        instructions: None,
        previous_response_id: None,
        tools: tools(src.tools.as_deref(), cx, &mut rec)?,
        tool_choice,
        parallel_tool_calls,
        temperature: src.temperature,
        top_p: src.top_p,
        max_output_tokens: Some(src.max_tokens),
        max_tool_calls: None,
        stream: src.stream,
        stream_options: None,
        store: Some(false),
        metadata: None,
        reasoning: thinking_effort(src.thinking.as_ref(), cx, &mut rec)?.map(|effort| {
            responses::ReasoningConfig {
                effort: Some(effort.to_owned()),
                summary: None,
                extra: Extra::new(),
            }
        }),
        text: None,
        truncation: None,
        include: None,
        user: user_id(src.metadata.as_ref(), &mut rec)?,
        service_tier: None,
        background: None,
        conversation: None,
        prompt_cache_key: None,
        safety_identifier: None,
        extra: Extra::new(),
    };
    Ok((request, rec.finish()))
}

fn message_item(role: &str, parts: Vec<Value>) -> Result<responses::Item, BridgeError> {
    Ok(responses::Item::Message(responses::Message {
        kind: Some("message".to_owned()),
        role: role.to_owned(),
        id: None,
        status: None,
        phase: None,
        content: Some(to_raw(&parts, "messages.content")?),
        extra: Extra::new(),
    }))
}

fn input_text(text: &str) -> Value {
    json!({"type": "input_text", "text": text})
}

/// Responses has no cache breakpoints: OpenAI caches prefixes by itself.
fn cache_breakpoint(cache_control: Option<&messages::CacheControl>, rec: &mut Recorder) {
    if cache_control.is_some() {
        rec.lossy("cache_control");
    }
}

fn system(
    system: Option<&serde_json::value::RawValue>,
    rec: &mut Recorder,
) -> Result<Vec<responses::Item>, BridgeError> {
    let texts = system_texts(system, rec)?;
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let parts = texts
        .iter()
        .map(|text| {
            cache_breakpoint(text.cache_control.as_ref(), rec);
            input_text(&text.text)
        })
        .collect();
    Ok(vec![message_item("system", parts)?])
}

fn turn(
    message: &messages::Message,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    items: &mut Vec<responses::Item>,
) -> Result<(), BridgeError> {
    rec.unknown("messages", &message.extra, &[])?;
    let content = message
        .parsed_content()
        .map_err(|_| malformed("messages.content"))?;
    match (message.role.as_str(), content) {
        ("user", messages::Content::Text(text)) => {
            items.push(message_item("user", vec![input_text(&text)])?)
        }
        ("user", messages::Content::Blocks(blocks)) => user_turn(blocks, cx, rec, items)?,
        ("assistant", messages::Content::Text(text)) => {
            items.push(message_item("assistant", vec![output_text(&text)])?);
        }
        ("assistant", messages::Content::Blocks(blocks)) => assistant_turn(blocks, rec, items)?,
        _ => rec.unsupported("messages.role")?,
    }
    Ok(())
}

fn output_text(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": []})
}

fn user_turn(
    blocks: Vec<messages::ContentBlock>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    items: &mut Vec<responses::Item>,
) -> Result<(), BridgeError> {
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            messages::ContentBlock::ToolResult(result) => {
                items.push(function_call_output(&result, cx, rec)?)
            }
            other => parts.extend(input_part(other, cx, rec)?),
        }
    }
    if !parts.is_empty() {
        items.push(message_item("user", parts)?);
    }
    Ok(())
}

fn input_part(
    block: messages::ContentBlock,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<Value>, BridgeError> {
    match block {
        messages::ContentBlock::Text(text) => {
            text_extra(&text.extra, rec)?;
            cache_breakpoint(text.cache_control.as_ref(), rec);
            Ok(Some(input_text(&text.text)))
        }
        messages::ContentBlock::Image(image) => {
            rec.unknown("content", &image.extra, &[])?;
            cache_breakpoint(image.cache_control.as_ref(), rec);
            image_part(&image.source, cx, rec)
        }
        messages::ContentBlock::Document(document) => document_part(&document, cx, rec),
        messages::ContentBlock::SearchResult(result) => {
            cache_breakpoint(result.cache_control.as_ref(), rec);
            Ok(Some(input_text(&search_result_text(&result, rec)?)))
        }
        other => {
            rec.unsupported(&block_field(&other))?;
            Ok(None)
        }
    }
}

fn image_part(
    source: &ContentSource,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<Value>, BridgeError> {
    let part = match source {
        ContentSource::Base64 {
            media_type, data, ..
        } => {
            json!({"type": "input_image", "image_url": data_url_of(media_type, data), "detail": "auto"})
        }
        ContentSource::Url { url, .. } => {
            json!({"type": "input_image", "image_url": url, "detail": "auto"})
        }
        ContentSource::File { .. } if !cx.same_provider_family => {
            rec.unsupported("image.file_id")?;
            return Ok(None);
        }
        ContentSource::File { file_id, .. } => {
            json!({"type": "input_image", "file_id": file_id, "detail": "auto"})
        }
        ContentSource::Text { .. } | ContentSource::Content { .. } => {
            rec.unsupported("image.source")?;
            return Ok(None);
        }
    };
    Ok(Some(part))
}

fn document_part(
    document: &messages::DocumentBlock,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<Value>, BridgeError> {
    rec.unknown("content", &document.extra, &[])?;
    cache_breakpoint(document.cache_control.as_ref(), rec);
    if document.citations.is_some() {
        rec.lossy("citations");
    }
    if document.context.is_some() {
        rec.lossy("document.context");
    }
    let mut part = match &document.source {
        ContentSource::Base64 {
            media_type, data, ..
        } => json!({"type": "input_file", "file_data": data_url_of(media_type, data)}),
        ContentSource::File { .. } if !cx.same_provider_family => {
            rec.unsupported("document.file_id")?;
            return Ok(None);
        }
        ContentSource::File { file_id, .. } => json!({"type": "input_file", "file_id": file_id}),
        ContentSource::Url { url, .. } => json!({"type": "input_file", "file_url": url}),
        ContentSource::Text { data, .. } => {
            rec.lossy("document");
            return Ok(Some(input_text(data)));
        }
        ContentSource::Content { .. } => {
            rec.unsupported("document")?;
            return Ok(None);
        }
    };
    if let (Some(title), Some(object)) = (&document.title, part.as_object_mut()) {
        object.insert("filename".to_owned(), Value::from(title.as_str()));
    }
    rec.mapped("document");
    Ok(Some(part))
}

fn function_call_output(
    result: &messages::ToolResultBlock,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<responses::Item, BridgeError> {
    rec.unknown("tool_result", &result.extra, &[])?;
    cache_breakpoint(result.cache_control.as_ref(), rec);
    if result.is_error == Some(true) {
        rec.lossy("tool_result.is_error");
    }
    let output = match &result.content {
        None => Value::String(String::new()),
        Some(raw) => match from_raw::<messages::Content>(raw, "tool_result.content")? {
            messages::Content::Text(text) => Value::String(text),
            messages::Content::Blocks(blocks) => {
                let mut parts = Vec::new();
                for block in blocks {
                    match block {
                        messages::ContentBlock::Text(text) => {
                            text_extra(&text.extra, rec)?;
                            cache_breakpoint(text.cache_control.as_ref(), rec);
                            parts.push(input_text(&text.text));
                        }
                        messages::ContentBlock::Image(image) => {
                            rec.unknown("content", &image.extra, &[])?;
                            cache_breakpoint(image.cache_control.as_ref(), rec);
                            parts.extend(image_part(&image.source, cx, rec)?);
                        }
                        other => rec.unsupported(&block_field(&other))?,
                    }
                }
                Value::Array(parts)
            }
        },
    };
    Ok(responses::Item::FunctionCallOutput(
        responses::FunctionCallOutput {
            call_id: result.tool_use_id.clone(),
            output: to_raw(&output, "tool_result.content")?,
            id: None,
            status: None,
            extra: Extra::new(),
        },
    ))
}

/// Anthropic `signature` and OpenAI `encrypted_content` cannot be converted into each other,
/// so thinking history is stripped (Lossy).
fn assistant_turn(
    blocks: Vec<messages::ContentBlock>,
    rec: &mut Recorder,
    items: &mut Vec<responses::Item>,
) -> Result<(), BridgeError> {
    let mut parts = Vec::new();
    let mut calls = Vec::new();
    for block in blocks {
        match block {
            messages::ContentBlock::Text(text) => {
                text_extra(&text.extra, rec)?;
                cache_breakpoint(text.cache_control.as_ref(), rec);
                parts.push(output_text(&text.text));
            }
            messages::ContentBlock::ToolUse(call) => {
                rec.unknown("tool_calls", &call.extra, &[])?;
                cache_breakpoint(call.cache_control.as_ref(), rec);
                rec.mapped("tool_use.id");
                calls.push(responses::Item::FunctionCall(responses::FunctionCall {
                    call_id: call.id,
                    name: call.name,
                    arguments: call.input.get().to_owned(),
                    id: None,
                    status: None,
                    extra: Extra::new(),
                }));
            }
            messages::ContentBlock::Thinking(_) | messages::ContentBlock::RedactedThinking(_) => {
                rec.lossy("thinking");
            }
            other => rec.unsupported(&block_field(&other))?,
        }
    }
    if !parts.is_empty() {
        items.push(message_item("assistant", parts)?);
    }
    items.extend(calls);
    Ok(())
}

fn tools(
    source: Option<&[messages::Tool]>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<Vec<responses::Tool>>, BridgeError> {
    let Some(source) = source else {
        return Ok(None);
    };
    let mut tools = Vec::new();
    for tool in source {
        cache_breakpoint(tool.cache_control.as_ref(), rec);
        match tool.kind.as_deref() {
            None | Some("custom") => {
                let (name, strict) = custom_tool_parts(tool, rec)?;
                tools.push(responses::Tool {
                    kind: "function".to_owned(),
                    name: Some(name),
                    description: tool.description.clone(),
                    parameters: tool.input_schema.clone(),
                    strict,
                    extra: Extra::new(),
                });
            }
            Some(kind)
                if kind.starts_with(WEB_SEARCH_TOOL_PREFIX) && cx.target_model_caps.web_search =>
            {
                tools.push(web_search(tool, rec)?);
            }
            Some(kind) => rec.unsupported(kind)?,
        }
    }
    Ok(Some(tools))
}

/// Anthropic's web search server tool as Responses' `web_search`: `allowed_domains` becomes
/// `filters.allowed_domains` and `user_location` keeps its shape; `max_uses` and
/// `blocked_domains` have no counterpart.
fn web_search(tool: &messages::Tool, rec: &mut Recorder) -> Result<responses::Tool, BridgeError> {
    rec.unknown(
        "tools.web_search",
        &tool.extra,
        &["allowed_domains", "user_location"],
    )?;
    rec.mapped("tools.web_search");
    let mut extra = Extra::new();
    if let Some(domains) = tool.extra.get("allowed_domains") {
        extra.insert("filters".to_owned(), json!({"allowed_domains": domains}));
    }
    if let Some(location) = tool.extra.get("user_location") {
        extra.insert("user_location".to_owned(), location.clone());
    }
    Ok(responses::Tool {
        kind: "web_search".to_owned(),
        name: None,
        description: None,
        parameters: None,
        strict: None,
        extra,
    })
}

fn tool_choice(
    source: Option<&messages::ToolChoice>,
    rec: &mut Recorder,
) -> Result<(Option<Value>, Option<bool>), BridgeError> {
    let Some(choice) = source else {
        return Ok((None, None));
    };
    rec.unknown("tool_choice", &choice.extra, &[])?;
    let parallel = parallel_tool_calls(choice, rec);
    let converted = match (choice.kind.as_str(), &choice.name) {
        ("auto" | "none", _) => Some(Value::from(choice.kind.as_str())),
        ("any", _) => {
            rec.mapped("tool_choice");
            Some(Value::from("required"))
        }
        ("tool", Some(name)) => {
            rec.mapped("tool_choice");
            Some(json!({"type": "function", "name": name}))
        }
        _ => {
            rec.unsupported("tool_choice")?;
            None
        }
    };
    Ok((converted, parallel))
}

/// A Responses response as the Anthropic message the client asked for (§7.5.3 B4, response
/// rows). Reasoning text becomes an unsigned thinking block. OpenAI `encrypted_content` and an
/// Anthropic `signature` cannot be converted into each other, so the encrypted value never
/// reaches a messages client: it is reported `Lossy` (`reasoning.encrypted_content`).
pub fn response(
    dst: responses::Response,
    cx: &ReplyCx<'_>,
) -> Result<(messages::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_responses, messages_response)
}

/// A Responses stream as messages events (§7.5.3 B4). A fault ends the stream with `Err` after
/// the lossy report; the caller writes the client's `error` event from its fixed text.
pub fn stream<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<messages::StreamEvent>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<responses::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        ResponsesReader::new(cx.ids),
        MessagesWriter::new(),
        cx.bridge.unsupported,
    )
}
