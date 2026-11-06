//! B2: chat → responses (§7.5.3).

use futures_util::Stream;
use litellm_protocol::{Extra, chat, responses};
use serde_json::{Value, json};

use super::{
    BridgeCx, BridgeError, LossyReport, Recorder, SchemaFormat,
    b1::{ChatWriter, chat_response, other_field},
    b7::{
        ReplyCx, ResponseError, ResponsesReader, StreamFault, Streamed, drive,
        reply_from_responses, respond,
    },
    from_value, gated_effort, malformed, to_raw,
};

/// The `include` value that asks Responses for output-text logprobs.
const LOGPROBS_INCLUDE: &str = "message.output_text.logprobs";

pub fn request(
    src: &chat::Request,
    cx: &BridgeCx<'_>,
) -> Result<(responses::Request, LossyReport), BridgeError> {
    if src.n.is_some_and(|n| n > 1) {
        return Err(BridgeError::NGreaterThanOne);
    }
    let mut rec = Recorder::new(cx.unsupported);
    rec.unknown("", &src.extra, &[])?;
    unsupported_params(src, &mut rec)?;
    let (include, logprobs_extra) = logprobs(src, cx, &mut rec)?;
    if let Some(options) = &src.stream_options {
        rec.unknown("stream_options", &options.extra, &[])?;
        rec.mapped("stream_options");
    }
    if src.store == Some(true) {
        rec.mapped("store");
    }
    let max_output_tokens = src.max_completion_tokens.or(src.max_tokens);
    if max_output_tokens.is_some() {
        rec.mapped("max_completion_tokens");
    }
    let request = responses::Request {
        model: src.model.clone(),
        input: Some(responses::Input::Items(items(&src.messages, cx, &mut rec)?)),
        instructions: None,
        previous_response_id: None,
        tools: tools(src.tools.as_deref(), &mut rec)?,
        tool_choice: tool_choice(src.tool_choice.as_ref(), &mut rec)?,
        parallel_tool_calls: src.parallel_tool_calls,
        temperature: src.temperature,
        top_p: src.top_p,
        max_output_tokens,
        max_tool_calls: None,
        stream: src.stream,
        stream_options: None,
        store: Some(false),
        metadata: src.metadata.clone(),
        reasoning: reasoning(src.reasoning_effort.as_deref(), cx, &mut rec)?,
        text: text(src.response_format.as_ref(), &mut rec)?,
        truncation: None,
        include,
        user: src.user.clone(),
        service_tier: src.service_tier.clone(),
        background: None,
        conversation: None,
        prompt_cache_key: None,
        safety_identifier: None,
        extra: logprobs_extra,
    };
    Ok((request, rec.finish()))
}

fn unsupported_params(src: &chat::Request, rec: &mut Recorder) -> Result<(), BridgeError> {
    rec.unsupported_if(src.logit_bias.is_some(), "logit_bias")?;
    rec.unsupported_if(src.presence_penalty.is_some(), "presence_penalty")?;
    rec.unsupported_if(src.frequency_penalty.is_some(), "frequency_penalty")?;
    rec.unsupported_if(src.seed.is_some(), "seed")?;
    rec.unsupported_if(src.stop.is_some(), "stop")?;
    rec.unsupported_if(src.audio.is_some(), "audio")?;
    rec.unsupported_if(src.prediction.is_some(), "prediction")?;
    rec.unsupported_if(src.web_search_options.is_some(), "web_search_options")?;
    rec.unsupported_if(
        src.modalities
            .as_ref()
            .is_some_and(|modalities| modalities.iter().any(|m| m != "text")),
        "modalities",
    )
}

fn logprobs(
    src: &chat::Request,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<(Option<Vec<String>>, Extra), BridgeError> {
    if src.logprobs != Some(true) && src.top_logprobs.is_none() {
        return Ok((None, Extra::new()));
    }
    if !cx.target_model_caps.logprobs {
        rec.unsupported("logprobs")?;
        return Ok((None, Extra::new()));
    }
    rec.mapped("logprobs");
    let extra = src
        .top_logprobs
        .map(|top| ("top_logprobs".to_owned(), Value::from(top)))
        .into_iter()
        .collect();
    Ok((Some(vec![LOGPROBS_INCLUDE.to_owned()]), extra))
}

fn items(
    source: &[chat::Message],
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<responses::Item>, BridgeError> {
    let mut items = Vec::new();
    for message in source {
        let replayable: &[&str] = match message.role.as_str() {
            "assistant" => &["reasoning_items"],
            _ => &[],
        };
        rec.unknown("messages", &message.extra, replayable)?;
        if message.name.is_some() {
            rec.lossy("messages.name");
        }
        match message.role.as_str() {
            "system" | "developer" | "user" => {
                let content = match message
                    .parsed_content()
                    .map_err(|_| malformed("messages.content"))?
                {
                    Some(chat::Content::Text(text)) => Value::String(text),
                    Some(chat::Content::Parts(parts)) => {
                        Value::Array(input_parts(&parts, cx, rec)?)
                    }
                    None => Value::Array(Vec::new()),
                };
                items.push(message_item(&message.role, &content)?);
            }
            "assistant" => assistant(message, cx, rec, &mut items)?,
            "tool" => {
                rec.mapped("messages.tool");
                items.push(function_call_output(message, cx, rec)?);
            }
            _ => rec.unsupported("messages.role")?,
        }
    }
    rec.mapped("messages");
    Ok(items)
}

pub(super) fn message_item(role: &str, content: &Value) -> Result<responses::Item, BridgeError> {
    Ok(responses::Item::Message(responses::Message {
        kind: Some("message".to_owned()),
        role: role.to_owned(),
        id: None,
        status: None,
        phase: None,
        content: Some(to_raw(content, "messages.content")?),
        extra: Extra::new(),
    }))
}

fn input_parts(
    parts: &[chat::ContentPart],
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<Value>, BridgeError> {
    let mut converted = Vec::new();
    for part in parts {
        match part {
            chat::ContentPart::Text {
                text,
                cache_control,
                extra,
            } => {
                rec.unknown("content", extra, &[])?;
                if cache_control.is_some() {
                    rec.lossy("cache_control");
                }
                converted.push(json!({"type": "input_text", "text": text}));
            }
            chat::ContentPart::ImageUrl { image_url, extra } => {
                rec.unknown("content", extra, &[])?;
                let (url, detail) = match image_url {
                    chat::MediaUrl::Url(url) => (url, None),
                    chat::MediaUrl::Params(params) => {
                        rec.unknown("image_url", &params.extra, &[])?;
                        rec.unsupported_if(params.format.is_some(), "image_url.format")?;
                        (&params.url, params.detail.as_deref())
                    }
                };
                rec.mapped("image_url");
                converted.push(json!({
                    "type": "input_image",
                    "image_url": url,
                    "detail": detail.unwrap_or("auto"),
                }));
            }
            chat::ContentPart::File { file, extra } => {
                rec.unknown("content", extra, &[])?;
                rec.unknown("file", &file.extra, &[])?;
                if file.file_data.is_none() && file.file_id.is_none() {
                    return Err(malformed("file"));
                }
                if file.file_id.is_some() && !cx.same_provider_family {
                    rec.unsupported("file.file_id")?;
                    continue;
                }
                rec.mapped("file");
                let fields = [
                    ("file_data", &file.file_data),
                    ("file_id", &file.file_id),
                    ("filename", &file.filename),
                ];
                let mut part: serde_json::Map<String, Value> = fields
                    .into_iter()
                    .filter_map(|(key, value)| {
                        Some((key.to_owned(), Value::String(value.clone()?)))
                    })
                    .collect();
                part.insert("type".to_owned(), Value::from("input_file"));
                converted.push(Value::Object(part));
            }
            other => rec.unsupported(&part_name(other))?,
        }
    }
    Ok(converted)
}

fn part_name(part: &chat::ContentPart) -> String {
    match part {
        chat::ContentPart::Text { .. } => "text".to_owned(),
        chat::ContentPart::ImageUrl { .. } => "image_url".to_owned(),
        chat::ContentPart::VideoUrl { .. } => "video_url".to_owned(),
        chat::ContentPart::InputAudio { .. } => "input_audio".to_owned(),
        chat::ContentPart::File { .. } => "file".to_owned(),
        chat::ContentPart::Document { .. } => "document".to_owned(),
        chat::ContentPart::Refusal { .. } => "refusal".to_owned(),
        chat::ContentPart::Other(value) => other_field(value),
    }
}

fn assistant(
    message: &chat::Message,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    items: &mut Vec<responses::Item>,
) -> Result<(), BridgeError> {
    items.extend(replayed_reasoning(message, cx, rec)?);
    if message
        .thinking_blocks
        .as_ref()
        .is_some_and(|blocks| !blocks.is_empty())
    {
        rec.lossy("thinking_blocks");
    }
    if message.reasoning_content.is_some() {
        rec.lossy("reasoning_content");
    }
    let parts = match message
        .parsed_content()
        .map_err(|_| malformed("messages.content"))?
    {
        Some(chat::Content::Text(text)) if !text.is_empty() => vec![output_text(&text)],
        Some(chat::Content::Parts(parts)) => {
            parts
                .iter()
                .try_fold(Vec::new(), |mut converted, part| match part {
                    chat::ContentPart::Text { text, extra, .. } => {
                        rec.unknown("content", extra, &[])?;
                        converted.push(output_text(text));
                        Ok(converted)
                    }
                    chat::ContentPart::Refusal { refusal, extra } => {
                        rec.unknown("content", extra, &[])?;
                        converted.push(json!({"type": "refusal", "refusal": refusal}));
                        Ok(converted)
                    }
                    other => {
                        rec.unsupported(&part_name(other))?;
                        Ok(converted)
                    }
                })?
        }
        Some(chat::Content::Text(_)) | None => Vec::new(),
    };
    if !parts.is_empty() {
        items.push(message_item("assistant", &Value::Array(parts))?);
    }
    for call in message.tool_calls.iter().flatten() {
        if call.kind != "function" {
            rec.unsupported("tool_calls")?;
            continue;
        }
        rec.unknown("tool_calls", &call.extra, &[])?;
        rec.unknown("tool_calls.function", &call.function.extra, &[])?;
        items.push(responses::Item::FunctionCall(responses::FunctionCall {
            call_id: call.id.clone(),
            name: call.function.name.clone(),
            arguments: call.function.arguments.clone(),
            id: None,
            status: None,
            extra: Extra::new(),
        }));
    }
    Ok(())
}

pub(super) fn output_text(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": []})
}

fn function_call_output(
    message: &chat::Message,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<responses::Item, BridgeError> {
    let call_id = message
        .tool_call_id
        .clone()
        .ok_or_else(|| malformed("messages.tool_call_id"))?;
    let output = match message
        .parsed_content()
        .map_err(|_| malformed("messages.content"))?
    {
        Some(chat::Content::Text(text)) => Value::String(text),
        Some(chat::Content::Parts(parts)) => Value::Array(input_parts(&parts, cx, rec)?),
        None => Value::String(String::new()),
    };
    Ok(responses::Item::FunctionCallOutput(
        responses::FunctionCallOutput {
            call_id,
            output: to_raw(&output, "messages.content")?,
            id: None,
            status: None,
            extra: Extra::new(),
        },
    ))
}

fn tools(
    source: Option<&[chat::Tool]>,
    rec: &mut Recorder,
) -> Result<Option<Vec<responses::Tool>>, BridgeError> {
    let Some(source) = source else {
        return Ok(None);
    };
    let mut tools = Vec::new();
    for tool in source {
        if tool.kind != "function" {
            rec.unsupported(&format!("tools.{}", tool.kind))?;
            continue;
        }
        rec.unknown("tools", &tool.extra, &[])?;
        let function = tool
            .function
            .as_ref()
            .ok_or_else(|| malformed("tools.function"))?;
        rec.unknown("tools.function", &function.extra, &[])?;
        tools.push(responses::Tool {
            kind: "function".to_owned(),
            name: Some(function.name.clone()),
            description: function.description.clone(),
            parameters: function.parameters.clone(),
            strict: function.strict,
            extra: Extra::new(),
        });
    }
    rec.mapped("tools");
    Ok(Some(tools))
}

fn tool_choice(
    source: Option<&chat::ToolChoice>,
    rec: &mut Recorder,
) -> Result<Option<Value>, BridgeError> {
    match source {
        None => Ok(None),
        Some(chat::ToolChoice::Mode(mode))
            if matches!(mode.as_str(), "auto" | "none" | "required") =>
        {
            Ok(Some(Value::String(mode.clone())))
        }
        Some(chat::ToolChoice::Named(named)) if named.kind == "function" => {
            rec.unknown("tool_choice", &named.extra, &[])?;
            rec.unknown("tool_choice.function", &named.function.extra, &[])?;
            rec.mapped("tool_choice");
            Ok(Some(
                json!({"type": "function", "name": named.function.name}),
            ))
        }
        Some(_) => {
            rec.unsupported("tool_choice")?;
            Ok(None)
        }
    }
}

fn reasoning(
    effort: Option<&str>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<responses::ReasoningConfig>, BridgeError> {
    let Some(effort) = effort else {
        return Ok(None);
    };
    let Some(effort) = gated_effort(effort, "reasoning_effort", cx, rec)? else {
        return Ok(None);
    };
    Ok(Some(responses::ReasoningConfig {
        effort: Some(effort),
        summary: None,
        extra: Extra::new(),
    }))
}

fn text(
    format: Option<&chat::ResponseFormat>,
    rec: &mut Recorder,
) -> Result<Option<Value>, BridgeError> {
    let Some(format) = format else {
        return Ok(None);
    };
    rec.unknown("response_format", &format.extra, &[])?;
    let converted = match (format.kind.as_str(), &format.json_schema) {
        ("text" | "json_object", _) => json!({"type": format.kind}),
        ("json_schema", Some(schema)) => {
            rec.unknown("response_format.json_schema", &schema.extra, &[])?;
            text_format(&SchemaFormat {
                name: schema.name.clone(),
                description: schema.description.clone(),
                schema: schema.schema.clone(),
                strict: schema.strict,
            })?
        }
        _ => {
            rec.unsupported("response_format")?;
            return Ok(None);
        }
    };
    rec.mapped("response_format");
    Ok(Some(json!({"format": converted})))
}

/// A Responses `text.format` of type `json_schema`: the chat schema object, flattened.
pub(super) fn text_format(format: &SchemaFormat) -> Result<Value, BridgeError> {
    let mut converted = serde_json::Map::new();
    converted.insert("type".to_owned(), Value::from("json_schema"));
    converted.insert("name".to_owned(), Value::from(format.name.as_str()));
    if let Some(description) = &format.description {
        converted.insert("description".to_owned(), Value::from(description.as_str()));
    }
    if let Some(schema) = &format.schema {
        let schema: Value =
            serde_json::from_str(schema.get()).map_err(|_| malformed("response_format"))?;
        converted.insert("schema".to_owned(), schema);
    }
    if let Some(strict) = format.strict {
        converted.insert("strict".to_owned(), Value::from(strict));
    }
    Ok(Value::Object(converted))
}

/// A Responses response as the chat completion the client asked for (§7.5.3 B2, response rows):
/// function calls keep their `call_id` (the item's own `fc_` id is the upstream's and stays out),
/// reasoning text becomes `reasoning_content`, and `encrypted_content` is returned in the
/// `reasoning_items` extension for the continuity wrapper to seal (§8.15).
pub fn response(
    dst: responses::Response,
    cx: &ReplyCx<'_>,
) -> Result<(chat::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_responses, chat_response)
}

/// A Responses stream as chat chunks (§7.5.3 B2). A fault ends the stream with `Err` after the
/// lossy report; the caller writes the client's in-band error from its fixed text.
pub fn stream<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<chat::Chunk>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<responses::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        ResponsesReader::new(cx.ids),
        ChatWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}

/// Reasoning items a B2 response returned in `reasoning_items`: replayed only to the provider
/// family that issued their `encrypted_content`, stripped (Lossy) elsewhere.
fn replayed_reasoning(
    message: &chat::Message,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<responses::Item>, BridgeError> {
    let Some(value) = message.extra.get("reasoning_items") else {
        return Ok(Vec::new());
    };
    if !cx.same_provider_family {
        rec.lossy("reasoning_items");
        return Ok(Vec::new());
    }
    let entries: Vec<Value> = from_value(value, "reasoning_items")?;
    rec.mapped("reasoning_items");
    entries
        .iter()
        .map(|entry| {
            let encrypted = entry
                .get("encrypted_content")
                .and_then(Value::as_str)
                .ok_or_else(|| malformed("reasoning_items"))?;
            let summary = entry
                .get("summary")
                .map(|summary| to_raw(summary, "reasoning_items"))
                .transpose()?;
            Ok(responses::Item::Reasoning(responses::Reasoning {
                id: entry.get("id").and_then(Value::as_str).map(str::to_owned),
                status: None,
                summary,
                content: None,
                encrypted_content: Some(encrypted.to_owned()),
                extra: Extra::new(),
            }))
        })
        .collect()
}
