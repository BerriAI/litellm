//! B5: responses → chat (§7.5.3). Also the responses-source pieces B6 shares.

use futures_util::Stream;
use litellm_protocol::{Extra, Nullable, chat, responses};
use serde_json::Value;
use serde_json::value::RawValue;

use super::{
    BridgeCx, BridgeError, LossyReport, OUTPUT_TEXT_ARTIFACTS, Recorder, ResponsesContent,
    ResponsesPart, ResponsesText, SchemaFormat,
    b3::usage_in_stream,
    b6::{ResponsesWriter, responses_response},
    b7::{
        ChatReader, ReplyCx, ResponseError, StreamFault, Streamed, drive, reply_from_chat, respond,
    },
    from_raw, from_value, gated_effort, malformed, to_raw, type_name,
};

pub fn request(
    src: &responses::Request,
    cx: &BridgeCx<'_>,
) -> Result<(chat::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    common_fields(src, &mut rec)?;
    let mut messages = Vec::new();
    if let Some(instructions) = &src.instructions {
        rec.mapped("instructions");
        messages.push(chat_message(
            "system",
            &chat::Content::Text(instructions.clone()),
        )?);
    }
    match &src.input {
        Some(responses::Input::Text(text)) => {
            messages.push(chat_message("user", &chat::Content::Text(text.clone()))?);
        }
        Some(responses::Input::Items(items)) => {
            for item in items {
                item_message(item, cx, &mut rec, &mut messages)?;
            }
        }
        None => {}
    }
    let (response_format, verbosity) = text(src.text.as_ref(), cx, &mut rec)?;
    let max_completion_tokens = src.max_output_tokens;
    if max_completion_tokens.is_some() {
        rec.mapped("max_output_tokens");
    }
    let request = chat::Request {
        model: src.model.clone(),
        messages,
        temperature: src.temperature,
        top_p: src.top_p,
        max_tokens: None,
        max_completion_tokens,
        stop: None,
        n: None,
        stream: src.stream,
        stream_options: usage_in_stream(src.stream),
        tools: tools(src.tools.as_deref(), &mut rec)?,
        tool_choice: tool_choice(src.tool_choice.as_ref(), &mut rec)?,
        parallel_tool_calls: src.parallel_tool_calls,
        response_format,
        seed: None,
        user: src.user.clone(),
        reasoning_effort: reasoning_effort(src.reasoning.as_ref(), cx, &mut rec)?,
        logprobs: None,
        top_logprobs: None,
        logit_bias: None,
        presence_penalty: None,
        frequency_penalty: None,
        // Responses `metadata` annotates the stored response and is echoed by the gateway; it is
        // never sent to the provider (user ruling 2026-12-04, Python parity).
        metadata: None,
        store: None,
        service_tier: src.service_tier.clone(),
        modalities: None,
        audio: None,
        prediction: None,
        web_search_options: None,
        extra: verbosity,
    };
    Ok((request, rec.finish()))
}

/// The responses fields both B5 and B6 classify the same way.
pub(super) fn common_fields(
    src: &responses::Request,
    rec: &mut Recorder,
) -> Result<(), BridgeError> {
    rec.unknown("", &src.extra, &[])?;
    // Expanded into `input` before routing (§4.2 step 2, §8.18.4.6); still present means unexpanded.
    rec.unsupported_if(src.previous_response_id.is_some(), "previous_response_id")?;
    rec.unsupported_if(src.conversation.is_some(), "conversation")?;
    rec.unsupported_if(src.max_tool_calls.is_some(), "max_tool_calls")?;
    if src.background.is_some() {
        // Run by the gateway itself (§8.18.4.1), so the upstream call is an ordinary one.
        rec.mapped("background");
    }
    if src.store.is_some() {
        rec.mapped("store");
    }
    if src
        .include
        .as_ref()
        .is_some_and(|include| !include.is_empty())
    {
        rec.lossy("include");
    }
    for (present, field) in [
        (src.truncation.is_some(), "truncation"),
        (src.stream_options.is_some(), "stream_options"),
        (src.prompt_cache_key.is_some(), "prompt_cache_key"),
        (src.safety_identifier.is_some(), "safety_identifier"),
    ] {
        if present {
            rec.lossy(field);
        }
    }
    Ok(())
}

pub(super) fn chat_message(
    role: &str,
    content: &chat::Content,
) -> Result<chat::Message, BridgeError> {
    Ok(chat::Message {
        role: role.to_owned(),
        content: Nullable::Value(to_raw(content, "input.content")?),
        name: None,
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
        thinking_blocks: None,
        extra: Extra::new(),
    })
}

/// The typed content of an input message.
pub(super) fn message_content(
    message: &responses::Message,
    rec: &mut Recorder,
) -> Result<ResponsesContent, BridgeError> {
    rec.unknown("input", &message.extra, &[])?;
    if message.phase.is_some() {
        rec.lossy("phase");
    }
    match &message.content {
        Some(raw) => from_raw(raw, "input.content"),
        None => Ok(ResponsesContent::Parts(Vec::new())),
    }
}

/// An input item this gateway does not name is never converted (E-T4-2).
pub(super) fn other_item_field(raw: &RawValue) -> String {
    serde_json::from_str::<Value>(raw.get())
        .ok()
        .and_then(|value| type_name(&value).map(|kind| format!("input.{kind}")))
        .unwrap_or_else(|| "input".to_owned())
}

pub(super) fn part_field(part: &ResponsesPart) -> String {
    match part {
        ResponsesPart::InputText { .. } => "input_text".to_owned(),
        ResponsesPart::InputImage { .. } => "input_image".to_owned(),
        ResponsesPart::InputFile { .. } => "input_file".to_owned(),
        ResponsesPart::OutputText { .. } => "output_text".to_owned(),
        ResponsesPart::Refusal { .. } => "refusal".to_owned(),
        ResponsesPart::Other(value) => super::b1::other_field(value),
    }
}

fn item_message(
    item: &responses::Item,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    out: &mut Vec<chat::Message>,
) -> Result<(), BridgeError> {
    match item {
        responses::Item::Message(message) => {
            let content = match message_content(message, rec)? {
                ResponsesContent::Text(text) => chat::Content::Text(text),
                ResponsesContent::Parts(parts) => {
                    chat::Content::Parts(chat_parts(&parts, message.role == "assistant", cx, rec)?)
                }
            };
            match message.role.as_str() {
                "user" | "system" | "developer" | "assistant" => {
                    out.push(chat_message(&message.role, &content)?)
                }
                _ => rec.unsupported("input.role")?,
            }
        }
        responses::Item::FunctionCall(call) => {
            rec.unknown("tool_calls", &call.extra, &[])?;
            let tool_call = chat::ToolCall {
                id: call.call_id.clone(),
                kind: "function".to_owned(),
                function: chat::FunctionCall {
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                    extra: Extra::new(),
                },
                extra: Extra::new(),
            };
            push_tool_call(out, tool_call);
        }
        responses::Item::FunctionCallOutput(output) => {
            rec.unknown("input", &output.extra, &[])?;
            let content = match from_raw::<ResponsesContent>(
                &output.output,
                "function_call_output.output",
            )? {
                ResponsesContent::Text(text) => chat::Content::Text(text),
                ResponsesContent::Parts(parts) => {
                    chat::Content::Parts(chat_parts(&parts, false, cx, rec)?)
                }
            };
            let mut message = chat_message("tool", &content)?;
            message.tool_call_id = Some(output.call_id.clone());
            out.push(message);
        }
        responses::Item::Reasoning(_) => rec.lossy("reasoning"),
        responses::Item::Other(raw) => rec.unsupported(&other_item_field(raw))?,
    }
    Ok(())
}

/// Consecutive function calls belong to the assistant turn before them.
fn push_tool_call(out: &mut Vec<chat::Message>, call: chat::ToolCall) {
    if let Some(last) = out.last_mut().filter(|message| message.role == "assistant") {
        last.tool_calls.get_or_insert_with(Vec::new).push(call);
        return;
    }
    out.push(chat::Message {
        role: "assistant".to_owned(),
        content: Nullable::Null,
        name: None,
        tool_calls: Some(vec![call]),
        tool_call_id: None,
        reasoning_content: None,
        thinking_blocks: None,
        extra: Extra::new(),
    });
}

fn chat_parts(
    parts: &[ResponsesPart],
    assistant: bool,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<chat::ContentPart>, BridgeError> {
    let mut converted = Vec::new();
    for part in parts {
        match part {
            ResponsesPart::InputText { text, extra } if !assistant => {
                rec.unknown("content", extra, &[])?;
                converted.push(text_part(text));
            }
            ResponsesPart::OutputText { text, extra } if assistant => {
                rec.unknown("content", extra, OUTPUT_TEXT_ARTIFACTS)?;
                converted.push(text_part(text));
            }
            ResponsesPart::Refusal { refusal, extra } if assistant => {
                rec.unknown("content", extra, &[])?;
                converted.push(chat::ContentPart::Refusal {
                    refusal: refusal.clone(),
                    extra: Extra::new(),
                });
            }
            ResponsesPart::InputImage {
                image_url: Some(url),
                file_id: None,
                detail,
                extra,
            } if !assistant => {
                rec.unknown("content", extra, &[])?;
                converted.push(chat::ContentPart::ImageUrl {
                    image_url: chat::MediaUrl::Params(chat::MediaUrlParams {
                        url: url.clone(),
                        detail: detail.clone(),
                        format: None,
                        extra: Extra::new(),
                    }),
                    extra: Extra::new(),
                });
            }
            ResponsesPart::InputFile {
                file_id,
                file_data,
                file_url: None,
                filename,
                extra,
            } if !assistant && (file_id.is_some() || file_data.is_some()) => {
                rec.unknown("content", extra, &[])?;
                if file_id.is_some() && !cx.same_provider_family {
                    rec.unsupported("input_file.file_id")?;
                    continue;
                }
                converted.push(chat::ContentPart::File {
                    file: chat::FileRef {
                        file_data: file_data.clone(),
                        file_id: file_id.clone(),
                        filename: filename.clone(),
                        extra: Extra::new(),
                    },
                    extra: Extra::new(),
                });
            }
            other => rec.unsupported(&part_field(other))?,
        }
    }
    Ok(converted)
}

fn text_part(text: &str) -> chat::ContentPart {
    chat::ContentPart::Text {
        text: text.to_owned(),
        cache_control: None,
        extra: Extra::new(),
    }
}

fn tools(
    source: Option<&[responses::Tool]>,
    rec: &mut Recorder,
) -> Result<Option<Vec<chat::Tool>>, BridgeError> {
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
        tools.push(chat::Tool {
            kind: "function".to_owned(),
            function: Some(chat::FunctionDef {
                name: tool.name.clone().ok_or_else(|| malformed("tools.name"))?,
                description: tool.description.clone(),
                parameters: tool.parameters.clone(),
                strict: tool.strict,
                extra: Extra::new(),
            }),
            extra: Extra::new(),
        });
    }
    Ok(Some(tools))
}

/// A Responses `tool_choice`: a mode string or `{"type": "function", "name": …}`.
pub(super) enum ToolChoiceIn {
    Mode(String),
    Function(String),
}

pub(super) fn read_tool_choice(
    source: Option<&Value>,
    rec: &mut Recorder,
) -> Result<Option<ToolChoiceIn>, BridgeError> {
    let Some(choice) = source else {
        return Ok(None);
    };
    if let Some(mode) = choice
        .as_str()
        .filter(|mode| matches!(*mode, "auto" | "none" | "required"))
    {
        return Ok(Some(ToolChoiceIn::Mode(mode.to_owned())));
    }
    let named = (type_name(choice) == Some("function"))
        .then(|| choice.get("name").and_then(Value::as_str))
        .flatten();
    match named {
        Some(name) => Ok(Some(ToolChoiceIn::Function(name.to_owned()))),
        None => {
            rec.unsupported("tool_choice")?;
            Ok(None)
        }
    }
}

fn tool_choice(
    source: Option<&Value>,
    rec: &mut Recorder,
) -> Result<Option<chat::ToolChoice>, BridgeError> {
    Ok(read_tool_choice(source, rec)?.map(|choice| match choice {
        ToolChoiceIn::Mode(mode) => chat::ToolChoice::Mode(mode),
        ToolChoiceIn::Function(name) => {
            rec.mapped("tool_choice");
            chat::ToolChoice::Named(chat::NamedToolChoice {
                kind: "function".to_owned(),
                function: chat::ToolChoiceFunction {
                    name,
                    extra: Extra::new(),
                },
                extra: Extra::new(),
            })
        }
    }))
}

/// `reasoning.effort` as read, with `summary` classified (Lossy on both chat and messages).
pub(super) fn read_reasoning<'a>(
    reasoning: Option<&'a responses::ReasoningConfig>,
    rec: &mut Recorder,
) -> Result<Option<&'a str>, BridgeError> {
    let Some(reasoning) = reasoning else {
        return Ok(None);
    };
    rec.unknown("reasoning", &reasoning.extra, &[])?;
    if reasoning.summary.is_some() {
        rec.lossy("reasoning.summary");
    }
    Ok(reasoning.effort.as_deref())
}

fn reasoning_effort(
    reasoning: Option<&responses::ReasoningConfig>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<String>, BridgeError> {
    match read_reasoning(reasoning, rec)? {
        Some(effort) => gated_effort(effort, "reasoning.effort", cx, rec),
        None => Ok(None),
    }
}

/// The `text` object: its `format` (typed) and `verbosity`.
pub(super) fn read_text(
    text: Option<&Value>,
    rec: &mut Recorder,
) -> Result<Option<ResponsesText>, BridgeError> {
    let Some(text) = text else {
        return Ok(None);
    };
    let text: ResponsesText = from_value(text, "text")?;
    rec.unknown("text", &text.extra, &[])?;
    Ok(Some(text))
}

/// A `text.format` object: `text`, `json_object`, or a flattened `json_schema`.
pub(super) enum FormatIn {
    Text,
    JsonObject,
    JsonSchema(SchemaFormat),
}

pub(super) fn read_format(
    format: &Value,
    rec: &mut Recorder,
) -> Result<Option<FormatIn>, BridgeError> {
    #[derive(serde::Deserialize)]
    struct Flat {
        #[serde(rename = "type")]
        kind: String,
        name: Option<String>,
        description: Option<String>,
        schema: Option<Box<RawValue>>,
        strict: Option<bool>,
        #[serde(flatten)]
        extra: Extra,
    }
    let flat: Flat = from_value(format, "text.format")?;
    rec.unknown("text.format", &flat.extra, &[])?;
    match (flat.kind.as_str(), flat.name) {
        ("text", _) => Ok(Some(FormatIn::Text)),
        ("json_object", _) => Ok(Some(FormatIn::JsonObject)),
        ("json_schema", Some(name)) => Ok(Some(FormatIn::JsonSchema(SchemaFormat {
            name,
            description: flat.description,
            schema: flat.schema,
            strict: flat.strict,
        }))),
        _ => {
            rec.unsupported("text.format")?;
            Ok(None)
        }
    }
}

fn text(
    source: Option<&Value>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<(Option<chat::ResponseFormat>, Extra), BridgeError> {
    let Some(text) = read_text(source, rec)? else {
        return Ok((None, Extra::new()));
    };
    let mut extra = Extra::new();
    if let Some(verbosity) = text.verbosity {
        if cx.target_model_caps.verbosity {
            rec.mapped("text.verbosity");
            extra.insert("verbosity".to_owned(), Value::String(verbosity));
        } else {
            rec.lossy("text.verbosity");
        }
    }
    let format = match text.format {
        Some(format) => read_format(&format, rec)?,
        None => None,
    };
    let response_format = format.map(|format| {
        rec.mapped("text.format");
        let (kind, json_schema) = match format {
            FormatIn::Text => ("text", None),
            FormatIn::JsonObject => ("json_object", None),
            FormatIn::JsonSchema(schema) => (
                "json_schema",
                Some(chat::JsonSchema {
                    name: schema.name,
                    description: schema.description,
                    schema: schema.schema,
                    strict: schema.strict,
                    extra: Extra::new(),
                }),
            ),
        };
        chat::ResponseFormat {
            kind: kind.to_owned(),
            json_schema,
            extra: Extra::new(),
        }
    });
    Ok((response_format, extra))
}

/// A chat completion as the Responses response the client asked for (§7.5.3 B5, response
/// rows). Item ids the chat upstream never had are derived from the response id, tool call ids
/// become `call_id` unchanged, and thinking signatures are reported lost: Responses has nowhere
/// a later request could replay them from.
pub fn response(
    dst: chat::Response,
    cx: &ReplyCx<'_>,
) -> Result<(responses::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_chat, responses_response)
}

/// A chat stream as Responses events (§7.5.3 B5). A fault ends the stream with `Err` after the
/// lossy report; the caller writes the client's `response.failed` from its fixed text.
pub fn stream<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<responses::StreamEvent>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<chat::Chunk, StreamFault>>,
{
    drive(
        dst,
        ChatReader::new(cx.ids),
        ResponsesWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}
