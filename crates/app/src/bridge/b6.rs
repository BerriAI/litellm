//! B6: responses → messages (§7.5.3), a direct bridge rather than B5 followed by B1.

use litellm_protocol::{ContentSource, Extra, messages, responses};

use super::{
    BridgeCx, BridgeError, LossyReport, OUTPUT_TEXT_ARTIFACTS, Recorder, ResponsesContent,
    ResponsesPart,
    b1::{
        Choice, Turn, Turns, custom_tool, image_source, metadata, mid_conversation_system,
        structured_output, system_raw, text_block, thinking, tool_input,
    },
    b5::{
        FormatIn, ToolChoiceIn, common_fields, message_content, other_item_field, part_field,
        read_format, read_reasoning, read_text, read_tool_choice,
    },
    data_url, from_raw, malformed, required_output_cap, to_raw,
};

/// Anthropic's web search server tool, the target of Responses' built-in `web_search`.
const WEB_SEARCH_TOOL: &str = "web_search_20250305";

pub fn request(
    src: &responses::Request,
    cx: &BridgeCx<'_>,
) -> Result<(messages::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    common_fields(src, &mut rec)?;
    rec.unsupported_if(src.service_tier.is_some(), "service_tier")?;
    if src.metadata.is_some() {
        rec.lossy("metadata");
    }
    let (system, messages) = conversation(src, cx, &mut rec)?;
    if src.max_output_tokens.is_some() {
        rec.mapped("max_output_tokens");
    }
    let max_tokens = required_output_cap(src.max_output_tokens, cx, &mut rec)?;
    let mut tools = tools(src.tools.as_deref(), cx, &mut rec)?;
    let mut choice = tool_choice(src.tool_choice.as_ref(), &mut rec)?;
    let output_config = text(src.text.as_ref(), cx, &mut rec, &mut tools, &mut choice)?;
    if src.parallel_tool_calls == Some(false) {
        choice = choice.without_parallel_use(&tools, &mut rec);
    }
    let (tools, tool_choice) = choice.finish(tools);
    let effort = read_reasoning(src.reasoning.as_ref(), &mut rec)?;
    let request = messages::Request {
        model: src.model.clone(),
        messages,
        max_tokens,
        system,
        metadata: metadata(src.user.as_deref(), &mut rec),
        stop_sequences: None,
        stream: src.stream,
        temperature: src.temperature,
        top_k: None,
        top_p: src.top_p,
        tool_choice,
        tools,
        thinking: thinking(effort, "reasoning.effort", cx, &mut rec)?,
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

/// `instructions` and the leading system/developer items become the `system` blocks.
fn conversation(
    src: &responses::Request,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<
    (
        Option<Box<serde_json::value::RawValue>>,
        Vec<messages::Message>,
    ),
    BridgeError,
> {
    let mut system = Vec::new();
    if let Some(instructions) = &src.instructions {
        rec.mapped("instructions");
        system.push(text_block(instructions.clone(), None));
    }
    let mut turns = Turns::default();
    match &src.input {
        Some(responses::Input::Text(text)) => {
            turns.push(Turn::new("user", messages::Content::Text(text.clone())));
        }
        Some(responses::Input::Items(items)) => {
            let leading = items
                .iter()
                .take_while(|item| matches!(item, responses::Item::Message(m) if is_system(m)))
                .count();
            for item in items.iter().take(leading) {
                if let responses::Item::Message(message) = item {
                    system.extend(system_blocks(message, rec)?);
                    rec.mapped("messages.system");
                }
            }
            for item in items.iter().skip(leading) {
                item_turn(item, cx, rec, &mut turns)?;
            }
        }
        None => {}
    }
    Ok((system_raw(system)?, turns.finish()?))
}

fn is_system(message: &responses::Message) -> bool {
    matches!(message.role.as_str(), "system" | "developer")
}

fn system_blocks(
    message: &responses::Message,
    rec: &mut Recorder,
) -> Result<Vec<messages::TextBlock>, BridgeError> {
    match message_content(message, rec)? {
        ResponsesContent::Text(text) => Ok(vec![text_block(text, None)]),
        ResponsesContent::Parts(parts) => parts.iter().try_fold(Vec::new(), |mut blocks, part| {
            match part {
                ResponsesPart::InputText { text, extra } => {
                    rec.unknown(extra, &[])?;
                    blocks.push(text_block(text.clone(), None));
                }
                other => rec.unsupported(&part_field(other))?,
            }
            Ok(blocks)
        }),
    }
}

fn item_turn(
    item: &responses::Item,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    turns: &mut Turns,
) -> Result<(), BridgeError> {
    match item {
        responses::Item::Message(message) if is_system(message) => {
            let blocks = system_blocks(message, rec)?;
            turns.push(mid_conversation_system(blocks, cx, rec));
        }
        responses::Item::Message(message) if message.role == "user" => {
            let content = match message_content(message, rec)? {
                ResponsesContent::Text(text) => messages::Content::Text(text),
                ResponsesContent::Parts(parts) => {
                    messages::Content::Blocks(user_blocks(&parts, cx, rec)?)
                }
            };
            turns.push(Turn::new("user", content));
        }
        responses::Item::Message(message) if message.role == "assistant" => {
            for block in assistant_blocks(message, rec)? {
                turns.push_assistant_block(block);
            }
        }
        responses::Item::Message(_) => rec.unsupported("input.role")?,
        responses::Item::FunctionCall(call) => {
            rec.unknown(&call.extra, &[])?;
            turns.push_assistant_block(messages::ContentBlock::ToolUse(messages::ToolUseBlock {
                id: call.call_id.clone(),
                name: call.name.clone(),
                input: tool_input(&call.arguments)?,
                cache_control: None,
                extra: Extra::new(),
            }));
        }
        responses::Item::FunctionCallOutput(output) => {
            rec.unknown(&output.extra, &[])?;
            let content = match from_raw::<ResponsesContent>(
                &output.output,
                "function_call_output.output",
            )? {
                ResponsesContent::Text(text) => to_raw(&text, "function_call_output.output")?,
                ResponsesContent::Parts(parts) => to_raw(
                    &user_blocks(&parts, cx, rec)?,
                    "function_call_output.output",
                )?,
            };
            turns.push_tool_result(messages::ContentBlock::ToolResult(
                messages::ToolResultBlock {
                    tool_use_id: output.call_id.clone(),
                    content: Some(content),
                    is_error: None,
                    cache_control: None,
                    extra: Extra::new(),
                },
            ));
        }
        // OpenAI `encrypted_content` cannot be replayed to an Anthropic model (§7.1).
        responses::Item::Reasoning(_) => rec.lossy("reasoning"),
        responses::Item::Other(raw) => rec.unsupported(&other_item_field(raw))?,
    }
    Ok(())
}

fn assistant_blocks(
    message: &responses::Message,
    rec: &mut Recorder,
) -> Result<Vec<messages::ContentBlock>, BridgeError> {
    let text = |text: &str| messages::ContentBlock::Text(text_block(text.to_owned(), None));
    match message_content(message, rec)? {
        ResponsesContent::Text(content) => Ok(vec![text(&content)]),
        ResponsesContent::Parts(parts) => parts.iter().try_fold(Vec::new(), |mut blocks, part| {
            match part {
                ResponsesPart::OutputText {
                    text: content,
                    extra,
                } => {
                    rec.unknown(extra, OUTPUT_TEXT_ARTIFACTS)?;
                    blocks.push(text(content));
                }
                ResponsesPart::Refusal { refusal, extra } => {
                    rec.unknown(extra, &[])?;
                    rec.lossy("refusal");
                    blocks.push(text(refusal));
                }
                other => rec.unsupported(&part_field(other))?,
            }
            Ok(blocks)
        }),
    }
}

fn user_blocks(
    parts: &[ResponsesPart],
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<messages::ContentBlock>, BridgeError> {
    let mut blocks = Vec::new();
    for part in parts {
        match part {
            ResponsesPart::InputText { text, extra } => {
                rec.unknown(extra, &[])?;
                blocks.push(messages::ContentBlock::Text(text_block(text.clone(), None)));
            }
            ResponsesPart::InputImage {
                image_url,
                file_id,
                detail,
                extra,
            } => {
                rec.unknown(extra, &[])?;
                if detail.as_deref().is_some_and(|detail| detail != "auto") {
                    rec.lossy("input_image.detail");
                }
                let source = match (image_url, file_id) {
                    (Some(url), None) => image_source(url, "input_image", cx, rec)?,
                    (None, Some(file_id)) => Some(ContentSource::File {
                        file_id: file_id.clone(),
                        extra: Extra::new(),
                    }),
                    _ => return Err(malformed("input_image")),
                };
                blocks.extend(source.map(|source| {
                    messages::ContentBlock::Image(messages::ImageBlock {
                        source,
                        cache_control: None,
                        extra: Extra::new(),
                    })
                }));
            }
            ResponsesPart::InputFile {
                file_id,
                file_data,
                file_url,
                filename,
                extra,
            } => {
                rec.unknown(extra, &[])?;
                if !cx.target_model_caps.file_input {
                    rec.unsupported("input_file")?;
                    continue;
                }
                let source = file_source(
                    file_id.as_deref(),
                    file_data.as_deref(),
                    file_url.as_deref(),
                )?;
                rec.mapped("input_file");
                blocks.push(messages::ContentBlock::Document(messages::DocumentBlock {
                    source,
                    title: filename.clone(),
                    context: None,
                    citations: None,
                    cache_control: None,
                    extra: Extra::new(),
                }));
            }
            other => rec.unsupported(&part_field(other))?,
        }
    }
    Ok(blocks)
}

fn file_source(
    file_id: Option<&str>,
    file_data: Option<&str>,
    file_url: Option<&str>,
) -> Result<ContentSource, BridgeError> {
    match (file_id, file_data, file_url) {
        (Some(file_id), None, None) => Ok(ContentSource::File {
            file_id: file_id.to_owned(),
            extra: Extra::new(),
        }),
        (None, Some(data), None) => {
            let (media_type, data) =
                data_url(data).ok_or_else(|| malformed("input_file.file_data"))?;
            Ok(ContentSource::Base64 {
                media_type: media_type.to_owned(),
                data: data.to_owned(),
                extra: Extra::new(),
            })
        }
        (None, None, Some(url)) => Ok(ContentSource::Url {
            url: url.to_owned(),
            extra: Extra::new(),
        }),
        _ => Err(malformed("input_file")),
    }
}

fn tools(
    source: Option<&[responses::Tool]>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Vec<messages::Tool>, BridgeError> {
    let mut tools = Vec::new();
    for tool in source.unwrap_or_default() {
        match tool.kind.as_str() {
            "function" => {
                let name = tool
                    .name
                    .as_deref()
                    .ok_or_else(|| malformed("tools.name"))?;
                tools.push(custom_tool(
                    name,
                    tool.description.clone(),
                    tool.parameters.as_deref(),
                    tool.strict,
                    &tool.extra,
                    cx,
                    rec,
                )?);
            }
            "web_search" | "web_search_preview" if cx.target_model_caps.web_search => {
                rec.unknown(&tool.extra, &[])?;
                rec.mapped("tools.web_search");
                tools.push(messages::Tool {
                    kind: Some(WEB_SEARCH_TOOL.to_owned()),
                    name: Some("web_search".to_owned()),
                    description: None,
                    input_schema: None,
                    cache_control: None,
                    extra: Extra::new(),
                });
            }
            kind => rec.unsupported(&format!("tools.{kind}"))?,
        }
    }
    Ok(tools)
}

fn tool_choice(
    source: Option<&serde_json::Value>,
    rec: &mut Recorder,
) -> Result<Choice, BridgeError> {
    Ok(match read_tool_choice(source, rec)? {
        None => Choice::Unset,
        Some(ToolChoiceIn::Mode(mode)) => match mode.as_str() {
            "required" => {
                rec.mapped("tool_choice");
                Choice::of("any", None)
            }
            "none" => {
                rec.mapped("tool_choice");
                Choice::NoTools
            }
            _ => Choice::of("auto", None),
        },
        Some(ToolChoiceIn::Function(name)) => Choice::of("tool", Some(name)),
    })
}

fn text(
    source: Option<&serde_json::Value>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
    tools: &mut Vec<messages::Tool>,
    choice: &mut Choice,
) -> Result<Option<serde_json::Value>, BridgeError> {
    let Some(text) = read_text(source, rec)? else {
        return Ok(None);
    };
    if text.verbosity.is_some() {
        rec.lossy("text.verbosity");
    }
    let format = match &text.format {
        Some(format) => read_format(format, rec)?,
        None => None,
    };
    match format {
        None | Some(FormatIn::Text) => Ok(None),
        Some(FormatIn::JsonObject) => {
            rec.unsupported("text.format")?;
            Ok(None)
        }
        Some(FormatIn::JsonSchema(schema)) => {
            structured_output(schema, "text.format", cx, rec, tools, choice)
        }
    }
}
