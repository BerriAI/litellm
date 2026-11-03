//! B6: responses → messages (§7.5.3), a direct bridge rather than B5 followed by B1.

use litellm_protocol::{ContentSource, Extra, messages, responses};

use super::{
    BridgeCx, BridgeError, LossyReport, OUTPUT_TEXT_ARTIFACTS, Recorder, ResponsesContent,
    ResponsesPart,
    b1::{
        Choice, Sampling, ToolIds, Turn, Turns, custom_tool, image_source, metadata, provider_file,
        sendable_thinking, structured_output, system_raw, text_block, thinking, tool_input,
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
    let (system, turns) = conversation(src, cx, &mut rec)?;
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
    let requested = thinking(effort, "reasoning.effort", cx, &mut rec)?;
    let sampling = sendable_thinking(
        Sampling {
            thinking: requested,
            temperature: src.temperature,
            top_k: None,
            top_p: src.top_p,
        },
        "reasoning.effort",
        max_tokens,
        tool_choice.as_ref(),
        &turns,
        &mut rec,
    );
    let request = messages::Request {
        model: src.model.clone(),
        messages: turns.finish(cx, &mut rec)?,
        max_tokens,
        system,
        metadata: metadata(src.user.as_deref(), &mut rec),
        stop_sequences: None,
        stream: src.stream,
        temperature: sampling.temperature,
        top_k: None,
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
    };
    Ok((request, rec.finish()))
}

/// `instructions` and the leading system/developer items become the `system` blocks.
fn conversation(
    src: &responses::Request,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<(Option<Box<serde_json::value::RawValue>>, Turns), BridgeError> {
    let mut system = Vec::new();
    if let Some(instructions) = &src.instructions {
        rec.mapped("instructions");
        system.push(text_block(instructions.clone(), None));
    }
    let ids = match &src.input {
        Some(responses::Input::Items(items)) => {
            ToolIds::new(items.iter().filter_map(|item| match item {
                responses::Item::FunctionCall(call) => Some(call.call_id.as_str()),
                responses::Item::FunctionCallOutput(output) => Some(output.call_id.as_str()),
                _ => None,
            }))?
        }
        _ => ToolIds::default(),
    };
    let mut turns = Turns::new(ids);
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
    Ok((system_raw(system)?, turns))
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
                    rec.unknown("content", extra, &[])?;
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
            turns.push_system(system_blocks(message, rec)?);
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
            rec.unknown("tool_calls", &call.extra, &[])?;
            turns.push_assistant_block(messages::ContentBlock::ToolUse(messages::ToolUseBlock {
                id: turns.tool_id(&call.call_id, rec),
                name: call.name.clone(),
                input: tool_input(&call.arguments)?,
                cache_control: None,
                extra: Extra::new(),
            }));
        }
        responses::Item::FunctionCallOutput(output) => {
            rec.unknown("input", &output.extra, &[])?;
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
                    tool_use_id: turns.tool_id(&output.call_id, rec),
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
                    rec.unknown("content", extra, OUTPUT_TEXT_ARTIFACTS)?;
                    blocks.push(text(content));
                }
                ResponsesPart::Refusal { refusal, extra } => {
                    rec.unknown("content", extra, &[])?;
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
                rec.unknown("content", extra, &[])?;
                blocks.push(messages::ContentBlock::Text(text_block(text.clone(), None)));
            }
            ResponsesPart::InputImage {
                image_url,
                file_id,
                detail,
                extra,
            } => {
                rec.unknown("content", extra, &[])?;
                if detail.as_deref().is_some_and(|detail| detail != "auto") {
                    rec.lossy("input_image.detail");
                }
                let source = match (image_url, file_id) {
                    (Some(url), None) => image_source(url, "input_image", cx, rec)?,
                    (None, Some(file_id)) => {
                        provider_file(file_id, "input_image.file_id", cx, rec)?
                    }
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
                rec.unknown("content", extra, &[])?;
                if !cx.target_model_caps.file_input {
                    rec.unsupported("input_file")?;
                    continue;
                }
                let source = match (file_id, file_data, file_url) {
                    (Some(file_id), None, None) => {
                        match provider_file(file_id, "input_file.file_id", cx, rec)? {
                            Some(source) => source,
                            None => continue,
                        }
                    }
                    (None, Some(data), None) => {
                        let (media_type, data) =
                            data_url(data).ok_or_else(|| malformed("input_file.file_data"))?;
                        ContentSource::Base64 {
                            media_type: media_type.to_owned(),
                            data: data.to_owned(),
                            extra: Extra::new(),
                        }
                    }
                    (None, None, Some(url)) => ContentSource::Url {
                        url: url.clone(),
                        extra: Extra::new(),
                    },
                    _ => return Err(malformed("input_file")),
                };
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
                rec.unknown("tools", &tool.extra, &[])?;
                rec.mapped("tools.web_search");
                tools.push(web_search_tool());
            }
            kind => rec.unsupported(&format!("tools.{kind}"))?,
        }
    }
    Ok(tools)
}

/// Anthropic's web search server tool.
pub(super) fn web_search_tool() -> messages::Tool {
    messages::Tool {
        kind: Some(WEB_SEARCH_TOOL.to_owned()),
        name: Some("web_search".to_owned()),
        description: None,
        input_schema: None,
        cache_control: None,
        extra: Extra::new(),
    }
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
