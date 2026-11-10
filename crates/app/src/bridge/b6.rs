//! B6: responses → messages (§7.5.3), a direct bridge rather than B5 followed by B1.

use std::collections::BTreeMap;

use futures_util::Stream;
use litellm_protocol::{ContentSource, Extra, Nullable, messages, responses};
use serde_json::{Value, json};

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
    b7::{
        Ev, Finish, MessagesReader, Out, Reply, ReplyCx, ResponseError, StreamFault, Streamed,
        Tier, Tokens, Writer, carry_tier, drive, only_choice, reply_from_messages, respond,
        responses_usage,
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

fn resp_id(id: &str) -> String {
    match id.starts_with("resp_") {
        true => id.to_owned(),
        false => format!("resp_{id}"),
    }
}

/// Whether the response is `completed`, or `incomplete` with the reason Responses names.
fn status_of(finish: Finish) -> (responses::Status, Option<&'static str>) {
    match finish {
        Finish::Length => (responses::Status::Incomplete, Some("max_output_tokens")),
        Finish::ContentFilter => (responses::Status::Incomplete, Some("content_filter")),
        Finish::Stop | Finish::ToolCalls | Finish::Other => (responses::Status::Completed, None),
    }
}

/// Items of a finished response, with ids derived from the response id and the call id.
pub(super) fn output_items(
    id: &str,
    parts: Vec<Out>,
    rec: &mut Recorder,
) -> Result<Vec<responses::Item>, BridgeError> {
    let mut items = Vec::new();
    let mut content: Vec<Value> = Vec::new();
    let flush =
        |items: &mut Vec<responses::Item>, content: &mut Vec<Value>| -> Result<(), BridgeError> {
            if content.is_empty() {
                return Ok(());
            }
            let raw = to_raw(&std::mem::take(content), "output.content")?;
            items.push(responses::Item::Message(responses::Message {
                kind: Some("message".to_owned()),
                role: "assistant".to_owned(),
                id: Some(format!("msg_{id}_{}", items.len())),
                status: Some("completed".to_owned()),
                phase: None,
                content: Some(raw),
                extra: Extra::new(),
            }));
            Ok(())
        };
    for part in parts {
        match part {
            Out::Text(text) => {
                content.push(json!({"type": "output_text", "text": text, "annotations": []}));
            }
            Out::Refusal(refusal) => content.push(json!({"type": "refusal", "refusal": refusal})),
            Out::Sealed(state) => rec.lossy(state.lost()),
            Out::Thought(text) => {
                flush(&mut items, &mut content)?;
                let summary: Vec<Value> = (!text.is_empty())
                    .then(|| json!({"type": "summary_text", "text": text}))
                    .into_iter()
                    .collect();
                items.push(responses::Item::Reasoning(responses::Reasoning {
                    id: Some(format!("rs_{id}_{}", items.len())),
                    status: Some("completed".to_owned()),
                    summary: Some(to_raw(&summary, "reasoning.summary")?),
                    content: None,
                    encrypted_content: None,
                    extra: Extra::new(),
                }));
            }
            Out::Call {
                id: call_id,
                name,
                arguments,
            } => {
                flush(&mut items, &mut content)?;
                items.push(responses::Item::FunctionCall(responses::FunctionCall {
                    id: Some(format!("fc_{call_id}")),
                    call_id,
                    name,
                    arguments,
                    status: Some("completed".to_owned()),
                    extra: Extra::new(),
                }));
            }
        }
    }
    flush(&mut items, &mut content)?;
    Ok(items)
}

pub(super) fn responses_response(
    reply: Reply,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<responses::Response, ResponseError> {
    let usage = reply
        .usage
        .as_ref()
        .map(|tokens| responses_usage(tokens, rec));
    let tier = reply
        .usage
        .as_ref()
        .and_then(|tokens| carry_tier(tokens, Tier::openai_name, rec));
    let choice = only_choice(reply.choices, rec)?;
    let (status, incomplete) = status_of(choice.finish);
    Ok(responses::Response {
        id: resp_id(&reply.id),
        model: reply.model,
        output: output_items(&reply.id, choice.parts, rec)?,
        object: Some("response".to_owned()),
        created_at: Some(cx.created.into()),
        status: Some(status),
        usage: usage.map_or(Nullable::Null, Nullable::Value),
        error: Nullable::Null,
        incomplete_details: match incomplete {
            Some(reason) => Nullable::Value(json!({"reason": reason})),
            None => Nullable::Null,
        },
        extra: tier
            .map(|name| Extra::from([("service_tier".to_owned(), json!(name))]))
            .unwrap_or_default(),
    })
}

pub fn response(
    dst: messages::Response,
    cx: &ReplyCx<'_>,
) -> Result<(responses::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_messages, responses_response)
}

enum MsgPart {
    Text(String),
    Refusal(String),
}

enum Item {
    Message {
        id: String,
        parts: Vec<MsgPart>,
    },
    Reasoning {
        id: String,
        text: String,
    },
    Call {
        id: String,
        call_id: String,
        name: String,
        arguments: String,
    },
}

impl Item {
    fn json(&self, status: &str) -> Value {
        match self {
            Item::Message { id, parts } => {
                let content: Vec<Value> = parts.iter().map(MsgPart::json).collect();
                json!({"id": id, "type": "message", "status": status, "role": "assistant", "content": content})
            }
            Item::Reasoning { id, text } => {
                let summary: Vec<Value> = (!text.is_empty())
                    .then(|| json!({"type": "summary_text", "text": text}))
                    .into_iter()
                    .collect();
                json!({"id": id, "type": "reasoning", "status": status, "summary": summary})
            }
            Item::Call {
                id,
                call_id,
                name,
                arguments,
            } => json!({
                "id": id, "type": "function_call", "status": status,
                "call_id": call_id, "name": name, "arguments": arguments,
            }),
        }
    }

    fn id(&self) -> &str {
        match self {
            Item::Message { id, .. } | Item::Reasoning { id, .. } | Item::Call { id, .. } => id,
        }
    }
}

impl MsgPart {
    fn json(&self) -> Value {
        match self {
            MsgPart::Text(text) => json!({"type": "output_text", "text": text, "annotations": []}),
            MsgPart::Refusal(refusal) => json!({"type": "refusal", "refusal": refusal}),
        }
    }
}

/// Renders a messages stream as Responses events. Items open and close in output order, and
/// every event carries the next `sequence_number`.
pub(super) struct ResponsesWriter {
    created: u64,
    sequence: u64,
    id: String,
    model: String,
    items: Vec<Item>,
    open: bool,
    part_open: bool,
    calls: BTreeMap<u32, usize>,
    finish: Finish,
    usage: Option<Tokens>,
}

impl ResponsesWriter {
    pub(super) fn new(created: u64) -> ResponsesWriter {
        ResponsesWriter {
            created,
            sequence: 0,
            id: String::new(),
            model: String::new(),
            items: Vec::new(),
            open: false,
            part_open: false,
            calls: BTreeMap::new(),
            finish: Finish::Stop,
            usage: None,
        }
    }

    fn emit(&mut self, kind: &str, body: Value, out: &mut Vec<responses::StreamEvent>) {
        let mut data: Extra = match body {
            Value::Object(map) => map.into_iter().collect(),
            _ => Extra::new(),
        };
        data.insert("sequence_number".to_owned(), self.sequence.into());
        self.sequence += 1;
        out.push(responses::StreamEvent {
            kind: kind.to_owned(),
            data,
        });
    }

    fn envelope(&self, status: &str) -> Value {
        json!({
            "id": resp_id(&self.id), "object": "response", "created_at": self.created,
            "status": status, "model": self.model, "output": [],
        })
    }

    fn index(&self) -> usize {
        self.items.len().saturating_sub(1)
    }

    fn close_part(&mut self, out: &mut Vec<responses::StreamEvent>) {
        if !self.part_open {
            return;
        }
        self.part_open = false;
        let output_index = self.index();
        let Some(Item::Message { id, parts }) = self.items.last() else {
            return;
        };
        let (id, content_index) = (id.clone(), parts.len().saturating_sub(1));
        let (kind, body) = match parts.last() {
            Some(MsgPart::Text(text)) => (
                "response.output_text.done",
                json!({"text": text, "logprobs": []}),
            ),
            Some(MsgPart::Refusal(refusal)) => {
                ("response.refusal.done", json!({"refusal": refusal}))
            }
            None => return,
        };
        let part = parts.last().map(MsgPart::json).unwrap_or(Value::Null);
        let mut done =
            json!({"item_id": id, "output_index": output_index, "content_index": content_index});
        merge(&mut done, body);
        self.emit(kind, done, out);
        let part_done = json!({"item_id": id, "output_index": output_index, "content_index": content_index, "part": part});
        self.emit("response.content_part.done", part_done, out);
    }

    fn close_item(&mut self, out: &mut Vec<responses::StreamEvent>) {
        if !self.open {
            return;
        }
        self.close_part(out);
        self.open = false;
        let output_index = self.index();
        let Some(item) = self.items.last() else {
            return;
        };
        let (kind, extra) = match item {
            Item::Reasoning { id, text } => (
                Some("response.reasoning_summary_text.done"),
                Some(
                    json!({"item_id": id, "output_index": output_index, "summary_index": 0, "text": text}),
                ),
            ),
            Item::Call { id, arguments, .. } => (
                Some("response.function_call_arguments.done"),
                Some(json!({"item_id": id, "output_index": output_index, "arguments": arguments})),
            ),
            Item::Message { .. } => (None, None),
        };
        let done = json!({"output_index": output_index, "item": item.json("completed")});
        if let (Some(kind), Some(body)) = (kind, extra) {
            self.emit(kind, body, out);
        }
        self.emit("response.output_item.done", done, out);
    }

    fn open_item(&mut self, item: Item, out: &mut Vec<responses::StreamEvent>) {
        self.close_item(out);
        let added = json!({"output_index": self.items.len(), "item": item.json("in_progress")});
        self.items.push(item);
        self.open = true;
        self.emit("response.output_item.added", added, out);
    }

    fn message_text(&mut self, text: String, refusal: bool, out: &mut Vec<responses::StreamEvent>) {
        if !matches!(
            (self.open, self.items.last()),
            (true, Some(Item::Message { .. }))
        ) {
            let id = format!("msg_{}_{}", self.id, self.items.len());
            self.open_item(
                Item::Message {
                    id,
                    parts: Vec::new(),
                },
                out,
            );
        }
        let output_index = self.index();
        let same = match self.items.last() {
            Some(Item::Message { parts, .. }) => matches!(
                (parts.last(), refusal),
                (Some(MsgPart::Text(_)), false) | (Some(MsgPart::Refusal(_)), true)
            ),
            _ => false,
        };
        if !(same && self.part_open) {
            self.close_part(out);
            if let Some(Item::Message { parts, .. }) = self.items.last_mut() {
                parts.push(if refusal {
                    MsgPart::Refusal(String::new())
                } else {
                    MsgPart::Text(String::new())
                });
            }
            self.part_open = true;
            let (id, content_index, part) = match self.items.last() {
                Some(Item::Message { id, parts }) => (
                    id.clone(),
                    parts.len().saturating_sub(1),
                    parts.last().map(MsgPart::json).unwrap_or(Value::Null),
                ),
                _ => return,
            };
            let added = json!({"item_id": id, "output_index": output_index, "content_index": content_index, "part": part});
            self.emit("response.content_part.added", added, out);
        }
        let Some(Item::Message { id, parts }) = self.items.last_mut() else {
            return;
        };
        let content_index = parts.len().saturating_sub(1);
        if let Some(MsgPart::Text(buffer) | MsgPart::Refusal(buffer)) = parts.last_mut() {
            buffer.push_str(&text);
        }
        let id = id.clone();
        let (kind, mut body) = if refusal {
            ("response.refusal.delta", json!({}))
        } else {
            ("response.output_text.delta", json!({"logprobs": []}))
        };
        merge(
            &mut body,
            json!({"item_id": id, "output_index": output_index, "content_index": content_index, "delta": text}),
        );
        self.emit(kind, body, out);
    }

    fn thought(&mut self, text: String, out: &mut Vec<responses::StreamEvent>) {
        let reasoning = matches!(
            (self.open, self.items.last()),
            (true, Some(Item::Reasoning { .. }))
        );
        if !reasoning {
            let id = format!("rs_{}_{}", self.id, self.items.len());
            self.open_item(
                Item::Reasoning {
                    id,
                    text: String::new(),
                },
                out,
            );
            let (id, output_index) = (
                self.items
                    .last()
                    .map(|i| i.id().to_owned())
                    .unwrap_or_default(),
                self.index(),
            );
            let part = json!({"item_id": id, "output_index": output_index, "summary_index": 0, "part": {"type": "summary_text", "text": ""}});
            self.emit("response.reasoning_summary_part.added", part, out);
        }
        let output_index = self.index();
        let Some(Item::Reasoning { id, text: buffer }) = self.items.last_mut() else {
            return;
        };
        buffer.push_str(&text);
        let id = id.clone();
        let delta =
            json!({"item_id": id, "output_index": output_index, "summary_index": 0, "delta": text});
        self.emit("response.reasoning_summary_text.delta", delta, out);
    }

    fn tool_args(
        &mut self,
        slot: u32,
        json: String,
        out: &mut Vec<responses::StreamEvent>,
    ) -> Result<(), StreamFault> {
        let output_index = self.index();
        let current = self.open && self.calls.get(&slot) == Some(&output_index);
        let Some(Item::Call { id, arguments, .. }) = self.items.last_mut().filter(|_| current)
        else {
            return Err(StreamFault::Malformed);
        };
        arguments.push_str(&json);
        let id = id.clone();
        let delta = json!({"item_id": id, "output_index": output_index, "delta": json});
        self.emit("response.function_call_arguments.delta", delta, out);
        Ok(())
    }

    fn terminal(&mut self, out: &mut Vec<responses::StreamEvent>, rec: &mut Recorder) {
        self.close_item(out);
        let (status, incomplete) = status_of(self.finish);
        let mut response = self.envelope(status.as_str());
        let output: Vec<Value> = self
            .items
            .iter()
            .map(|item| item.json("completed"))
            .collect();
        merge(&mut response, json!({"output": output}));
        if let Some(tokens) = self.usage.take() {
            let usage = responses_usage(&tokens, rec);
            merge(&mut response, json!({"usage": usage}));
            if let Some(name) = carry_tier(&tokens, Tier::openai_name, rec) {
                merge(&mut response, json!({"service_tier": name}));
            }
        }
        let kind = match incomplete {
            Some(reason) => {
                merge(
                    &mut response,
                    json!({"incomplete_details": {"reason": reason}}),
                );
                "response.incomplete"
            }
            None => "response.completed",
        };
        self.emit(kind, json!({"response": response}), out);
    }
}

/// Adds the keys of `extra` to the object `base`.
fn merge(base: &mut Value, extra: Value) {
    if let (Value::Object(base), Value::Object(extra)) = (base, extra) {
        base.extend(extra);
    }
}

impl Writer for ResponsesWriter {
    type Event = responses::StreamEvent;

    fn push(
        &mut self,
        ev: Ev,
        rec: &mut Recorder,
    ) -> Result<Vec<responses::StreamEvent>, StreamFault> {
        let mut out = Vec::new();
        match ev {
            Ev::Start { id, model } => {
                self.id = id;
                self.model = model;
                let created = json!({"response": self.envelope("in_progress")});
                self.emit("response.created", created, &mut out);
                let progress = json!({"response": self.envelope("in_progress")});
                self.emit("response.in_progress", progress, &mut out);
            }
            Ev::Text { text, .. } => self.message_text(text, false, &mut out),
            Ev::Refusal { text, .. } => self.message_text(text, true, &mut out),
            Ev::Thought { text, .. } => self.thought(text, &mut out),
            Ev::Sealed { state, .. } => rec.lossy(state.lost()),
            Ev::ToolStart { slot, id, name, .. } => {
                let item = Item::Call {
                    id: format!("fc_{id}"),
                    call_id: id,
                    name,
                    arguments: String::new(),
                };
                self.open_item(item, &mut out);
                self.calls.insert(slot, self.index());
            }
            Ev::ToolArgs { slot, json, .. } => self.tool_args(slot, json, &mut out)?,
            Ev::Finish { finish, .. } => self.finish = finish,
            Ev::Usage(tokens) => self.usage = Some(tokens),
            Ev::End => self.terminal(&mut out, rec),
        }
        Ok(out)
    }
}

pub fn stream<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<responses::StreamEvent>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<messages::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        MessagesReader::new(cx.ids),
        ResponsesWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}
