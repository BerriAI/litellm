//! B1: chat → messages (§7.5.3). Also the messages-target pieces B6 shares: system turns,
//! structured output, thinking, image sources and the output cap.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use futures_util::Stream;
use litellm_protocol::{ContentSource, Extra, Nullable, chat, messages};
use serde_json::value::RawValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    BridgeCx, BridgeError, EffortRequest, LossyReport, Recorder, SchemaFormat,
    b7::{
        Ev, Finish, MessagesReader, Named, Out, Reader, Reply, ReplyChoice, ReplyCx, ResponseError,
        Sealed, StreamFault, Streamed, Tier, Writer, carry_tier, chat_usage, drive,
        reply_from_messages, respond,
    },
    data_url, effort_request, from_value, is_http_url, malformed, required_output_cap, to_raw,
    type_name,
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
    rec.unknown("", &src.extra, &[])?;
    unsupported_params(src, &mut rec)?;
    let (system, turns) = conversation(&src.messages, cx, &mut rec)?;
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
    let requested = thinking(
        src.reasoning_effort.as_deref(),
        "reasoning_effort",
        cx,
        &mut rec,
    )?;
    let sampling = sendable_thinking(
        Sampling {
            thinking: requested,
            temperature: src.temperature,
            top_k: None,
            top_p: src.top_p,
        },
        "reasoning_effort",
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
        stop_sequences: stop_sequences(src.stop.as_ref(), &mut rec),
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
        rec.unknown("stream_options", &options.extra, &[])?;
        rec.mapped("stream_options");
    }
    Ok(())
}

/// The leading system run becomes the `system` blocks; later system turns stay in place.
fn conversation(
    source: &[chat::Message],
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<(Option<Box<RawValue>>, Turns), BridgeError> {
    let leading = source.iter().take_while(|m| is_system(m)).count();
    let mut system = Vec::new();
    for message in source.iter().take(leading) {
        system.extend(system_blocks(message, rec)?);
        rec.mapped("messages.system");
    }
    let calls = source
        .iter()
        .flat_map(|message| message.tool_calls.iter().flatten())
        .map(|call| call.id.as_str());
    let answers = source
        .iter()
        .filter_map(|message| message.tool_call_id.as_deref());
    let mut turns = Turns::new(ToolIds::new(calls.chain(answers))?);
    for message in source.iter().skip(leading) {
        turn(message, cx, rec, &mut turns)?;
    }
    Ok((system_raw(system)?, turns))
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
            turns.push_system(system_blocks(message, rec)?);
        }
        "user" => {
            rec.unknown("messages", &message.extra, &[])?;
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
            rec.unknown("messages", &message.extra, &["prefix"])?;
            if message.extra.contains_key("prefix") {
                rec.mapped("prefix");
            }
            let blocks = assistant_blocks(message, cx, rec, turns)?;
            if !blocks.is_empty() {
                turns.push(Turn::new("assistant", messages::Content::Blocks(blocks)));
            }
        }
        "tool" => {
            rec.unknown("messages", &message.extra, &[])?;
            rec.mapped("messages.tool");
            let result = tool_result(message, cx, rec, turns)?;
            turns.push_tool_result(result);
        }
        _ => rec.unsupported("messages.role")?,
    }
    Ok(())
}

/// A turn, or a mid-conversation system message that `Turns::finish` places (E-T12-1 ①).
enum Slot {
    Turn(Turn),
    System(Vec<messages::TextBlock>),
}

pub(super) struct Turns(Vec<Slot>, ToolIds);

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
    pub(super) fn new(ids: ToolIds) -> Turns {
        Turns(Vec::new(), ids)
    }

    pub(super) fn tool_id(&self, id: &str, rec: &mut Recorder) -> String {
        self.1.get(id, rec)
    }

    pub(super) fn push(&mut self, turn: Turn) {
        self.0.push(Slot::Turn(turn));
    }

    pub(super) fn push_system(&mut self, blocks: Vec<messages::TextBlock>) {
        if !blocks.is_empty() {
            self.0.push(Slot::System(blocks));
        }
    }

    /// Appends to the assistant turn just before, so one assistant turn carries its text and
    /// every tool call that followed it.
    pub(super) fn push_assistant_block(&mut self, block: messages::ContentBlock) {
        if let Some(Slot::Turn(Turn {
            role: "assistant",
            content: messages::Content::Blocks(blocks),
            ..
        })) = self.0.last_mut()
        {
            blocks.push(block);
            return;
        }
        self.push(Turn::new(
            "assistant",
            messages::Content::Blocks(vec![block]),
        ));
    }

    /// Consecutive tool results answer one assistant turn, so they share one user turn.
    pub(super) fn push_tool_result(&mut self, block: messages::ContentBlock) {
        if let Some(Slot::Turn(Turn {
            content: messages::Content::Blocks(blocks),
            tool_results: true,
            ..
        })) = self.0.last_mut()
        {
            blocks.push(block);
            return;
        }
        self.0.push(Slot::Turn(Turn {
            role: "user",
            content: messages::Content::Blocks(vec![block]),
            tool_results: true,
        }));
    }

    /// With thinking on, Anthropic expects the last assistant turn that calls a tool to open
    /// with thinking; when no assistant turn carries any, thinking has to go instead.
    fn tool_use_without_thinking(&self) -> bool {
        let assistant = || {
            self.0.iter().filter_map(|slot| match slot {
                Slot::Turn(Turn {
                    role: "assistant",
                    content: messages::Content::Blocks(blocks),
                    ..
                }) => Some(blocks),
                _ => None,
            })
        };
        let thinking = assistant().flatten().any(|block| {
            matches!(
                block,
                messages::ContentBlock::Thinking(_) | messages::ContentBlock::RedactedThinking(_)
            )
        });
        let tool_use = assistant()
            .flatten()
            .any(|block| matches!(block, messages::ContentBlock::ToolUse(_)));
        tool_use && !thinking
    }

    pub(super) fn finish(
        self,
        cx: &BridgeCx<'_>,
        rec: &mut Recorder,
    ) -> Result<Vec<messages::Message>, BridgeError> {
        let turns = match cx.target_model_caps.mid_conversation_system {
            true => placed_system(self.0, rec),
            false => system_as_user(self.0, rec),
        };
        if turns.is_empty() {
            return Err(malformed("messages"));
        }
        turns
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

/// A system message the model does not accept inside the conversation, as marked user text.
fn marked_user(texts: Vec<messages::TextBlock>, rec: &mut Recorder) -> Turn {
    rec.lossy("messages.system");
    let note = text_block(MID_CONVERSATION_SYSTEM_NOTE.to_owned(), None);
    Turn::new(
        "user",
        messages::Content::Blocks(
            std::iter::once(note)
                .chain(texts)
                .map(messages::ContentBlock::Text)
                .collect(),
        ),
    )
}

/// Each system message becomes marked user text in place, except that a run just before tool
/// results moves after them: `tool_result` must directly answer the `tool_use` turn.
fn system_as_user(slots: Vec<Slot>, rec: &mut Recorder) -> Vec<Turn> {
    let mut out = Vec::new();
    let mut held = Vec::new();
    for slot in slots {
        match slot {
            Slot::System(texts) => held.push(texts),
            Slot::Turn(turn) if turn.tool_results => {
                out.push(turn);
                out.extend(held.drain(..).map(|texts| marked_user(texts, rec)));
            }
            Slot::Turn(turn) => {
                out.extend(held.drain(..).map(|texts| marked_user(texts, rec)));
                out.push(turn);
            }
        }
    }
    out.extend(held.into_iter().map(|texts| marked_user(texts, rec)));
    out
}

/// Where a turn sits: user-type or assistant, and its run of same-type turns.
#[derive(Debug, Clone, Copy)]
struct Side {
    user: bool,
    block: usize,
}

/// The reference placement for models that accept system turns in `messages`: a system turn
/// must follow a user turn and precede an assistant turn or the end, never next to another
/// system turn. A run after a user turn joins that user run; a run after an assistant turn
/// moves behind the user run that follows; otherwise it becomes marked user text in place.
/// Runs on the same user run merge into one system turn after it.
fn placed_system(slots: Vec<Slot>, rec: &mut Recorder) -> Vec<Turn> {
    let mut block = 0;
    let mut last_user: Option<bool> = None;
    let sides: Vec<Option<Side>> = slots
        .iter()
        .map(|slot| match slot {
            Slot::System(_) => None,
            Slot::Turn(turn) => {
                let user = turn.role == "user";
                if last_user.is_some_and(|last| last != user) {
                    block += 1;
                }
                last_user = Some(user);
                Some(Side { user, block })
            }
        })
        .collect();
    let nearest = |last: &mut Option<Side>, side: &Option<Side>| {
        let seen = *last;
        if side.is_some() {
            *last = *side;
        }
        Some(seen)
    };
    let before: Vec<Option<Side>> = sides.iter().scan(None, nearest).collect();
    let mut after: Vec<Option<Side>> = sides.iter().rev().scan(None, nearest).collect();
    after.reverse();
    let anchors = before
        .into_iter()
        .zip(after)
        .map(|(before, after)| match (before, after) {
            (Some(Side { user: true, block }), _) | (_, Some(Side { user: true, block })) => {
                Some(block)
            }
            _ => None,
        });
    let mut out = Vec::new();
    let mut held: BTreeMap<usize, Vec<messages::TextBlock>> = BTreeMap::new();
    let mut current = None;
    for ((slot, side), anchor) in slots.into_iter().zip(sides).zip(anchors) {
        match slot {
            Slot::System(texts) => match anchor {
                Some(block) => held.entry(block).or_default().extend(texts),
                None => out.push(marked_user(texts, rec)),
            },
            Slot::Turn(turn) => {
                let block = side.map(|side| side.block);
                if current != block {
                    flush_system(&mut held, current, &mut out, rec);
                    current = block;
                }
                out.push(turn);
            }
        }
    }
    flush_system(&mut held, current, &mut out, rec);
    out
}

fn flush_system(
    held: &mut BTreeMap<usize, Vec<messages::TextBlock>>,
    block: Option<usize>,
    out: &mut Vec<Turn>,
    rec: &mut Recorder,
) {
    let Some(texts) = block.and_then(|block| held.remove(&block)) else {
        return;
    };
    rec.mapped("messages.system");
    out.push(Turn::new(
        "system",
        messages::Content::Blocks(
            texts
                .into_iter()
                .map(messages::ContentBlock::Text)
                .collect(),
        ),
    ));
}

fn system_blocks(
    message: &chat::Message,
    rec: &mut Recorder,
) -> Result<Vec<messages::TextBlock>, BridgeError> {
    rec.unknown("messages", &message.extra, &[])?;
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
                        rec.unknown("content", extra, &[])?;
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

fn valid_tool_id(id: &str) -> bool {
    !id.is_empty() && id.chars().all(tool_id_char)
}

fn tool_id_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// Tool ids as Anthropic accepts them (`^[a-zA-Z0-9_-]+$`), one-to-one within one request
/// (E-T12-1 ③). Valid ids are kept and reserved first; an invalid id becomes its cleaned text
/// plus a short sha256 suffix, the full digest when that is taken, and the request is refused
/// when even that is taken. Every `tool_use` and `tool_result` reads the same map.
#[derive(Debug, Default)]
pub(super) struct ToolIds(HashMap<String, String>);

impl ToolIds {
    pub(super) fn new<'a>(ids: impl IntoIterator<Item = &'a str>) -> Result<ToolIds, BridgeError> {
        let ids: BTreeSet<&str> = ids.into_iter().collect();
        let mut used: HashSet<String> = ids
            .iter()
            .filter(|id| valid_tool_id(id))
            .map(|id| (*id).to_owned())
            .collect();
        let mut map = HashMap::new();
        for id in ids.into_iter().filter(|id| !valid_tool_id(id)) {
            let cleaned: String = id
                .chars()
                .map(|c| if tool_id_char(c) { c } else { '_' })
                .collect();
            let digest = hex::encode(Sha256::digest(id.as_bytes()));
            let short: String = digest.chars().take(8).collect();
            let rewritten = [format!("{cleaned}_{short}"), format!("{cleaned}_{digest}")]
                .into_iter()
                .find(|candidate| !used.contains(candidate))
                .ok_or_else(|| malformed("tool_calls.id"))?;
            used.insert(rewritten.clone());
            map.insert(id.to_owned(), rewritten);
        }
        Ok(ToolIds(map))
    }

    fn get(&self, id: &str, rec: &mut Recorder) -> String {
        match self.0.get(id) {
            Some(rewritten) => {
                rec.mapped("tool_calls.id");
                rewritten.clone()
            }
            None => id.to_owned(),
        }
    }
}

/// A provider file id only resolves at the provider family that issued it (E-T12-1 ⑤).
pub(super) fn provider_file(
    file_id: &str,
    field: &str,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<ContentSource>, BridgeError> {
    if !cx.same_provider_family {
        rec.unsupported(field)?;
        return Ok(None);
    }
    Ok(Some(ContentSource::File {
        file_id: file_id.to_owned(),
        extra: Extra::new(),
    }))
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
    rec.unknown("content", extra, &["cache_control"])?;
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
            rec.unknown("content", extra, &[])?;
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
                    rec.unknown("image_url", &params.extra, &[])?;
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
            rec.unknown("file", &file.extra, &[])?;
            let source = match (&file.file_data, &file.file_id) {
                (Some(data), _) => base64_source(data, "file.file_data")?,
                (None, Some(file_id)) => match provider_file(file_id, "file.file_id", cx, rec)? {
                    Some(source) => source,
                    None => return Ok(None),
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
    turns: &Turns,
) -> Result<Vec<messages::ContentBlock>, BridgeError> {
    let mut blocks = thinking_history(message, cx, rec)?;
    let content = message
        .parsed_content()
        .map_err(|_| malformed("messages.content"))?;
    let empty_text = matches!(&content, Some(chat::Content::Text(text)) if text.is_empty());
    match content {
        Some(chat::Content::Text(text)) if text.is_empty() => {}
        Some(chat::Content::Text(text)) => {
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
                        rec.unknown("content", extra, &[])?;
                        blocks.push(messages::ContentBlock::Text(text_block(
                            text.clone(),
                            cache_control_of(cache_control.as_ref())?,
                        )));
                    }
                    chat::ContentPart::Refusal { refusal, extra } => {
                        rec.unknown("content", extra, &[])?;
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
        None => {}
    }
    for call in message.tool_calls.iter().flatten() {
        if call.kind != "function" {
            rec.unsupported("tool_calls")?;
            continue;
        }
        rec.unknown("tool_calls", &call.extra, &[])?;
        rec.unknown("tool_calls.function", &call.function.extra, &[])?;
        blocks.push(messages::ContentBlock::ToolUse(messages::ToolUseBlock {
            id: turns.tool_id(&call.id, rec),
            name: call.function.name.clone(),
            input: tool_input(&call.function.arguments)?,
            cache_control: None,
            extra: Extra::new(),
        }));
    }
    if empty_text && blocks.is_empty() {
        rec.lossy("messages.content");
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
                rec.unknown("content", extra, &[])?;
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
                rec.unknown("content", extra, &[])?;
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
    turns: &Turns,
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
            tool_use_id: turns.tool_id(&tool_use_id, rec),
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
    rec.unknown("tools.function", extra, &[])?;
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
            rec.unknown("tool_choice", &named.extra, &[])?;
            rec.unknown("tool_choice.function", &named.function.extra, &[])?;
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
    rec.unknown("response_format", &format.extra, &[])?;
    match (format.kind.as_str(), &format.json_schema) {
        ("text", _) => Ok(None),
        ("json_schema", Some(schema)) => {
            rec.unknown("response_format.json_schema", &schema.extra, &[])?;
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

/// Anthropic's smallest thinking budget; `max_tokens` must stay above the budget.
pub(super) const MIN_THINKING_BUDGET: u64 = 1024;

/// Anthropic accepts `top_p` below this only while thinking is off.
const MIN_THINKING_TOP_P: f64 = 0.95;

/// Thinking with the sampling parameters Anthropic refuses beside it.
pub(super) struct Sampling {
    pub(super) thinking: Option<messages::ThinkingConfig>,
    pub(super) temperature: Option<f64>,
    pub(super) top_k: Option<Named<u64>>,
    pub(super) top_p: Option<f64>,
}

/// The requested thinking, removed (Lossy) where Anthropic would refuse the request: a forced
/// tool choice, tool calls in history without any thinking block, or no room under
/// `max_tokens`; otherwise a budget the target model's effort table chose is kept below
/// `max_tokens` (a budget the client stated was refused earlier unless already below it,
/// ruling 125). While thinking stays on,
/// `temperature` other than 1, `top_k` and a `top_p` outside [0.95, 1] are removed (Lossy) as
/// well (E-T12-1 ②④⑦, E-T13-1 ③, E-T13-2 ⑨).
pub(super) fn sendable_thinking(
    requested: Sampling,
    field: &str,
    max_tokens: u64,
    tool_choice: Option<&messages::ToolChoice>,
    turns: &Turns,
    rec: &mut Recorder,
) -> Sampling {
    let Sampling {
        thinking,
        temperature,
        top_k,
        top_p,
    } = requested;
    let Some(mut thinking) = thinking else {
        return Sampling {
            thinking: None,
            temperature,
            top_k,
            top_p,
        };
    };
    let forced = tool_choice.is_some_and(|choice| matches!(choice.kind.as_str(), "any" | "tool"));
    if forced || turns.tool_use_without_thinking() || max_tokens <= MIN_THINKING_BUDGET {
        rec.lossy(field);
        return Sampling {
            thinking: None,
            temperature,
            top_k,
            top_p,
        };
    }
    thinking.budget_tokens = thinking
        .budget_tokens
        .map(|budget| budget.min(max_tokens - 1));
    let temperature = match temperature {
        Some(value) if (value - 1.0).abs() > f64::EPSILON => {
            rec.lossy("temperature");
            None
        }
        other => other,
    };
    if let Some(dropped) = &top_k {
        rec.lossy(dropped.field);
    }
    let top_p = match top_p {
        Some(value) if !(MIN_THINKING_TOP_P..=1.0).contains(&value) => {
            rec.lossy("top_p");
            None
        }
        other => other,
    };
    Sampling {
        thinking: Some(thinking),
        temperature,
        top_k: None,
        top_p,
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
    Some(capped_stop(sequences, "stop", rec))
}

/// Stop sequences as Anthropic accepts them: the first four, Lossy past that.
pub(super) fn capped_stop(sequences: Vec<String>, field: &str, rec: &mut Recorder) -> Vec<String> {
    if sequences.len() > MAX_STOP_SEQUENCES {
        rec.lossy(field);
        return sequences.into_iter().take(MAX_STOP_SEQUENCES).collect();
    }
    rec.mapped(field);
    sequences
}

/// Whether the request carried a JSON-schema answer on the forced tool (E-T12-1, §7.5.3 B1),
/// so the response direction turns the tool call back into `content`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JsonAnswer(bool);

impl JsonAnswer {
    pub fn of(src: &chat::Request, sent: &messages::Request) -> JsonAnswer {
        let asked = src
            .response_format
            .as_ref()
            .is_some_and(|format| format.kind == "json_schema");
        let forced = sent.tool_choice.as_ref().is_some_and(|choice| {
            choice.kind == "tool" && choice.name.as_deref() == Some(RESPONSE_FORMAT_TOOL)
        });
        JsonAnswer(asked && forced)
    }
}

fn json_answer(reply: Reply, rec: &mut Recorder) -> Reply {
    let choices = reply
        .choices
        .into_iter()
        .map(|choice| {
            let hit = choice
                .parts
                .iter()
                .any(|part| matches!(part, Out::Call { name, .. } if name == RESPONSE_FORMAT_TOOL));
            if !hit {
                return choice;
            }
            rec.lossy("response_format");
            ReplyChoice {
                index: choice.index,
                parts: choice
                    .parts
                    .into_iter()
                    .map(|part| match part {
                        Out::Call {
                            name, arguments, ..
                        } if name == RESPONSE_FORMAT_TOOL => Out::Text(arguments),
                        other => other,
                    })
                    .collect(),
                finish: match choice.finish {
                    Finish::ToolCalls => Finish::Stop,
                    other => other,
                },
            }
        })
        .collect();
    Reply { choices, ..reply }
}

pub(super) fn finish_reason(finish: Finish) -> &'static str {
    match finish {
        Finish::Stop | Finish::Other => "stop",
        Finish::Length => "length",
        Finish::ToolCalls => "tool_calls",
        Finish::ContentFilter => "content_filter",
    }
}

/// A reasoning item that holds opaque state, in the shape the request direction replays. Only
/// the replayable fields are kept, so the continuity wrapper seals `encrypted_content`.
pub(super) fn reasoning_item(id: Option<&str>, summary: &str, encrypted: &str) -> Value {
    let parts: Vec<Value> = (!summary.is_empty())
        .then(|| json!({"type": "summary_text", "text": summary}))
        .into_iter()
        .collect();
    let mut item = json!({"type": "reasoning", "summary": parts, "encrypted_content": encrypted});
    if let (Some(id), Some(object)) = (id, item.as_object_mut()) {
        object.insert("id".to_owned(), Value::String(id.to_owned()));
    }
    item
}

fn chat_message(parts: Vec<Out>) -> chat::AssistantMessage {
    let mut text = String::new();
    let mut refusal = String::new();
    let mut reasoning = Vec::new();
    let mut blocks = Vec::new();
    let mut items = Vec::new();
    let mut calls = Vec::new();
    let mut thought = String::new();
    for part in parts {
        match part {
            Out::Text(piece) => text.push_str(&piece),
            Out::Refusal(piece) => refusal.push_str(&piece),
            Out::Thought(piece) => {
                reasoning.push(piece.clone());
                thought = piece;
            }
            Out::Sealed(Sealed::Signature(signature)) if !signature.is_empty() => {
                blocks.push(chat::ThinkingBlock::Thinking {
                    thinking: Some(std::mem::take(&mut thought)),
                    signature: Some(signature),
                    cache_control: None,
                    extra: Extra::new(),
                });
            }
            Out::Sealed(Sealed::Signature(_)) => {}
            Out::Sealed(Sealed::Redacted(data)) => {
                blocks.push(chat::ThinkingBlock::RedactedThinking {
                    data: Some(data),
                    cache_control: None,
                    extra: Extra::new(),
                });
            }
            Out::Sealed(Sealed::Encrypted { id, value }) => {
                items.push(reasoning_item(
                    id.as_deref(),
                    &std::mem::take(&mut thought),
                    &value,
                ));
            }
            Out::Call {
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
        }
    }
    let reasoning: Vec<String> = reasoning.into_iter().filter(|r| !r.is_empty()).collect();
    let mut extra = Extra::new();
    if !items.is_empty() {
        extra.insert("reasoning_items".to_owned(), Value::Array(items));
    }
    chat::AssistantMessage {
        role: "assistant".to_owned(),
        content: match (text.is_empty(), calls.is_empty() && refusal.is_empty()) {
            (true, false) => Nullable::Null,
            _ => Nullable::Value(text),
        },
        refusal: match refusal.is_empty() {
            true => Nullable::Absent,
            false => Nullable::Value(refusal),
        },
        tool_calls: (!calls.is_empty()).then_some(calls),
        reasoning_content: (!reasoning.is_empty()).then(|| reasoning.join("\n\n")),
        thinking_blocks: (!blocks.is_empty()).then_some(blocks),
        extra,
    }
}

/// The chat completion every chat source (B1, B2) answers with. Thinking signatures and
/// redacted data go to `thinking_blocks` and encrypted reasoning to `reasoning_items`, both of
/// which the continuity wrapper seals (§8.15); the upstream's own item ids never appear.
pub(super) fn chat_response(
    reply: Reply,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<chat::Response, ResponseError> {
    let usage = reply.usage.as_ref().map(|tokens| chat_usage(tokens, rec));
    let tier = reply
        .usage
        .as_ref()
        .and_then(|tokens| carry_tier(tokens, Tier::openai_name, rec));
    let choices = reply
        .choices
        .into_iter()
        .map(|choice| chat::Choice {
            index: choice.index,
            message: chat_message(choice.parts),
            finish_reason: Nullable::Value(finish_reason(choice.finish).to_owned()),
            logprobs: Nullable::Null,
            extra: Extra::new(),
        })
        .collect();
    Ok(chat::Response {
        id: reply.id,
        object: "chat.completion".to_owned(),
        created: cx.created,
        model: reply.model,
        choices,
        usage: usage.map_or(Nullable::Absent, Nullable::Value),
        system_fingerprint: Nullable::Absent,
        service_tier: tier.map_or(Nullable::Absent, |name| Nullable::Value(name.to_owned())),
        extra: Extra::new(),
    })
}

/// A messages response as the chat completion the client asked for (§7.5.3 B1, response rows).
pub fn response(
    dst: messages::Response,
    cx: &ReplyCx<'_>,
    answer: JsonAnswer,
) -> Result<(chat::Response, LossyReport), ResponseError> {
    respond(
        dst,
        cx,
        |dst, cx, rec| {
            let reply = reply_from_messages(dst, cx, rec)?;
            Ok(match answer.0 {
                true => json_answer(reply, rec),
                false => reply,
            })
        },
        chat_response,
    )
}

/// Renders chat chunks: a role chunk, deltas, one finish chunk per choice, then the usage chunk.
pub(super) struct ChatWriter {
    created: u64,
    id: String,
    model: String,
    thought: String,
}

impl ChatWriter {
    pub(super) fn new(created: u64) -> ChatWriter {
        ChatWriter {
            created,
            id: String::new(),
            model: String::new(),
            thought: String::new(),
        }
    }

    fn chunk(&self, choice: u32, delta: chat::Delta, finish: Option<&str>) -> chat::Chunk {
        chat::Chunk {
            id: Some(self.id.clone()),
            object: Some("chat.completion.chunk".to_owned()),
            created: Some(self.created),
            model: Some(self.model.clone()),
            choices: vec![chat::ChunkChoice {
                index: choice,
                delta,
                finish_reason: finish
                    .map_or(Nullable::Null, |reason| Nullable::Value(reason.to_owned())),
                logprobs: Nullable::Absent,
                extra: Extra::new(),
            }],
            usage: Nullable::Absent,
            system_fingerprint: Nullable::Absent,
            service_tier: Nullable::Absent,
            extra: Extra::new(),
        }
    }

    fn sealed(&mut self, state: Sealed) -> chat::Delta {
        match state {
            Sealed::Signature(signature) if !signature.is_empty() => chat::Delta {
                thinking_blocks: Some(vec![chat::ThinkingBlock::Thinking {
                    thinking: Some(std::mem::take(&mut self.thought)),
                    signature: Some(signature),
                    cache_control: None,
                    extra: Extra::new(),
                }]),
                ..chat::Delta::default()
            },
            Sealed::Signature(_) => chat::Delta::default(),
            Sealed::Redacted(data) => chat::Delta {
                thinking_blocks: Some(vec![chat::ThinkingBlock::RedactedThinking {
                    data: Some(data),
                    cache_control: None,
                    extra: Extra::new(),
                }]),
                ..chat::Delta::default()
            },
            Sealed::Encrypted { id, value } => {
                let mut delta = chat::Delta::default();
                let item =
                    reasoning_item(id.as_deref(), &std::mem::take(&mut self.thought), &value);
                delta
                    .extra
                    .insert("reasoning_items".to_owned(), Value::Array(vec![item]));
                delta
            }
        }
    }
}

impl Writer for ChatWriter {
    type Event = chat::Chunk;

    fn push(&mut self, ev: Ev, rec: &mut Recorder) -> Result<Vec<chat::Chunk>, StreamFault> {
        let one = |writer: &ChatWriter, choice: u32, delta: chat::Delta| {
            vec![writer.chunk(choice, delta, None)]
        };
        Ok(match ev {
            Ev::Start { id, model } => {
                self.id = id;
                self.model = model;
                let delta = chat::Delta {
                    role: Nullable::Value("assistant".to_owned()),
                    content: Nullable::Value(String::new()),
                    ..chat::Delta::default()
                };
                one(self, 0, delta)
            }
            Ev::Text { choice, text } => {
                let delta = chat::Delta {
                    content: Nullable::Value(text),
                    ..chat::Delta::default()
                };
                one(self, choice, delta)
            }
            Ev::Refusal { choice, text } => {
                let delta = chat::Delta {
                    refusal: Nullable::Value(text),
                    ..chat::Delta::default()
                };
                one(self, choice, delta)
            }
            Ev::Thought { text, .. } if text.is_empty() => Vec::new(),
            Ev::Thought { choice, text } => {
                self.thought.push_str(&text);
                let delta = chat::Delta {
                    reasoning_content: Some(text),
                    ..chat::Delta::default()
                };
                one(self, choice, delta)
            }
            Ev::Sealed { choice, state } => {
                let delta = self.sealed(state);
                match delta.thinking_blocks.is_some() || !delta.extra.is_empty() {
                    true => one(self, choice, delta),
                    false => Vec::new(),
                }
            }
            Ev::ToolStart {
                choice,
                slot,
                id,
                name,
            } => {
                let delta = chat::Delta {
                    tool_calls: Some(vec![chat::ToolCallDelta {
                        index: slot,
                        id: Some(id),
                        kind: Some("function".to_owned()),
                        function: Some(chat::FunctionCallDelta {
                            name: Some(name),
                            arguments: Some(String::new()),
                            extra: Extra::new(),
                        }),
                        extra: Extra::new(),
                    }]),
                    ..chat::Delta::default()
                };
                one(self, choice, delta)
            }
            Ev::ToolArgs { choice, slot, json } => {
                let delta = chat::Delta {
                    tool_calls: Some(vec![chat::ToolCallDelta {
                        index: slot,
                        id: None,
                        kind: None,
                        function: Some(chat::FunctionCallDelta {
                            name: None,
                            arguments: Some(json),
                            extra: Extra::new(),
                        }),
                        extra: Extra::new(),
                    }]),
                    ..chat::Delta::default()
                };
                one(self, choice, delta)
            }
            Ev::Finish { choice, finish } => {
                vec![self.chunk(choice, chat::Delta::default(), Some(finish_reason(finish)))]
            }
            Ev::Usage(tokens) => {
                let mut chunk = self.chunk(0, chat::Delta::default(), None);
                chunk.choices.clear();
                chunk.usage = Nullable::Value(chat_usage(&tokens, rec));
                chunk.service_tier = carry_tier(&tokens, Tier::openai_name, rec)
                    .map_or(Nullable::Absent, |name| Nullable::Value(name.to_owned()));
                vec![chunk]
            }
            Ev::End => Vec::new(),
        })
    }
}

/// Reads a messages stream, turning the forced JSON-schema tool back into content when the
/// request used it.
struct JsonToolReader {
    inner: MessagesReader,
    enabled: bool,
    slots: BTreeSet<(u32, u32)>,
}

impl Reader for JsonToolReader {
    type Event = messages::StreamEvent;

    fn push(
        &mut self,
        event: messages::StreamEvent,
        rec: &mut Recorder,
    ) -> Result<Vec<Ev>, StreamFault> {
        let evs = self.inner.push(event, rec)?;
        if !self.enabled {
            return Ok(evs);
        }
        Ok(evs
            .into_iter()
            .filter_map(|ev| match ev {
                Ev::ToolStart {
                    choice, slot, name, ..
                } if name == RESPONSE_FORMAT_TOOL => {
                    self.slots.insert((choice, slot));
                    rec.lossy("response_format");
                    None
                }
                Ev::ToolArgs { choice, slot, json } if self.slots.contains(&(choice, slot)) => {
                    Some(Ev::Text { choice, text: json })
                }
                Ev::Finish {
                    choice,
                    finish: Finish::ToolCalls,
                } if self.slots.iter().any(|(seen, _)| *seen == choice) => Some(Ev::Finish {
                    choice,
                    finish: Finish::Stop,
                }),
                other => Some(other),
            })
            .collect())
    }

    fn finish(&mut self) -> Result<Vec<Ev>, StreamFault> {
        self.inner.finish()
    }
}

/// A messages stream as chat chunks (§7.5.3 B1). A fault ends the stream with `Err` after the
/// lossy report; the caller writes the client's in-band error from its fixed text.
pub fn stream<S>(
    dst: S,
    cx: &ReplyCx<'_>,
    answer: JsonAnswer,
) -> impl Stream<Item = Result<Streamed<chat::Chunk>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<messages::StreamEvent, StreamFault>>,
{
    let reader = JsonToolReader {
        inner: MessagesReader::new(cx.ids),
        enabled: answer.0,
        slots: BTreeSet::new(),
    };
    drive(
        dst,
        reader,
        ChatWriter::new(cx.created),
        cx.bridge.unsupported,
    )
}
