//! The gate a request's unknown client keys pass before dispatch (user ruling 122, design §7.2):
//! every key a protocol type keeps in a flattened `extra` map, at the top level or nested in its
//! messages, parts, tools, tool choice and configurations, is named as a dotted path without
//! indices (`messages.content.cache_control`). A key the adapter does not take for the protocol
//! on the deployment ([`litellm_ports::provider::Provider::accepted_extra`]) is refused, so no
//! unknown key reaches an upstream that carries gateway credentials. Under the `drop` policy a
//! top-level key is left out instead, as the parameter matrix leaves out an unsupported
//! parameter; a nested key is refused under every policy.

use std::collections::BTreeSet;

use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_protocol::{Extra, chat, completions, messages, responses};

use crate::error::AppError;

/// The unknown keys of one request, in the order they are found.
#[derive(Debug, Default)]
pub(crate) struct UnknownKeys(Vec<String>);

impl UnknownKeys {
    /// Every key of `extra`, below `at` (the empty path is the top level).
    pub(crate) fn add(&mut self, at: &str, extra: &Extra) {
        self.0.extend(extra.keys().map(|key| match at {
            "" => key.clone(),
            at => format!("{at}.{key}"),
        }));
    }

    pub(crate) fn into_keys(self) -> Vec<String> {
        self.0
    }
}

/// The keys of a request whose type keeps unknown keys at the top level only.
pub(crate) fn top_level(extra: &Extra) -> Vec<String> {
    let mut keys = UnknownKeys::default();
    keys.add("", extra);
    keys.into_keys()
}

/// The unknown keys of a chat request. A message whose content cannot be read as parts is named
/// by its `messages.content` path, so that it is refused rather than passed unread.
pub(crate) fn chat_keys(req: &chat::Request) -> Vec<String> {
    let mut keys = UnknownKeys::default();
    keys.add("", &req.extra);
    for message in &req.messages {
        keys.add("messages", &message.extra);
        chat_content(&mut keys, message);
        for call in message.tool_calls.iter().flatten() {
            keys.add("messages.tool_calls", &call.extra);
            keys.add("messages.tool_calls.function", &call.function.extra);
        }
        for block in message.thinking_blocks.iter().flatten() {
            match block {
                chat::ThinkingBlock::Thinking { extra, .. }
                | chat::ThinkingBlock::RedactedThinking { extra, .. } => {
                    keys.add("messages.thinking_blocks", extra);
                }
            }
        }
    }
    for tool in req.tools.iter().flatten() {
        keys.add("tools", &tool.extra);
        if let Some(function) = &tool.function {
            keys.add("tools.function", &function.extra);
        }
    }
    if let Some(chat::ToolChoice::Named(named)) = &req.tool_choice {
        keys.add("tool_choice", &named.extra);
        keys.add("tool_choice.function", &named.function.extra);
    }
    if let Some(format) = &req.response_format {
        keys.add("response_format", &format.extra);
        if let Some(schema) = &format.json_schema {
            keys.add("response_format.json_schema", &schema.extra);
        }
    }
    if let Some(options) = &req.stream_options {
        keys.add("stream_options", &options.extra);
    }
    keys.into_keys()
}

fn chat_content(keys: &mut UnknownKeys, message: &chat::Message) {
    let parts = match message.parsed_content() {
        Ok(Some(chat::Content::Parts(parts))) => parts,
        Ok(Some(chat::Content::Text(_)) | None) => return,
        Err(_) => {
            keys.0.push("messages.content".to_owned());
            return;
        }
    };
    const AT: &str = "messages.content";
    for part in &parts {
        match part {
            chat::ContentPart::Text { extra, .. }
            | chat::ContentPart::Document { extra, .. }
            | chat::ContentPart::Refusal { extra, .. } => keys.add(AT, extra),
            chat::ContentPart::ImageUrl { image_url, extra } => {
                keys.add(AT, extra);
                media_url(keys, "messages.content.image_url", image_url);
            }
            chat::ContentPart::VideoUrl { video_url, extra } => {
                keys.add(AT, extra);
                media_url(keys, "messages.content.video_url", video_url);
            }
            chat::ContentPart::InputAudio { input_audio, extra } => {
                keys.add(AT, extra);
                keys.add("messages.content.input_audio", &input_audio.extra);
            }
            chat::ContentPart::File { file, extra } => {
                keys.add(AT, extra);
                keys.add("messages.content.file", &file.extra);
            }
            chat::ContentPart::Other(_) => {}
        }
    }
}

fn media_url(keys: &mut UnknownKeys, at: &str, url: &chat::MediaUrl) {
    if let chat::MediaUrl::Params(params) = url {
        keys.add(at, &params.extra);
    }
}

/// The unknown keys of a Messages request, its content blocks read as the upstream reads them.
pub(crate) fn messages_keys(req: &messages::Request) -> Vec<String> {
    let mut keys = UnknownKeys::default();
    keys.add("", &req.extra);
    if let Some(metadata) = &req.metadata {
        keys.add("metadata", &metadata.extra);
    }
    messages_body(
        &mut keys,
        MessagesBody {
            messages: &req.messages,
            tools: req.tools.as_deref(),
            tool_choice: req.tool_choice.as_ref(),
            thinking: req.thinking.as_ref(),
            cache_control: req.cache_control.as_ref(),
        },
    );
    keys.into_keys()
}

/// The unknown keys of a Messages count request, read as [`messages_keys`] reads a request.
pub(crate) fn count_tokens_keys(req: &messages::CountTokensRequest) -> Vec<String> {
    let mut keys = UnknownKeys::default();
    keys.add("", &req.extra);
    messages_body(
        &mut keys,
        MessagesBody {
            messages: &req.messages,
            tools: req.tools.as_deref(),
            tool_choice: req.tool_choice.as_ref(),
            thinking: req.thinking.as_ref(),
            cache_control: req.cache_control.as_ref(),
        },
    );
    keys.into_keys()
}

/// The parts a Messages request and a Messages count request share.
struct MessagesBody<'a> {
    messages: &'a [messages::Message],
    tools: Option<&'a [messages::Tool]>,
    tool_choice: Option<&'a messages::ToolChoice>,
    thinking: Option<&'a messages::ThinkingConfig>,
    cache_control: Option<&'a messages::CacheControl>,
}

fn messages_body(keys: &mut UnknownKeys, body: MessagesBody<'_>) {
    for message in body.messages {
        keys.add("messages", &message.extra);
        match message.parsed_content() {
            Ok(messages::Content::Blocks(blocks)) => {
                blocks.iter().for_each(|block| message_block(keys, block));
            }
            Ok(messages::Content::Text(_)) => {}
            Err(_) => keys.0.push("messages.content".to_owned()),
        }
    }
    for tool in body.tools.unwrap_or_default() {
        keys.add("tools", &tool.extra);
        cache_control(keys, "tools.cache_control", tool.cache_control.as_ref());
    }
    if let Some(choice) = body.tool_choice {
        keys.add("tool_choice", &choice.extra);
    }
    if let Some(thinking) = body.thinking {
        keys.add("thinking", &thinking.extra);
    }
    cache_control(keys, "cache_control", body.cache_control);
}

fn message_block(keys: &mut UnknownKeys, block: &messages::ContentBlock) {
    const AT: &str = "messages.content";
    const MARK: &str = "messages.content.cache_control";
    let (extra, marker) = match block {
        messages::ContentBlock::Text(b) => (&b.extra, b.cache_control.as_ref()),
        messages::ContentBlock::Image(b) => (&b.extra, b.cache_control.as_ref()),
        messages::ContentBlock::Document(b) => (&b.extra, b.cache_control.as_ref()),
        messages::ContentBlock::SearchResult(b) => (&b.extra, b.cache_control.as_ref()),
        messages::ContentBlock::ToolUse(b) => (&b.extra, b.cache_control.as_ref()),
        messages::ContentBlock::ToolResult(b) => (&b.extra, b.cache_control.as_ref()),
        messages::ContentBlock::ServerToolUse(b) => (&b.extra, None),
        messages::ContentBlock::Thinking(b) => (&b.extra, None),
        messages::ContentBlock::RedactedThinking(b) => (&b.extra, None),
        messages::ContentBlock::Other(_) => return,
    };
    keys.add(AT, extra);
    cache_control(keys, MARK, marker);
}

fn cache_control(keys: &mut UnknownKeys, at: &str, marker: Option<&messages::CacheControl>) {
    if let Some(marker) = marker {
        keys.add(at, &marker.extra);
    }
}

/// The unknown keys of a Responses request.
pub(crate) fn responses_keys(req: &responses::Request) -> Vec<String> {
    let mut keys = UnknownKeys::default();
    keys.add("", &req.extra);
    responses_input(&mut keys, req.input.as_ref());
    for tool in req.tools.iter().flatten() {
        keys.add("tools", &tool.extra);
    }
    if let Some(reasoning) = &req.reasoning {
        keys.add("reasoning", &reasoning.extra);
    }
    keys.into_keys()
}

/// The unknown keys of a compaction request: its own and those of its input items.
pub(crate) fn compact_keys(req: &responses::CompactRequest) -> Vec<String> {
    let mut keys = UnknownKeys::default();
    keys.add("", &req.extra);
    responses_input(&mut keys, req.input.as_ref());
    keys.into_keys()
}

fn responses_input(keys: &mut UnknownKeys, input: Option<&responses::Input>) {
    let Some(responses::Input::Items(items)) = input else {
        return;
    };
    for item in items {
        match item {
            responses::Item::Message(body) => keys.add("input", &body.extra),
            responses::Item::FunctionCall(body) => keys.add("input", &body.extra),
            responses::Item::FunctionCallOutput(body) => keys.add("input", &body.extra),
            responses::Item::Reasoning(body) => keys.add("input", &body.extra),
            responses::Item::Other(_) => {}
        }
    }
}

/// The unknown keys of a text completion request.
pub(crate) fn completions_keys(req: &completions::Request) -> Vec<String> {
    let mut keys = UnknownKeys::default();
    keys.add("", &req.extra);
    if let Some(options) = &req.stream_options {
        keys.add("stream_options", &options.extra);
    }
    keys.into_keys()
}

/// Whether `accepted` takes `key`: named whole, or by an entry that ends in `*` and names its
/// start (the bracketed fields of a form).
fn takes(accepted: &BTreeSet<String>, key: &str) -> bool {
    accepted.contains(key)
        || accepted.iter().any(|entry| {
            entry
                .strip_suffix('*')
                .is_some_and(|start| key.starts_with(start))
        })
}

/// The top-level keys of `keys` to leave out of the request, under `policy`, on a deployment
/// whose adapter takes `accepted`. Any other key `accepted` does not take is refused, named in
/// the answer: a nested one always, a top-level one under `reject`.
pub fn screen(
    keys: &[String],
    accepted: &BTreeSet<String>,
    policy: UnsupportedPolicy,
) -> Result<Vec<String>, AppError> {
    let mut dropped = Vec::new();
    for key in keys.iter().filter(|key| !takes(accepted, key)) {
        if policy == UnsupportedPolicy::Drop && !key.contains('.') {
            dropped.push(key.clone());
            continue;
        }
        return Err(refusal(key));
    }
    Ok(dropped)
}

/// The client error that names a key the deployment does not take.
pub(crate) fn refusal(key: &str) -> AppError {
    AppError::InvalidRequest {
        reason: format!("the request field `{key}` is not accepted by the deployment"),
    }
}
