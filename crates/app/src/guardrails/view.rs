//! Per-protocol guardrail views (design §8.20.1): extract the inspected text, tool calls and
//! image metadata from a request or response body, write edits back to exactly the positions
//! that were extracted, and read or rewrite the text of one stream chunk.
//!
//! A [`TextPath`] produced here is a JSON Pointer into the body. A string that carries JSON
//! (chat `tool_calls[].function.arguments`) is addressed as `<pointer to the string>#<pointer
//! into the parsed value>`, so `#` inside a key is written `~2`.

use bytes::Bytes;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, ImageRef, InlineImage, Message, Role, ScanScope, TextPath, TextRef,
    ToolCall, ToolDef, UnscannableRef,
};
use litellm_domain::guardrails::verdict::{AppliedEdits, EditError, MAX_EDITED_TEXT_BYTES};
use litellm_domain::ids::ModelGroupId;
use litellm_ports::provider::Protocol;
use serde_json::{Map, Value, json};

/// The text carried by one stream chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkText {
    pub delta: String,
    pub index: u32,
    pub finished: bool,
}

/// A request that carries guardrails on a protocol with no view is refused, never skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("guardrails cannot inspect the {0:?} protocol")]
pub struct GuardrailProtocolUnsupported(pub Protocol);

impl GuardrailProtocolUnsupported {
    pub const CODE: &'static str = "guardrail_protocol_unsupported";
    pub const STATUS: u16 = 400;
}

/// A tool the gateway adds to a request, as a neutral definition each protocol writes in its own
/// shape.
pub struct AddedTool<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub parameters: Value,
}

pub trait GuardrailView: Send + Sync {
    /// Lists what a driver may inspect. `scope` history and role flags apply to requests only,
    /// because every part of a response is new output.
    fn extract(
        &self,
        body: &Value,
        dir: Direction,
        scope: &ScanScope,
        model: ModelGroupId,
    ) -> GuardrailInput;

    /// Writes `edits` back. Either every position is written or `body` is left untouched.
    fn apply(&self, body: &mut Value, edits: &AppliedEdits) -> Result<(), EditError>;

    /// Appends `tool` to the tools of the request in this protocol's own shape. A protocol
    /// the gateway cannot answer the tool on, a `tools` that is not a list and a tool of that name
    /// already in the request are refused, and `body` is left untouched.
    fn append_tool(&self, _body: &mut Value, _tool: &AddedTool<'_>) -> Result<(), EditError> {
        Err(EditError::ToolNotDeclared)
    }

    /// `None` when the chunk carries neither text nor the end of the stream.
    fn chunk_text(&self, chunk: &Bytes) -> Option<ChunkText>;

    /// Re-emits `chunk` with its text replaced by `new_delta`, keeping every other field.
    fn rewrite_chunk(&self, chunk: &Bytes, new_delta: &str) -> Result<Bytes, EditError>;
}

pub fn view_for(protocol: Protocol) -> Option<Box<dyn GuardrailView>> {
    Surface::of(protocol).map(|surface| Box::new(ProtocolView(surface)) as Box<dyn GuardrailView>)
}

pub fn require_view(
    protocol: Protocol,
) -> Result<Box<dyn GuardrailView>, GuardrailProtocolUnsupported> {
    view_for(protocol).ok_or(GuardrailProtocolUnsupported(protocol))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Surface {
    Chat,
    Messages,
    Responses,
    TextCompletion,
    GenerateContent,
    Embeddings,
}

impl Surface {
    pub(super) fn of(protocol: Protocol) -> Option<Surface> {
        match protocol {
            Protocol::Chat => Some(Surface::Chat),
            Protocol::Messages => Some(Surface::Messages),
            Protocol::Responses => Some(Surface::Responses),
            Protocol::TextCompletion => Some(Surface::TextCompletion),
            Protocol::GenerateContent => Some(Surface::GenerateContent),
            Protocol::Embeddings => Some(Surface::Embeddings),
            Protocol::Interactions
            | Protocol::A2a
            | Protocol::ImageGeneration
            | Protocol::ImageEdit
            | Protocol::ImageVariation
            | Protocol::Transcription
            | Protocol::Translation
            | Protocol::Speech
            | Protocol::Moderations
            | Protocol::Rerank
            | Protocol::Ocr
            | Protocol::Decisions
            | Protocol::Extraction
            | Protocol::AssistantsRuns => None,
        }
    }
}

struct ProtocolView(Surface);

impl GuardrailView for ProtocolView {
    fn extract(
        &self,
        body: &Value,
        dir: Direction,
        scope: &ScanScope,
        model: ModelGroupId,
    ) -> GuardrailInput {
        let all = segments(self.0, body, dir, scope);
        let kept = match dir {
            Direction::Request => filter_scope(all, scope),
            Direction::Response => all,
        };
        let structured_messages = (self.0 != Surface::Embeddings).then(|| structured(&kept));
        let mut input = GuardrailInput {
            direction: dir,
            texts: Vec::new(),
            images: Vec::new(),
            unscannable: Vec::new(),
            tools: match dir {
                Direction::Request => tool_defs(self.0, body),
                Direction::Response => Vec::new(),
            },
            tool_calls: Vec::new(),
            structured_messages,
            mcp: None,
            model,
            stream_holdback_chars: None,
        };
        for segment in kept {
            input.texts.extend(segment.texts);
            input.images.extend(segment.images);
            input.unscannable.extend(segment.unscannable);
            input.tool_calls.extend(segment.tool_calls);
        }
        input
    }

    fn apply(&self, body: &mut Value, edits: &AppliedEdits) -> Result<(), EditError> {
        let mut staged = body.clone();
        for edit in &edits.texts {
            set_text(&mut staged, &edit.path, &edit.text)?;
        }
        remove_paths(&mut staged, &edits.dropped)?;
        *body = staged;
        Ok(())
    }

    fn append_tool(&self, body: &mut Value, tool: &AddedTool<'_>) -> Result<(), EditError> {
        let entry = match self.0 {
            Surface::Chat => json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }),
            Surface::Messages => json!({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }),
            Surface::Responses
            | Surface::TextCompletion
            | Surface::GenerateContent
            | Surface::Embeddings => return Err(EditError::ToolNotDeclared),
        };
        let map = body.as_object_mut().ok_or(EditError::ToolNotDeclared)?;
        match map.get_mut("tools") {
            None | Some(Value::Null) => {
                map.insert("tools".to_owned(), Value::Array(vec![entry]));
            }
            Some(Value::Array(tools)) => {
                if tools
                    .iter()
                    .any(|existing| tool_name_of(existing) == Some(tool.name))
                {
                    return Err(EditError::ToolNotDeclared);
                }
                tools.push(entry);
            }
            Some(_) => return Err(EditError::ToolNotDeclared),
        }
        Ok(())
    }

    fn chunk_text(&self, chunk: &Bytes) -> Option<ChunkText> {
        let frame = Frame::parse(chunk)?;
        text_of(&scan_chunk(self.0, &frame.json))
    }

    fn rewrite_chunk(&self, chunk: &Bytes, new_delta: &str) -> Result<Bytes, EditError> {
        let mut frame = Frame::parse(chunk).ok_or_else(chunk_error)?;
        let scan = scan_chunk(self.0, &frame.json);
        let (first, rest) = scan.slots.split_first().ok_or_else(chunk_error)?;
        if new_delta.len() > MAX_EDITED_TEXT_BYTES {
            return Err(EditError::TooLong {
                path: TextPath::new("chunk"),
                bytes: new_delta.len(),
            });
        }
        write_slot(&mut frame.json, first, new_delta)?;
        for slot in rest {
            write_slot(&mut frame.json, slot, "")?;
        }
        frame.render()
    }
}

/// The name a tool entry of a request declares: a chat tool names itself under `function`, every
/// other protocol at the top.
pub(crate) fn tool_name_of(tool: &Value) -> Option<&str> {
    tool.pointer("/function/name")
        .or_else(|| tool.get("name"))
        .and_then(Value::as_str)
}

pub(super) fn chunk_error() -> EditError {
    EditError::UnknownPosition(TextPath::new("chunk"))
}

pub(super) fn text_of(scan: &ChunkScan) -> Option<ChunkText> {
    if scan.slots.is_empty() && !scan.finished {
        return None;
    }
    Some(ChunkText {
        delta: scan.slots.iter().map(|slot| slot.text.as_str()).collect(),
        index: scan.slots.first().map_or(0, |slot| slot.index),
        finished: scan.finished,
    })
}

/// Whether the text slots of a chunk belong to more than one choice, candidate or output.
pub(super) fn spans_several_indexes(scan: &ChunkScan) -> bool {
    let mut indexes = scan.slots.iter().map(|slot| slot.index);
    indexes
        .next()
        .is_some_and(|first| indexes.any(|index| index != first))
}

/// A tool call put back together from the fragments of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledToolCall {
    pub key: String,
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

/// The input a guardrail sees for tool calls assembled from a stream: the call and every text
/// leaf of its arguments, addressed like the same call in a complete response.
pub fn tool_calls_input(calls: &[AssembledToolCall], model: ModelGroupId) -> GuardrailInput {
    let mut input = GuardrailInput {
        direction: Direction::Response,
        texts: Vec::new(),
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: None,
        model,
        stream_holdback_chars: None,
    };
    for (i, call) in calls.iter().enumerate() {
        let mut segment = Segment::new(i, Role::Assistant);
        segment.tool_call(
            call.id.as_deref(),
            &call.name,
            &Value::String(call.arguments.clone()),
            &join(&join("/tool_calls", &call.key), "arguments"),
            Origin::new(&join("/tool_calls", &call.key), None, None),
        );
        input.texts.extend(segment.texts);
        input.tool_calls.extend(segment.tool_calls);
    }
    input
}

fn escape(token: &str) -> String {
    token
        .replace('~', "~0")
        .replace('/', "~1")
        .replace('#', "~2")
}

/// Where a tool call sits in the body and what it declares about itself.
#[derive(Clone, Copy)]
struct Origin<'a> {
    object: &'a str,
    kind: Option<&'a str>,
    server: Option<&'a str>,
}

impl<'a> Origin<'a> {
    fn new(object: &'a str, kind: Option<&'a str>, server: Option<&'a str>) -> Self {
        Origin {
            object,
            kind,
            server,
        }
    }
}

fn join(base: &str, token: &str) -> String {
    format!("{base}/{}", escape(token))
}

fn join_idx(base: &str, index: usize) -> String {
    format!("{base}/{index}")
}

fn pointer(path: &str) -> String {
    path.replace("~2", "#")
}

fn stale(path: &TextPath) -> EditError {
    EditError::UnknownPosition(path.clone())
}

/// Removes the elements at `paths`: each is an array element or an object member of the body.
/// The indices of one array are removed from the last to the first, so removing one element
/// never shifts another that is still to go. A path that no longer leads to an element fails the
/// whole call.
fn remove_paths(body: &mut Value, paths: &[TextPath]) -> Result<(), EditError> {
    let mut targets: Vec<(&TextPath, &str, String)> = Vec::with_capacity(paths.len());
    for path in paths {
        let (parent, token) = path.as_str().rsplit_once('/').ok_or_else(|| stale(path))?;
        let token = token
            .replace("~2", "#")
            .replace("~1", "/")
            .replace("~0", "~");
        targets.push((path, parent, token));
    }
    targets.sort_by_key(|(_, parent, token)| {
        (
            parent.to_owned(),
            std::cmp::Reverse(token.parse::<usize>().ok()),
        )
    });
    for (path, parent, token) in targets {
        let slot = body
            .pointer_mut(&pointer(parent))
            .ok_or_else(|| stale(path))?;
        match slot {
            Value::Array(items) => {
                let index: usize = token.parse().map_err(|_| stale(path))?;
                if index >= items.len() {
                    return Err(stale(path));
                }
                items.remove(index);
            }
            Value::Object(members) => {
                members.remove(&token).ok_or_else(|| stale(path))?;
            }
            _ => return Err(stale(path)),
        }
    }
    Ok(())
}

fn set_text(body: &mut Value, path: &TextPath, text: &str) -> Result<(), EditError> {
    let (outer, inner) = match path.as_str().split_once('#') {
        Some((outer, inner)) => (outer, Some(inner)),
        None => (path.as_str(), None),
    };
    let slot = body
        .pointer_mut(&pointer(outer))
        .ok_or_else(|| stale(path))?;
    let Some(inner) = inner else {
        return replace_string(slot, text).ok_or_else(|| stale(path));
    };
    let raw = slot.as_str().ok_or_else(|| stale(path))?;
    let mut parsed: Value = serde_json::from_str(raw).map_err(|_| stale(path))?;
    let leaf = parsed
        .pointer_mut(&pointer(inner))
        .ok_or_else(|| stale(path))?;
    replace_string(leaf, text).ok_or_else(|| stale(path))?;
    let rendered = serde_json::to_string(&parsed).map_err(|_| stale(path))?;
    *slot = Value::String(rendered);
    Ok(())
}

fn replace_string(slot: &mut Value, text: &str) -> Option<()> {
    if !slot.is_string() {
        return None;
    }
    *slot = Value::String(text.to_owned());
    Some(())
}

/// One message (or one block of a message that plays a different role, such as an Anthropic
/// `tool_result`) with what it carries. `message` orders segments by conversation position.
struct Segment {
    message: usize,
    role: Role,
    texts: Vec<TextRef>,
    images: Vec<ImageRef>,
    unscannable: Vec<UnscannableRef>,
    tool_calls: Vec<ToolCall>,
}

impl Segment {
    fn new(message: usize, role: Role) -> Segment {
        Segment {
            message,
            role,
            texts: Vec::new(),
            images: Vec::new(),
            unscannable: Vec::new(),
            tool_calls: Vec::new(),
        }
    }

    fn text(&mut self, path: String, text: &str) {
        if !text.is_empty() {
            self.texts.push(TextRef {
                path: TextPath::new(path),
                text: text.to_owned(),
            });
        }
    }

    fn leaves(&mut self, value: &Value, path: &str) {
        match value {
            Value::String(text) => self.text(path.to_owned(), text),
            Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    self.leaves(item, &join_idx(path, i));
                }
            }
            Value::Object(map) => {
                for (key, item) in map {
                    self.leaves(item, &join(path, key));
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }

    fn image(
        &mut self,
        path: &str,
        media_type: Option<&str>,
        size_bytes: Option<u64>,
        content: Option<InlineImage>,
    ) {
        self.images.push(ImageRef {
            path: TextPath::new(path),
            media_type: media_type
                .filter(|media| !media.is_empty())
                .map(str::to_owned),
            size_bytes,
            content,
        });
    }

    fn attachment(&mut self, path: &str, kind: &str) {
        self.unscannable.push(UnscannableRef {
            path: TextPath::new(path),
            kind: kind.to_owned(),
        });
    }

    fn url_image(&mut self, path: &str, url: Option<&str>) {
        match url.and_then(data_url_meta) {
            Some((media_type, size, payload)) => {
                let content = payload.and_then(|base64| InlineImage::new(media_type, base64));
                self.image(path, Some(media_type), Some(size), content)
            }
            None => self.image(path, None, None, None),
        }
    }

    fn tool_call(
        &mut self,
        id: Option<&str>,
        name: &str,
        arguments: &Value,
        path: &str,
        origin: Origin<'_>,
    ) {
        let parsed = match arguments {
            Value::String(raw) => match serde_json::from_str::<Value>(raw) {
                Ok(parsed) => {
                    self.leaves(&parsed, &format!("{path}#"));
                    parsed
                }
                Err(_) => {
                    self.text(path.to_owned(), raw);
                    arguments.clone()
                }
            },
            other => {
                self.leaves(other, path);
                other.clone()
            }
        };
        self.tool_calls.push(ToolCall {
            id: id.map(str::to_owned),
            name: name.to_owned(),
            arguments: parsed,
            kind: origin.kind.map(str::to_owned),
            server: origin.server.map(str::to_owned),
            path: TextPath::new(origin.object.to_owned()),
        });
    }

    fn call_in(
        &mut self,
        id: Option<&str>,
        o: &Map<String, Value>,
        path: &str,
        origin: Origin<'_>,
    ) {
        let name = o.get("name").and_then(Value::as_str).unwrap_or_default();
        let key = if o.contains_key("arguments") {
            "arguments"
        } else {
            "input"
        };
        let arguments = o.get(key).unwrap_or(&Value::Null);
        self.tool_call(id, name, arguments, &join(path, key), origin);
    }
}

fn base64_len(payload: &str) -> u64 {
    let padding = payload.bytes().rev().take_while(|b| *b == b'=').count();
    let decoded = payload.len().saturating_mul(3) / 4;
    u64::try_from(decoded.saturating_sub(padding)).unwrap_or(u64::MAX)
}

/// The media type, the size and, for a base64 payload, the payload of a `data:` URL.
fn data_url_meta(url: &str) -> Option<(&str, u64, Option<&str>)> {
    let rest = url.strip_prefix("data:")?;
    let (head, payload) = rest.split_once(',')?;
    let mut params = head.split(';');
    let media_type = params.next().unwrap_or_default();
    if params.any(|p| p == "base64") {
        Some((media_type, base64_len(payload), Some(payload)))
    } else {
        let size = u64::try_from(payload.len()).unwrap_or(u64::MAX);
        Some((media_type, size, None))
    }
}

fn role_of(name: Option<&str>) -> Role {
    match name {
        Some("system" | "developer") => Role::System,
        Some("user") => Role::User,
        Some("assistant" | "model") => Role::Assistant,
        Some("tool" | "function") => Role::Tool,
        _ => Role::Other,
    }
}

fn array_of<'a>(body: &'a Value, key: &str) -> &'a [Value] {
    body.get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
}

fn aliased<'a>(
    o: &'a Map<String, Value>,
    names: [&'static str; 2],
) -> impl Iterator<Item = (&'static str, &'a Value)> {
    names
        .into_iter()
        .filter_map(move |name| o.get(name).map(|value| (name, value)))
}

fn segments(surface: Surface, body: &Value, dir: Direction, scope: &ScanScope) -> Vec<Segment> {
    match (surface, dir) {
        (Surface::Chat, Direction::Request) => chat_request(body),
        (Surface::Chat, Direction::Response) => chat_response(body),
        (Surface::TextCompletion, Direction::Request) => completion_request(body),
        (Surface::TextCompletion, Direction::Response) => completion_response(body),
        (Surface::Messages, Direction::Request) => messages_request(body),
        (Surface::Messages, Direction::Response) => messages_response(body),
        (Surface::Responses, Direction::Request) => responses_request(body),
        (Surface::Responses, Direction::Response) => responses_response(body),
        (Surface::GenerateContent, Direction::Request) => gemini_request(body),
        (Surface::GenerateContent, Direction::Response) => gemini_response(body),
        (Surface::Embeddings, Direction::Request) if scope.inspect_embeddings => {
            embeddings_request(body)
        }
        (Surface::Embeddings, _) => Vec::new(),
    }
}

fn filter_scope(all: Vec<Segment>, scope: &ScanScope) -> Vec<Segment> {
    let newest = all.iter().map(|s| s.message).max();
    let last_assistant = all
        .iter()
        .filter(|s| s.role == Role::Assistant)
        .map(|s| s.message)
        .max();
    all.into_iter()
        .filter(|s| {
            if scope.latest_role_message_only && Some(s.message) != newest {
                return false;
            }
            if scope.only_scan_new_messages && last_assistant.is_some_and(|a| s.message <= a) {
                return false;
            }
            match s.role {
                Role::System if scope.skip_system_message => false,
                Role::Tool if scope.skip_tool_message => false,
                role => !scope.scan_only_tool_results || role == Role::Tool,
            }
        })
        .collect()
}

fn structured(kept: &[Segment]) -> Vec<Message> {
    kept.iter()
        .filter(|s| !s.texts.is_empty())
        .map(|s| Message {
            role: s.role,
            text: s
                .texts
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
        })
        .collect()
}

fn content_parts(seg: &mut Segment, content: &Value, path: &str) {
    match content {
        Value::String(text) => seg.text(path.to_owned(), text),
        Value::Array(parts) => {
            for (i, part) in parts.iter().enumerate() {
                let part_path = join_idx(path, i);
                match part {
                    Value::String(text) => seg.text(part_path, text),
                    Value::Object(o) => part_object(seg, o, &part_path),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// Part types whose content the view extracts as text or image metadata. Any other type,
/// including one this code has never heard of, is listed as unscannable.
const SCANNED_PART_TYPES: [&str; 8] = [
    "text",
    "input_text",
    "output_text",
    "refusal",
    "summary_text",
    "reasoning_text",
    "image_url",
    "input_image",
];

fn part_object(seg: &mut Segment, o: &Map<String, Value>, path: &str) {
    for key in ["text", "refusal"] {
        if let Some(Value::String(text)) = o.get(key) {
            seg.text(join(path, key), text);
        }
    }
    if matches!(
        o.get("type").and_then(Value::as_str),
        Some("image_url" | "input_image")
    ) {
        let url = match o.get("image_url") {
            Some(Value::String(url)) => Some(url.as_str()),
            Some(Value::Object(image)) => image.get("url").and_then(Value::as_str),
            _ => None,
        };
        seg.url_image(path, url);
    }
    match o.get("type").and_then(Value::as_str) {
        Some(kind) if SCANNED_PART_TYPES.contains(&kind) => {}
        Some(kind) => seg.attachment(path, kind),
        None if matches!(o.get("text"), Some(Value::String(_))) => {}
        None => seg.attachment(path, "unknown"),
    }
}

fn chat_message(index: usize, message: &Value, path: &str) -> Segment {
    let Some(o) = message.as_object() else {
        return Segment::new(index, Role::Other);
    };
    let mut seg = Segment::new(index, role_of(o.get("role").and_then(Value::as_str)));
    if let Some(content) = o.get("content") {
        content_parts(&mut seg, content, &join(path, "content"));
    }
    if let Some(Value::String(refusal)) = o.get("refusal") {
        seg.text(join(path, "refusal"), refusal);
    }
    let calls_path = join(path, "tool_calls");
    for (i, call) in array_of(message, "tool_calls").iter().enumerate() {
        let call_path = join_idx(&calls_path, i);
        let id = call.get("id").and_then(Value::as_str);
        for key in ["function", "custom"] {
            if let Some(Value::Object(f)) = call.get(key) {
                let kind = call.get("type").and_then(Value::as_str).unwrap_or(key);
                let origin = Origin::new(&call_path, Some(kind), None);
                seg.call_in(id, f, &join(&call_path, key), origin);
            }
        }
    }
    if let Some(Value::Object(f)) = o.get("function_call") {
        let object = join(path, "function_call");
        seg.call_in(
            None,
            f,
            &object,
            Origin::new(&object, Some("function"), None),
        );
    }
    seg
}

fn chat_request(body: &Value) -> Vec<Segment> {
    array_of(body, "messages")
        .iter()
        .enumerate()
        .map(|(i, m)| chat_message(i + 1, m, &join_idx("/messages", i)))
        .collect()
}

fn chat_response(body: &Value) -> Vec<Segment> {
    array_of(body, "choices")
        .iter()
        .enumerate()
        .filter_map(|(i, choice)| {
            let message = choice.get("message")?;
            Some(chat_message(
                i,
                message,
                &join(&join_idx("/choices", i), "message"),
            ))
        })
        .collect()
}

fn prompt_segment(index: usize, role: Role, value: Option<&Value>, path: &str) -> Segment {
    let mut seg = Segment::new(index, role);
    match value {
        Some(Value::String(text)) => seg.text(path.to_owned(), text),
        Some(Value::Array(items)) => {
            for (i, item) in items.iter().enumerate() {
                if let Value::String(text) = item {
                    seg.text(join_idx(path, i), text);
                }
            }
        }
        _ => {}
    }
    seg
}

fn completion_request(body: &Value) -> Vec<Segment> {
    vec![prompt_segment(0, Role::User, body.get("prompt"), "/prompt")]
}

fn completion_response(body: &Value) -> Vec<Segment> {
    array_of(body, "choices")
        .iter()
        .enumerate()
        .map(|(i, choice)| {
            let path = join(&join_idx("/choices", i), "text");
            prompt_segment(i, Role::Assistant, choice.get("text"), &path)
        })
        .collect()
}

fn embeddings_request(body: &Value) -> Vec<Segment> {
    vec![prompt_segment(0, Role::User, body.get("input"), "/input")]
}

fn anthropic_blocks(out: &mut Vec<Segment>, index: usize, role: Role, content: &Value, path: &str) {
    let mut main = Segment::new(index, role);
    let mut results = Vec::new();
    match content {
        Value::String(text) => main.text(path.to_owned(), text),
        Value::Array(blocks) => {
            for (i, block) in blocks.iter().enumerate() {
                if let Value::Object(o) = block {
                    anthropic_block(&mut main, &mut results, index, o, &join_idx(path, i));
                }
            }
        }
        _ => {}
    }
    out.push(main);
    out.append(&mut results);
}

fn anthropic_block(
    main: &mut Segment,
    results: &mut Vec<Segment>,
    index: usize,
    o: &Map<String, Value>,
    path: &str,
) {
    let kind = o.get("type").and_then(Value::as_str).unwrap_or("text");
    match kind {
        "image" => anthropic_image(main, o.get("source"), path),
        "tool_use" | "server_tool_use" | "mcp_tool_use" => {
            let (kind, server) = match kind {
                "tool_use" => ("function", None),
                "mcp_tool_use" => ("mcp", o.get("server_name").and_then(Value::as_str)),
                other => (other, None),
            };
            let origin = Origin::new(path, Some(kind), server);
            main.call_in(o.get("id").and_then(Value::as_str), o, path, origin);
        }
        "document" => {
            let source = o.get("source").and_then(Value::as_object);
            if let Some(Value::String(data)) = source
                .filter(|s| s.get("type").and_then(Value::as_str) == Some("text"))
                .and_then(|s| s.get("data"))
            {
                main.text(join(&join(path, "source"), "data"), data);
            } else {
                main.attachment(path, "document");
            }
        }
        result if result.ends_with("tool_result") => {
            if let Some(content) = o.get("content") {
                anthropic_blocks(results, index, Role::Tool, content, &join(path, "content"));
            }
        }
        _ => {
            if let Some(Value::String(text)) = o.get("text") {
                main.text(join(path, "text"), text);
            }
            if !matches!(kind, "text" | "thinking" | "redacted_thinking") {
                main.attachment(path, kind);
            }
        }
    }
}

fn anthropic_image(seg: &mut Segment, source: Option<&Value>, path: &str) {
    let Some(source) = source.and_then(Value::as_object) else {
        seg.image(path, None, None, None);
        return;
    };
    let media_type = source.get("media_type").and_then(Value::as_str);
    match source.get("data").and_then(Value::as_str) {
        Some(data) => seg.image(
            path,
            media_type,
            Some(base64_len(data)),
            media_type.and_then(|media| InlineImage::new(media, data)),
        ),
        None => seg.image(path, media_type, None, None),
    }
}

fn messages_request(body: &Value) -> Vec<Segment> {
    let mut out = Vec::new();
    if let Some(system) = body.get("system") {
        anthropic_blocks(&mut out, 0, Role::System, system, "/system");
    }
    for (i, message) in array_of(body, "messages").iter().enumerate() {
        let role = role_of(message.get("role").and_then(Value::as_str));
        if let Some(content) = message.get("content") {
            let path = join(&join_idx("/messages", i), "content");
            anthropic_blocks(&mut out, i + 1, role, content, &path);
        }
    }
    out
}

fn messages_response(body: &Value) -> Vec<Segment> {
    let mut out = Vec::new();
    if let Some(content) = body.get("content") {
        anthropic_blocks(&mut out, 0, Role::Assistant, content, "/content");
    }
    out
}

fn response_items(out: &mut Vec<Segment>, items: &Value, base: &str, default_role: Role) {
    let Some(items) = items.as_array() else {
        return;
    };
    for (i, item) in items.iter().enumerate() {
        let Some(o) = item.as_object() else { continue };
        let path = join_idx(base, i);
        let kind = o.get("type").and_then(Value::as_str).unwrap_or("message");
        let id = o.get("call_id").and_then(Value::as_str);
        match kind {
            "message" => {
                let role = o
                    .get("role")
                    .and_then(Value::as_str)
                    .map_or(default_role, |r| role_of(Some(r)));
                let mut seg = Segment::new(i + 1, role);
                if let Some(content) = o.get("content") {
                    content_parts(&mut seg, content, &join(&path, "content"));
                }
                out.push(seg);
            }
            "function_call" | "custom_tool_call" => {
                let mut seg = Segment::new(i + 1, Role::Assistant);
                let kind = if kind == "function_call" {
                    "function"
                } else {
                    "custom"
                };
                seg.call_in(id, o, &path, Origin::new(&path, Some(kind), None));
                out.push(seg);
            }
            "reasoning" => {
                let mut seg = Segment::new(i + 1, Role::Assistant);
                for key in ["summary", "content"] {
                    if let Some(parts) = o.get(key) {
                        content_parts(&mut seg, parts, &join(&path, key));
                    }
                }
                if !seg.texts.is_empty() {
                    out.push(seg);
                }
            }
            "function_call_output" | "custom_tool_call_output" => {
                let mut seg = Segment::new(i + 1, Role::Tool);
                if let Some(output) = o.get("output") {
                    content_parts(&mut seg, output, &join(&path, "output"));
                }
                out.push(seg);
            }
            _ => {}
        }
    }
}

fn responses_request(body: &Value) -> Vec<Segment> {
    let mut out = Vec::new();
    if let Some(Value::String(text)) = body.get("instructions") {
        let mut seg = Segment::new(0, Role::System);
        seg.text("/instructions".to_owned(), text);
        out.push(seg);
    }
    match body.get("input") {
        Some(Value::String(text)) => {
            let mut seg = Segment::new(1, Role::User);
            seg.text("/input".to_owned(), text);
            out.push(seg);
        }
        Some(items) => response_items(&mut out, items, "/input", Role::User),
        None => {}
    }
    out
}

fn responses_response(body: &Value) -> Vec<Segment> {
    let mut out = Vec::new();
    if let Some(items) = body.get("output") {
        response_items(&mut out, items, "/output", Role::Assistant);
    }
    out
}

fn gemini_content(
    out: &mut Vec<Segment>,
    index: usize,
    content: &Value,
    path: &str,
    forced_role: Option<Role>,
) {
    let role = forced_role
        .unwrap_or_else(|| role_of(content.get("role").and_then(Value::as_str).or(Some("user"))));
    let mut main = Segment::new(index, role);
    let mut results = Vec::new();
    let parts_path = join(path, "parts");
    for (i, part) in array_of(content, "parts").iter().enumerate() {
        if let Value::Object(o) = part {
            gemini_part(&mut main, &mut results, index, o, &join_idx(&parts_path, i));
        }
    }
    out.push(main);
    out.append(&mut results);
}

fn gemini_part(
    main: &mut Segment,
    results: &mut Vec<Segment>,
    index: usize,
    o: &Map<String, Value>,
    path: &str,
) {
    if let Some(Value::String(text)) = o.get("text") {
        main.text(join(path, "text"), text);
    }
    for (key, blob) in aliased(o, ["inlineData", "inline_data"]) {
        let size = blob.get("data").and_then(Value::as_str).map(base64_len);
        let media_type = ["mimeType", "mime_type"]
            .into_iter()
            .find_map(|k| blob.get(k).and_then(Value::as_str));
        let content = blob
            .get("data")
            .and_then(Value::as_str)
            .zip(media_type)
            .and_then(|(data, media)| InlineImage::new(media, data));
        main.image(&join(path, key), media_type, size, content);
    }
    for (key, file) in aliased(o, ["fileData", "file_data"]) {
        let media_type = ["mimeType", "mime_type"]
            .into_iter()
            .find_map(|k| file.get(k).and_then(Value::as_str));
        main.image(&join(path, key), media_type, None, None);
    }
    for (key, call) in aliased(o, ["functionCall", "function_call"]) {
        let name = call.get("name").and_then(Value::as_str).unwrap_or_default();
        let args = call.get("args").unwrap_or(&Value::Null);
        main.tool_call(
            None,
            name,
            args,
            &join(&join(path, key), "args"),
            Origin::new(path, Some("function"), None),
        );
    }
    for (key, response) in aliased(o, ["functionResponse", "function_response"]) {
        let mut seg = Segment::new(index, Role::Tool);
        if let Some(value) = response.get("response") {
            seg.leaves(value, &join(&join(path, key), "response"));
        }
        results.push(seg);
    }
}

fn gemini_request(body: &Value) -> Vec<Segment> {
    let mut out = Vec::new();
    if let Some(o) = body.as_object() {
        for (key, system) in aliased(o, ["systemInstruction", "system_instruction"]) {
            gemini_content(&mut out, 0, system, &join("", key), Some(Role::System));
        }
    }
    for (i, content) in array_of(body, "contents").iter().enumerate() {
        gemini_content(&mut out, i + 1, content, &join_idx("/contents", i), None);
    }
    out
}

fn gemini_response(body: &Value) -> Vec<Segment> {
    let mut out = Vec::new();
    for (i, candidate) in array_of(body, "candidates").iter().enumerate() {
        if let Some(content) = candidate.get("content") {
            let path = join(&join_idx("/candidates", i), "content");
            gemini_content(&mut out, i, content, &path, Some(Role::Assistant));
        }
    }
    out
}

#[derive(Default)]
struct Mcp<'a> {
    server: Option<&'a str>,
    url: Option<String>,
    connector_id: Option<String>,
}

fn written(o: &Map<String, Value>, key: &str) -> Option<String> {
    match o.get(key)? {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    }
}

fn tool_def(
    o: &Map<String, Value>,
    schema_key: &str,
    kind: Option<&str>,
    mcp: Mcp<'_>,
    path: String,
) -> Option<ToolDef> {
    let name = match kind {
        None | Some("function" | "custom") => o.get("name")?.as_str()?.to_owned(),
        Some(other) => other.to_owned(),
    };
    Some(ToolDef {
        name,
        description: o
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_owned),
        parameters: o.get(schema_key).cloned(),
        kind: kind.map(str::to_owned),
        server: mcp.server.map(str::to_owned),
        url: mcp.url,
        connector_id: mcp.connector_id,
        path: TextPath::new(path),
    })
}

/// A function or custom tool is named by the client. Any other tool is named after its type,
/// whatever `name` the client wrote, so a client cannot dodge or hit a rule on the name. A
/// function that carries no name is named after its type too, so a rule still sees it.
fn hosted_tool_def(
    o: &Map<String, Value>,
    schema_key: &str,
    kind: &str,
    mcp: Mcp<'_>,
    path: String,
) -> ToolDef {
    let mut named = o.clone();
    if !named.get("name").is_some_and(Value::is_string) {
        named.insert("name".to_owned(), Value::String(kind.to_owned()));
    }
    tool_def(&named, schema_key, Some(kind), mcp, path.clone())
        .unwrap_or_else(|| opaque_tool_def(Some(o), path))
}

/// A definition whose shape the view cannot read is still shown to the rules. A built-in type
/// is named and typed after itself. Anything else has no name and no type, so an allowlist
/// refuses it and a rule that needs the type fails closed.
fn opaque_tool_def(o: Option<&Map<String, Value>>, path: String) -> ToolDef {
    let kind = o
        .and_then(declared_type)
        .filter(|kind| !matches!(*kind, "function" | "custom"));
    ToolDef {
        name: kind.unwrap_or_default().to_owned(),
        description: None,
        parameters: None,
        kind: kind.map(str::to_owned),
        server: None,
        url: None,
        connector_id: None,
        path: TextPath::new(path),
    }
}

fn declared_type(o: &Map<String, Value>) -> Option<&str> {
    o.get("type").and_then(Value::as_str)
}

fn function_tool_def(
    o: &Value,
    function: Option<&Value>,
    schema_key: &str,
    kind: &str,
    path: String,
) -> ToolDef {
    let declared = function.and_then(Value::as_object);
    declared
        .and_then(|f| tool_def(f, schema_key, Some(kind), Mcp::default(), path.clone()))
        .unwrap_or_else(|| opaque_tool_def(o.as_object(), path))
}

const GEMINI_DECLARATIONS: [&str; 2] = ["functionDeclarations", "function_declarations"];

/// A Gemini entry without declarations is a built-in named and typed by its single key. Any other
/// shape stays opaque.
fn gemini_built_in_def(o: &Map<String, Value>, path: String) -> ToolDef {
    let mut keys = o.keys();
    match (keys.next(), keys.next()) {
        (Some(key), None) => built_in_def(key, path),
        _ => opaque_tool_def(None, path),
    }
}

fn built_in_def(key: &str, path: String) -> ToolDef {
    ToolDef {
        name: key.to_owned(),
        kind: Some(key.to_owned()),
        ..opaque_tool_def(None, path)
    }
}

fn gemini_tool_defs(i: usize, t: &Value) -> Vec<ToolDef> {
    let base = join_idx("/tools", i);
    let Some(o) = t.as_object() else {
        return vec![opaque_tool_def(None, base)];
    };
    if aliased(o, GEMINI_DECLARATIONS).next().is_none() {
        return vec![gemini_built_in_def(o, base)];
    }
    let declared = aliased(o, GEMINI_DECLARATIONS).flat_map(|(key, declarations)| {
        let at = join(&base, key);
        let Some(list) = declarations.as_array() else {
            return vec![opaque_tool_def(None, at)];
        };
        list.iter()
            .enumerate()
            .map(|(j, d)| function_tool_def(d, Some(d), "parameters", "function", join_idx(&at, j)))
            .collect()
    });
    let built_ins = o
        .keys()
        .filter(|key| !GEMINI_DECLARATIONS.contains(&key.as_str()))
        .map(|key| built_in_def(key, join(&base, key)));
    declared.chain(built_ins).collect()
}

fn tool_defs(surface: Surface, body: &Value) -> Vec<ToolDef> {
    let tools = array_of(body, "tools");
    match surface {
        Surface::Chat => {
            let declared = tools.iter().enumerate().map(|(i, t)| {
                let kind = t.get("type").and_then(Value::as_str).unwrap_or("function");
                function_tool_def(
                    t,
                    t.get("function"),
                    "parameters",
                    kind,
                    join_idx("/tools", i),
                )
            });
            let legacy = array_of(body, "functions")
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    function_tool_def(
                        f,
                        Some(f),
                        "parameters",
                        "function",
                        join_idx("/functions", i),
                    )
                });
            declared.chain(legacy).collect()
        }
        Surface::Responses => tools
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let path = join_idx("/tools", i);
                let Some(o) = t.as_object() else {
                    return opaque_tool_def(None, path);
                };
                let kind = declared_type(o).unwrap_or("function");
                let mcp = Mcp {
                    server: o.get("server_label").and_then(Value::as_str),
                    url: written(o, "server_url"),
                    connector_id: written(o, "connector_id"),
                };
                hosted_tool_def(o, "parameters", kind, mcp, path)
            })
            .collect(),
        Surface::Messages => {
            let declared = tools.iter().enumerate().map(|(i, t)| {
                let path = join_idx("/tools", i);
                let Some(o) = t.as_object() else {
                    return opaque_tool_def(None, path);
                };
                let (kind, server) = match declared_type(o) {
                    None | Some("custom") => ("function", None),
                    Some("mcp_toolset") => {
                        ("mcp", o.get("mcp_server_name").and_then(Value::as_str))
                    }
                    Some(other) => (other, None),
                };
                let mcp = Mcp {
                    server,
                    ..Mcp::default()
                };
                hosted_tool_def(o, "input_schema", kind, mcp, path)
            });
            let servers = array_of(body, "mcp_servers")
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let o = s.as_object();
                    let field = |key: &str| o.and_then(|o| written(o, key));
                    let mcp = Mcp {
                        server: o.and_then(|o| o.get("name")).and_then(Value::as_str),
                        url: field("url"),
                        connector_id: None,
                    };
                    hosted_tool_def(
                        o.unwrap_or(&Map::new()),
                        "input_schema",
                        "mcp",
                        mcp,
                        join_idx("/mcp_servers", i),
                    )
                });
            declared.chain(servers).collect()
        }
        Surface::GenerateContent => tools
            .iter()
            .enumerate()
            .flat_map(|(i, t)| gemini_tool_defs(i, t))
            .collect(),
        Surface::TextCompletion | Surface::Embeddings => Vec::new(),
    }
}

pub(super) struct Frame {
    lines: Vec<String>,
    data_at: Vec<usize>,
    pub(super) json: Value,
}

impl Frame {
    pub(super) fn parse(chunk: &Bytes) -> Option<Frame> {
        let text = std::str::from_utf8(chunk).ok()?;
        let lines: Vec<String> = text.split('\n').map(str::to_owned).collect();
        let data_at: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter(|(_, line)| line.trim_end_matches('\r').starts_with("data:"))
            .map(|(i, _)| i)
            .collect();
        let payload = if data_at.is_empty() {
            text.trim().to_owned()
        } else {
            data_at
                .iter()
                .filter_map(|i| lines.get(*i))
                .map(|line| data_payload(line))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let json = serde_json::from_str(&payload).ok()?;
        Some(Frame {
            lines,
            data_at,
            json,
        })
    }

    pub(super) fn render(&self) -> Result<Bytes, EditError> {
        let body = serde_json::to_string(&self.json).map_err(|_| chunk_error())?;
        let Some(first) = self.data_at.first() else {
            return Ok(Bytes::from(body));
        };
        let rendered = self
            .lines
            .iter()
            .enumerate()
            .filter_map(|(i, line)| {
                if i == *first {
                    let cr = if line.ends_with('\r') { "\r" } else { "" };
                    return Some(format!("data: {body}{cr}"));
                }
                (!self.data_at.contains(&i)).then(|| line.clone())
            })
            .collect::<Vec<_>>()
            .join("\n");
        Ok(Bytes::from(rendered))
    }
}

fn data_payload(line: &str) -> &str {
    let rest = line
        .trim_end_matches('\r')
        .strip_prefix("data:")
        .unwrap_or(line);
    rest.strip_prefix(' ').unwrap_or(rest)
}

pub(super) struct Slot {
    parent: String,
    key: &'static str,
    text: String,
    index: u32,
}

pub(super) struct ChunkScan {
    pub(super) slots: Vec<Slot>,
    pub(super) finished: bool,
}

fn index_of(value: Option<&Value>, fallback: usize) -> u32 {
    value
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or_else(|| u32::try_from(fallback).unwrap_or(u32::MAX))
}

fn slot_of(parent: String, key: &'static str, holder: &Value, index: u32) -> Option<Slot> {
    let text = holder.get(key)?.as_str()?;
    Some(Slot {
        parent,
        key,
        text: text.to_owned(),
        index,
    })
}

fn non_null(value: Option<&Value>) -> bool {
    value.is_some_and(|v| !v.is_null())
}

pub(super) fn scan_chunk(surface: Surface, json: &Value) -> ChunkScan {
    match surface {
        Surface::Chat | Surface::TextCompletion => scan_choices(surface, json),
        Surface::Messages => scan_messages_event(json),
        Surface::Responses => scan_responses_event(json),
        Surface::GenerateContent => scan_candidates(json),
        Surface::Embeddings => ChunkScan {
            slots: Vec::new(),
            finished: false,
        },
    }
}

fn scan_choices(surface: Surface, json: &Value) -> ChunkScan {
    let mut slots = Vec::new();
    let mut finished = false;
    let mut first_delta = None;
    for (i, choice) in array_of(json, "choices").iter().enumerate() {
        finished |= non_null(choice.get("finish_reason"));
        let base = join_idx("/choices", i);
        let index = index_of(choice.get("index"), i);
        if surface == Surface::TextCompletion {
            slots.extend(slot_of(base, "text", choice, index));
            continue;
        }
        let Some(delta) = choice.get("delta").filter(|d| d.is_object()) else {
            continue;
        };
        let delta_path = join(&base, "delta");
        let found: Vec<Slot> = ["content", "refusal", "reasoning_content"]
            .into_iter()
            .filter_map(|key| slot_of(delta_path.clone(), key, delta, index))
            .collect();
        if found.is_empty() {
            first_delta.get_or_insert((delta_path, index));
        } else {
            slots.extend(found);
        }
    }
    if let Some((parent, index)) = first_delta.filter(|_| slots.is_empty() && finished) {
        slots.push(Slot {
            parent,
            key: "content",
            text: String::new(),
            index,
        });
    }
    ChunkScan { slots, finished }
}

fn scan_messages_event(json: &Value) -> ChunkScan {
    let kind = json.get("type").and_then(Value::as_str);
    let index = index_of(json.get("index"), 0);
    let mut slots = Vec::new();
    let mut finished = false;
    match kind {
        Some("content_block_delta") => {
            if let Some((delta, key)) =
                json.get("delta")
                    .and_then(|d| match d.get("type").and_then(Value::as_str) {
                        Some("text_delta") => Some((d, "text")),
                        Some("thinking_delta") => Some((d, "thinking")),
                        _ => None,
                    })
            {
                slots.extend(slot_of("/delta".to_owned(), key, delta, index));
            }
        }
        Some("content_block_start") => {
            if let Some((block, key)) = json.get("content_block").and_then(|b| {
                match b.get("type").and_then(Value::as_str) {
                    Some("text") => Some((b, "text")),
                    Some("thinking") => Some((b, "thinking")),
                    _ => None,
                }
            }) {
                slots.extend(slot_of("/content_block".to_owned(), key, block, index));
            }
        }
        Some("message_delta") => {
            finished = non_null(json.get("delta").and_then(|d| d.get("stop_reason")));
        }
        Some("message_stop") => finished = true,
        _ => {}
    }
    ChunkScan { slots, finished }
}

fn scan_responses_event(json: &Value) -> ChunkScan {
    let kind = json.get("type").and_then(Value::as_str);
    let index = index_of(json.get("output_index"), 0);
    let slots = match kind {
        Some(
            "response.output_text.delta"
            | "response.refusal.delta"
            | "response.reasoning_text.delta"
            | "response.reasoning_summary_text.delta",
        ) => slot_of(String::new(), "delta", json, index)
            .into_iter()
            .collect(),
        _ => Vec::new(),
    };
    let finished = matches!(
        kind,
        Some("response.completed" | "response.incomplete" | "response.failed")
    );
    ChunkScan { slots, finished }
}

fn scan_candidates(json: &Value) -> ChunkScan {
    let mut slots = Vec::new();
    let mut finished = false;
    for (i, candidate) in array_of(json, "candidates").iter().enumerate() {
        finished |= ["finishReason", "finish_reason"]
            .into_iter()
            .any(|k| non_null(candidate.get(k)));
        let index = index_of(candidate.get("index"), i);
        let parts_path = join(&join(&join_idx("/candidates", i), "content"), "parts");
        let Some(content) = candidate.get("content") else {
            continue;
        };
        for (j, part) in array_of(content, "parts").iter().enumerate() {
            slots.extend(slot_of(join_idx(&parts_path, j), "text", part, index));
        }
    }
    ChunkScan { slots, finished }
}

fn write_slot(json: &mut Value, slot: &Slot, text: &str) -> Result<(), EditError> {
    let parent = json
        .pointer_mut(&slot.parent)
        .and_then(Value::as_object_mut)
        .ok_or_else(chunk_error)?;
    parent.insert(slot.key.to_owned(), Value::String(text.to_owned()));
    Ok(())
}
