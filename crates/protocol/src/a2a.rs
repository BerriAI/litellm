//! Agent2Agent (A2A) protocol 0.3 JSON-RPC payloads: the `message/send` and `message/stream`
//! params, the message and its parts, and the task the agent returns.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, value::RawValue};

use crate::{
    Extra, chat,
    common::{KindTagged, kind_tag, parse_body, tagged_body},
};

/// The `params` of `message/send` and `message/stream`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MessageSendParams {
    pub message: Message,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub configuration: Option<MessageSendConfiguration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl MessageSendParams {
    /// Every field this type names (§7.4.3 rule 4).
    pub const KNOWN_FIELDS: &'static [&'static str] = &["message", "configuration", "metadata"];
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MessageSendConfiguration {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accepted_output_modes: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub history_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub push_notification_config: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocking: Option<bool>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `kind` is `"message"` on the wire; it stays optional so a client that omits it is not rejected
/// and the message re-serializes as received.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Message {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub role: String,
    pub parts: Vec<Part>,
    pub message_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_task_ids: Option<Vec<String>>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A message or artifact part, discriminated by `kind`. A part without a known `kind` is kept
/// verbatim in `Other`.
#[derive(Clone, Debug)]
pub enum Part {
    Text(TextPart),
    File(FilePart),
    Data(DataPart),
    Other(Box<RawValue>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextPart {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FilePart {
    pub file: File,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `data` is an arbitrary JSON object, kept as received.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DataPart {
    pub data: Box<RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

tagged_body!(TextPart, FilePart, DataPart);

/// The file of a file part: inline base64 `bytes` or a `uri`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum File {
    Bytes(FileWithBytes),
    Uri(FileWithUri),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileWithBytes {
    pub bytes: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileWithUri {
    pub uri: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Serialize for Part {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Text(body) => KindTagged { kind: "text", body }.serialize(serializer),
            Self::File(body) => KindTagged { kind: "file", body }.serialize(serializer),
            Self::Data(body) => KindTagged { kind: "data", body }.serialize(serializer),
            Self::Other(raw) => raw.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for Part {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        match kind_tag::<D::Error>(&raw)?.as_deref() {
            Some("text") => parse_body(&raw, "kind").map(Self::Text),
            Some("file") => parse_body(&raw, "kind").map(Self::File),
            Some("data") => parse_body(&raw, "kind").map(Self::Data),
            Some(_) | None => Ok(Self::Other(raw)),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Task {
    pub id: String,
    pub context_id: String,
    pub status: TaskStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub history: Option<Vec<Message>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<Vec<Artifact>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    pub kind: String,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `state` is one of `submitted`, `working`, `input-required`, `completed`, `canceled`, `failed`,
/// `rejected`, `auth-required`, `unknown`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskStatus {
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Artifact {
    pub artifact_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parts: Vec<Part>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Vec<String>>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Deepest nesting of message parts the text extraction follows.
pub const MAX_PART_DEPTH: usize = 10;

/// The task states that end a task.
pub const TERMINAL_STATES: [&str; 4] = ["completed", "failed", "canceled", "rejected"];
/// The task states that say the agent did not do the work.
pub const FAILED_STATES: [&str; 3] = ["failed", "rejected", "canceled"];

/// A chat conversation an A2A message cannot carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unrepresentable;

/// An inline image: its mime type and base64 payload.
struct InlineImage {
    mime: String,
    bytes: String,
}

/// `data:<mime>;base64,<payload>` and nothing else: a remote address is never forwarded, the agent
/// would fetch a client-chosen URL.
fn inline_image(url: &chat::MediaUrl) -> Result<InlineImage, Unrepresentable> {
    let text = match url {
        chat::MediaUrl::Url(url) => url.as_str(),
        chat::MediaUrl::Params(params) => params.url.as_str(),
    };
    let rest = text.strip_prefix("data:").ok_or(Unrepresentable)?;
    let (head, payload) = rest.split_once(',').ok_or(Unrepresentable)?;
    let mime = head.strip_suffix(";base64").ok_or(Unrepresentable)?;
    let base64 = payload
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'='));
    if mime.is_empty() || payload.is_empty() || !base64 {
        return Err(Unrepresentable);
    }
    Ok(InlineImage {
        mime: mime.to_owned(),
        bytes: payload.to_owned(),
    })
}

/// The one `user` A2A message that carries a chat: every message with text becomes a
/// `role: text` line, an inline image becomes a file part. A tool call, a tool result, audio and
/// any other part, an empty conversation and a remote image address are refused.
pub fn message_of_chat(
    messages: &[chat::Message],
    message_id: &str,
) -> Result<Value, Unrepresentable> {
    use chat::{Content, ContentPart};
    if messages.is_empty() {
        return Err(Unrepresentable);
    }
    let mut lines = Vec::new();
    let mut images = Vec::new();
    for message in messages {
        if message.tool_calls.is_some() || message.tool_call_id.is_some() {
            return Err(Unrepresentable);
        }
        let content = message.parsed_content().map_err(|_| Unrepresentable)?;
        let text = match content {
            None => String::new(),
            Some(Content::Text(text)) => text,
            Some(Content::Parts(parts)) => {
                let mut text = String::new();
                for part in parts {
                    match part {
                        ContentPart::Text { text: piece, .. } => text.push_str(&piece),
                        ContentPart::ImageUrl { image_url, .. } => {
                            images.push(inline_image(&image_url)?);
                        }
                        _ => return Err(Unrepresentable),
                    }
                }
                text
            }
        };
        if !text.is_empty() {
            lines.push(format!("{}: {text}", message.role));
        }
    }
    if lines.is_empty() && images.is_empty() {
        return Err(Unrepresentable);
    }
    let mut parts = Vec::new();
    if !lines.is_empty() {
        parts.push(serde_json::json!({"kind": "text", "text": lines.join("\n")}));
    }
    parts.extend(images.iter().map(|image| {
        serde_json::json!({"kind": "file", "file": {"bytes": image.bytes, "mimeType": image.mime}})
    }));
    Ok(serde_json::json!({
        "kind": "message",
        "role": "user",
        "parts": parts,
        "messageId": message_id,
    }))
}

/// The JSON-RPC request of a chat: `message/send` waiting for the answer, or `message/stream`.
pub fn chat_request(message: Value, stream: bool, request_id: &str) -> Value {
    let (method, params) = if stream {
        ("message/stream", serde_json::json!({"message": message}))
    } else {
        (
            "message/send",
            serde_json::json!({"message": message, "configuration": {"blocking": true}}),
        )
    };
    serde_json::json!({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
}

/// The text of a message-like object: its text parts and nested parts up to [`MAX_PART_DEPTH`],
/// joined with a space.
fn parts_text(message: &Value, depth: usize) -> String {
    if depth >= MAX_PART_DEPTH {
        return String::new();
    }
    let Some(parts) = message.get("parts").and_then(Value::as_array) else {
        return String::new();
    };
    let mut pieces: Vec<String> = Vec::new();
    for part in parts {
        if part.get("kind").and_then(Value::as_str) == Some("text") {
            pieces.push(
                part.get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            );
        } else if part.get("parts").is_some() {
            let nested = parts_text(part, depth + 1);
            if !nested.is_empty() {
                pieces.push(nested);
            }
        }
    }
    pieces.join(" ")
}

fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(flag) => !flag,
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
        Value::Number(_) => false,
    }
}

/// The text of a JSON-RPC result, by the shapes the reference reads in this order: a message, a
/// nested message, a streamed artifact, a task's status message, a task's first artifact.
pub fn result_text(result: &serde_json::Map<String, Value>) -> String {
    let whole = Value::Object(result.clone());
    if result.contains_key("parts") {
        return parts_text(&whole, 0);
    }
    let present = |key: &str| result.get(key).filter(|value| !is_empty(value));
    if let Some(message) = present("message") {
        return parts_text(message, 0);
    }
    if let Some(artifact) = present("artifact").filter(|value| value.is_object()) {
        return parts_text(artifact, 0);
    }
    if let Some(status_message) = result
        .get("status")
        .filter(|status| status.is_object())
        .and_then(|status| status.get("message"))
        .filter(|message| !is_empty(message))
    {
        return parts_text(status_message, 0);
    }
    result
        .get("artifacts")
        .and_then(Value::as_array)
        .and_then(|artifacts| artifacts.first())
        .map(|first| parts_text(first, 0))
        .unwrap_or_default()
}

/// The task state of a result, when it is a task.
pub fn state_of(result: &serde_json::Map<String, Value>) -> Option<&str> {
    result.get("status")?.get("state")?.as_str()
}

/// The parameters of a chat request that an A2A message has no place for: an agent takes the
/// conversation and nothing else. `stream` and the gateway-level fields are not among them, and
/// `n` only when it asks for more than one choice.
pub fn unsent_params(req: &chat::Request) -> Vec<String> {
    const GATEWAY_LEVEL: [&str; 6] = [
        "stream",
        "stream_options",
        "user",
        "store",
        "metadata",
        "service_tier",
    ];
    [
        ("temperature", req.temperature.is_some()),
        ("top_p", req.top_p.is_some()),
        ("max_tokens", req.max_tokens.is_some()),
        ("max_completion_tokens", req.max_completion_tokens.is_some()),
        ("stop", req.stop.is_some()),
        ("tools", req.tools.is_some()),
        ("tool_choice", req.tool_choice.is_some()),
        ("response_format", req.response_format.is_some()),
        ("seed", req.seed.is_some()),
        ("reasoning_effort", req.reasoning_effort.is_some()),
    ]
    .iter()
    .filter(|(_, set)| *set)
    .map(|(name, _)| (*name).to_owned())
    .chain(req.extra.keys().cloned())
    .chain(req.n.is_some_and(|n| n != 1).then(|| "n".to_owned()))
    .filter(|name| !GATEWAY_LEVEL.contains(&name.as_str()))
    .collect()
}
