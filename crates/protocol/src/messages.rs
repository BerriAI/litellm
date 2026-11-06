//! Anthropic Messages (`POST /v1/messages`, `POST /v1/messages/count_tokens`), served by Anthropic
//! and by hosts that speak its wire format (Bedrock, Vertex AI, Azure AI Foundry).

use std::fmt;

use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{self, SeqAccess, Visitor},
};
use serde_json::{Value, value::RawValue};

use crate::{
    CitationsConfig, ContentSource, Extra, Nullable,
    common::{Tagged, parse_body, tagged_body, type_tag},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Request {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: u64,
    /// A string or an array of text blocks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<Box<RawValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Metadata>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_config: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_servers: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_management: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_geo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Request {
    /// Every field this type names (§7.4.3 rule 4).
    pub const KNOWN_FIELDS: &'static [&'static str] = &[
        "model",
        "messages",
        "max_tokens",
        "system",
        "metadata",
        "stop_sequences",
        "stream",
        "temperature",
        "top_k",
        "top_p",
        "tool_choice",
        "tools",
        "thinking",
        "output_config",
        "service_tier",
        "container",
        "mcp_servers",
        "context_management",
        "cache_control",
        "inference_geo",
        "speed",
        "diagnostics",
    ];
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Metadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `auto`, `any`, `tool` (with `name`) or `none`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolChoice {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disable_parallel_tool_use: Option<bool>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThinkingConfig {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CacheControl {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A custom tool (`kind` absent or `"custom"`, with `input_schema`) or a server tool such as
/// `web_search_20250305`, which carries neither `input_schema` nor, for toolsets, `name`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_schema: Option<Box<RawValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Tool {
    pub fn is_custom(&self) -> bool {
        matches!(self.kind.as_deref(), None | Some("custom"))
    }
}

/// A request message. `content` stays raw JSON so a large turn is parsed once and forwarded
/// byte-for-byte; [`Message::parsed_content`] types it for the paths that look inside.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: Box<RawValue>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Message {
    pub fn parsed_content(&self) -> Result<Content, serde_json::Error> {
        serde_json::from_str(self.content.get())
    }
}

/// Message content: a string or an array of blocks. Deserialized by hand: the blocks hold
/// `RawValue` payloads, which an untagged enum would buffer and break.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

impl<'de> Deserialize<'de> for Content {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ContentVisitor)
    }
}

struct ContentVisitor;

impl<'de> Visitor<'de> for ContentVisitor {
    type Value = Content;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a string or an array of content blocks")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Content, E> {
        Ok(Content::Text(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Content, E> {
        Ok(Content::Text(value))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Content, A::Error> {
        let mut blocks = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 12));
        while let Some(block) = seq.next_element::<ContentBlock>()? {
            blocks.push(block);
        }
        Ok(Content::Blocks(blocks))
    }
}

/// A content block of a request message or a response. Block types this gateway does not read
/// (server tool results, `container_upload`, future types) are kept verbatim in `Other`. Each
/// block is read once as text, its `type` peeked, then the typed body built from that text.
#[derive(Clone, Debug)]
pub enum ContentBlock {
    Text(TextBlock),
    Image(ImageBlock),
    Document(DocumentBlock),
    SearchResult(SearchResultBlock),
    ToolUse(ToolUseBlock),
    ToolResult(ToolResultBlock),
    ServerToolUse(ServerToolUseBlock),
    Thinking(ThinkingBlock),
    RedactedThinking(RedactedThinkingBlock),
    Other(Box<RawValue>),
}

/// `citations` stays in `extra`: requests omit it and responses send an array or `null`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextBlock {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageBlock {
    pub source: ContentSource,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocumentBlock {
    pub source: ContentSource,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub citations: Option<CitationsConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchResultBlock {
    pub source: String,
    pub title: String,
    pub content: Box<RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub citations: Option<CitationsConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolUseBlock {
    pub id: String,
    pub name: String,
    pub input: Box<RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolResultBlock {
    pub tool_use_id: String,
    /// A string or an array of content blocks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Box<RawValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ServerToolUseBlock {
    pub id: String,
    pub name: String,
    pub input: Box<RawValue>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `signature` is only valid back to the provider family that produced it (§7.1).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThinkingBlock {
    pub thinking: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RedactedThinkingBlock {
    pub data: String,
    #[serde(flatten)]
    pub extra: Extra,
}

tagged_body!(
    TextBlock,
    ImageBlock,
    DocumentBlock,
    SearchResultBlock,
    ToolUseBlock,
    ToolResultBlock,
    ServerToolUseBlock,
    ThinkingBlock,
    RedactedThinkingBlock,
);

impl Serialize for ContentBlock {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Text(body) => tagged("text", body, serializer),
            Self::Image(body) => tagged("image", body, serializer),
            Self::Document(body) => tagged("document", body, serializer),
            Self::SearchResult(body) => tagged("search_result", body, serializer),
            Self::ToolUse(body) => tagged("tool_use", body, serializer),
            Self::ToolResult(body) => tagged("tool_result", body, serializer),
            Self::ServerToolUse(body) => tagged("server_tool_use", body, serializer),
            Self::Thinking(body) => tagged("thinking", body, serializer),
            Self::RedactedThinking(body) => tagged("redacted_thinking", body, serializer),
            Self::Other(raw) => raw.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        match type_tag::<D::Error>(&raw)?.as_deref() {
            Some("text") => parse_body(&raw, "type").map(Self::Text),
            Some("image") => parse_body(&raw, "type").map(Self::Image),
            Some("document") => parse_body(&raw, "type").map(Self::Document),
            Some("search_result") => parse_body(&raw, "type").map(Self::SearchResult),
            Some("tool_use") => parse_body(&raw, "type").map(Self::ToolUse),
            Some("tool_result") => parse_body(&raw, "type").map(Self::ToolResult),
            Some("server_tool_use") => parse_body(&raw, "type").map(Self::ServerToolUse),
            Some("thinking") => parse_body(&raw, "type").map(Self::Thinking),
            Some("redacted_thinking") => parse_body(&raw, "type").map(Self::RedactedThinking),
            Some(_) => Ok(Self::Other(raw)),
            None => Err(de::Error::missing_field("type")),
        }
    }
}

fn tagged<T: Serialize, S: Serializer>(
    kind: &'static str,
    body: &T,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    Tagged { kind, body }.serialize(serializer)
}

/// A non-streamed response, and the `message` of a `message_start` event (there `usage` may be
/// absent and `stop_reason` is `null`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Response {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub role: String,
    pub model: String,
    pub content: Vec<ContentBlock>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub stop_reason: Nullable<String>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub stop_sequence: Nullable<String>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub usage: Nullable<Usage>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Counts are cumulative. The API types the input and cache counts as `number or null`, so those
/// keep an explicit `null`; an absent count stays absent and is never invented as 0.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub input_tokens: Nullable<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub cache_creation_input_tokens: Nullable<u64>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub cache_read_input_tokens: Nullable<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A streamed event. Anthropic adds event types over time; an unknown one is kept verbatim in
/// `Other` so the stream is never aborted by it.
#[derive(Clone, Debug)]
pub enum StreamEvent {
    MessageStart(MessageStartEvent),
    ContentBlockStart(ContentBlockStartEvent),
    ContentBlockDelta(ContentBlockDeltaEvent),
    ContentBlockStop(ContentBlockStopEvent),
    MessageDelta(MessageDeltaEvent),
    MessageStop(MessageStopEvent),
    Ping(PingEvent),
    Error(ErrorEvent),
    Other(Box<RawValue>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MessageStartEvent {
    pub message: Response,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContentBlockStartEvent {
    pub index: u64,
    pub content_block: ContentBlock,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContentBlockDeltaEvent {
    pub index: u64,
    pub delta: Delta,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContentBlockStopEvent {
    pub index: u64,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MessageDeltaEvent {
    pub delta: MessageDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MessageStopEvent {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PingEvent {
    #[serde(flatten)]
    pub extra: Extra,
}

impl StreamEvent {
    /// Whether the event carries generated output: any block delta (design §8.3).
    pub fn carries_content(&self) -> bool {
        matches!(self, Self::ContentBlockDelta(_))
    }
}

/// A streamed `error` event, and the body of a non-streamed error response.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErrorEvent {
    pub error: ErrorBody,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErrorBody {
    #[serde(rename = "type")]
    pub kind: String,
    pub message: String,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MessageDelta {
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub stop_reason: Nullable<String>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub stop_sequence: Nullable<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

tagged_body!(
    MessageStartEvent,
    ContentBlockStartEvent,
    ContentBlockDeltaEvent,
    ContentBlockStopEvent,
    MessageDeltaEvent,
    MessageStopEvent,
    PingEvent,
    ErrorEvent,
);

impl Serialize for StreamEvent {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::MessageStart(body) => tagged("message_start", body, serializer),
            Self::ContentBlockStart(body) => tagged("content_block_start", body, serializer),
            Self::ContentBlockDelta(body) => tagged("content_block_delta", body, serializer),
            Self::ContentBlockStop(body) => tagged("content_block_stop", body, serializer),
            Self::MessageDelta(body) => tagged("message_delta", body, serializer),
            Self::MessageStop(body) => tagged("message_stop", body, serializer),
            Self::Ping(body) => tagged("ping", body, serializer),
            Self::Error(body) => tagged("error", body, serializer),
            Self::Other(raw) => raw.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for StreamEvent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        match type_tag::<D::Error>(&raw)?.as_deref() {
            Some("message_start") => parse_body(&raw, "type").map(Self::MessageStart),
            Some("content_block_start") => parse_body(&raw, "type").map(Self::ContentBlockStart),
            Some("content_block_delta") => parse_body(&raw, "type").map(Self::ContentBlockDelta),
            Some("content_block_stop") => parse_body(&raw, "type").map(Self::ContentBlockStop),
            Some("message_delta") => parse_body(&raw, "type").map(Self::MessageDelta),
            Some("message_stop") => parse_body(&raw, "type").map(Self::MessageStop),
            Some("ping") => parse_body(&raw, "type").map(Self::Ping),
            Some("error") => parse_body(&raw, "type").map(Self::Error),
            Some(_) => Ok(Self::Other(raw)),
            None => Err(de::Error::missing_field("type")),
        }
    }
}

/// The `delta` of a `content_block_delta` event; unknown delta types are kept verbatim.
#[derive(Clone, Debug)]
pub enum Delta {
    Text(TextDelta),
    InputJson(InputJsonDelta),
    Thinking(ThinkingDelta),
    Signature(SignatureDelta),
    Citations(CitationsDelta),
    Other(Box<RawValue>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextDelta {
    pub text: String,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InputJsonDelta {
    pub partial_json: String,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThinkingDelta {
    pub thinking: String,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignatureDelta {
    pub signature: String,
    #[serde(flatten)]
    pub extra: Extra,
}

/// One citation to append to the current text block's `citations`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CitationsDelta {
    pub citation: Value,
    #[serde(flatten)]
    pub extra: Extra,
}

tagged_body!(
    TextDelta,
    InputJsonDelta,
    ThinkingDelta,
    SignatureDelta,
    CitationsDelta,
);

impl Serialize for Delta {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Text(body) => tagged("text_delta", body, serializer),
            Self::InputJson(body) => tagged("input_json_delta", body, serializer),
            Self::Thinking(body) => tagged("thinking_delta", body, serializer),
            Self::Signature(body) => tagged("signature_delta", body, serializer),
            Self::Citations(body) => tagged("citations_delta", body, serializer),
            Self::Other(raw) => raw.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for Delta {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        match type_tag::<D::Error>(&raw)?.as_deref() {
            Some("text_delta") => parse_body(&raw, "type").map(Self::Text),
            Some("input_json_delta") => parse_body(&raw, "type").map(Self::InputJson),
            Some("thinking_delta") => parse_body(&raw, "type").map(Self::Thinking),
            Some("signature_delta") => parse_body(&raw, "type").map(Self::Signature),
            Some("citations_delta") => parse_body(&raw, "type").map(Self::Citations),
            Some(_) => Ok(Self::Other(raw)),
            None => Err(de::Error::missing_field("type")),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CountTokensRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<Box<RawValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_config: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl CountTokensRequest {
    /// Every field this type names (§7.4.3 rule 4).
    pub const KNOWN_FIELDS: &'static [&'static str] = &[
        "model",
        "messages",
        "system",
        "tools",
        "tool_choice",
        "thinking",
        "output_config",
        "cache_control",
        "speed",
    ];
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CountTokensResponse {
    pub input_tokens: u64,
    #[serde(flatten)]
    pub extra: Extra,
}
