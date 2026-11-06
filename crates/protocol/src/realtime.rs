//! OpenAI Realtime WebSocket events (`GET /v1/realtime`). Only the events the session engine
//! reads are typed (the client `session.update`, the server `response.done` and the input
//! transcription completion); every other event is kept verbatim in `Other` and forwarded
//! unchanged. Classification reads the `type` field only.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, value::RawValue};

use crate::{
    Extra, Nullable,
    common::{Tagged, parse_body, tagged_body, type_tag},
};

const SESSION_UPDATE: &str = "session.update";
const RESPONSE_DONE: &str = "response.done";
const TRANSCRIPTION_COMPLETED: &str = "conversation.item.input_audio_transcription.completed";

#[derive(Clone, Debug)]
pub enum ClientEvent {
    SessionUpdate(SessionUpdate),
    Other(Box<RawValue>),
}

#[derive(Clone, Debug)]
pub enum ServerEvent {
    ResponseDone(ResponseDone),
    TranscriptionCompleted(TranscriptionCompleted),
    Other(Box<RawValue>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionUpdate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event_id: Option<String>,
    /// The session configuration, forwarded as received.
    pub session: Value,
    #[serde(flatten)]
    pub extra: Extra,
}

/// The end of a response turn; its `usage` settles the turn.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResponseDone {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event_id: Option<String>,
    pub response: DoneResponse,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DoneResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// `completed`, `cancelled`, `failed`, `incomplete`, kept as sent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub usage: Nullable<Usage>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A turn's token usage, split by modality.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Usage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_token_details: Option<InputTokenDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_token_details: Option<OutputTokenDetails>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InputTokenDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OutputTokenDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<u64>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// The completion of an input-audio transcription, billed by the transcription model's own
/// `usage` (`type` is `tokens` or `duration`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranscriptionCompleted {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event_id: Option<String>,
    pub item_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_index: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
    #[serde(default, skip_serializing_if = "Nullable::is_absent")]
    pub usage: Nullable<TranscriptionUsage>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TranscriptionUsage {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_token_details: Option<InputTokenDetails>,
    #[serde(flatten)]
    pub extra: Extra,
}

tagged_body!(SessionUpdate, ResponseDone, TranscriptionCompleted);

impl Serialize for ClientEvent {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::SessionUpdate(body) => Tagged {
                kind: SESSION_UPDATE,
                body,
            }
            .serialize(serializer),
            Self::Other(raw) => raw.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ClientEvent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        match type_tag::<D::Error>(&raw)?.as_deref() {
            Some(SESSION_UPDATE) => parse_body(&raw, "type").map(Self::SessionUpdate),
            _ => Ok(Self::Other(raw)),
        }
    }
}

impl Serialize for ServerEvent {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::ResponseDone(body) => Tagged {
                kind: RESPONSE_DONE,
                body,
            }
            .serialize(serializer),
            Self::TranscriptionCompleted(body) => Tagged {
                kind: TRANSCRIPTION_COMPLETED,
                body,
            }
            .serialize(serializer),
            Self::Other(raw) => raw.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ServerEvent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        match type_tag::<D::Error>(&raw)?.as_deref() {
            Some(RESPONSE_DONE) => parse_body(&raw, "type").map(Self::ResponseDone),
            Some(TRANSCRIPTION_COMPLETED) => {
                parse_body(&raw, "type").map(Self::TranscriptionCompleted)
            }
            _ => Ok(Self::Other(raw)),
        }
    }
}
