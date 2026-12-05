//! What the real-time transcription sessions of this crate share, per the Python reference
//! `litellm/llms/base_llm/realtime/transcription_protocol.py` (baseline `a713ed6bab`): reading the
//! client's OpenAI `session.update` (beta and GA layouts), decoding PCM16 appends, the OpenAI
//! events every adapter emits (speech started and stopped, the client's `error`), and queueing the
//! events an adapter emits itself beside the upstream's.

use std::sync::{Mutex, MutexGuard, PoisonError};

use base64::Engine;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::{malformed, refused};
use litellm_ports::provider::UpstreamError;
use litellm_ports::session::UpstreamEvent;
use litellm_protocol::realtime::ServerEvent;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

/// The session update events a transcription session takes.
pub(crate) const SESSION_UPDATES: [&str; 2] = ["session.update", "transcription_session.update"];
/// The input audio encodings that are PCM16.
pub(crate) const PCM16_ENCODINGS: [&str; 2] = ["pcm16", "audio/pcm"];
const SUPPORTED_TRANSCRIPTION_KEYS: [&str; 2] = ["model", "language"];

/// The most events an adapter itself emitted (session creation, refusals of client frames) that
/// the session engine has not read yet. A client whose frames produce events faster than they are
/// read past this cap has its session closed with an error, never buffered without bound and never
/// dropped silently.
pub const MAX_PENDING_CLIENT_EVENTS: usize = 64;

/// Queues an event the adapter emitted for the engine to read. Past [`MAX_PENDING_CLIENT_EVENTS`]
/// unread events the client frame is refused and the session ends: the engine cannot be made to
/// wait here, since it reads the events only between client frames.
pub(crate) fn pend(
    provider: &'static str,
    local: &mpsc::Sender<Value>,
    event: Value,
) -> Result<(), UpstreamError> {
    local.try_send(event).map_err(|full| {
        tracing::warn!(
            event = "realtime_transcription_client_events_overflow",
            provider,
            cap = MAX_PENDING_CLIENT_EVENTS,
            closed = matches!(full, mpsc::error::TrySendError::Closed(_)),
        );
        refused(UpstreamErrorClass::BadRequest)
    })
}

pub(crate) fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An OpenAI server event as the session engine reads it; an event that is not one is malformed.
pub(crate) fn event_of(value: Value) -> Result<UpstreamEvent, UpstreamError> {
    serde_json::from_str::<ServerEvent>(&value.to_string())
        .map(|event| UpstreamEvent::Event(Box::new(event)))
        .map_err(|_| malformed())
}

pub(crate) fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", ulid::Ulid::new().to_string().to_lowercase())
}

/// Why a client frame was not translated; the client reads it as an `error` event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refusal(pub(crate) String);

pub(crate) fn refusal(message: &str) -> Refusal {
    Refusal(message.to_owned())
}

pub(crate) fn client_error(Refusal(message): &Refusal) -> Value {
    json!({
        "type": "error",
        "event_id": new_id("event"),
        "error": {"type": "invalid_request_error", "message": message},
    })
}

pub(crate) fn speech_event(kind: &str, item_id: &str) -> Value {
    json!({"type": kind, "event_id": new_id("event"), "item_id": item_id})
}

/// The input audio format a session update asks for.
#[derive(Debug, Clone, Default)]
pub(crate) struct AudioFormat {
    /// The beta layout (`session.input_audio_format`), which names an encoding only.
    pub(crate) beta: bool,
    pub(crate) encoding: Option<String>,
    pub(crate) rate: Option<i64>,
    pub(crate) channels: Option<i64>,
}

impl AudioFormat {
    pub(crate) fn is_pcm16(&self) -> bool {
        self.encoding
            .as_deref()
            .is_some_and(|encoding| PCM16_ENCODINGS.contains(&encoding))
    }
}

/// What an adapter reads of a `session.update` (beta and GA layouts).
#[derive(Debug, Clone, Default)]
pub(crate) struct Update {
    pub(crate) session_type: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) audio_format: Option<AudioFormat>,
    pub(crate) language: Option<String>,
    pub(crate) unsupported: Vec<String>,
    pub(crate) turn_detection: Option<Map<String, Value>>,
    pub(crate) turn_detection_disabled: bool,
}

/// A JSON object, a missing or null value read as an empty one.
fn mapping(value: Option<&Value>, name: &str) -> Result<Map<String, Value>, Refusal> {
    match value {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(object)) => Ok(object.clone()),
        Some(_) => Err(Refusal(format!("{name} must be an object"))),
    }
}

fn string(value: Option<&Value>, name: &str) -> Result<Option<String>, Refusal> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(Refusal(format!("{name} must be a string"))),
    }
}

fn integer(value: Option<&Value>, name: &str) -> Result<Option<i64>, Refusal> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) if number.is_i64() => Ok(number.as_i64()),
        Some(_) => Err(Refusal(format!("{name} must be an integer"))),
    }
}

/// A present, non-null value.
fn present<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|value| !value.is_null())
}

pub(crate) fn parse_update(message: &Map<String, Value>) -> Result<Update, Refusal> {
    let session = mapping(message.get("session"), "session")?;
    if session.is_empty() {
        return Err(refusal("session.update requires a session object"));
    }
    let audio = mapping(session.get("audio"), "session.audio")?;
    let input = mapping(audio.get("input"), "session.audio.input")?;
    let beta = present(&session, "input_audio_transcription");
    let ga = present(&input, "transcription");
    if beta.is_some() && ga.is_some() {
        return Err(refusal(
            "input transcription must use either beta or GA layout",
        ));
    }
    let transcription = mapping(beta.or(ga), "input audio transcription")?;
    let session_type = string(session.get("type"), "session.type")?;
    let model = string(transcription.get("model"), "transcription model")?;
    let present_detection =
        session.contains_key("turn_detection") || input.contains_key("turn_detection");
    let detection = if session.contains_key("turn_detection") {
        session.get("turn_detection")
    } else {
        input.get("turn_detection")
    };
    let turn_detection = match detection {
        None | Some(Value::Null) => None,
        Some(value) => Some(mapping(Some(value), "turn_detection")?),
    };
    let mut unsupported: Vec<String> = transcription
        .keys()
        .filter(|key| !SUPPORTED_TRANSCRIPTION_KEYS.contains(&key.as_str()))
        .cloned()
        .collect();
    unsupported.sort();
    Ok(Update {
        session_type,
        model,
        audio_format: audio_format(&session, &input)?,
        language: string(transcription.get("language"), "language")?,
        unsupported,
        turn_detection_disabled: present_detection && turn_detection.is_none(),
        turn_detection,
    })
}

fn audio_format(
    session: &Map<String, Value>,
    input: &Map<String, Value>,
) -> Result<Option<AudioFormat>, Refusal> {
    let beta = present(session, "input_audio_format");
    let ga = present(input, "format");
    if beta.is_some() && ga.is_some() {
        return Err(refusal(
            "input audio format must use either beta or GA layout",
        ));
    }
    if let Some(beta) = beta {
        return Ok(Some(AudioFormat {
            beta: true,
            encoding: string(Some(beta), "session.input_audio_format")?,
            ..AudioFormat::default()
        }));
    }
    match ga {
        None => Ok(None),
        Some(Value::String(encoding)) => Ok(Some(AudioFormat {
            encoding: Some(encoding.clone()),
            ..AudioFormat::default()
        })),
        Some(format) => {
            let format = mapping(Some(format), "session.audio.input.format")?;
            Ok(Some(AudioFormat {
                beta: false,
                encoding: string(format.get("type"), "session.audio.input.format.type")?,
                rate: integer(format.get("rate"), "session.audio.input.format.rate")?,
                channels: integer(
                    format.get("channels"),
                    "session.audio.input.format.channels",
                )?,
            }))
        }
    }
}

/// Whether the update keeps the backend's own turn detection on: server VAD or no turn detection
/// type keeps it, an explicit `null` turns it off, any other turn detection is refused.
pub(crate) fn uses_server_vad(update: &Update, backend: &str) -> Result<bool, Refusal> {
    if update.turn_detection_disabled {
        return Ok(false);
    }
    let kind = update
        .turn_detection
        .as_ref()
        .and_then(|detection| detection.get("type"));
    match kind {
        None | Some(Value::Null) => Ok(true),
        Some(Value::String(kind)) if kind == "server_vad" => Ok(true),
        Some(_) => Err(Refusal(format!(
            "{backend} supports server_vad turn detection or null"
        ))),
    }
}

/// The PCM16 bytes of an append: a base64 string of complete samples, of at most
/// `max_encoded_bytes` characters when a backend caps the append.
pub(crate) fn decode_pcm16(
    audio: Option<&Value>,
    max_encoded_bytes: Option<usize>,
) -> Result<Bytes, Refusal> {
    let Some(Value::String(encoded)) = audio else {
        return Err(refusal("Audio must be a base64 string"));
    };
    if max_encoded_bytes.is_some_and(|max| encoded.len() > max) {
        return Err(refusal(
            "Audio append exceeds the four-second backlog limit",
        ));
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|_| refusal("Audio must be valid base64"))?;
    if decoded.len() % 2 != 0 {
        return Err(refusal("PCM16 audio must contain complete samples"));
    }
    Ok(Bytes::from(decoded))
}

/// The events of a session: the upstream's, translated in batches, and the events the adapter
/// itself emitted (`local`), which join them in the order they arise.
pub(crate) fn merged(
    upstream: BoxStream<'static, Vec<Result<UpstreamEvent, UpstreamError>>>,
    local: mpsc::Receiver<Value>,
) -> BoxStream<'static, Result<UpstreamEvent, UpstreamError>> {
    futures_util::stream::unfold((upstream, local), |(mut upstream, mut local)| async move {
        let batch = tokio::select! {
            biased;
            Some(event) = local.recv() => Some(vec![event_of(event)]),
            next = upstream.next() => next,
        };
        batch.map(|batch| (futures_util::stream::iter(batch), (upstream, local)))
    })
    .flatten()
    .boxed()
}
