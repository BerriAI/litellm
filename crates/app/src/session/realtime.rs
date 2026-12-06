//! The wire shapes of the OpenAI Realtime protocol and of Gemini Live (design §8.18.3 B table):
//! how their frames and events are told apart and how their usage becomes [`Usage`].

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::usage::detail::EndpointFamily;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::config::DeploymentRow;
use litellm_ports::session::UpstreamEvent;
use litellm_protocol::realtime::{self, ServerEvent};
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::{ClientFrameKind, SessionEndpoint, SessionOverrides, TurnEnd, UpstreamEventKind};
use litellm_domain::admission::models::Resolution;

use crate::auth::{Principal, resolve_requested_model};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::PipelineServices;
use crate::router::group_deployments;

/// Providers whose realtime upstream takes `turn_detection.create_response = false`.
const MANUAL_RESPONSE_PROVIDERS: [&str; 2] = ["openai", "azure"];

/// Providers whose realtime sessions only transcribe (Soniox `stt-rt-*`, Meta Muse Voice on
/// `meta_llama`): the session shape is the provider's, so no client query parameter can make one a
/// conversation (user ruling 2026-12-04).
const TRANSCRIPTION_ONLY_PROVIDERS: [&str; 2] = ["soniox", "meta_llama"];

/// The deployment's provider declares its realtime sessions transcription-only.
fn transcription_provider(d: &DeploymentRow) -> bool {
    TRANSCRIPTION_ONLY_PROVIDERS.contains(&d.provider.as_str())
}

/// What a transcription check is told of the session.
pub struct TranscriptionCx<'a> {
    pub principal: &'a Principal,
    pub model: ModelGroupId,
    pub request: RequestId,
}

/// The check that runs on the input transcription before the gateway starts a response itself
/// (§8.18.5.2, the guardrail `realtime_input_transcription`). A check that `inspects` the session
/// holds the response of every committed input back until the upstream reports its transcription,
/// and a refused or unreadable transcription never starts a response.
pub trait TranscriptionCheck: Send + Sync {
    fn inspects<'a>(&'a self, cx: &'a TranscriptionCx<'a>) -> BoxFuture<'a, bool>;

    fn allow<'a>(&'a self, cx: &'a TranscriptionCx<'a>, transcript: &'a str)
    -> BoxFuture<'a, bool>;
}

/// The check of a gateway with no transcription guardrail: everything passes.
#[derive(Debug, Clone, Copy, Default)]
pub struct AllowAll;

impl TranscriptionCheck for AllowAll {
    fn inspects<'a>(&'a self, _: &'a TranscriptionCx<'a>) -> BoxFuture<'a, bool> {
        Box::pin(std::future::ready(false))
    }

    fn allow<'a>(&'a self, _: &'a TranscriptionCx<'a>, _: &'a str) -> BoxFuture<'a, bool> {
        Box::pin(std::future::ready(true))
    }
}

fn json_frame(value: &Value) -> Bytes {
    Bytes::from(value.to_string())
}

/// The bytes a base64 string of `chars` characters decodes to, rounded down.
fn decoded_len(chars: usize) -> u64 {
    u64::try_from(chars / 4 * 3).unwrap_or(u64::MAX)
}

fn event_type(frame: &[u8]) -> Option<(Value, String)> {
    let value: Value = serde_json::from_slice(frame).ok()?;
    let kind = value.get("type")?.as_str()?.to_owned();
    Some((value, kind))
}

fn token(value: Option<u64>) -> u64 {
    value.unwrap_or(0)
}

pub(crate) fn realtime_usage(u: &realtime::Usage) -> Usage {
    let mut usage = Usage {
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    };
    match &u.input_token_details {
        Some(d) => {
            let cached = token(d.cached_tokens);
            usage.cache_read = cached;
            usage.input_uncached = token(d.text_tokens).saturating_sub(cached);
            usage.audio_in = token(d.audio_tokens);
            usage.image_in = token(d.image_tokens);
        }
        None => usage.input_uncached = token(u.input_tokens),
    }
    match &u.output_token_details {
        Some(d) => {
            usage.output_text = token(d.text_tokens);
            usage.audio_out = token(d.audio_tokens);
        }
        None => usage.output_text = token(u.output_tokens),
    }
    usage
}

fn transcription_usage(u: &realtime::TranscriptionUsage) -> Usage {
    let mut usage = Usage {
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    };
    if u.kind.as_deref() == Some("duration") {
        let seconds = u
            .seconds
            .and_then(|s| Decimal::try_from(s).ok())
            .and_then(|s| litellm_domain::money::Quantity::new(s).ok());
        if let Some(seconds) = seconds {
            usage.service.insert(ServiceUnit::AudioInSeconds, seconds);
        }
        return usage;
    }
    match &u.input_token_details {
        Some(d) => {
            usage.input_uncached = token(d.text_tokens);
            usage.audio_in = token(d.audio_tokens);
        }
        None => usage.audio_in = token(u.input_tokens),
    }
    usage.output_text = token(u.output_tokens);
    usage
}

/// The OpenAI Realtime protocol (`GET /v1/realtime`, `/v1/live/sessions`).
pub struct RealtimeEndpoint;

impl RealtimeEndpoint {
    fn intent(query: &[(String, String)]) -> Option<&str> {
        query
            .iter()
            .find(|(name, _)| name == "intent")
            .map(|(_, value)| value.as_str())
    }
}

impl SessionEndpoint for RealtimeEndpoint {
    const FAMILY: EndpointFamily = EndpointFamily::Realtime;
    const SERVES_TRANSCRIPTION: bool = true;

    fn model(query: &[(String, String)]) -> Option<&str> {
        query
            .iter()
            .find(|(name, _)| name == "model")
            .map(|(_, value)| value.as_str())
    }

    fn session_overrides(d: &DeploymentRow, query: &[(String, String)]) -> SessionOverrides {
        let transcription_only =
            transcription_provider(d) || Self::intent(query) == Some("transcription");
        SessionOverrides {
            max_response_output_tokens: d
                .params
                .max_response_output_tokens
                .map(|cap| u64::from(cap.get())),
            can_disable_auto_reply: !transcription_only
                && MANUAL_RESPONSE_PROVIDERS.contains(&d.provider.as_str()),
            transcription_only,
        }
    }

    fn session_setup(o: &SessionOverrides) -> Option<Bytes> {
        if o.transcription_only {
            return None;
        }
        let mut session = serde_json::Map::new();
        if let Some(cap) = o.max_response_output_tokens {
            session.insert("max_response_output_tokens".to_owned(), json!(cap));
        }
        if o.can_disable_auto_reply {
            session.insert(
                "turn_detection".to_owned(),
                json!({"type": "server_vad", "create_response": false}),
            );
        }
        if session.is_empty() {
            return None;
        }
        Some(json_frame(
            &json!({"type": "session.update", "session": session}),
        ))
    }

    fn classify_client(frame: &[u8]) -> ClientFrameKind {
        let Some((value, kind)) = event_type(frame) else {
            return ClientFrameKind::Invalid;
        };
        match kind.as_str() {
            "session.update" | "transcription_session.update" => ClientFrameKind::SessionUpdate,
            "input_audio_buffer.append" => ClientFrameKind::AudioAppend {
                bytes: decoded_len(
                    value
                        .get("audio")
                        .and_then(Value::as_str)
                        .map_or(0, str::len),
                ),
            },
            "input_audio_buffer.commit" => ClientFrameKind::AudioCommit,
            "response.create" => ClientFrameKind::ResponseCreate,
            "conversation.item.create" if is_user_text(&value) => ClientFrameKind::UserTextMessage,
            _ => ClientFrameKind::Other,
        }
    }

    fn rewrite_client(frame: Bytes, kind: ClientFrameKind, o: &SessionOverrides) -> Bytes {
        if kind != ClientFrameKind::SessionUpdate {
            return frame;
        }
        let Ok(mut value) = serde_json::from_slice::<Value>(&frame) else {
            return frame;
        };
        if let Some(session) = value.get_mut("session").and_then(Value::as_object_mut) {
            // A cap above the deployment's never gets here (`refuse_client`, user ruling
            // 2026-12-06, ruling 100): one the client asked for goes as asked, a missing or null one
            // is the cap.
            if let Some(cap) = o.max_response_output_tokens
                && session
                    .get("max_response_output_tokens")
                    .is_none_or(Value::is_null)
            {
                session.insert("max_response_output_tokens".to_owned(), json!(cap));
            }
            if o.can_disable_auto_reply
                && let Some(detection) = session
                    .get_mut("turn_detection")
                    .and_then(Value::as_object_mut)
            {
                detection.insert("create_response".to_owned(), json!(false));
            }
        }
        json_frame(&value)
    }

    fn classify_upstream(e: &UpstreamEvent) -> Vec<UpstreamEventKind> {
        let UpstreamEvent::Event(event) = e else {
            return vec![UpstreamEventKind::Other];
        };
        let kind = match event.as_ref() {
            ServerEvent::ResponseDone(done) => UpstreamEventKind::TurnDone(TurnEnd {
                usage: done.response.usage.value().map(realtime_usage),
                cancelled: done.response.status.as_deref() == Some("cancelled"),
            }),
            ServerEvent::TranscriptionCompleted(done) => UpstreamEventKind::TranscriptionDone {
                usage: done.usage.value().map(transcription_usage),
                transcript: done.transcript.clone(),
            },
            ServerEvent::Other(raw) => other_event(raw.get()),
        };
        vec![kind]
    }

    fn create_response() -> Bytes {
        json_frame(&json!({"type": "response.create"}))
    }

    fn refuse_client(frame: &[u8], kind: ClientFrameKind, o: &SessionOverrides) -> Option<Bytes> {
        if kind != ClientFrameKind::SessionUpdate {
            return None;
        }
        let cap = o.max_response_output_tokens?;
        let (value, _) = event_type(frame)?;
        let session = value.get("session").and_then(Value::as_object)?;
        let above = OUTPUT_CAP_FIELDS.into_iter().find(|name| {
            session
                .get(*name)
                .is_some_and(|asked| above_cap(asked, cap))
        })?;
        Some(json_frame(&json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": OUTPUT_CAP_REFUSED,
                "message": format!(
                    "session.{above} must be a number of tokens at most the model's limit of {cap}; the session keeps its previous settings"
                ),
            },
        })))
    }

    fn error_frame(code: &str, message: &str) -> Bytes {
        json_frame(&json!({
            "type": "error",
            "error": {"type": "gateway_error", "code": code, "message": message},
        }))
    }
}

/// The session fields a client caps a response's output tokens with.
const OUTPUT_CAP_FIELDS: [&str; 2] = ["max_response_output_tokens", "max_output_tokens"];

/// The code of the error event that refuses a `session.update` asking for more output tokens than
/// the deployment allows (user ruling 2026-12-06, ruling 100).
const OUTPUT_CAP_REFUSED: &str = "max_output_tokens_above_limit";

/// A client's output cap that is set and is not a number of tokens within `cap`.
fn above_cap(asked: &Value, cap: u64) -> bool {
    !asked.is_null() && asked.as_u64().is_none_or(|n| n > cap)
}

fn is_user_text(value: &Value) -> bool {
    let Some(item) = value.get("item") else {
        return false;
    };
    item.get("type").and_then(Value::as_str) == Some("message")
        && item.get("role").and_then(Value::as_str) == Some("user")
        && item
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts
                    .iter()
                    .any(|part| part.get("type").and_then(Value::as_str) == Some("input_text"))
            })
}

fn other_event(raw: &str) -> UpstreamEventKind {
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return UpstreamEventKind::Other;
    };
    match value.get("type").and_then(Value::as_str) {
        Some("response.created") => UpstreamEventKind::TurnStarted,
        Some("input_audio_buffer.committed") => UpstreamEventKind::AudioCommitted,
        Some("conversation.item.input_audio_transcription.delta") => {
            UpstreamEventKind::TranscriptionActivity
        }
        Some("response.audio.delta" | "response.output_audio.delta") => {
            UpstreamEventKind::OutputAudio {
                bytes: decoded_len(
                    value
                        .get("delta")
                        .and_then(Value::as_str)
                        .map_or(0, str::len),
                ),
            }
        }
        Some("error") => UpstreamEventKind::Error(
            value
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        ),
        _ => UpstreamEventKind::Other,
    }
}

/// Gemini Live (`/vertex_ai/live`): the events arrive as opaque JSON messages, and the usage of
/// a turn comes in `usageMetadata` (§8.18.3 B table; shape per
/// https://ai.google.dev/api/live, not yet recorded).
pub struct GeminiLiveEndpoint;

fn gemini_tokens(details: Option<&Value>, modality: &str) -> u64 {
    details
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|d| d.get("modality").and_then(Value::as_str) == Some(modality))
        .filter_map(|d| d.get("tokenCount").and_then(Value::as_u64))
        .sum()
}

fn gemini_usage(meta: &Value) -> Usage {
    let count = |name: &str| meta.get(name).and_then(Value::as_u64).unwrap_or(0);
    let prompt = meta.get("promptTokensDetails");
    let response = meta.get("responseTokensDetails");
    let cached = count("cachedContentTokenCount");
    let mut usage = Usage {
        usage_source: UsageSource::Upstream,
        cache_read: cached,
        ..Usage::default()
    };
    if prompt.is_some() {
        usage.input_uncached = gemini_tokens(prompt, "TEXT").saturating_sub(cached);
        usage.audio_in = gemini_tokens(prompt, "AUDIO");
        usage.image_in = gemini_tokens(prompt, "IMAGE");
    } else {
        usage.input_uncached = count("promptTokenCount").saturating_sub(cached);
    }
    if response.is_some() {
        usage.output_text = gemini_tokens(response, "TEXT");
        usage.audio_out = gemini_tokens(response, "AUDIO");
    } else {
        usage.output_text = count("responseTokenCount");
    }
    usage.output_reasoning = count("thoughtsTokenCount");
    usage
}

impl SessionEndpoint for GeminiLiveEndpoint {
    const FAMILY: EndpointFamily = EndpointFamily::Realtime;

    fn model(query: &[(String, String)]) -> Option<&str> {
        RealtimeEndpoint::model(query)
    }

    fn session_overrides(d: &DeploymentRow, _: &[(String, String)]) -> SessionOverrides {
        SessionOverrides {
            max_response_output_tokens: d
                .params
                .max_response_output_tokens
                .map(|cap| u64::from(cap.get())),
            can_disable_auto_reply: false,
            transcription_only: transcription_provider(d),
        }
    }

    fn session_setup(_: &SessionOverrides) -> Option<Bytes> {
        None
    }

    fn classify_client(frame: &[u8]) -> ClientFrameKind {
        let Ok(value) = serde_json::from_slice::<Value>(frame) else {
            return ClientFrameKind::Invalid;
        };
        let Some(object) = value.as_object() else {
            return ClientFrameKind::Invalid;
        };
        if object.contains_key("setup") {
            return ClientFrameKind::SessionUpdate;
        }
        if let Some(data) = value
            .pointer("/realtimeInput/audio/data")
            .and_then(Value::as_str)
        {
            return ClientFrameKind::AudioAppend {
                bytes: decoded_len(data.len()),
            };
        }
        if value.pointer("/clientContent/turns").is_some() {
            return ClientFrameKind::UserTextMessage;
        }
        ClientFrameKind::Other
    }

    fn rewrite_client(frame: Bytes, kind: ClientFrameKind, o: &SessionOverrides) -> Bytes {
        let Some(cap) = o.max_response_output_tokens else {
            return frame;
        };
        if kind != ClientFrameKind::SessionUpdate {
            return frame;
        }
        let Ok(mut value) = serde_json::from_slice::<Value>(&frame) else {
            return frame;
        };
        if let Some(setup) = value.get_mut("setup").and_then(Value::as_object_mut) {
            let config = setup.entry("generationConfig").or_insert_with(|| json!({}));
            if config.is_null() {
                *config = json!({});
            }
            // A cap above the deployment's never gets here (`refuse_client`, user ruling
            // 2026-12-06, ruling 100): one the client asked for goes as asked, a missing or null one
            // is the cap.
            if let Some(config) = config.as_object_mut()
                && config.get("maxOutputTokens").is_none_or(Value::is_null)
            {
                config.insert("maxOutputTokens".to_owned(), json!(cap));
            }
        }
        json_frame(&value)
    }

    fn refuse_client(frame: &[u8], kind: ClientFrameKind, o: &SessionOverrides) -> Option<Bytes> {
        if kind != ClientFrameKind::SessionUpdate {
            return None;
        }
        let cap = o.max_response_output_tokens?;
        let value: Value = serde_json::from_slice(frame).ok()?;
        let asked = value.pointer("/setup/generationConfig/maxOutputTokens")?;
        above_cap(asked, cap).then(|| {
            Self::error_frame(
                OUTPUT_CAP_REFUSED,
                &format!(
                    "setup.generationConfig.maxOutputTokens must be a number of tokens at most the model's limit of {cap}; the setup was not sent"
                ),
            )
        })
    }

    fn classify_upstream(e: &UpstreamEvent) -> Vec<UpstreamEventKind> {
        let UpstreamEvent::Event(event) = e else {
            return vec![UpstreamEventKind::Other];
        };
        let ServerEvent::Other(raw) = event.as_ref() else {
            return vec![UpstreamEventKind::Other];
        };
        let Ok(value) = serde_json::from_str::<Value>(raw.get()) else {
            return vec![UpstreamEventKind::Other];
        };
        let mut kinds = Vec::new();
        if let Some(meta) = value.get("usageMetadata") {
            kinds.push(UpstreamEventKind::UsageObserved(gemini_usage(meta)));
        }
        if let Some(parts) = value
            .pointer("/serverContent/modelTurn/parts")
            .and_then(Value::as_array)
        {
            kinds.push(UpstreamEventKind::TurnStarted);
            let audio: u64 = parts
                .iter()
                .filter_map(|p| p.pointer("/inlineData/data").and_then(Value::as_str))
                .map(|data| decoded_len(data.len()))
                .sum();
            if audio > 0 {
                kinds.push(UpstreamEventKind::OutputAudio { bytes: audio });
            }
        }
        if value.pointer("/serverContent/inputTranscription").is_some() {
            kinds.push(UpstreamEventKind::TranscriptionActivity);
        }
        let complete = value
            .pointer("/serverContent/turnComplete")
            .and_then(Value::as_bool)
            == Some(true);
        let interrupted = value
            .pointer("/serverContent/interrupted")
            .and_then(Value::as_bool)
            == Some(true);
        if complete || interrupted {
            kinds.push(UpstreamEventKind::TurnDone(TurnEnd {
                usage: None,
                cancelled: interrupted,
            }));
        }
        if kinds.is_empty() {
            kinds.push(UpstreamEventKind::Other);
        }
        kinds
    }

    fn create_response() -> Bytes {
        json_frame(&json!({"clientContent": {"turnComplete": true}}))
    }

    fn error_frame(code: &str, message: &str) -> Bytes {
        json_frame(&json!({"error": {"code": code, "message": message}}))
    }
}

/// The wire a session takes on a route that serves both families (`/v1/live/sessions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveWire {
    Realtime,
    GeminiLive,
}

/// Providers whose realtime port speaks Gemini Live.
const GEMINI_LIVE_PROVIDERS: [&str; 2] = ["gemini", "vertex_ai"];

/// The wire of the group `model` names for `principal`, from its deployments' providers. A group
/// that mixes the two wires cannot be served by one adapter and is refused.
pub fn live_wire<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    principal: &Principal,
    model: &str,
) -> Result<LiveWire, AppError> {
    let snapshot = svc.snapshot.load();
    let Resolution::Resolved(requested) = resolve_requested_model(&snapshot, principal, model)
    else {
        return Ok(LiveWire::Realtime);
    };
    let rows = group_deployments(&snapshot, principal, requested.group);
    let gemini = rows
        .iter()
        .filter(|row| GEMINI_LIVE_PROVIDERS.contains(&row.provider.as_str()))
        .count();
    match gemini {
        0 => Ok(LiveWire::Realtime),
        count if count == rows.len() => Ok(LiveWire::GeminiLive),
        _ => Err(AppError::InvalidRequest {
            reason: "the model group mixes realtime protocols".to_owned(),
        }),
    }
}
