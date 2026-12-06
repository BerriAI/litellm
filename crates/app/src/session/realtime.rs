//! The wire shapes of the OpenAI Realtime protocol and of Gemini Live (design §8.18.3 B table):
//! how their frames and events are told apart and how their usage becomes [`Usage`].

use std::collections::BTreeSet;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::usage::detail::EndpointFamily;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::config::DeploymentRow;
use litellm_ports::session::{RealtimeHelper, UpstreamEvent};
use litellm_protocol::realtime::{self, ServerEvent};
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::{ClientFrameKind, SessionEndpoint, SessionOverrides, TurnEnd, UpstreamEventKind};
use litellm_domain::admission::models::Resolution;

use crate::auth::{Principal, resolve_requested_model};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{PipelineServices, is_data_url, reject_live_pointers};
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
            transcription_models: d.params.realtime_transcription_models.clone(),
        }
    }

    fn transcription_model(frame: &[u8]) -> Option<String> {
        let (value, _) = event_type(frame)?;
        TRANSCRIPTION_MODEL_PATHS
            .into_iter()
            .find_map(|path| value.pointer(path).and_then(Value::as_str))
            .map(str::to_owned)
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
        // A cap above the deployment's never gets here (`refuse_client`, user ruling 2026-12-06,
        // ruling 100): one the client asked for goes as asked, a missing or null one is the cap.
        if let Some(cap) = o.max_response_output_tokens
            && let Some(session) = value.get_mut("session").and_then(Value::as_object_mut)
            && session
                .get("max_response_output_tokens")
                .is_none_or(Value::is_null)
        {
            session.insert("max_response_output_tokens".to_owned(), json!(cap));
        }
        if o.can_disable_auto_reply {
            for path in TURN_DETECTION_PATHS {
                if let Some(detection) = value.pointer_mut(path).and_then(Value::as_object_mut) {
                    detection.insert("create_response".to_owned(), json!(false));
                }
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

    fn refuse_client(frame: &[u8], _: ClientFrameKind, o: &SessionOverrides) -> Option<Bytes> {
        let Some((value, event)) = event_type(frame) else {
            return Some(invalid_request(EVENT_REFUSED, "the event is not valid"));
        };
        realtime_refusal(&value, &event, o).map(|(code, message)| invalid_request(code, &message))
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

/// The code of the error that refuses a client event or message of a kind the dialect does not
/// carry (user ruling 2026-12-06, ruling 123).
const EVENT_REFUSED: &str = "unknown_event_type";

/// The code of the error that refuses a client frame or helper body with a field outside its
/// allowlist (user ruling 2026-12-06, ruling 123).
const FIELD_REFUSED: &str = "unknown_parameter";

/// Where a `session.update` turns the upstream's own start of responses on or off: the beta top
/// level and the GA `audio.input`.
const TURN_DETECTION_PATHS: [&str; 2] = ["/session/turn_detection", "/session/audio/input/turn_detection"];

/// The code of the error that refuses a `session.update` whose input transcription does not name
/// one of the deployment's `realtime_transcription_models` (ruling 132).
const TRANSCRIPTION_MODEL_REFUSED: &str = "transcription_model_not_allowed";

/// Where a `session.update` configures input transcription: the beta top level and the GA
/// `audio.input`.
const TRANSCRIPTION_PATHS: [&str; 2] = [
    "/session/input_audio_transcription",
    "/session/audio/input/transcription",
];

/// The model of each of [`TRANSCRIPTION_PATHS`].
const TRANSCRIPTION_MODEL_PATHS: [&str; 2] = [
    "/session/input_audio_transcription/model",
    "/session/audio/input/transcription/model",
];

/// Why a `session.update`'s input transcription is not forwarded (ruling 132): it is set (not
/// null) and does not name one of `allowed`, so it would bill a model the deployment does not
/// price. A transcription that names no model would run the upstream's default and is refused too.
fn transcription_refusal(value: &Value, allowed: &BTreeSet<String>) -> Option<String> {
    TRANSCRIPTION_PATHS.into_iter().find_map(|path| {
        let transcription = value.pointer(path).filter(|t| !t.is_null())?;
        let named = transcription.get("model").and_then(Value::as_str);
        if named.is_some_and(|model| allowed.contains(model)) {
            return None;
        }
        let field = format!("{}.model", path.trim_start_matches('/').replace('/', "."));
        Some(format!(
            "{field} must name one of the deployment's transcription models"
        ))
    })
}

/// An OpenAI Realtime `error` event of type `invalid_request_error`.
fn invalid_request(code: &str, message: &str) -> Bytes {
    json_frame(&json!({
        "type": "error",
        "error": {"type": "invalid_request_error", "code": code, "message": message},
    }))
}

/// Why an OpenAI Realtime client event is not forwarded: a type outside [`REALTIME_EVENTS`] or a
/// field outside its allowlist (user ruling 2026-12-06, ruling 123), or an output cap above the
/// deployment's in a `session.update` or a `response.create` (ruling 100).
fn realtime_refusal(
    value: &Value,
    event: &str,
    o: &SessionOverrides,
) -> Option<(&'static str, String)> {
    let Some((_, shape)) = REALTIME_EVENTS.iter().find(|(known, _)| *known == event) else {
        return Some((EVENT_REFUSED, format!("the event type {event} is not accepted")));
    };
    if let Some(path) = refused_field(value, *shape) {
        return Some((FIELD_REFUSED, field_not_accepted("", &path)));
    }
    if let Some(message) = transcription_refusal(value, &o.transcription_models) {
        return Some((TRANSCRIPTION_MODEL_REFUSED, message));
    }
    let cap = o.max_response_output_tokens?;
    let (scope, kept) = match event {
        "response.create" => ("response", "the response was not started"),
        _ => ("session", "the session keeps its previous settings"),
    };
    let fields = value.get(scope).and_then(Value::as_object)?;
    let above = OUTPUT_CAP_FIELDS
        .into_iter()
        .find(|name| fields.get(*name).is_some_and(|asked| above_cap(asked, cap)))?;
    Some((
        OUTPUT_CAP_REFUSED,
        format!(
            "{scope}.{above} must be a number of tokens at most the model's limit of {cap}; {kept}"
        ),
    ))
}

/// What a client value may hold (user ruling 2026-12-06, ruling 123). Client frames and helper
/// bodies reach the upstream under the deployment's credential, so every key is allowlisted; a key
/// outside the list is refused, never forwarded.
#[derive(Debug, Clone, Copy)]
enum Shape {
    /// Data the upstream reads as the client's own: a number, a flag, a schema, an audio format.
    Any,
    /// A string.
    Text,
    /// A string out of a closed set.
    OneOf(&'static [&'static str]),
    /// An inline `data:` URL, never a reference the upstream would fetch.
    Inline,
    /// An object holding only these keys.
    Keys(&'static [(&'static str, Shape)]),
    /// An array of values of one shape.
    Each(&'static Shape),
}

/// The path below `value` of its first field that `shape` does not allow (empty for `value`
/// itself), or `None` when every field is allowed. A null means "unset" and is allowed anywhere.
fn refused_field(value: &Value, shape: Shape) -> Option<String> {
    match (shape, value) {
        (_, Value::Null) | (Shape::Any, _) | (Shape::Text, Value::String(_)) => None,
        (Shape::OneOf(allowed), Value::String(text)) if allowed.contains(&text.as_str()) => None,
        (Shape::Inline, Value::String(text)) if is_data_url(text) => None,
        (Shape::Keys(keys), Value::Object(fields)) => fields.iter().find_map(|(name, inner)| {
            match keys.iter().find(|(allowed, _)| *allowed == name.as_str()) {
                Some((_, shape)) => {
                    refused_field(inner, *shape).map(|rest| format!(".{name}{rest}"))
                }
                None => Some(format!(".{name}")),
            }
        }),
        (Shape::Each(shape), Value::Array(items)) => {
            items.iter().enumerate().find_map(|(at, item)| {
                refused_field(item, *shape).map(|rest| format!("[{at}]{rest}"))
            })
        }
        _ => Some(String::new()),
    }
}

/// The message that names the refused field at `path` below `root`.
fn field_not_accepted(root: &str, path: &str) -> String {
    let field = format!("{root}{path}");
    format!("the field {} is not accepted", field.trim_start_matches('.'))
}

const ANY: Shape = Shape::Any;
const TEXT: Shape = Shape::Text;
const TEXTS: Shape = Shape::Each(&TEXT);

/// `turn_detection` (beta top level, GA `audio.input`): server or semantic VAD.
const TURN_DETECTION: Shape = Shape::Keys(&[
    ("type", TEXT),
    ("threshold", ANY),
    ("prefix_padding_ms", ANY),
    ("silence_duration_ms", ANY),
    ("idle_timeout_ms", ANY),
    ("create_response", ANY),
    ("interrupt_response", ANY),
    ("eagerness", TEXT),
]);

const NOISE_REDUCTION: Shape = Shape::Keys(&[("type", TEXT)]);

/// Input transcription. Its `model` is replaced or refused like every model the client names.
const TRANSCRIPTION: Shape = Shape::Keys(&[
    ("model", TEXT),
    ("language", TEXT),
    ("languages", TEXTS),
    ("prompt", TEXT),
    ("delay", TEXT),
    ("keywords", TEXTS),
]);

const AUDIO_INPUT: Shape = Shape::Keys(&[
    ("format", ANY),
    ("noise_reduction", NOISE_REDUCTION),
    ("transcription", TRANSCRIPTION),
    ("turn_detection", TURN_DETECTION),
]);

/// Output audio. A `voice` is a name: a custom voice object of the deployment's account is refused.
const AUDIO_OUTPUT: Shape = Shape::Keys(&[("format", ANY), ("voice", TEXT), ("speed", ANY)]);

const AUDIO: Shape = Shape::Keys(&[("input", AUDIO_INPUT), ("output", AUDIO_OUTPUT)]);

const RESPONSE_AUDIO: Shape = Shape::Keys(&[("output", AUDIO_OUTPUT)]);

const REASONING: Shape = Shape::Keys(&[("effort", TEXT)]);

/// A tool the model calls back through the client. A hosted tool (`mcp`: a server URL, its
/// headers, a connector of the deployment's account) is refused.
const FUNCTION_TOOL: Shape = Shape::Keys(&[
    ("type", Shape::OneOf(&["function"])),
    ("name", TEXT),
    ("description", TEXT),
    ("parameters", ANY),
]);

const TOOLS: Shape = Shape::Each(&FUNCTION_TOOL);

/// The session a `session.update`, a `transcription_session.update` or a client secret
/// configures: the GA keys, then the beta keys. A stored `prompt` of the deployment's account and
/// the server's own fields are refused.
const SESSION: Shape = Shape::Keys(&[
    ("type", TEXT),
    ("model", TEXT),
    ("instructions", TEXT),
    ("audio", AUDIO),
    ("include", TEXTS),
    ("max_output_tokens", ANY),
    ("output_modalities", TEXTS),
    ("parallel_tool_calls", ANY),
    ("reasoning", REASONING),
    ("tool_choice", ANY),
    ("tools", TOOLS),
    ("tracing", ANY),
    ("truncation", ANY),
    ("modalities", TEXTS),
    ("voice", TEXT),
    ("input_audio_format", ANY),
    ("output_audio_format", ANY),
    ("input_audio_transcription", TRANSCRIPTION),
    ("turn_detection", TURN_DETECTION),
    ("input_audio_noise_reduction", NOISE_REDUCTION),
    ("temperature", ANY),
    ("max_response_output_tokens", ANY),
    ("speed", ANY),
]);

/// A part of a conversation item. An image is inline (`data:`), never a URL the upstream fetches.
const CONTENT_PART: Shape = Shape::Keys(&[
    (
        "type",
        Shape::OneOf(&[
            "input_text",
            "input_audio",
            "input_image",
            "text",
            "output_text",
            "audio",
            "output_audio",
            "item_reference",
        ]),
    ),
    ("text", TEXT),
    ("audio", TEXT),
    ("transcript", TEXT),
    ("image_url", Shape::Inline),
    ("detail", TEXT),
    ("id", TEXT),
]);

const CONTENT_PARTS: Shape = Shape::Each(&CONTENT_PART);

/// A conversation item: a message, a function call or its output. Hosted-tool items (`mcp_*`) are
/// refused.
const ITEM: Shape = Shape::Keys(&[
    ("id", TEXT),
    (
        "type",
        Shape::OneOf(&[
            "message",
            "function_call",
            "function_call_output",
            "item_reference",
        ]),
    ),
    ("object", TEXT),
    ("status", TEXT),
    ("role", Shape::OneOf(&["user", "assistant", "system"])),
    ("content", CONTENT_PARTS),
    ("call_id", TEXT),
    ("name", TEXT),
    ("arguments", TEXT),
    ("output", TEXT),
]);

const ITEMS: Shape = Shape::Each(&ITEM);

/// The response a `response.create` starts: GA keys, then beta keys.
const RESPONSE: Shape = Shape::Keys(&[
    ("audio", RESPONSE_AUDIO),
    ("conversation", TEXT),
    ("input", ITEMS),
    ("instructions", TEXT),
    ("max_output_tokens", ANY),
    ("metadata", ANY),
    ("output_modalities", TEXTS),
    ("parallel_tool_calls", ANY),
    ("reasoning", REASONING),
    ("tool_choice", ANY),
    ("tools", TOOLS),
    ("modalities", TEXTS),
    ("voice", TEXT),
    ("output_audio_format", ANY),
    ("temperature", ANY),
    ("max_response_output_tokens", ANY),
]);

const BARE_EVENT: Shape = Shape::Keys(&[("type", TEXT), ("event_id", TEXT)]);

const ITEM_ID_EVENT: Shape = Shape::Keys(&[("type", TEXT), ("event_id", TEXT), ("item_id", TEXT)]);

const SESSION_EVENT: Shape =
    Shape::Keys(&[("type", TEXT), ("event_id", TEXT), ("session", SESSION)]);

/// The client events of the OpenAI Realtime wire, GA and beta, and `input_audio_buffer.end`, the
/// end of the audio stream the transcription-only adapters (Soniox, Meta Muse) take as in the
/// Python reference (user ruling 2026-12-06, ruling 123). Any other event type is refused.
const REALTIME_EVENTS: [(&str, Shape); 13] = [
    ("session.update", SESSION_EVENT),
    ("transcription_session.update", SESSION_EVENT),
    (
        "input_audio_buffer.append",
        Shape::Keys(&[("type", TEXT), ("event_id", TEXT), ("audio", TEXT)]),
    ),
    ("input_audio_buffer.commit", BARE_EVENT),
    ("input_audio_buffer.clear", BARE_EVENT),
    ("input_audio_buffer.end", BARE_EVENT),
    ("output_audio_buffer.clear", BARE_EVENT),
    (
        "conversation.item.create",
        Shape::Keys(&[
            ("type", TEXT),
            ("event_id", TEXT),
            ("previous_item_id", TEXT),
            ("item", ITEM),
        ]),
    ),
    ("conversation.item.retrieve", ITEM_ID_EVENT),
    ("conversation.item.delete", ITEM_ID_EVENT),
    (
        "conversation.item.truncate",
        Shape::Keys(&[
            ("type", TEXT),
            ("event_id", TEXT),
            ("item_id", TEXT),
            ("content_index", ANY),
            ("audio_end_ms", ANY),
        ]),
    ),
    (
        "response.create",
        Shape::Keys(&[("type", TEXT), ("event_id", TEXT), ("response", RESPONSE)]),
    ),
    (
        "response.cancel",
        Shape::Keys(&[("type", TEXT), ("event_id", TEXT), ("response_id", TEXT)]),
    ),
];

const EXPIRY: Shape = Shape::Keys(&[("anchor", Shape::OneOf(&["created_at"])), ("seconds", ANY)]);

/// `POST /v1/realtime/client_secrets`: the key's expiry and its session; a top-level `model` names
/// the group when the session does not.
const CLIENT_SECRET_BODY: Shape = Shape::Keys(&[
    ("model", TEXT),
    ("expires_after", EXPIRY),
    ("session", SESSION),
]);

const TRANSCRIPTION_KEY: Shape = Shape::Keys(&[("expires_at", EXPIRY)]);

/// `POST /v1/realtime/transcription_sessions` (the beta transcription session); a top-level
/// `model` names the group.
const TRANSCRIPTION_SESSION_BODY: Shape = Shape::Keys(&[
    ("model", TEXT),
    ("client_secret", TRANSCRIPTION_KEY),
    ("include", TEXTS),
    ("input_audio_format", ANY),
    ("input_audio_transcription", TRANSCRIPTION),
    ("input_audio_noise_reduction", NOISE_REDUCTION),
    ("turn_detection", TURN_DETECTION),
    ("modalities", TEXTS),
]);

/// Why a realtime helper body is not forwarded (user ruling 2026-12-06, ruling 123): a field
/// outside the allowlist of `client_secrets` or `transcription_sessions`, so the document that
/// goes upstream under the deployment's credential holds allowlisted fields only. An SDP offer
/// (`calls`) is not a JSON body.
pub(super) fn helper_body_refusal(helper: RealtimeHelper, body: &Value) -> Option<String> {
    let shape = match helper {
        RealtimeHelper::ClientSecret => CLIENT_SECRET_BODY,
        RealtimeHelper::TranscriptionSession => TRANSCRIPTION_SESSION_BODY,
        RealtimeHelper::Call => return None,
    };
    refused_field(body, shape).map(|path| field_not_accepted("", &path))
}

const BLOB: Shape = Shape::Keys(&[("mimeType", TEXT), ("data", TEXT)]);

const EMPTY: Shape = Shape::Keys(&[]);

/// A Live `thinkingConfig`; its budget is checked against the cap (`thinking_refusal`).
const LIVE_THINKING: Shape = Shape::Keys(&[("thinkingBudget", ANY), ("includeThoughts", ANY)]);

/// A Live `setup.generationConfig`. `candidateCount` is refused: more than one candidate multiplies
/// the output a turn's bound allows for.
const LIVE_GENERATION: Shape = Shape::Keys(&[
    ("maxOutputTokens", ANY),
    ("temperature", ANY),
    ("topP", ANY),
    ("topK", ANY),
    ("seed", ANY),
    ("presencePenalty", ANY),
    ("frequencyPenalty", ANY),
    ("responseModalities", TEXTS),
    ("speechConfig", ANY),
    ("mediaResolution", ANY),
    ("thinkingConfig", LIVE_THINKING),
    ("enableAffectiveDialog", ANY),
]);

const LIVE_INPUT_CONFIG: Shape = Shape::Keys(&[
    ("automaticActivityDetection", ANY),
    ("activityHandling", TEXT),
    ("turnCoverage", TEXT),
]);

/// A resumption `handle` names a stored session the caller cannot be shown to own: refused.
const LIVE_RESUMPTION: Shape = Shape::Keys(&[("transparent", ANY)]);

const LIVE_COMPRESSION: Shape = Shape::Keys(&[("slidingWindow", ANY), ("triggerTokens", ANY)]);

/// A Live `setup`. Its `systemInstruction` and `tools` also pass the generateContent gate
/// (`reject_live_pointers`).
const LIVE_SETUP: Shape = Shape::Keys(&[
    ("model", TEXT),
    ("generationConfig", LIVE_GENERATION),
    ("systemInstruction", ANY),
    ("tools", ANY),
    ("realtimeInputConfig", LIVE_INPUT_CONFIG),
    ("sessionResumption", LIVE_RESUMPTION),
    ("contextWindowCompression", LIVE_COMPRESSION),
    ("inputAudioTranscription", ANY),
    ("outputAudioTranscription", ANY),
    ("proactivity", Shape::Keys(&[("proactiveAudio", ANY)])),
]);

/// Live realtime input. The deprecated `mediaChunks` is refused: its audio is not counted toward
/// the window the way `audio` is.
const LIVE_INPUT: Shape = Shape::Keys(&[
    ("audio", BLOB),
    ("video", BLOB),
    ("text", TEXT),
    ("activityStart", EMPTY),
    ("activityEnd", EMPTY),
    ("audioStreamEnd", ANY),
]);

const LIVE_FUNCTION_RESPONSE: Shape = Shape::Keys(&[
    ("id", TEXT),
    ("name", TEXT),
    ("response", ANY),
    ("willContinue", ANY),
    ("scheduling", TEXT),
]);

const LIVE_FUNCTION_RESPONSES: Shape = Shape::Each(&LIVE_FUNCTION_RESPONSE);

/// The messages a Gemini Live client sends (user ruling 2026-12-06, ruling 123); a frame carries
/// exactly one. Any other message is refused.
const LIVE_MESSAGES: [(&str, Shape); 4] = [
    ("setup", LIVE_SETUP),
    (
        "clientContent",
        Shape::Keys(&[("turns", ANY), ("turnComplete", ANY)]),
    ),
    ("realtimeInput", LIVE_INPUT),
    (
        "toolResponse",
        Shape::Keys(&[("functionResponses", LIVE_FUNCTION_RESPONSES)]),
    ),
];

/// Why a Gemini Live client message is not forwarded: not exactly one known message, a field
/// outside its allowlist, or a content or tool the generateContent gate refuses (user ruling
/// 2026-12-06, ruling 123); or a `setup` output cap above the deployment's (ruling 100).
fn live_refusal(
    frame: &[u8],
    kind: ClientFrameKind,
    o: &SessionOverrides,
) -> Option<(&'static str, String)> {
    let one_message = || {
        Some((
            EVENT_REFUSED,
            "a message carries exactly one of setup, clientContent, realtimeInput or toolResponse"
                .to_owned(),
        ))
    };
    let Ok(Value::Object(fields)) = serde_json::from_slice::<Value>(frame) else {
        return one_message();
    };
    let mut messages = fields.iter();
    let (Some((name, body)), None) = (messages.next(), messages.next()) else {
        return one_message();
    };
    let Some((_, shape)) = LIVE_MESSAGES.iter().find(|(known, _)| *known == name.as_str()) else {
        return Some((EVENT_REFUSED, format!("the message {name} is not accepted")));
    };
    if let Some(path) = refused_field(body, *shape) {
        return Some((FIELD_REFUSED, field_not_accepted(name, &path)));
    }
    if !matches!(kind, ClientFrameKind::AudioAppend { .. })
        && let Err(reason) = reject_live_pointers(frame)
    {
        return Some((FIELD_REFUSED, reason));
    }
    let cap = o.max_response_output_tokens;
    let asked = body
        .pointer("/generationConfig/maxOutputTokens")
        .filter(|asked| !asked.is_null());
    if let (Some(cap), Some(asked)) = (cap, asked)
        && above_cap(asked, cap)
    {
        return Some((
            OUTPUT_CAP_REFUSED,
            format!(
                "setup.generationConfig.maxOutputTokens must be a number of tokens at most the model's limit of {cap}; the setup was not sent"
            ),
        ));
    }
    thinking_refusal(body, cap, asked)
}

/// The code of the error that refuses a Live `thinkingConfig` the turn bound cannot count
/// (ruling 132).
const THINKING_REFUSED: &str = "thinking_budget_above_limit";

/// Why a Live `setup.generationConfig.thinkingConfig` is not forwarded (ruling 132): it needs an
/// explicit `thinkingBudget` that, with the response's `maxOutputTokens` (the deployment cap when
/// unset, as `rewrite_client` fills it), stays within the deployment cap. The turn bound reserves
/// the cap at the dearest output price and Gemini bills thinking tokens as output tokens, so a
/// budget within it is counted; any other is refused, as is any thinking without a cap.
fn thinking_refusal(
    setup: &Value,
    cap: Option<u64>,
    asked: Option<&Value>,
) -> Option<(&'static str, String)> {
    let thinking = setup
        .pointer("/generationConfig/thinkingConfig")
        .filter(|thinking| !thinking.is_null())?;
    let budget = thinking.get("thinkingBudget").and_then(Value::as_u64);
    let within = cap.zip(budget).is_some_and(|(cap, budget)| {
        asked
            .map_or(Some(cap), Value::as_u64)
            .and_then(|output| output.checked_add(budget))
            .is_some_and(|total| total <= cap)
    });
    if within {
        return None;
    }
    let limit = cap.map_or_else(|| "the deployment's output cap".to_owned(), |cap| cap.to_string());
    Some((
        THINKING_REFUSED,
        format!(
            "setup.generationConfig.thinkingConfig needs a thinkingBudget that, with maxOutputTokens (the limit itself when unset), stays within {limit}; the setup was not sent"
        ),
    ))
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
            // Gemini Live transcription names no model: it is the session model's own.
            transcription_models: BTreeSet::new(),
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
        live_refusal(frame, kind, o).map(|(code, message)| Self::error_frame(code, &message))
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
