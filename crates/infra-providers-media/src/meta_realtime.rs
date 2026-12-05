//! Meta Muse Voice real-time transcription (`muse-voice-transcribe-1.0`) as a
//! [`RealtimeProvider`], per the Python reference `litellm/llms/meta/realtime/transformation.py`,
//! `litellm/types/llms/meta.py` and `litellm/llms/base_llm/realtime/transcription_protocol.py`
//! (baseline `a713ed6bab`, read 2026-12-05, not recorded against the vendor). Plan P5 Task 33c;
//! session billing per user ruling 2026-12-04 #30.
//!
//! The client speaks the OpenAI realtime transcription events. The first `session.update` becomes
//! the Muse handshake (the key as `authorization.accessToken`, a `Bearer` token; the audio
//! encoding from the sample rate, 16 or 24 kHz PCM16 mono; the deployment's model; `ENDPOINTING`
//! under server VAD, `PUSH_TO_TALK` when turn detection is `null`; cumulative partials; audio
//! progress on; the session's language as `languageBias`); a later update is ignored, as in the
//! reference. Audio goes upstream as binary frames of 80 ms, sent no faster than real time; an
//! append longer than a four-second backlog is refused; a commit flushes the remainder (and ends
//! the stream in push-to-talk), `input_audio_buffer.end` flushes and ends it. Audio before the
//! handshake is refused. Muse answers become OpenAI events: `session.created` for the handshake
//! answer, speech started and stopped, cumulative transcripts as deltas and the completion. A
//! frame the adapter cannot translate never goes upstream: the client reads an `error` event. An
//! unreadable Muse frame ends the session; a Muse `error` frame reaches the client as a fixed
//! message, never the vendor's text.
//!
//! Billing: a completion carries the audio seconds Muse reported processed (`audioProgress`)
//! since the previous completion, as `usage.type = duration`; as in the reference, a completion
//! with nothing new carries no usage, so its window settles on the session engine's own basis,
//! never at zero. The catalog prices the model by the second (`input_cost_per_second` under
//! `meta/muse-voice-transcribe-1.0`, so the deployment's upstream model is written with the
//! `meta/` prefix, which the adapter strips); a session is transcription-only whatever the client
//! asks (the session engine declares the shape for this provider) and each window is bounded at
//! its longest length at that price, an unpriced model refused at admission.
//!
//! The port is joined to the compat `meta_llama` adapter ([`joined`]), whose alias `meta` the
//! Python reference names: that adapter keeps describing, crediting and bounding every other
//! request. The session URL is the reference's default unless the deployment's base URL is a host
//! of its own, in which case that host (`wss`, or `https` made `wss`, no credentials, no
//! fragment) serves the fixed path `/v1/asr/realtime`.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use futures_util::future::BoxFuture;
use futures_util::{SinkExt, StreamExt};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::passthrough::headers::UpstreamHeaders;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::{malformed, refused};
use litellm_infra_providers_core::socket::fault_error;
use litellm_ports::config::DeploymentRow;
use litellm_ports::passthrough::{SocketMessage, UpstreamScope, UpstreamSocket};
use litellm_ports::provider::{
    Capabilities, CostBoundProvider, DeploymentView, FamilyPorts, FrozenRequest, Provider,
    ProviderId, ProviderPorts, ResolvedCredentials, TokenSourceError, UpstreamError,
    upstream_model_of,
};
use litellm_ports::session::{
    ClientFrameBytes, DialRequest, RealtimeProvider, SessionOpen, SocketDialer, UpstreamSession,
};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio::time::Instant;
use url::Url;

use crate::transcription::{
    MAX_PENDING_CLIENT_EVENTS, Refusal, SESSION_UPDATES, Update, client_error, decode_pcm16,
    event_of, locked, merged, new_id, parse_update, pend, refusal, speech_event, uses_server_vad,
};

/// The provider id the realtime port joins: the compat `meta_llama` adapter, whose alias is
/// `meta`.
pub const PROVIDER_ID: &str = "meta_llama";
/// The one model Muse Voice serves.
pub const MUSE_MODEL: &str = "muse-voice-transcribe-1.0";
/// The reference's default session URL.
pub const DEFAULT_URL: &str = "wss://api.meta.ai/v1/asr/realtime";
/// The host of the compat spec's default base URL (the Llama API); a deployment on it dials
/// [`DEFAULT_URL`].
const SPEC_HOST: &str = "api.llama.com";
const REALTIME_PATH: &str = "/v1/asr/realtime";
const MODEL_PREFIX: &str = "meta/";
const BACKEND: &str = "Muse Voice";
const PACKET_MS: usize = 80;
const MAX_AUDIO_BACKLOG_SECONDS: usize = 4;
const END_STREAM: &str = r#"{"type":"endStream"}"#;
const PROVIDER_ERROR_MESSAGE: &str = "Meta Muse realtime transcription failed";
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
/// The most turns whose emit state is kept; the oldest is dropped past it.
const TURN_LIMIT: usize = 128;
const BEARER: &str = "bearer";

/// The languages Muse Voice documents.
const LANGUAGES: [&str; 25] = [
    "Arabic",
    "Bengali",
    "Dutch",
    "English",
    "French",
    "German",
    "Hebrew",
    "Hindi",
    "Indonesian",
    "Italian",
    "Japanese",
    "Kannada",
    "Korean",
    "Malay",
    "Mandarin Chinese",
    "Marathi",
    "Polish",
    "Portuguese",
    "Spanish",
    "Tagalog",
    "Tamil",
    "Telugu",
    "Thai",
    "Turkish",
    "Vietnamese",
];
/// The language codes the reference maps to a documented language.
const LANGUAGE_CODES: [(&str, &str); 27] = [
    ("ar", "Arabic"),
    ("bn", "Bengali"),
    ("de", "German"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fil", "Tagalog"),
    ("fr", "French"),
    ("he", "Hebrew"),
    ("hi", "Hindi"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("iw", "Hebrew"),
    ("ja", "Japanese"),
    ("kn", "Kannada"),
    ("ko", "Korean"),
    ("ms", "Malay"),
    ("mr", "Marathi"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ta", "Tamil"),
    ("te", "Telugu"),
    ("th", "Thai"),
    ("tl", "Tagalog"),
    ("tr", "Turkish"),
    ("vi", "Vietnamese"),
    ("zh", "Mandarin Chinese"),
];

/// The Meta realtime port; every other part of the provider is the compat adapter's.
pub struct MetaRealtime {
    sockets: Arc<dyn SocketDialer>,
    compat: Arc<dyn CostBoundProvider>,
}

/// The compat `meta_llama` adapter's ports with the realtime session joined to them; the other
/// ports of `ports` are returned as they are.
pub fn joined(ports: Vec<ProviderPorts>, sockets: &Arc<dyn SocketDialer>) -> Vec<ProviderPorts> {
    ports
        .into_iter()
        .map(|port| {
            if port.provider().id().0 == PROVIDER_ID {
                join(port, Arc::clone(sockets))
            } else {
                port
            }
        })
        .collect()
}

/// `compat` joined with the realtime port: the compat adapter stays the base, the realtime port
/// is the one family it adds.
pub fn join(compat: ProviderPorts, sockets: Arc<dyn SocketDialer>) -> ProviderPorts {
    let realtime = Arc::new(MetaRealtime {
        sockets,
        compat: Arc::clone(&compat.bound),
    });
    let families = ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            realtime: Some(Arc::clone(&realtime) as Arc<dyn RealtimeProvider>),
            ..FamilyPorts::default()
        },
        bound: realtime,
    };
    compat.join(families)
}

impl Provider for MetaRealtime {
    fn id(&self) -> ProviderId {
        self.compat.id()
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        self.compat.capabilities(d)
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        self.compat.credentials_for(key)
    }

    fn takes_stored_api_key(&self) -> bool {
        self.compat.takes_stored_api_key()
    }

    fn host_credentials<'a>(
        &'a self,
        d: &'a DeploymentRow,
    ) -> Option<BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>>> {
        self.compat.host_credentials(d)
    }

    fn proven_zero_statuses(&self, d: &DeploymentView<'_>) -> BTreeSet<u16> {
        self.compat.proven_zero_statuses(d)
    }
}

impl CostBoundProvider for MetaRealtime {
    /// A session is bounded per window by the session engine; every request that reaches a cost
    /// bound is the compat adapter's.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        self.compat.bound(d, req, price)
    }
}

impl RealtimeProvider for MetaRealtime {
    fn connect<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        open: SessionOpen,
    ) -> BoxFuture<'a, Result<UpstreamSession, UpstreamError>> {
        Box::pin(async move {
            let upstream = upstream_model_of(d.row, d.captured_model);
            let model = normalized_model(&upstream);
            if model != MUSE_MODEL {
                tracing::debug!(event = "meta_realtime_model_refused");
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            let token = access_token(c)?;
            let request = DialRequest {
                url: session_url(d.base_url)?,
                headers: UpstreamHeaders {
                    forwarded: Vec::new(),
                    injected: Vec::new(),
                },
                credential_query: None,
                scope: match d.row.owner_org {
                    Some(_) => UpstreamScope::Org,
                    None => UpstreamScope::Global,
                },
                max_message_bytes: MAX_MESSAGE_BYTES,
            };
            let socket = tokio::select! {
                () = open.cancel.cancelled() => return Err(refused(UpstreamErrorClass::Connection)),
                dialed = self.sockets.dial(request) => dialed.map_err(fault_error)?,
            };
            Ok(session(socket, Translator::new(token)))
        })
    }
}

/// The model without the `meta/` prefix the catalog names it with.
pub fn normalized_model(model: &str) -> &str {
    model.strip_prefix(MODEL_PREFIX).unwrap_or(model).trim()
}

/// The session URL of a deployment whose base URL is `base`.
pub fn session_url(base: &Url) -> Result<Url, UpstreamError> {
    let misconfigured = || {
        tracing::error!(event = "meta_realtime_base_url_refused");
        refused(UpstreamErrorClass::Server)
    };
    if base.host_str() == Some(SPEC_HOST) {
        return Url::parse(DEFAULT_URL).map_err(|_| misconfigured());
    }
    let scheme = match base.scheme() {
        "wss" | "https" => "wss",
        _ => return Err(misconfigured()),
    };
    let Some(host) = base.host_str() else {
        return Err(misconfigured());
    };
    if !base.username().is_empty() || base.password().is_some() || base.fragment().is_some() {
        return Err(misconfigured());
    }
    let authority = match base.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_owned(),
    };
    Url::parse(&format!("{scheme}://{authority}{REALTIME_PATH}")).map_err(|_| misconfigured())
}

/// The Muse access token of the deployment's key: `Bearer <token>`, whichever way the key was
/// written. A credential of another kind or a blank key is refused before anything is dialed.
fn access_token(credentials: &ResolvedCredentials) -> Result<SecretValue, UpstreamError> {
    let ResolvedCredentials::Header { value, .. } = credentials else {
        tracing::error!(event = "meta_realtime_credential_kind_refused");
        return Err(refused(UpstreamErrorClass::Auth));
    };
    let raw = value.expose().trim();
    let token = match raw.split_once(char::is_whitespace) {
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case(BEARER) => rest.trim(),
        _ if raw.eq_ignore_ascii_case(BEARER) => "",
        _ => raw,
    };
    if token.is_empty() {
        return Err(refused(UpstreamErrorClass::Auth));
    }
    Ok(SecretValue::new(format!("Bearer {token}")))
}

/// A documented language, by its name (any case) or by the primary subtag of a language code.
pub fn normalize_language(language: &str) -> Option<&'static str> {
    let value = language.trim();
    if value.is_empty() {
        return None;
    }
    if let Some(name) = LANGUAGES
        .iter()
        .find(|name| name.eq_ignore_ascii_case(value))
    {
        return Some(name);
    }
    let normalized = value.replace('_', "-");
    let primary = normalized
        .split('-')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    LANGUAGE_CODES
        .iter()
        .find(|(code, _)| *code == primary)
        .map(|(_, name)| *name)
}

/// How Muse decides a turn has ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Endpointing,
    PushToTalk,
}

impl Mode {
    fn wire(self) -> &'static str {
        match self {
            Mode::Endpointing => "ENDPOINTING",
            Mode::PushToTalk => "PUSH_TO_TALK",
        }
    }
}

/// The session the handshake opened.
#[derive(Debug, Clone)]
struct Config {
    mode: Mode,
    sample_rate: usize,
    language: Option<&'static str>,
}

impl Config {
    fn bytes_per_second(&self) -> usize {
        self.sample_rate * 2
    }

    fn packet_bytes(&self) -> usize {
        self.bytes_per_second() * PACKET_MS / 1000
    }

    /// The longest base64 append: four seconds of audio.
    fn max_encoded_append_bytes(&self) -> usize {
        4 * (self.bytes_per_second() * MAX_AUDIO_BACKLOG_SECONDS).div_ceil(3)
    }

    fn handshake(&self, token: &SecretValue) -> String {
        let encoding = if self.sample_rate == 16_000 {
            "PCM_16KHZ"
        } else {
            "PCM_24KHZ"
        };
        let mut handshake = json!({
            "authorization": {"accessToken": token.expose()},
            "audioEncoding": encoding,
            "model": MUSE_MODEL,
            "mode": self.mode.wire(),
            "partialMode": "CUMULATIVE",
            "emitAudioProgress": true,
        });
        if let (Some(language), Some(object)) = (self.language, handshake.as_object_mut()) {
            object.insert("languageBias".to_owned(), json!([language]));
        }
        handshake.to_string()
    }

    fn session_created(&self, session_id: &str) -> Value {
        let mut transcription = Map::new();
        transcription.insert("model".to_owned(), json!(MUSE_MODEL));
        if let Some(language) = self.language {
            transcription.insert("language".to_owned(), json!(language));
        }
        let turn_detection = match self.mode {
            Mode::Endpointing => json!({"type": "server_vad"}),
            Mode::PushToTalk => Value::Null,
        };
        json!({
            "type": "session.created",
            "event_id": new_id("event"),
            "session": {
                "id": session_id,
                "object": "realtime.transcription_session",
                "type": "transcription",
                "audio": {"input": {
                    "format": {"type": "audio/pcm", "rate": self.sample_rate},
                    "transcription": transcription,
                    "turn_detection": turn_detection,
                }},
            },
        })
    }
}

/// The sample rate of the stream: PCM16 mono at 16 or 24 kHz, 24 kHz unless the update names one.
fn sample_rate(update: &Update) -> Result<usize, Refusal> {
    let Some(format) = &update.audio_format else {
        return Ok(24_000);
    };
    if format.beta {
        return if format.encoding.as_deref() == Some("pcm16") {
            Ok(24_000)
        } else {
            Err(refusal("Muse Voice requires pcm16 input audio"))
        };
    }
    if !format.is_pcm16() {
        return Err(refusal("Muse Voice requires audio/pcm input audio"));
    }
    if format.channels.is_some_and(|channels| channels != 1) {
        return Err(refusal("Muse Voice requires mono input audio"));
    }
    match format.rate {
        None | Some(24_000) => Ok(24_000),
        Some(16_000) => Ok(16_000),
        Some(_) => Err(refusal("Muse Voice supports PCM16 at 16000 Hz or 24000 Hz")),
    }
}

/// The session a client's first update asks for.
fn configure(update: &Update) -> Result<Config, Refusal> {
    if update
        .session_type
        .as_deref()
        .is_some_and(|kind| !matches!(kind, "transcription" | "realtime"))
    {
        return Err(refusal("Muse Voice supports transcription sessions only"));
    }
    if !update.unsupported.is_empty() {
        tracing::warn!(event = "meta_realtime_settings_ignored", settings = ?update.unsupported);
    }
    if update
        .model
        .as_deref()
        .is_some_and(|model| normalized_model(model) != MUSE_MODEL)
    {
        return Err(refusal("realtime session model cannot be changed"));
    }
    let language = update
        .language
        .as_deref()
        .map(|language| {
            normalize_language(language).ok_or_else(|| {
                if language.trim().is_empty() {
                    refusal("language must be non-empty")
                } else {
                    refusal("unsupported Muse Voice language")
                }
            })
        })
        .transpose()?;
    Ok(Config {
        mode: if uses_server_vad(update, BACKEND)? {
            Mode::Endpointing
        } else {
            Mode::PushToTalk
        },
        sample_rate: sample_rate(update)?,
        language,
    })
}

/// What one client frame becomes: the messages for Muse and the events for the client.
#[derive(Default)]
struct Outbound {
    upstream: Vec<SocketMessage>,
    client: Vec<Value>,
}

/// When the next audio frame may go: no faster than the audio's own duration since the stream
/// last caught up with real time (the reference's `pace_backend_send`).
#[derive(Debug, Default)]
struct Pacing {
    origin: Option<Instant>,
    sent: Duration,
}

impl Pacing {
    /// The wait before sending `bytes` of audio at `bytes_per_second`, counting them as sent.
    fn delay(&mut self, now: Instant, bytes: usize, bytes_per_second: usize) -> Duration {
        let behind = self.origin.is_none_or(|origin| now > origin + self.sent);
        let origin = match self.origin {
            Some(origin) if !behind => origin,
            _ => now.checked_sub(self.sent).unwrap_or(now),
        };
        let delay = (origin + self.sent).saturating_duration_since(now);
        self.origin = Some(origin);
        if bytes_per_second > 0 {
            self.sent += Duration::from_secs_f64(bytes as f64 / bytes_per_second as f64);
        }
        delay
    }
}

/// One turn's emit state, keyed by its Muse turn id.
#[derive(Debug, Default)]
struct Turn {
    item_id: String,
    started: bool,
    start_emitted: bool,
    latest_partial: Option<String>,
    emitted_partial: String,
    final_text: Option<String>,
    completed_emitted: bool,
    stopped: bool,
    stopped_emitted: bool,
}

impl Turn {
    fn finish(&mut self, transcript: String) {
        self.final_text = Some(transcript);
        self.stopped = true;
    }

    fn drain(&mut self, usage: &mut Billing) -> Vec<Value> {
        let mut events = Vec::new();
        let has_content = self.latest_partial.is_some() || self.final_text.is_some();
        if (self.started || has_content) && !self.start_emitted {
            self.start_emitted = true;
            events.push(speech_event(
                "input_audio_buffer.speech_started",
                &self.item_id,
            ));
        }
        if let (Some(latest), None) = (&self.latest_partial, &self.final_text) {
            let delta = latest
                .strip_prefix(self.emitted_partial.as_str())
                .unwrap_or_default();
            if !delta.is_empty() {
                events.push(json!({
                    "type": "conversation.item.input_audio_transcription.delta",
                    "event_id": new_id("event"),
                    "item_id": self.item_id,
                    "content_index": 0,
                    "delta": delta,
                }));
                self.emitted_partial.clone_from(latest);
            }
        }
        if self.stopped && !self.stopped_emitted {
            self.stopped_emitted = true;
            events.push(speech_event(
                "input_audio_buffer.speech_stopped",
                &self.item_id,
            ));
        }
        if let Some(transcript) = &self.final_text
            && self.stopped_emitted
            && !self.completed_emitted
        {
            self.completed_emitted = true;
            let mut event = json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": new_id("event"),
                "item_id": self.item_id,
                "content_index": 0,
                "transcript": transcript,
            });
            if let (Some(seconds), Some(object)) = (usage.take(), event.as_object_mut()) {
                object.insert(
                    "usage".to_owned(),
                    json!({"type": "duration", "seconds": seconds}),
                );
            }
            events.push(event);
        }
        events
    }
}

/// The audio Muse reported processed and the part of it no completion has billed yet.
#[derive(Debug, Default)]
struct Billing {
    processed_ms: f64,
    unbilled_seconds: f64,
}

impl Billing {
    fn progress(&mut self, processed_ms: f64) {
        if processed_ms > self.processed_ms {
            self.unbilled_seconds += (processed_ms - self.processed_ms) / 1000.0;
            self.processed_ms = processed_ms;
        }
    }

    /// The seconds the next completion bills; `None` when nothing new was processed.
    fn take(&mut self) -> Option<f64> {
        let seconds = std::mem::take(&mut self.unbilled_seconds);
        (seconds > 0.0).then_some(seconds)
    }
}

/// The upstream side of a session: the turns (at most [`TURN_LIMIT`], the oldest dropped first),
/// the active turn and the audio billed.
#[derive(Debug, Default)]
struct Turns {
    turns: HashMap<String, Turn>,
    order: VecDeque<String>,
    active: Option<String>,
    billing: Billing,
}

impl Turns {
    fn turn(&mut self, turn_id: &str) -> &mut Turn {
        if !self.turns.contains_key(turn_id) {
            self.order.push_back(turn_id.to_owned());
            if self.order.len() > TURN_LIMIT
                && let Some(oldest) = self.order.pop_front()
            {
                self.turns.remove(&oldest);
            }
        }
        self.turns
            .entry(turn_id.to_owned())
            .or_insert_with(|| Turn {
                item_id: turn_id.to_owned(),
                ..Turn::default()
            })
    }

    fn release(&mut self, turn_id: &str) {
        if self.active.as_deref() == Some(turn_id) {
            self.active = None;
        }
    }

    fn drain(&mut self, turn_id: &str) -> Vec<Value> {
        let Self { turns, billing, .. } = self;
        turns
            .get_mut(turn_id)
            .map(|turn| turn.drain(billing))
            .unwrap_or_default()
    }

    /// The turn a transcript belongs to: its own id, else the active turn, else (in push-to-talk
    /// only) a new one.
    fn transcript_turn(
        &mut self,
        frame: &Map<String, Value>,
        unnamed: bool,
        push_to_talk: bool,
    ) -> Result<String, UpstreamError> {
        if !unnamed {
            return turn_id(frame);
        }
        if let Some(active) = &self.active {
            return Ok(active.clone());
        }
        if !push_to_talk {
            tracing::warn!(event = "meta_realtime_transcript_outside_a_turn");
            return Err(malformed());
        }
        let id = new_id("item");
        self.active = Some(id.clone());
        Ok(id)
    }
}

/// A Muse turn id: a non-empty string or an integer, as text.
fn turn_id(message: &Map<String, Value>) -> Result<String, UpstreamError> {
    let id = match message.get("turnId") {
        Some(Value::String(id)) => id.trim().to_owned(),
        Some(Value::Number(id)) if id.is_i64() || id.is_u64() => id.to_string(),
        _ => String::new(),
    };
    if id.is_empty() {
        tracing::warn!(event = "meta_realtime_turn_id_unreadable");
        return Err(malformed());
    }
    Ok(id)
}

fn transcript(message: &Map<String, Value>) -> Result<String, UpstreamError> {
    message
        .get("transcript")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(malformed)
}

/// The state of one session on both sides of the adapter.
struct Translator {
    token: SecretValue,
    config: Option<Config>,
    pending_audio: BytesMut,
    end_stream_sent: bool,
    pacing: Pacing,
    turns: Turns,
}

impl Translator {
    fn new(token: SecretValue) -> Translator {
        Translator {
            token,
            config: None,
            pending_audio: BytesMut::new(),
            end_stream_sent: false,
            pacing: Pacing::default(),
            turns: Turns::default(),
        }
    }

    fn client_frame(&mut self, frame: &[u8]) -> Outbound {
        self.translate(frame).unwrap_or_else(|why| Outbound {
            upstream: Vec::new(),
            client: vec![client_error(&why)],
        })
    }

    fn require_config(&self) -> Result<&Config, Refusal> {
        self.config.as_ref().ok_or_else(|| {
            refusal("session.update must configure the Muse session before audio is sent")
        })
    }

    fn translate(&mut self, frame: &[u8]) -> Result<Outbound, Refusal> {
        let request = match serde_json::from_slice::<Value>(frame) {
            Ok(Value::Object(request)) => request,
            Ok(_) => return Err(refusal("message must be a JSON object")),
            Err(_) => return Err(refusal("invalid JSON object")),
        };
        let kind = request.get("type").and_then(Value::as_str).unwrap_or("");
        let mut out = Outbound::default();
        match kind {
            kind if SESSION_UPDATES.contains(&kind) => {
                if self.config.is_some() {
                    tracing::debug!(event = "meta_realtime_session_update_after_handshake");
                    return Ok(out);
                }
                let config = configure(&parse_update(&request)?)?;
                out.upstream
                    .push(SocketMessage::Text(config.handshake(&self.token)));
                self.config = Some(config);
            }
            "input_audio_buffer.append" => {
                let config = self.require_config()?;
                let packet = config.packet_bytes();
                let audio = decode_pcm16(
                    request.get("audio"),
                    Some(config.max_encoded_append_bytes()),
                )?;
                self.pending_audio.extend_from_slice(&audio);
                let whole = self.pending_audio.len() - self.pending_audio.len() % packet.max(1);
                let mut packets = self.pending_audio.split_to(whole).freeze();
                while !packets.is_empty() {
                    let take = packet.min(packets.len());
                    out.upstream
                        .push(SocketMessage::Binary(packets.split_to(take)));
                }
            }
            "input_audio_buffer.commit" => {
                let push_to_talk = self.require_config()?.mode == Mode::PushToTalk;
                self.flush(push_to_talk, &mut out);
            }
            "input_audio_buffer.end" => self.flush(true, &mut out),
            "input_audio_buffer.clear" => self.pending_audio.clear(),
            other => {
                tracing::debug!(event = "meta_realtime_client_event_not_sent", kind = other);
            }
        }
        Ok(out)
    }

    fn flush(&mut self, end_stream: bool, out: &mut Outbound) {
        let remainder: Bytes = self.pending_audio.split().freeze();
        if !remainder.is_empty() {
            out.upstream.push(SocketMessage::Binary(remainder));
        }
        if end_stream && !self.end_stream_sent {
            self.end_stream_sent = true;
            out.upstream
                .push(SocketMessage::Text(END_STREAM.to_owned()));
        }
    }

    /// The wait before an audio frame of `bytes` may go upstream.
    fn pace(&mut self, bytes: usize) -> Duration {
        let rate = self.config.as_ref().map_or(0, Config::bytes_per_second);
        self.pacing.delay(Instant::now(), bytes, rate)
    }

    /// The OpenAI events of one Muse frame; a frame that is not a readable Muse message is an
    /// unreadable answer that ends the session.
    fn upstream_frame(&mut self, message: SocketMessage) -> Result<Vec<Value>, UpstreamError> {
        let text = match message {
            SocketMessage::Text(text) => text,
            SocketMessage::Binary(bytes) => {
                String::from_utf8(bytes.to_vec()).map_err(|_| malformed())?
            }
        };
        let frame = match serde_json::from_str::<Value>(&text).map_err(|_| malformed())? {
            Value::Object(frame) => frame,
            _ => return Err(malformed()),
        };
        match frame.get("sessionId") {
            None | Some(Value::Null) => self.event(&frame),
            Some(Value::String(id)) if !id.trim().is_empty() => {
                let config = self.config.as_ref().ok_or_else(malformed)?;
                Ok(vec![config.session_created(id.trim())])
            }
            Some(_) => {
                tracing::warn!(event = "meta_realtime_handshake_answer_unreadable");
                Err(malformed())
            }
        }
    }

    fn event(&mut self, frame: &Map<String, Value>) -> Result<Vec<Value>, UpstreamError> {
        let push_to_talk = self
            .config
            .as_ref()
            .is_some_and(|config| config.mode == Mode::PushToTalk);
        let turns = &mut self.turns;
        let turn_id = match frame.get("type").and_then(Value::as_str) {
            Some("error") => {
                tracing::warn!(event = "meta_realtime_error");
                return Ok(vec![json!({
                    "type": "error",
                    "event_id": new_id("event"),
                    "error": {"type": "server_error", "message": PROVIDER_ERROR_MESSAGE},
                })]);
            }
            Some("audioProgress") => {
                let processed = frame
                    .get("audioProcessedMs")
                    .and_then(Value::as_f64)
                    .filter(|ms| ms.is_finite() && *ms >= 0.0)
                    .ok_or_else(malformed)?;
                turns.billing.progress(processed);
                return Ok(Vec::new());
            }
            Some("speechStart") => {
                let id = turn_id(frame)?;
                let turn = turns.turn(&id);
                if !turn.stopped {
                    turn.started = true;
                    turns.active = Some(id.clone());
                }
                id
            }
            Some("transcript") => {
                let text = transcript(frame)?;
                let unnamed = frame.get("turnId").is_none_or(Value::is_null);
                if text.is_empty() && unnamed && turns.active.is_none() {
                    return Ok(Vec::new());
                }
                let id = turns.transcript_turn(frame, unnamed, push_to_talk)?;
                let is_final = frame.get("final") == Some(&Value::Bool(true));
                let turn = turns.turn(&id);
                if is_final {
                    turn.finish(text);
                    turns.release(&id);
                } else if turn.final_text.is_none() {
                    turn.latest_partial = Some(text);
                }
                id
            }
            Some("speechEnd") => {
                let id = turn_id(frame)?;
                turns.turn(&id).stopped = true;
                id
            }
            Some("speechComplete") => {
                let text = transcript(frame)?;
                let id = turn_id(frame)?;
                turns.turn(&id).finish(text);
                turns.release(&id);
                id
            }
            _ => return Ok(Vec::new()),
        };
        Ok(turns.drain(&turn_id))
    }
}

/// The open session over `socket`: client frames are translated before they go upstream (audio
/// paced at real time), Muse frames before they reach the engine, and the events the adapter
/// itself emits (refusals of client frames) join the events in the order they arise.
fn session(socket: UpstreamSocket, translator: Translator) -> UpstreamSession {
    let UpstreamSocket { sink, events } = socket;
    let translator = Arc::new(Mutex::new(translator));
    let sink = Arc::new(tokio::sync::Mutex::new(sink));
    let (local, local_events) = mpsc::channel::<Value>(MAX_PENDING_CLIENT_EVENTS);
    let client = futures_util::sink::unfold(
        (Arc::clone(&translator), Arc::clone(&sink), local),
        |(translator, sink, local), frame: ClientFrameBytes| async move {
            let outbound = locked(&translator).client_frame(&frame.0);
            for event in outbound.client {
                pend(PROVIDER_ID, &local, event)?;
            }
            if !outbound.upstream.is_empty() {
                let mut socket = sink.lock().await;
                for message in outbound.upstream {
                    if let SocketMessage::Binary(audio) = &message {
                        let wait = locked(&translator).pace(audio.len());
                        if !wait.is_zero() {
                            tokio::time::sleep(wait).await;
                        }
                    }
                    socket.send(message).await.map_err(fault_error)?;
                }
            }
            Ok::<_, UpstreamError>((translator, sink, local))
        },
    );
    let reader = Arc::clone(&translator);
    let upstream = events
        .map(move |message| match message {
            Err(fault) => vec![Err(fault_error(fault))],
            Ok(message) => match locked(&reader).upstream_frame(message) {
                Ok(values) => values.into_iter().map(event_of).collect(),
                Err(error) => vec![Err(error)],
            },
        })
        .boxed();
    let closing = Arc::clone(&sink);
    UpstreamSession::new(
        Box::pin(client),
        merged(upstream, local_events),
        move || -> BoxFuture<'static, ()> {
            Box::pin(async move {
                if let Err(fault) = closing.lock().await.close().await {
                    tracing::debug!(event = "meta_realtime_close_failed", ?fault);
                }
            })
        },
    )
}
