//! Soniox real-time transcription (`stt-rt-*`) as a [`RealtimeProvider`], per the Python
//! reference `litellm/llms/soniox/realtime/transformation.py` and
//! `litellm/llms/base_llm/realtime/transcription_protocol.py` (baseline `a713ed6bab`, read
//! 2026-12-04, not recorded against the vendor).
//!
//! The client speaks the OpenAI realtime transcription events. The adapter turns them into the
//! Soniox stream: one start request (the deployment's model, PCM16 at the session's sample rate,
//! mono, endpoint detection, the deployment's options), the audio as binary frames, `finalize` for
//! a commit or a clear, and an empty frame for the end of the stream, with a keepalive after five
//! idle seconds. Soniox tokens come back as OpenAI events: speech started and stopped,
//! transcription deltas and completions. Every completion carries the audio seconds Soniox
//! processed since the previous one (`usage.type = duration`), zero included, so the window it
//! ends settles on it (the reference leaves the usage out when nothing new was processed, which
//! would keep that window's whole reservation). A frame the adapter cannot translate never goes
//! upstream: the client reads an `error` event instead. An unreadable Soniox frame ends the
//! session.
//!
//! The session is transcription-only whatever the client asks: the session engine declares the
//! shape for this provider, and the client's query parameters never reach Soniox. The adapter has
//! no cost bound of its own, since a session is bounded per window by the session engine; it is
//! joined to the compat `soniox` adapter ([`joined`]), which keeps describing, crediting and
//! bounding every other request of the provider.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use base64::Engine;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::{SinkExt, StreamExt};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::passthrough::headers::UpstreamHeaders;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_core::exchange::{malformed, refused};
use litellm_infra_providers_core::socket::fault_error;
use litellm_ports::config::DeploymentRow;
use litellm_ports::passthrough::{SocketMessage, SocketSink, UpstreamScope, UpstreamSocket};
use litellm_ports::provider::{
    Capabilities, CostBoundProvider, DeploymentView, FamilyPorts, FrozenRequest, Provider,
    ProviderId, ProviderPorts, ResolvedCredentials, TokenSourceError, UpstreamError,
    upstream_model_of,
};
use litellm_ports::session::{
    ClientFrameBytes, DialRequest, RealtimeProvider, SessionOpen, SocketDialer, UpstreamEvent,
    UpstreamSession,
};
use litellm_protocol::realtime::ServerEvent;
use litellm_util::secret::SecretValue;
use serde_json::{Map, Number, Value, json};
use tokio::sync::mpsc;
use tokio::time::Instant;
use url::Url;

/// The provider id the realtime port joins.
pub const PROVIDER_ID: &str = "soniox";

/// The reference's default session URL.
const DEFAULT_URL: &str = "wss://stt-rt.soniox.com/transcribe-websocket";
/// The host of the compat spec's default base URL (the asynchronous API). A deployment on it has
/// no realtime base of its own and dials [`DEFAULT_URL`]; any other base is the session URL with
/// its scheme made a WebSocket scheme, as the reference treats an explicit `api_base`.
const ASYNC_HOST: &str = "api.soniox.com";
const DEFAULT_SAMPLE_RATE: u64 = 24_000;
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(5);
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
/// The most events the adapter itself emitted (session creation, refusals of client frames) that
/// the session engine has not read yet. A client whose frames produce events faster than they are
/// read past this cap has its session closed with an error, never buffered without bound and never
/// dropped silently.
pub const MAX_PENDING_CLIENT_EVENTS: usize = 64;
const FINALIZE: &str = r#"{"type":"finalize"}"#;
const KEEPALIVE: &str = r#"{"type":"keepalive"}"#;
const ENDPOINT_TOKEN: &str = "<end>";
const FINALIZED_TOKEN: &str = "<fin>";
const SESSION_UPDATES: [&str; 2] = ["session.update", "transcription_session.update"];
const PCM16_ENCODINGS: [&str; 2] = ["pcm16", "audio/pcm"];
const SUPPORTED_TRANSCRIPTION_KEYS: [&str; 2] = ["model", "language"];
const CHANGED_STREAM: &str = "Soniox realtime can't change the session once the stream has started";

/// The deployment options the reference reads from `litellm_params`, as deployment provider
/// parameters. Clients cannot set them.
const LANGUAGE_HINTS: &str = "language_hints";
const LANGUAGE_HINTS_STRICT: &str = "language_hints_strict";
const BOOL_OPTIONS: [&str; 3] = [
    LANGUAGE_HINTS_STRICT,
    "enable_language_identification",
    "enable_speaker_diarization",
];
const INT_OPTIONS: [&str; 2] = ["max_endpoint_delay_ms", "endpoint_latency_adjustment_level"];
const FLOAT_OPTION: &str = "endpoint_sensitivity";
const CONTEXT: &str = "context";
const TRANSLATION: &str = "translation";
const CLIENT_REFERENCE_ID: &str = "client_reference_id";

/// The Soniox realtime port; every other part of the provider is the compat adapter's.
pub struct SonioxRealtime {
    sockets: Arc<dyn SocketDialer>,
    compat: Arc<dyn CostBoundProvider>,
}

/// The compat `soniox` adapter's ports with the realtime session joined to them; the other ports
/// of `ports` are returned as they are.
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
    let realtime = Arc::new(SonioxRealtime {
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

impl Provider for SonioxRealtime {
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

impl CostBoundProvider for SonioxRealtime {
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

impl RealtimeProvider for SonioxRealtime {
    fn connect<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        open: SessionOpen,
    ) -> BoxFuture<'a, Result<UpstreamSession, UpstreamError>> {
        Box::pin(async move {
            let options = Options::from_params(d.provider_params)?;
            let (headers, credential_query) = dial_credentials(c)?;
            let request = DialRequest {
                url: session_url(d.base_url)?,
                headers,
                credential_query,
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
            let model = upstream_model_of(d.row, d.captured_model).into_owned();
            Ok(session(socket, Translator::new(model, options)))
        })
    }
}

/// The session URL of a deployment whose base URL is `base`.
fn session_url(base: &Url) -> Result<Url, UpstreamError> {
    if base.host_str() == Some(ASYNC_HOST) {
        return Url::parse(DEFAULT_URL).map_err(|_| refused(UpstreamErrorClass::Server));
    }
    let scheme = match base.scheme() {
        "wss" | "https" => "wss",
        "ws" | "http" => "ws",
        _ => return Err(refused(UpstreamErrorClass::Server)),
    };
    let mut url = base.clone();
    url.set_fragment(None);
    url.set_scheme(scheme)
        .map_err(|()| refused(UpstreamErrorClass::Server))?;
    Ok(url)
}

fn dial_credentials(
    credentials: &ResolvedCredentials,
) -> Result<(UpstreamHeaders, Option<(String, SecretValue)>), UpstreamError> {
    match credentials {
        ResolvedCredentials::Header { name, value } => Ok((
            UpstreamHeaders {
                forwarded: Vec::new(),
                injected: vec![(name.as_str().to_owned(), value.clone())],
            },
            None,
        )),
        ResolvedCredentials::Query { .. }
        | ResolvedCredentials::AwsSigV4(_)
        | ResolvedCredentials::OciSignature(_)
        | ResolvedCredentials::GcpToken(_)
        | ResolvedCredentials::AzureAd(_)
        | ResolvedCredentials::None => Err(refused(UpstreamErrorClass::Auth)),
    }
}

/// Queues an event the adapter emitted for the engine to read. Past [`MAX_PENDING_CLIENT_EVENTS`]
/// unread events the client frame is refused and the session ends: the engine cannot be made to
/// wait here, since it reads the events only between client frames.
fn pend(local: &mpsc::Sender<Value>, event: Value) -> Result<(), UpstreamError> {
    local.try_send(event).map_err(|full| {
        tracing::warn!(
            event = "soniox_realtime_client_events_overflow",
            cap = MAX_PENDING_CLIENT_EVENTS,
            closed = matches!(full, mpsc::error::TrySendError::Closed(_)),
        );
        refused(UpstreamErrorClass::BadRequest)
    })
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The open session over `socket`: client frames are translated before they go upstream, Soniox
/// frames before they reach the engine, and the events the adapter itself emits (the session
/// creation, refusals of client frames) join the events in the order they arise.
fn session(socket: UpstreamSocket, translator: Translator) -> UpstreamSession {
    let UpstreamSocket { sink, events } = socket;
    let translator = Arc::new(Mutex::new(translator));
    let sink = Arc::new(tokio::sync::Mutex::new(sink));
    let (local, local_events) = mpsc::channel::<Value>(MAX_PENDING_CLIENT_EVENTS);
    let keepalive = tokio::spawn(keepalive(Arc::downgrade(&sink), Arc::clone(&translator)));
    let client = futures_util::sink::unfold(
        (Arc::clone(&translator), Arc::clone(&sink), local),
        |(translator, sink, local), frame: ClientFrameBytes| async move {
            let outbound = locked(&translator).client_frame(&frame.0);
            for event in outbound.client {
                pend(&local, event)?;
            }
            if !outbound.upstream.is_empty() {
                let mut socket = sink.lock().await;
                for message in outbound.upstream {
                    socket.send(message).await.map_err(fault_error)?;
                }
                locked(&translator).last_sent = Instant::now();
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
    let merged = futures_util::stream::unfold(
        (upstream, local_events),
        |(mut upstream, mut local)| async move {
            let batch = tokio::select! {
                biased;
                Some(event) = local.recv() => Some(vec![event_of(event)]),
                next = upstream.next() => next,
            };
            batch.map(|batch| (futures_util::stream::iter(batch), (upstream, local)))
        },
    )
    .flatten()
    .boxed();
    let closing = Arc::clone(&sink);
    UpstreamSession::new(
        Box::pin(client),
        merged,
        move || -> BoxFuture<'static, ()> {
            Box::pin(async move {
                keepalive.abort();
                if let Err(fault) = closing.lock().await.close().await {
                    tracing::debug!(event = "soniox_realtime_close_failed", ?fault);
                }
            })
        },
    )
}

/// Sends a keepalive when nothing went upstream for [`KEEPALIVE_INTERVAL`], until the stream was
/// ended or the session is gone.
async fn keepalive(sink: Weak<tokio::sync::Mutex<SocketSink>>, translator: Arc<Mutex<Translator>>) {
    let mut ticks =
        tokio::time::interval_at(Instant::now() + KEEPALIVE_INTERVAL, KEEPALIVE_INTERVAL);
    loop {
        ticks.tick().await;
        let Some(sink) = sink.upgrade() else {
            return;
        };
        {
            let translator = locked(&translator);
            if translator.ended {
                return;
            }
            if translator.last_sent.elapsed() < KEEPALIVE_INTERVAL {
                continue;
            }
        }
        let sent = sink
            .lock()
            .await
            .send(SocketMessage::Text(KEEPALIVE.to_owned()))
            .await;
        if let Err(fault) = sent {
            tracing::debug!(event = "soniox_realtime_keepalive_stopped", ?fault);
            return;
        }
        locked(&translator).last_sent = Instant::now();
    }
}

fn event_of(value: Value) -> Result<UpstreamEvent, UpstreamError> {
    serde_json::from_str::<ServerEvent>(&value.to_string())
        .map(|event| UpstreamEvent::Event(Box::new(event)))
        .map_err(|_| malformed())
}

fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", ulid::Ulid::new().to_string().to_lowercase())
}

/// Why a client frame was not translated; the client reads it as an `error` event.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Refusal(String);

fn refusal(message: &str) -> Refusal {
    Refusal(message.to_owned())
}

fn client_error(Refusal(message): &Refusal) -> Value {
    json!({
        "type": "error",
        "event_id": new_id("event"),
        "error": {"type": "invalid_request_error", "message": message},
    })
}

/// The deployment's Soniox options.
#[derive(Debug, Clone, Default)]
struct Options {
    language_hints: Option<Vec<String>>,
    strict: Option<bool>,
    /// Translation drops the original-language tokens from the transcript.
    translates: bool,
    /// Every option but the language hints, as the start request carries it.
    sent: Map<String, Value>,
}

impl Options {
    /// The options among `params`; a value that is not of its option's type is a configuration
    /// error, refused before anything is dialed. Other parameters are not Soniox options.
    fn from_params(params: &BTreeMap<String, String>) -> Result<Options, UpstreamError> {
        let invalid = |key: &str| {
            tracing::error!(event = "soniox_realtime_option_invalid", option = key);
            refused(UpstreamErrorClass::BadRequest)
        };
        let mut options = Options::default();
        for (key, raw) in params {
            let key = key.as_str();
            let value = if key == LANGUAGE_HINTS {
                options.language_hints = Some(hints(raw).ok_or_else(|| invalid(key))?);
                continue;
            } else if BOOL_OPTIONS.contains(&key) {
                let flag = raw.parse::<bool>().map_err(|_| invalid(key))?;
                if key == LANGUAGE_HINTS_STRICT {
                    options.strict = Some(flag);
                }
                Value::Bool(flag)
            } else if INT_OPTIONS.contains(&key) {
                Value::from(raw.parse::<i64>().map_err(|_| invalid(key))?)
            } else if key == FLOAT_OPTION {
                raw.parse::<f64>()
                    .ok()
                    .and_then(Number::from_f64)
                    .map(Value::Number)
                    .ok_or_else(|| invalid(key))?
            } else if key == CONTEXT {
                serde_json::from_str::<Value>(raw)
                    .ok()
                    .filter(|value| value.is_object() || value.is_array())
                    .unwrap_or_else(|| Value::String(raw.clone()))
            } else if key == TRANSLATION {
                options.translates = true;
                serde_json::from_str::<Value>(raw)
                    .ok()
                    .filter(Value::is_object)
                    .ok_or_else(|| invalid(key))?
            } else if key == CLIENT_REFERENCE_ID {
                Value::String(raw.clone())
            } else {
                continue;
            };
            options.sent.insert(key.to_owned(), value);
        }
        Ok(options)
    }
}

/// `language_hints` as a JSON array of strings or a comma separated list.
fn hints(raw: &str) -> Option<Vec<String>> {
    if raw.trim_start().starts_with('[') {
        return serde_json::from_str::<Vec<String>>(raw).ok();
    }
    Some(
        raw.split(',')
            .map(str::trim)
            .filter(|hint| !hint.is_empty())
            .map(str::to_owned)
            .collect(),
    )
}

/// The language hints of a stream: the session's language first, then the configured hints,
/// unless the configured hints are strict.
fn language_hints(
    language: Option<&str>,
    configured: Option<&Vec<String>>,
    strict: Option<bool>,
) -> Option<Vec<String>> {
    let configured_set = configured.is_some_and(|hints| !hints.is_empty());
    match language {
        None | Some("") => configured.cloned(),
        Some(_) if strict == Some(true) && configured_set => configured.cloned(),
        Some(language) => Some(
            std::iter::once(language.to_owned())
                .chain(
                    configured
                        .into_iter()
                        .flatten()
                        .filter(|hint| hint.as_str() != language)
                        .cloned(),
                )
                .collect(),
        ),
    }
}

/// The input audio format a session update asks for.
#[derive(Debug, Clone, Default)]
struct AudioFormat {
    encoding: Option<String>,
    rate: Option<i64>,
    channels: Option<i64>,
}

/// What the adapter reads of a `session.update` (beta and GA layouts).
#[derive(Debug, Clone, Default)]
struct Update {
    audio_format: Option<AudioFormat>,
    language: Option<String>,
    unsupported: Vec<String>,
    turn_detection: Option<Map<String, Value>>,
    turn_detection_disabled: bool,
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

fn parse_update(message: &Map<String, Value>) -> Result<Update, Refusal> {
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
    string(session.get("type"), "session.type")?;
    string(transcription.get("model"), "transcription model")?;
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

/// The sample rate of the stream: PCM16 mono only, 24 kHz unless the update names a rate.
fn sample_rate(update: Option<&Update>) -> Result<u64, Refusal> {
    let Some(format) = update.and_then(|update| update.audio_format.as_ref()) else {
        return Ok(DEFAULT_SAMPLE_RATE);
    };
    let pcm16 = format
        .encoding
        .as_deref()
        .is_some_and(|encoding| PCM16_ENCODINGS.contains(&encoding));
    if !pcm16 {
        return Err(refusal("Soniox realtime requires pcm16 input audio"));
    }
    if format.channels.is_some_and(|channels| channels != 1) {
        return Err(refusal("Soniox realtime requires mono input audio"));
    }
    match format.rate {
        None => Ok(DEFAULT_SAMPLE_RATE),
        Some(rate) => u64::try_from(rate)
            .ok()
            .filter(|rate| *rate > 0)
            .ok_or_else(|| refusal("sample rate must be positive")),
    }
}

/// Whether the update keeps Soniox's endpoint detection on: server VAD or no turn detection
/// type keeps it, an explicit `null` turns it off, any other turn detection is refused.
fn uses_server_vad(update: &Update) -> Result<bool, Refusal> {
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
        Some(_) => Err(refusal(
            "Soniox realtime supports server_vad turn detection or null",
        )),
    }
}

fn decode_pcm16(audio: Option<&Value>) -> Result<Bytes, Refusal> {
    let Some(Value::String(encoded)) = audio else {
        return Err(refusal("Audio must be a base64 string"));
    };
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|_| refusal("Audio must be valid base64"))?;
    if decoded.len() % 2 != 0 {
        return Err(refusal("PCM16 audio must contain complete samples"));
    }
    Ok(Bytes::from(decoded))
}

/// The start request a stream was opened with.
#[derive(Debug, Clone)]
struct Started {
    language_hints: Option<Vec<String>>,
    strict: Option<bool>,
    sample_rate: u64,
    endpoint_detection: bool,
}

impl Started {
    fn build(update: Option<&Update>, options: &Options) -> Result<Started, Refusal> {
        Ok(Started {
            language_hints: language_hints(
                update.and_then(|update| update.language.as_deref()),
                options.language_hints.as_ref(),
                options.strict,
            ),
            strict: options.strict,
            sample_rate: sample_rate(update)?,
            endpoint_detection: match update {
                None => true,
                Some(update) => uses_server_vad(update)?,
            },
        })
    }

    fn request(&self, model: &str, options: &Options) -> Value {
        let mut request = options.sent.clone();
        if let Some(hints) = &self.language_hints {
            request.insert(LANGUAGE_HINTS.to_owned(), json!(hints));
        }
        request.insert("model".to_owned(), json!(model));
        request.insert("audio_format".to_owned(), json!("pcm_s16le"));
        request.insert("sample_rate".to_owned(), json!(self.sample_rate));
        request.insert("num_channels".to_owned(), json!(1));
        request.insert(
            "enable_endpoint_detection".to_owned(),
            json!(self.endpoint_detection),
        );
        Value::Object(request)
    }

    /// Whether `update` asks for another stream than this one.
    fn changed_by(&self, update: &Update) -> Result<bool, Refusal> {
        if let Some(format) = &update.audio_format {
            let requested = sample_rate(Some(update))?;
            if format.rate.is_some() && requested != self.sample_rate {
                return Ok(true);
            }
        }
        if update.language.is_some()
            && language_hints(
                update.language.as_deref(),
                self.language_hints.as_ref(),
                self.strict,
            ) != self.language_hints
        {
            return Ok(true);
        }
        let detection_set = update.turn_detection.is_some() || update.turn_detection_disabled;
        Ok(detection_set && uses_server_vad(update)? != self.endpoint_detection)
    }
}

/// One Soniox token.
#[derive(Debug, Clone)]
struct Token {
    text: String,
    is_final: bool,
    translation_status: Option<String>,
    speaker: Option<String>,
    language: Option<String>,
}

impl Token {
    fn read(value: &Value) -> Option<Token> {
        let object = value.as_object()?;
        let optional = |key: &str| match object.get(key) {
            None | Some(Value::Null) => Some(None),
            Some(Value::String(text)) => Some(Some(text.clone())),
            Some(_) => None,
        };
        Some(Token {
            text: object.get("text")?.as_str()?.to_owned(),
            is_final: match object.get("is_final") {
                None | Some(Value::Null) => false,
                Some(flag) => flag.as_bool()?,
            },
            translation_status: optional("translation_status")?,
            speaker: optional("speaker")?,
            language: optional("language")?,
        })
    }

    fn labelled(&self) -> bool {
        self.speaker.is_some() || self.language.is_some()
    }

    fn labels(&self, event: &mut Map<String, Value>) {
        if let Some(speaker) = &self.speaker {
            event.insert("speaker".to_owned(), json!(speaker));
        }
        if let Some(language) = &self.language {
            event.insert("language".to_owned(), json!(language));
        }
    }
}

fn speech_event(kind: &str, item_id: &str) -> Value {
    json!({"type": kind, "event_id": new_id("event"), "item_id": item_id})
}

fn delta_event(item_id: &str, token: &Token) -> Value {
    let mut event = Map::new();
    event.insert(
        "type".to_owned(),
        json!("conversation.item.input_audio_transcription.delta"),
    );
    event.insert("event_id".to_owned(), json!(new_id("event")));
    event.insert("item_id".to_owned(), json!(item_id));
    event.insert("content_index".to_owned(), json!(0));
    event.insert("delta".to_owned(), json!(token.text));
    token.labels(&mut event);
    Value::Object(event)
}

fn transcript_of(tokens: &[Token]) -> String {
    tokens
        .iter()
        .map(|token| token.text.as_str())
        .collect::<String>()
        .trim()
        .to_owned()
}

/// The runs of consecutive tokens with the same speaker and language.
fn segments(tokens: &[Token]) -> Vec<Value> {
    tokens
        .chunk_by(|a, b| a.speaker == b.speaker && a.language == b.language)
        .filter_map(|run| {
            let first = run.first()?;
            let mut segment = Map::new();
            first.labels(&mut segment);
            segment.insert("text".to_owned(), json!(transcript_of(run)));
            Some(Value::Object(segment))
        })
        .collect()
}

fn completed_event(item_id: &str, tokens: &[Token], usage: Value) -> Value {
    let mut event = Map::new();
    event.insert(
        "type".to_owned(),
        json!("conversation.item.input_audio_transcription.completed"),
    );
    event.insert("event_id".to_owned(), json!(new_id("event")));
    event.insert("item_id".to_owned(), json!(item_id));
    event.insert("content_index".to_owned(), json!(0));
    event.insert("transcript".to_owned(), json!(transcript_of(tokens)));
    event.insert("usage".to_owned(), usage);
    if tokens.iter().any(Token::labelled) {
        event.insert("segments".to_owned(), Value::Array(segments(tokens)));
    }
    Value::Object(event)
}

/// What one client frame becomes: the messages for Soniox and the events for the client.
#[derive(Default)]
struct Outbound {
    upstream: Vec<SocketMessage>,
    client: Vec<Value>,
}

/// The state of one session on both sides of the adapter.
struct Translator {
    model: String,
    options: Options,
    session_id: String,
    started: Option<Started>,
    transcript: Transcript,
    last_sent: Instant,
    /// The client ended the stream: no keepalive follows.
    ended: bool,
}

impl Translator {
    fn new(model: String, options: Options) -> Translator {
        Translator {
            transcript: Transcript {
                drops_originals: options.translates,
                ..Transcript::default()
            },
            model,
            options,
            session_id: new_id("sess"),
            started: None,
            last_sent: Instant::now(),
            ended: false,
        }
    }

    fn client_frame(&mut self, frame: &[u8]) -> Outbound {
        self.translate(frame).unwrap_or_else(|why| Outbound {
            upstream: Vec::new(),
            client: vec![client_error(&why)],
        })
    }

    fn translate(&mut self, frame: &[u8]) -> Result<Outbound, Refusal> {
        let request = match serde_json::from_slice::<Value>(frame) {
            Ok(Value::Object(request)) => request,
            Ok(_) => return Err(refusal("message must be a JSON object")),
            Err(_) => return Err(refusal("invalid JSON object")),
        };
        let Some(kind) = request.get("type").and_then(Value::as_str) else {
            return Err(refusal(
                "Soniox realtime takes OpenAI realtime events, and this message has no type",
            ));
        };
        let mut out = Outbound::default();
        match kind {
            kind if SESSION_UPDATES.contains(&kind) => {
                let update = parse_update(&request)?;
                ignored_settings(&update);
                self.start(Some(&update), &mut out)?;
            }
            "input_audio_buffer.append" => {
                let audio = decode_pcm16(request.get("audio"))?;
                self.start(None, &mut out)?;
                out.upstream.push(SocketMessage::Binary(audio));
            }
            "input_audio_buffer.commit" => self.finalize(false, &mut out)?,
            "input_audio_buffer.clear" => {
                if self.started.is_some() {
                    self.finalize(true, &mut out)?;
                }
            }
            "input_audio_buffer.end" => {
                self.start(None, &mut out)?;
                out.upstream.push(SocketMessage::Text(String::new()));
                self.ended = true;
            }
            other => {
                tracing::debug!(
                    event = "soniox_realtime_client_event_not_sent",
                    kind = other
                );
            }
        }
        Ok(out)
    }

    /// Opens the stream on the first frame that needs it; once open, an update that asks for
    /// another rate, language or endpoint detection is refused.
    fn start(&mut self, update: Option<&Update>, out: &mut Outbound) -> Result<(), Refusal> {
        if let Some(started) = &self.started {
            if let Some(update) = update
                && started.changed_by(update)?
            {
                return Err(refusal(CHANGED_STREAM));
            }
            return Ok(());
        }
        let started = Started::build(update, &self.options)?;
        out.upstream.push(SocketMessage::Text(
            started.request(&self.model, &self.options).to_string(),
        ));
        out.client.push(self.session_created(&started));
        self.started = Some(started);
        Ok(())
    }

    fn finalize(&mut self, discards_turn: bool, out: &mut Outbound) -> Result<(), Refusal> {
        self.start(None, out)?;
        self.transcript.queue_finalize(discards_turn);
        out.upstream.push(SocketMessage::Text(FINALIZE.to_owned()));
        Ok(())
    }

    fn session_created(&self, started: &Started) -> Value {
        let mut transcription = Map::new();
        transcription.insert("model".to_owned(), json!(self.model));
        if let Some(language) = started.language_hints.as_ref().and_then(|h| h.first()) {
            transcription.insert("language".to_owned(), json!(language));
        }
        let turn_detection = if started.endpoint_detection {
            json!({"type": "server_vad"})
        } else {
            Value::Null
        };
        json!({
            "type": "session.created",
            "event_id": new_id("event"),
            "session": {
                "id": self.session_id,
                "object": "realtime.transcription_session",
                "type": "transcription",
                "audio": {"input": {
                    "format": {"type": "audio/pcm", "rate": started.sample_rate},
                    "transcription": transcription,
                    "turn_detection": turn_detection,
                }},
            },
        })
    }

    /// The OpenAI events of one Soniox frame; a frame that is not a Soniox response is an
    /// unreadable answer that ends the session.
    fn upstream_frame(&mut self, message: SocketMessage) -> Result<Vec<Value>, UpstreamError> {
        let SocketMessage::Text(text) = message else {
            return Err(malformed());
        };
        let response = serde_json::from_str::<Value>(&text).map_err(|_| malformed())?;
        let response = response.as_object().ok_or_else(malformed)?;
        let number = |key: &str| match response.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value.as_i64().map(Some).ok_or_else(malformed),
        };
        let processed = number("total_audio_proc_ms")?;
        let error_code = number("error_code")?;
        let error_message = match response.get("error_message") {
            None | Some(Value::Null) => None,
            Some(value) => Some(value.as_str().ok_or_else(malformed)?.to_owned()),
        };
        let tokens = match response.get("tokens") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(tokens)) => tokens
                .iter()
                .map(Token::read)
                .collect::<Option<Vec<_>>>()
                .ok_or_else(malformed)?,
            Some(_) => return Err(malformed()),
        };
        self.transcript.bill(processed);
        if error_code.is_some() || error_message.is_some() {
            let code = error_code.map_or_else(|| "None".to_owned(), |code| code.to_string());
            let message = error_message.as_deref().unwrap_or("None");
            tracing::warn!(event = "soniox_realtime_error", code = %code);
            return Ok(vec![json!({
                "type": "error",
                "event_id": new_id("event"),
                "error": {
                    "type": "server_error",
                    "message": format!("Soniox realtime error {code}: {message}"),
                },
            })]);
        }
        Ok(tokens
            .into_iter()
            .flat_map(|token| self.transcript.token_events(token))
            .collect())
    }
}

fn ignored_settings(update: &Update) {
    let tuning = update
        .turn_detection
        .iter()
        .flat_map(|detection| detection.keys())
        .filter(|key| key.as_str() != "type")
        .map(|key| format!("turn_detection.{key}"));
    let ignored: Vec<String> = update.unsupported.iter().cloned().chain(tuning).collect();
    if !ignored.is_empty() {
        tracing::warn!(event = "soniox_realtime_settings_ignored", settings = ?ignored);
    }
}

/// The transcript side of a session: the current item, its final tokens, the finalizes the
/// client asked for and the audio Soniox processed and the completions billed.
#[derive(Debug, Default)]
struct Transcript {
    drops_originals: bool,
    item_id: Option<String>,
    final_tokens: Vec<Token>,
    /// One entry per finalize sent, oldest first: whether it discards the turn (a clear).
    finalizes: VecDeque<bool>,
    oldest_commit_answered: bool,
    processed_ms: u64,
    billed_ms: u64,
}

impl Transcript {
    fn bill(&mut self, total_audio_proc_ms: Option<i64>) {
        if let Some(total) = total_audio_proc_ms.and_then(|total| u64::try_from(total).ok())
            && total > self.processed_ms
        {
            self.processed_ms = total;
        }
    }

    fn queue_finalize(&mut self, discards_turn: bool) {
        if discards_turn && self.finalizes.is_empty() {
            self.item_id = None;
            self.final_tokens.clear();
        }
        self.finalizes.push_back(discards_turn);
    }

    /// The seconds processed since the last completion, which this completion bills.
    fn usage(&mut self) -> Value {
        let unbilled = self.processed_ms.saturating_sub(self.billed_ms);
        self.billed_ms = self.billed_ms.max(self.processed_ms);
        json!({"type": "duration", "seconds": unbilled as f64 / 1000.0})
    }

    fn discarding(&self) -> bool {
        self.finalizes.front().copied().unwrap_or(false)
    }

    fn token_events(&mut self, token: Token) -> Vec<Value> {
        if token.text == FINALIZED_TOKEN {
            return self.finalized();
        }
        if self.discarding() {
            return Vec::new();
        }
        if token.text == ENDPOINT_TOKEN {
            return self.end_turn();
        }
        let mut events = self.start_item();
        let original = token.translation_status.as_deref() == Some("original");
        if !token.is_final || (self.drops_originals && original) {
            return events;
        }
        let item_id = self.item_id.clone().unwrap_or_default();
        events.push(delta_event(&item_id, &token));
        self.final_tokens.push(token);
        events
    }

    fn finalized(&mut self) -> Vec<Value> {
        let discarded = self.finalizes.pop_front();
        let answered = std::mem::take(&mut self.oldest_commit_answered);
        if discarded == Some(true) {
            return Vec::new();
        }
        if self.item_id.is_some() {
            return self.complete(false);
        }
        if discarded.is_none() || answered {
            return Vec::new();
        }
        let usage = self.usage();
        vec![completed_event(&new_id("item"), &[], usage)]
    }

    fn end_turn(&mut self) -> Vec<Value> {
        let events = self.complete(true);
        if !events.is_empty() && !self.finalizes.is_empty() {
            self.oldest_commit_answered = true;
        }
        events
    }

    fn start_item(&mut self) -> Vec<Value> {
        if self.item_id.is_some() {
            return Vec::new();
        }
        let item_id = new_id("item");
        let started = speech_event("input_audio_buffer.speech_started", &item_id);
        self.item_id = Some(item_id);
        vec![started]
    }

    fn complete(&mut self, speech_stopped: bool) -> Vec<Value> {
        let Some(item_id) = self.item_id.take() else {
            return Vec::new();
        };
        let tokens = std::mem::take(&mut self.final_tokens);
        let mut events = Vec::new();
        if speech_stopped {
            events.push(speech_event("input_audio_buffer.speech_stopped", &item_id));
        }
        let usage = self.usage();
        events.push(completed_event(&item_id, &tokens, usage));
        events
    }
}
