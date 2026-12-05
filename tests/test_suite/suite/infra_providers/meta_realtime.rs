//! The Meta Muse Voice real-time transcription session (plan P5 Task 33c; session billing per user
//! ruling 2026-12-04 #30): the URL and handshake the adapter dials, how OpenAI transcription events
//! become the Muse stream (handshake, 80 ms audio packets, end of stream) and how Muse frames
//! become OpenAI events, and the join with the compat `meta_llama` adapter. The upstream is a
//! scripted socket whose answers the tests write; the Muse frames follow the Python reference
//! `litellm/llms/meta/realtime/transformation.py` (baseline `a713ed6bab`, read 2026-12-05, not
//! recorded against the vendor; live debt in the register).

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use base64::Engine;
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use litellm_app::session::{RealtimeEndpoint, SessionEndpoint, UpstreamEventKind};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::ServiceUnit;
use litellm_infra_providers_media::meta_realtime::{
    DEFAULT_URL, MUSE_MODEL, PROVIDER_ID, joined, normalize_language,
};
use litellm_ports::passthrough::{FaultKind, SocketMessage, UpstreamFault, UpstreamScope};
use litellm_ports::provider::{ProviderId, ProviderPorts, ProviderRegistry, ResolvedCredentials};
use litellm_ports::session::{
    ClientFrameBytes, RealtimeProvider, SessionOpen, SocketDialer, UpstreamEvent, UpstreamSession,
};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::p5_assembly::{builtin_specs, compat_deps};
use super::wire::{SECRET, ScriptedDialer, Target, bearer, header, socket};

/// The deployment's upstream model as the catalog prices it.
const MODEL: &str = "meta/muse-voice-transcribe-1.0";
const SPEC_BASE: &str = "https://api.llama.com/compat/v1";

type Sent = Arc<Mutex<Vec<SocketMessage>>>;

/// The compat adapters with the Meta realtime port joined, as the server builds them.
fn ports(dialer: Arc<dyn SocketDialer>) -> Vec<ProviderPorts> {
    joined(
        litellm_infra_providers_compat::all(&compat_deps(), &builtin_specs()).unwrap(),
        &dialer,
    )
}

fn realtime(dialer: Arc<dyn SocketDialer>) -> Arc<dyn RealtimeProvider> {
    ports(dialer)
        .into_iter()
        .find(|port| port.provider().id().0 == PROVIDER_ID)
        .and_then(|port| port.families.realtime)
        .unwrap()
}

fn open() -> SessionOpen {
    SessionOpen {
        query: vec![("model".to_owned(), "the-clients-group".to_owned())],
        max_response_output_tokens: None,
        cancel: CancellationToken::new(),
    }
}

fn unreachable_dialer() -> Arc<ScriptedDialer> {
    ScriptedDialer::with(Err(UpstreamFault {
        kind: FaultKind::Connect,
        sent: false,
    }))
}

/// A session on a scripted socket that delivers `incoming`.
async fn scripted(incoming: Vec<Value>) -> (UpstreamSession, Sent) {
    let frames = incoming
        .into_iter()
        .map(|value| SocketMessage::Text(value.to_string()))
        .collect();
    scripted_frames(frames).await
}

async fn scripted_frames(frames: Vec<SocketMessage>) -> (UpstreamSession, Sent) {
    let (upstream, sent) = socket(frames);
    let dialer = ScriptedDialer::with(Ok(upstream));
    let target = Target::new(PROVIDER_ID, SPEC_BASE, MODEL);
    let session = realtime(dialer)
        .connect(&target.view(), &bearer(), open())
        .await
        .unwrap();
    (session, sent)
}

async fn send(session: &mut UpstreamSession, frame: &Value) {
    session
        .sink
        .send(ClientFrameBytes(Bytes::from(frame.to_string())))
        .await
        .unwrap();
}

fn json_of(event: &UpstreamEvent) -> Value {
    match event {
        UpstreamEvent::Event(event) => serde_json::to_value(&**event).unwrap(),
        UpstreamEvent::Binary(_) => Value::Null,
    }
}

/// Every event until the scripted upstream ends, as JSON.
async fn drain(session: &mut UpstreamSession) -> Vec<Value> {
    let events: Vec<_> = tokio::time::timeout(
        Duration::from_secs(10),
        session.events.by_ref().collect::<Vec<_>>(),
    )
    .await
    .unwrap();
    events
        .into_iter()
        .map(|event| json_of(&event.unwrap()))
        .collect()
}

fn kinds(events: &[Value]) -> Vec<String> {
    events
        .iter()
        .map(|event| event["type"].as_str().unwrap_or_default().to_owned())
        .collect()
}

fn sent(record: &Sent) -> Vec<SocketMessage> {
    record
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

fn text(message: &SocketMessage) -> Value {
    match message {
        SocketMessage::Text(text) => serde_json::from_str(text).unwrap_or(Value::Null),
        SocketMessage::Binary(_) => Value::Null,
    }
}

fn binary_len(message: &SocketMessage) -> Option<usize> {
    match message {
        SocketMessage::Binary(bytes) => Some(bytes.len()),
        SocketMessage::Text(_) => None,
    }
}

fn append(pcm: &[u8]) -> Value {
    json!({
        "type": "input_audio_buffer.append",
        "audio": base64::engine::general_purpose::STANDARD.encode(pcm),
    })
}

/// A GA session update at `rate` Hz; `turn_detection` is left out when `None`.
fn update(rate: i64, language: Option<&str>, turn_detection: Option<Value>) -> Value {
    let mut transcription = json!({"model": MUSE_MODEL});
    if let Some(language) = language {
        transcription["language"] = json!(language);
    }
    let mut input = json!({
        "format": {"type": "audio/pcm", "rate": rate, "channels": 1},
        "transcription": transcription,
    });
    if let Some(turn_detection) = turn_detection {
        input["turn_detection"] = turn_detection;
    }
    json!({
        "type": "session.update",
        "session": {"type": "transcription", "audio": {"input": input}},
    })
}

fn errors(events: &[Value]) -> Vec<String> {
    events
        .iter()
        .filter(|event| event["type"] == "error")
        .map(|event| event["error"]["message"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn meta_realtime_port_joins_the_compat_adapter_in_one_registry_entry() {
    let registry = ProviderRegistry::new(ports(unreachable_dialer())).unwrap();
    let meta = registry.get(&ProviderId(PROVIDER_ID.to_owned())).unwrap();
    assert!(meta.families.realtime.is_some());
    assert!(
        meta.chat.is_some(),
        "the compat adapter keeps the chat port"
    );
    let others_with_realtime: Vec<_> = registry
        .ids()
        .filter(|id| id.0 != PROVIDER_ID)
        .filter(|id| {
            registry
                .get(id)
                .is_some_and(|port| port.families.realtime.is_some())
        })
        .collect();
    assert!(others_with_realtime.is_empty(), "{others_with_realtime:?}");
}

#[test]
fn muse_language_takes_a_documented_name_or_the_primary_subtag_of_a_code() {
    assert_eq!(normalize_language("french"), Some("French"));
    assert_eq!(normalize_language("fr-FR"), Some("French"));
    assert_eq!(normalize_language("zh_Hans"), Some("Mandarin Chinese"));
    assert_eq!(normalize_language("iw"), Some("Hebrew"));
    assert_eq!(normalize_language("Klingon"), None);
    assert_eq!(normalize_language("  "), None);
}

#[tokio::test]
async fn connect_on_the_spec_base_dials_the_default_url_with_no_header_or_query_credential() {
    let (upstream, _) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(upstream));
    let target = Target::new(PROVIDER_ID, SPEC_BASE, MODEL);
    realtime(dialer.clone())
        .connect(&target.view(), &bearer(), open())
        .await
        .unwrap();
    let dialed = dialer.dialed();
    let request = dialed.first().unwrap();
    assert_eq!(request.url.as_str(), DEFAULT_URL);
    assert!(
        request.headers.injected.is_empty(),
        "the key travels in the handshake"
    );
    assert!(request.headers.forwarded.is_empty());
    assert!(request.credential_query.is_none());
    assert!(matches!(request.scope, UpstreamScope::Global));
    assert!(!request.url.as_str().contains("the-clients-group"));
}

#[tokio::test]
async fn connect_on_a_host_of_its_own_dials_its_fixed_websocket_path() {
    for (base, expected) in [
        (
            "https://muse.example.test/anything?x=1",
            "wss://muse.example.test/v1/asr/realtime",
        ),
        (
            "wss://muse.example.test:8443/ws",
            "wss://muse.example.test:8443/v1/asr/realtime",
        ),
    ] {
        let (upstream, _) = socket(Vec::new());
        let dialer = ScriptedDialer::with(Ok(upstream));
        let target = Target::new(PROVIDER_ID, base, MODEL);
        realtime(dialer.clone())
            .connect(&target.view(), &bearer(), open())
            .await
            .unwrap();
        assert_eq!(dialer.dialed()[0].url.as_str(), expected, "{base}");
    }
}

#[tokio::test]
async fn connect_refuses_a_plain_base_url_credentials_or_a_fragment_before_dialing() {
    for base in [
        "http://127.0.0.1:9/",
        "ws://muse.example.test/",
        "https://user:pw@muse.example.test/",
        "https://muse.example.test/#fragment",
    ] {
        let dialer = unreachable_dialer();
        let target = Target::new(PROVIDER_ID, base, MODEL);
        let Err(error) = realtime(dialer.clone())
            .connect(&target.view(), &bearer(), open())
            .await
        else {
            panic!("{base} was dialed");
        };
        assert_eq!(error.class, UpstreamErrorClass::Server, "{base}");
        assert!(dialer.dialed().is_empty(), "{base}");
    }
}

#[tokio::test]
async fn connect_refuses_a_model_other_than_muse_before_dialing() {
    for model in ["meta/Llama-4-Maverick-17B-128E-Instruct-FP8", "whisper-1"] {
        let dialer = unreachable_dialer();
        let target = Target::new(PROVIDER_ID, SPEC_BASE, model);
        let Err(error) = realtime(dialer.clone())
            .connect(&target.view(), &bearer(), open())
            .await
        else {
            panic!("{model} was dialed");
        };
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{model}");
        assert!(dialer.dialed().is_empty(), "{model}");
    }
}

#[tokio::test]
async fn connect_refuses_a_blank_key_or_a_credential_that_is_not_a_header_before_dialing() {
    for credentials in [
        header("authorization", "Bearer   "),
        ResolvedCredentials::Query {
            name: "key".to_owned(),
            value: SecretValue::new(SECRET),
        },
        ResolvedCredentials::None,
    ] {
        let dialer = unreachable_dialer();
        let target = Target::new(PROVIDER_ID, SPEC_BASE, MODEL);
        let Err(error) = realtime(dialer.clone())
            .connect(&target.view(), &credentials, open())
            .await
        else {
            panic!("{credentials:?} was dialed");
        };
        assert_eq!(error.class, UpstreamErrorClass::Auth);
        assert!(dialer.dialed().is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn first_update_is_the_muse_handshake_and_audio_goes_in_80_ms_packets() {
    let (mut session, record) = scripted(Vec::new()).await;
    send(
        &mut session,
        &update(16_000, Some("fr-FR"), Some(Value::Null)),
    )
    .await;
    send(&mut session, &update(24_000, Some("de"), None)).await;
    send(&mut session, &append(&[0; 3000])).await;
    send(&mut session, &json!({"type": "input_audio_buffer.commit"})).await;
    let sent = sent(&record);
    assert_eq!(sent.len(), 4, "handshake, packet, remainder, end of stream");
    let handshake = text(&sent[0]);
    assert_eq!(
        handshake,
        json!({
            "authorization": {"accessToken": format!("Bearer {SECRET}")},
            "audioEncoding": "PCM_16KHZ",
            "model": MUSE_MODEL,
            "mode": "PUSH_TO_TALK",
            "partialMode": "CUMULATIVE",
            "emitAudioProgress": true,
            "languageBias": ["French"],
        }),
        "a later update is ignored"
    );
    assert_eq!(binary_len(&sent[1]), Some(2560), "80 ms at 16 kHz");
    assert_eq!(binary_len(&sent[2]), Some(440));
    assert_eq!(text(&sent[3]), json!({"type": "endStream"}));
    let events = drain(&mut session).await;
    assert!(events.is_empty(), "{events:?}");
}

#[tokio::test]
async fn a_raw_key_becomes_a_bearer_token_in_the_handshake() {
    let (upstream, record) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(upstream));
    let target = Target::new(PROVIDER_ID, SPEC_BASE, MODEL);
    let mut session = realtime(dialer)
        .connect(&target.view(), &header("x-api-key", "raw-token"), open())
        .await
        .unwrap();
    send(&mut session, &update(24_000, None, None)).await;
    let handshake = text(&sent(&record)[0]);
    assert_eq!(
        handshake["authorization"]["accessToken"],
        "Bearer raw-token"
    );
    assert_eq!(handshake["audioEncoding"], "PCM_24KHZ");
    assert_eq!(handshake["mode"], "ENDPOINTING");
    assert!(handshake.get("languageBias").is_none());
}

#[tokio::test]
async fn under_server_vad_a_commit_only_flushes_and_end_closes_the_stream_once() {
    let (mut session, record) = scripted(Vec::new()).await;
    send(&mut session, &update(24_000, None, None)).await;
    send(&mut session, &append(&[0; 100])).await;
    send(&mut session, &json!({"type": "input_audio_buffer.commit"})).await;
    send(&mut session, &json!({"type": "input_audio_buffer.end"})).await;
    send(&mut session, &json!({"type": "input_audio_buffer.end"})).await;
    let sent = sent(&record);
    assert_eq!(sent.len(), 3, "{sent:?}");
    assert_eq!(binary_len(&sent[1]), Some(100));
    assert_eq!(text(&sent[2]), json!({"type": "endStream"}));
}

#[tokio::test]
async fn a_cleared_buffer_sends_nothing_on_commit() {
    let (mut session, record) = scripted(Vec::new()).await;
    send(&mut session, &update(24_000, None, None)).await;
    send(&mut session, &append(&[0; 100])).await;
    send(&mut session, &json!({"type": "input_audio_buffer.clear"})).await;
    send(&mut session, &json!({"type": "input_audio_buffer.commit"})).await;
    assert_eq!(sent(&record).len(), 1, "the handshake only");
}

#[tokio::test]
async fn audio_before_the_handshake_and_untranslatable_frames_never_go_upstream() {
    let (mut session, record) = scripted(Vec::new()).await;
    send(&mut session, &append(&[0, 0])).await;
    send(&mut session, &json!({"type": "input_audio_buffer.commit"})).await;
    send(&mut session, &update(24_000, None, None)).await;
    send(&mut session, &append(&[1, 2, 3])).await;
    send(
        &mut session,
        &json!({"type": "input_audio_buffer.append", "audio": "not base64!"}),
    )
    .await;
    session
        .sink
        .send(ClientFrameBytes(Bytes::from_static(b"not json")))
        .await
        .unwrap();
    send(&mut session, &json!({"type": "response.create"})).await;
    assert_eq!(sent(&record).len(), 1, "the handshake only");
    let errors = errors(&drain(&mut session).await);
    assert_eq!(errors.len(), 5, "{errors:?}");
    assert!(errors[0].contains("before audio is sent"));
    assert!(errors[1].contains("before audio is sent"));
    assert!(errors[2].contains("complete samples"));
}

#[tokio::test]
async fn an_append_longer_than_the_four_second_backlog_is_refused() {
    let (mut session, record) = scripted(Vec::new()).await;
    send(&mut session, &update(16_000, None, None)).await;
    send(&mut session, &append(&vec![0; 4 * 32_000 + 2])).await;
    assert_eq!(sent(&record).len(), 1, "the handshake only");
    let errors = errors(&drain(&mut session).await);
    assert_eq!(errors.len(), 1);
    assert!(errors[0].contains("backlog"));
}

#[tokio::test]
async fn a_session_update_muse_cannot_serve_is_refused_before_the_handshake() {
    for (frame, message) in [
        (
            json!({"type": "session.update", "session": {"input_audio_format": "g711_ulaw"}}),
            "pcm16",
        ),
        (update(8_000, None, None), "16000 Hz or 24000 Hz"),
        (update(24_000, Some("Klingon"), None), "unsupported"),
        (
            update(24_000, None, Some(json!({"type": "semantic_vad"}))),
            "server_vad",
        ),
        (
            json!({
                "type": "session.update",
                "session": {"input_audio_transcription": {"model": "whisper-1"}},
            }),
            "cannot be changed",
        ),
        (
            json!({"type": "session.update", "session": {"type": "conversation"}}),
            "transcription sessions only",
        ),
    ] {
        let (mut session, record) = scripted(Vec::new()).await;
        send(&mut session, &frame).await;
        assert!(sent(&record).is_empty(), "{frame}");
        let errors = errors(&drain(&mut session).await);
        assert_eq!(errors.len(), 1, "{frame}");
        assert!(errors[0].contains(message), "{frame}: {errors:?}");
    }
}

#[tokio::test]
async fn muse_turns_become_transcription_events_billed_only_by_newly_processed_audio() {
    let (mut session, _) = scripted(vec![
        json!({"sessionId": " sess-1 "}),
        json!({"type": "speechStart", "turnId": "t1"}),
        json!({"type": "transcript", "turnId": "t1", "transcript": "Hel", "final": false}),
        json!({"type": "transcript", "turnId": "t1", "transcript": "Hello", "final": false}),
        json!({"type": "audioProgress", "audioProcessedMs": 1500}),
        json!({"type": "speechEnd", "turnId": "t1"}),
        json!({"type": "speechComplete", "turnId": "t1", "transcript": "Hello"}),
        json!({"type": "speechStart", "turnId": 2}),
        json!({"type": "speechComplete", "turnId": 2, "transcript": "again"}),
    ])
    .await;
    send(&mut session, &update(16_000, Some("en"), None)).await;
    let events = drain(&mut session).await;
    assert_eq!(
        kinds(&events),
        [
            "session.created",
            "input_audio_buffer.speech_started",
            "conversation.item.input_audio_transcription.delta",
            "conversation.item.input_audio_transcription.delta",
            "input_audio_buffer.speech_stopped",
            "conversation.item.input_audio_transcription.completed",
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "conversation.item.input_audio_transcription.completed",
        ]
    );
    let created = &events[0]["session"];
    assert_eq!(created["id"], "sess-1");
    assert_eq!(created["audio"]["input"]["format"]["rate"], 16000);
    assert_eq!(
        created["audio"]["input"]["transcription"]["language"],
        "English"
    );
    assert_eq!(events[2]["delta"], "Hel");
    assert_eq!(events[3]["delta"], "lo");
    assert_eq!(events[5]["item_id"], "t1");
    assert_eq!(events[5]["transcript"], "Hello");
    assert_eq!(
        events[5]["usage"],
        json!({"type": "duration", "seconds": 1.5})
    );
    assert_eq!(events[8]["item_id"], "2");
    assert!(
        events[8].get("usage").is_none(),
        "nothing new was processed, so the window settles on the engine's basis"
    );
}

#[tokio::test]
async fn a_push_to_talk_transcript_without_a_turn_opens_one() {
    let (mut session, _) = scripted(vec![
        json!({"type": "transcript", "transcript": "", "final": false}),
        json!({"type": "audioProgress", "audioProcessedMs": 800}),
        json!({"type": "transcript", "transcript": "hi", "final": true}),
    ])
    .await;
    send(&mut session, &update(24_000, None, Some(Value::Null))).await;
    let events = drain(&mut session).await;
    assert_eq!(
        kinds(&events),
        [
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "conversation.item.input_audio_transcription.completed",
        ]
    );
    assert_eq!(events[2]["transcript"], "hi");
    assert_eq!(events[2]["usage"]["seconds"], 0.8);
}

#[tokio::test]
async fn completion_classifies_as_a_billed_transcription_window_end() {
    let (mut session, _) = scripted(vec![
        json!({"type": "audioProgress", "audioProcessedMs": 2000}),
        json!({"type": "speechComplete", "turnId": "t1", "transcript": "hi"}),
    ])
    .await;
    send(&mut session, &update(24_000, None, None)).await;
    let events: Vec<_> = session.events.by_ref().collect::<Vec<_>>().await;
    let done: Vec<_> = events
        .iter()
        .flat_map(|event| RealtimeEndpoint::classify_upstream(event.as_ref().unwrap()))
        .filter_map(|kind| match kind {
            UpstreamEventKind::TranscriptionDone { usage, transcript } => Some((usage, transcript)),
            _ => None,
        })
        .collect();
    assert_eq!(done.len(), 1);
    let (usage, transcript) = &done[0];
    assert_eq!(transcript.as_deref(), Some("hi"));
    let seconds = usage
        .as_ref()
        .and_then(|usage| usage.service.get(&ServiceUnit::AudioInSeconds))
        .map(|seconds| seconds.value());
    assert_eq!(seconds, Some(rust_decimal::Decimal::from(2)));
}

#[tokio::test]
async fn a_muse_error_frame_reaches_the_client_as_a_fixed_server_error() {
    let (mut session, _) = scripted(vec![
        json!({"type": "error", "message": "vendor detail sk-leaked"}),
    ])
    .await;
    send(&mut session, &update(24_000, None, None)).await;
    let events = drain(&mut session).await;
    assert_eq!(kinds(&events), ["error"]);
    assert_eq!(events[0]["error"]["type"], "server_error");
    assert_eq!(
        events[0]["error"]["message"],
        "Meta Muse realtime transcription failed"
    );
}

#[tokio::test]
async fn an_unreadable_muse_frame_ends_the_session_as_malformed() {
    for frame in [
        SocketMessage::Text("not json".to_owned()),
        SocketMessage::Binary(Bytes::from_static(b"\xff\xfe")),
        SocketMessage::Text(json!({"sessionId": 5}).to_string()),
        SocketMessage::Text(json!({"type": "audioProgress", "audioProcessedMs": "x"}).to_string()),
        SocketMessage::Text(json!({"type": "speechStart"}).to_string()),
        SocketMessage::Text(json!({"type": "speechComplete", "turnId": "t1"}).to_string()),
    ] {
        let (mut session, _) = scripted_frames(vec![frame.clone()]).await;
        send(&mut session, &update(24_000, None, None)).await;
        let first = session.events.next().await.unwrap();
        assert!(first.is_err(), "{frame:?}");
    }
}

#[tokio::test]
async fn a_handshake_answer_before_the_client_configured_the_session_is_malformed() {
    let (mut session, _) = scripted(vec![json!({"sessionId": "sess-1"})]).await;
    let first = session.events.next().await.unwrap();
    assert!(first.is_err());
}

#[tokio::test]
async fn an_endpointing_transcript_outside_a_turn_is_malformed() {
    let (mut session, _) =
        scripted(vec![json!({"type": "transcript", "transcript": "stray"})]).await;
    send(&mut session, &update(24_000, None, None)).await;
    let first = session.events.next().await.unwrap();
    assert!(first.is_err());
}
