//! The Soniox real-time transcription session (user ruling 2026-12-04; design §8.18.5, "P5 T33b
//! 补齐"): the handshake the adapter asks for, how OpenAI transcription events become the Soniox
//! stream and how Soniox responses become OpenAI events, and the join with the compat `soniox`
//! adapter. The upstream is a scripted socket or a local WebSocket server whose answers the tests
//! write; the Soniox frames follow the Python reference
//! `litellm/llms/soniox/realtime/transformation.py` (baseline `a713ed6bab`, read 2026-12-04, not
//! recorded against the vendor; live debt in the register).

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use base64::Engine;
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use litellm_app::session::{RealtimeEndpoint, SessionEndpoint, UpstreamEventKind};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::usage::ServiceUnit;
use litellm_infra_http::SystemResolver;
use litellm_infra_http::ws::HttpSocketDialer;
use litellm_infra_providers_media::soniox_realtime::{
    MAX_PENDING_CLIENT_EVENTS, PROVIDER_ID, joined,
};
use litellm_ports::passthrough::{SocketMessage, UpstreamScope};
use litellm_ports::provider::{ProviderId, ProviderPorts, ProviderRegistry};
use litellm_ports::session::{
    ClientFrameBytes, RealtimeProvider, SessionOpen, SocketDialer, UpstreamEvent, UpstreamSession,
};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;
use tokio_util::sync::CancellationToken;

use super::p5_assembly::{builtin_specs, compat_deps};
use super::wire::{SECRET, ScriptedDialer, Target, bearer, loopback, socket};
use crate::app::passthrough::ws::WsUpstream;

const MODEL: &str = "stt-rt-v5";

type Sent = Arc<Mutex<Vec<SocketMessage>>>;

/// The compat adapters with the Soniox realtime port joined, as the server builds them.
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

fn open(query: &[(&str, &str)]) -> SessionOpen {
    SessionOpen {
        query: query
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect(),
        max_response_output_tokens: None,
        cancel: CancellationToken::new(),
    }
}

fn target(params: &[(&str, &str)]) -> Target {
    let mut deployment = DeploymentParams::default();
    for (key, value) in params {
        deployment
            .provider
            .insert((*key).to_owned(), (*value).to_owned());
    }
    Target::owned(
        PROVIDER_ID,
        "https://api.soniox.com",
        MODEL,
        None,
        deployment,
    )
}

/// A session on a scripted socket that delivers `incoming`.
async fn scripted(params: &[(&str, &str)], incoming: Vec<Value>) -> (UpstreamSession, Sent) {
    let frames = incoming
        .into_iter()
        .map(|value| SocketMessage::Text(value.to_string()))
        .collect();
    let (upstream, sent) = socket(frames);
    let dialer = ScriptedDialer::with(Ok(upstream));
    let target = target(params);
    let session = realtime(dialer)
        .connect(&target.view(), &bearer(), open(&[]))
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

async fn send_raw(session: &mut UpstreamSession, frame: &str) {
    session
        .sink
        .send(ClientFrameBytes(Bytes::from(frame.to_owned())))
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

fn append(pcm: &[u8]) -> Value {
    json!({
        "type": "input_audio_buffer.append",
        "audio": base64::engine::general_purpose::STANDARD.encode(pcm),
    })
}

fn tokens(tokens: &[(&str, bool)], processed_ms: i64) -> Value {
    json!({
        "tokens": tokens
            .iter()
            .map(|(text, is_final)| json!({"text": text, "is_final": is_final}))
            .collect::<Vec<_>>(),
        "total_audio_proc_ms": processed_ms,
    })
}

#[test]
fn soniox_realtime_port_joins_the_compat_adapter_in_one_registry_entry() {
    let dialer: Arc<dyn SocketDialer> =
        ScriptedDialer::with(Err(litellm_ports::passthrough::UpstreamFault {
            kind: litellm_ports::passthrough::FaultKind::Connect,
            sent: false,
        }));
    let registry = ProviderRegistry::new(ports(dialer)).unwrap();
    let soniox = registry.get(&ProviderId(PROVIDER_ID.to_owned())).unwrap();
    assert!(soniox.families.realtime.is_some());
    assert!(
        soniox.families.audio.is_some(),
        "the compat adapter keeps the asynchronous transcription"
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

#[tokio::test]
async fn connect_dials_the_realtime_url_with_the_deployment_key_and_no_client_query() {
    let (upstream, _) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(upstream));
    let target = target(&[]);
    let query = [
        ("model", "the-clients-group"),
        ("intent", "conversation"),
        ("api_key", "client-supplied"),
    ];
    realtime(dialer.clone())
        .connect(&target.view(), &bearer(), open(&query))
        .await
        .unwrap();
    let dialed = dialer.dialed();
    let request = dialed.first().unwrap();
    assert_eq!(
        request.url.as_str(),
        "wss://stt-rt.soniox.com/transcribe-websocket"
    );
    assert_eq!(request.headers.injected.len(), 1);
    assert_eq!(request.headers.injected[0].0, "authorization");
    assert_eq!(
        request.headers.injected[0].1.expose(),
        format!("Bearer {SECRET}")
    );
    assert!(request.headers.forwarded.is_empty());
    assert!(request.credential_query.is_none());
    assert!(matches!(request.scope, UpstreamScope::Global));
}

#[tokio::test]
async fn connect_makes_an_explicit_base_url_a_websocket_url() {
    for (base, expected) in [
        (
            "https://eu.stt.example.test/transcribe-websocket",
            "wss://eu.stt.example.test/transcribe-websocket",
        ),
        ("http://127.0.0.1:9/rt", "ws://127.0.0.1:9/rt"),
        ("wss://stt.example.test/ws", "wss://stt.example.test/ws"),
    ] {
        let (upstream, _) = socket(Vec::new());
        let dialer = ScriptedDialer::with(Ok(upstream));
        let target = Target::new(PROVIDER_ID, base, MODEL);
        realtime(dialer.clone())
            .connect(&target.view(), &bearer(), open(&[]))
            .await
            .unwrap();
        assert_eq!(dialer.dialed()[0].url.as_str(), expected, "{base}");
    }
}

#[tokio::test]
async fn connect_refuses_an_invalid_deployment_option_before_dialing() {
    let (upstream, _) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(upstream));
    let target = target(&[("enable_speaker_diarization", "yes")]);
    let Err(error) = realtime(dialer.clone())
        .connect(&target.view(), &bearer(), open(&[]))
        .await
    else {
        panic!("an invalid option was accepted");
    };
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    assert!(dialer.dialed().is_empty(), "nothing was dialed");
}

#[tokio::test]
async fn first_frame_is_the_start_request_of_the_deployment_model_and_options() {
    let (mut session, record) = scripted(
        &[
            ("language_hints", "en, de"),
            ("enable_speaker_diarization", "true"),
            ("max_endpoint_delay_ms", "500"),
            ("unrelated_param", "kept-out"),
        ],
        Vec::new(),
    )
    .await;
    send(
        &mut session,
        &json!({
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {"input": {
                    "format": {"type": "audio/pcm", "rate": 16000},
                    "transcription": {"model": "whisper-1", "language": "fr"},
                }},
            },
        }),
    )
    .await;
    send(&mut session, &append(&[1, 0, 2, 0])).await;
    send(&mut session, &json!({"type": "input_audio_buffer.commit"})).await;
    let sent = sent(&record);
    assert_eq!(sent.len(), 3, "start request, audio, finalize");
    let start = text(&sent[0]);
    assert_eq!(
        start["model"], MODEL,
        "the client's model never goes upstream"
    );
    assert_eq!(start["audio_format"], "pcm_s16le");
    assert_eq!(start["sample_rate"], 16000);
    assert_eq!(start["num_channels"], 1);
    assert_eq!(start["enable_endpoint_detection"], true);
    assert_eq!(start["language_hints"], json!(["fr", "en", "de"]));
    assert_eq!(start["enable_speaker_diarization"], true);
    assert_eq!(start["max_endpoint_delay_ms"], 500);
    assert!(start.get("unrelated_param").is_none());
    assert!(
        start.get("api_key").is_none(),
        "the key is in the handshake only"
    );
    assert_eq!(
        sent[1],
        SocketMessage::Binary(Bytes::from_static(&[1, 0, 2, 0]))
    );
    assert_eq!(text(&sent[2]), json!({"type": "finalize"}));
    let events = drain(&mut session).await;
    assert_eq!(kinds(&events), ["session.created"]);
    assert_eq!(
        events[0]["session"]["audio"]["input"]["format"]["rate"],
        16000
    );
}

#[tokio::test]
async fn audio_without_a_session_update_starts_a_default_stream_and_end_closes_it() {
    let (mut session, record) = scripted(&[], Vec::new()).await;
    send(&mut session, &append(&[0, 0])).await;
    send(&mut session, &json!({"type": "input_audio_buffer.end"})).await;
    let sent = sent(&record);
    assert_eq!(sent.len(), 3);
    assert_eq!(text(&sent[0])["sample_rate"], 24000);
    assert!(text(&sent[0]).get("language_hints").is_none());
    assert_eq!(sent[2], SocketMessage::Text(String::new()));
}

#[tokio::test]
async fn untranslatable_client_frames_never_go_upstream() {
    let (mut session, record) = scripted(&[], Vec::new()).await;
    send(&mut session, &append(&[0, 0])).await;
    let before = sent(&record).len();
    send(&mut session, &append(&[1, 2, 3])).await;
    send(
        &mut session,
        &json!({"type": "input_audio_buffer.append", "audio": "not base64!"}),
    )
    .await;
    send_raw(&mut session, "not json").await;
    send(&mut session, &json!({"no": "type"})).await;
    send(
        &mut session,
        &json!({
            "type": "session.update",
            "session": {"input_audio_transcription": {"language": "ja"}},
        }),
    )
    .await;
    send(
        &mut session,
        &json!({"type": "response.create", "response": {"instructions": "talk"}}),
    )
    .await;
    assert_eq!(sent(&record).len(), before, "nothing more went upstream");
    let events = drain(&mut session).await;
    let errors: Vec<_> = events
        .iter()
        .filter(|event| event["type"] == "error")
        .map(|event| event["error"]["message"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(errors.len(), 5, "{events:?}");
    assert!(
        errors
            .iter()
            .any(|message| message.contains("complete samples"))
    );
    assert!(
        errors
            .iter()
            .any(|message| message.contains("once the stream has started"))
    );
}

#[tokio::test]
async fn a_session_update_that_asks_for_other_audio_is_refused() {
    let (mut session, record) = scripted(&[], Vec::new()).await;
    send(
        &mut session,
        &json!({"type": "session.update", "session": {"input_audio_format": "g711_ulaw"}}),
    )
    .await;
    assert!(sent(&record).is_empty());
    let events = drain(&mut session).await;
    assert_eq!(kinds(&events), ["error"]);
}

#[tokio::test]
async fn soniox_tokens_become_transcription_events_billed_by_processed_seconds() {
    let (mut session, record) = scripted(
        &[],
        vec![
            tokens(&[("Bon", true), ("jour", false)], 500),
            tokens(&[("jour", true), ("<fin>", true)], 1500),
        ],
    )
    .await;
    send(&mut session, &append(&[0, 0])).await;
    send(&mut session, &json!({"type": "input_audio_buffer.commit"})).await;
    assert_eq!(sent(&record).len(), 3);
    let events = drain(&mut session).await;
    assert_eq!(
        kinds(&events),
        [
            "session.created",
            "input_audio_buffer.speech_started",
            "conversation.item.input_audio_transcription.delta",
            "conversation.item.input_audio_transcription.delta",
            "conversation.item.input_audio_transcription.completed",
        ]
    );
    let completed = events.last().unwrap();
    assert_eq!(completed["transcript"], "Bonjour");
    assert_eq!(
        completed["usage"],
        json!({"type": "duration", "seconds": 1.5})
    );
    assert_eq!(completed["item_id"], events[1]["item_id"]);
}

#[tokio::test]
async fn endpoint_token_ends_the_turn_and_the_next_completion_bills_only_new_audio() {
    let (mut session, _) = scripted(
        &[],
        vec![
            tokens(&[("one", true), ("<end>", true)], 1000),
            tokens(&[("two", true), ("<end>", true)], 2500),
        ],
    )
    .await;
    send(&mut session, &append(&[0, 0])).await;
    let events = drain(&mut session).await;
    let completed: Vec<_> = events
        .iter()
        .filter(|event| event["type"] == "conversation.item.input_audio_transcription.completed")
        .collect();
    assert_eq!(completed.len(), 2);
    assert_eq!(completed[0]["usage"]["seconds"], 1.0);
    assert_eq!(completed[1]["usage"]["seconds"], 1.5);
    assert_eq!(
        kinds(&events)
            .iter()
            .filter(|kind| *kind == "input_audio_buffer.speech_stopped")
            .count(),
        2
    );
}

#[tokio::test]
async fn completion_classifies_as_a_billed_transcription_window_end() {
    let (mut session, _) =
        scripted(&[], vec![tokens(&[("hi", true), ("<end>", true)], 2000)]).await;
    send(&mut session, &append(&[0, 0])).await;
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
async fn a_cleared_turn_emits_nothing_for_its_tokens() {
    let (mut session, record) = scripted(
        &[],
        vec![tokens(&[("dropped", true), ("<fin>", true)], 800)],
    )
    .await;
    send(&mut session, &append(&[0, 0])).await;
    send(&mut session, &json!({"type": "input_audio_buffer.clear"})).await;
    assert_eq!(text(&sent(&record)[2]), json!({"type": "finalize"}));
    let events = drain(&mut session).await;
    assert_eq!(kinds(&events), ["session.created"]);
}

#[tokio::test]
async fn soniox_error_response_reaches_the_client_as_a_server_error() {
    let (mut session, _) = scripted(
        &[],
        vec![json!({"error_code": 401, "error_message": "Invalid API key"})],
    )
    .await;
    send(&mut session, &append(&[0, 0])).await;
    let events = drain(&mut session).await;
    let error = events.last().unwrap();
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["type"], "server_error");
    assert!(error["error"]["message"].as_str().unwrap().contains("401"));
}

#[tokio::test]
async fn an_unreadable_soniox_frame_ends_the_session_as_malformed() {
    for frame in [
        SocketMessage::Text("not json".to_owned()),
        SocketMessage::Binary(Bytes::from_static(b"\x00\x01")),
        SocketMessage::Text(json!({"tokens": "nope"}).to_string()),
    ] {
        let (upstream, _) = socket(vec![frame]);
        let dialer = ScriptedDialer::with(Ok(upstream));
        let target = target(&[]);
        let mut session = realtime(dialer)
            .connect(&target.view(), &bearer(), open(&[]))
            .await
            .unwrap();
        let first = session.events.next().await.unwrap();
        assert!(first.is_err());
    }
}

#[tokio::test(start_paused = true)]
async fn an_idle_stream_gets_a_keepalive_until_the_client_ends_it() {
    let (upstream, record) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(upstream));
    let target = target(&[]);
    let mut session = realtime(dialer)
        .connect(&target.view(), &bearer(), open(&[]))
        .await
        .unwrap();
    send(&mut session, &append(&[0, 0])).await;
    tokio::time::sleep(Duration::from_secs(6)).await;
    let keepalive = json!({"type": "keepalive"});
    let count = |record: &Sent| {
        sent(record)
            .iter()
            .filter(|message| text(message) == keepalive)
            .count()
    };
    assert_eq!(count(&record), 1);
    send(&mut session, &json!({"type": "input_audio_buffer.end"})).await;
    tokio::time::sleep(Duration::from_secs(20)).await;
    assert_eq!(
        count(&record),
        1,
        "no keepalive after the end of the stream"
    );
    session.close().await;
}

#[tokio::test]
async fn a_websocket_session_round_trips_through_the_real_dialer() {
    let server = WsUpstream::start().await;
    let dialer: Arc<dyn SocketDialer> = Arc::new(
        HttpSocketDialer::new(
            Arc::new(SystemResolver),
            loopback(),
            Duration::from_secs(5),
            false,
        )
        .unwrap(),
    );
    let target = Target::new(PROVIDER_ID, &server.http_url(), MODEL);
    let mut session = realtime(dialer)
        .connect(
            &target.view(),
            &bearer(),
            open(&[("model", "client-model")]),
        )
        .await
        .unwrap();
    send(&mut session, &append(&[5, 0, 6, 0])).await;
    let received = server.received_at_least(2).await;
    let Message::Text(start) = &received[0] else {
        panic!("the start request is a text frame: {received:?}");
    };
    let start: Value = serde_json::from_str(start.as_str()).unwrap();
    assert_eq!(start["model"], MODEL);
    assert_eq!(
        received[1],
        Message::Binary(Bytes::from_static(&[5, 0, 6, 0]))
    );
    let handshake = server.handshakes().remove(0);
    assert_eq!(
        handshake.header("authorization"),
        [format!("Bearer {SECRET}")]
    );
    assert!(!handshake.target.contains("client-model"));
    server
        .send_json(&tokens(&[("hello", true), ("<end>", true)], 1200))
        .await;
    let mut seen = Vec::new();
    while !seen.iter().any(|event: &Value| {
        event["type"] == "conversation.item.input_audio_transcription.completed"
    }) {
        let event = tokio::time::timeout(Duration::from_secs(10), session.events.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        seen.push(json_of(&event));
    }
    assert_eq!(
        kinds(&seen),
        [
            "session.created",
            "input_audio_buffer.speech_started",
            "conversation.item.input_audio_transcription.delta",
            "input_audio_buffer.speech_stopped",
            "conversation.item.input_audio_transcription.completed",
        ]
    );
    assert_eq!(seen[4]["usage"]["seconds"], 1.2);
    session.close().await;
    assert!(server.wait_closed().await);
}

#[tokio::test]
async fn client_frames_faster_than_their_events_drain_close_the_session_instead_of_buffering() {
    let (mut session, record) = scripted(&[], Vec::new()).await;
    for n in 0..MAX_PENDING_CLIENT_EVENTS {
        let sent = session
            .sink
            .send(ClientFrameBytes(Bytes::from_static(b"not json")))
            .await;
        assert!(sent.is_ok(), "refusal {n} is within the cap");
    }
    let overflow = session
        .sink
        .send(ClientFrameBytes(Bytes::from_static(b"not json")))
        .await;
    let Err(error) = overflow else {
        panic!("the frame past the cap was buffered");
    };
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    assert!(sent(&record).is_empty(), "nothing went upstream");
    let events = drain(&mut session).await;
    assert_eq!(
        events.len(),
        MAX_PENDING_CLIENT_EVENTS,
        "no event past the cap was kept"
    );
}
