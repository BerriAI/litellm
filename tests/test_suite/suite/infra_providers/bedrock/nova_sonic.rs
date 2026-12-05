//! Amazon Nova Sonic realtime sessions, per the reference
//! `a713ed6bab:litellm/llms/bedrock/realtime/{handler,transformation,trigger_audio}.py`. The
//! bidirectional stream is a scripted `BidiTransport`: it records the target and every payload the
//! session sends, and answers with Nova events shaped as in the reference's tests (not recorded
//! from AWS; live acceptance is debt in the register). The session's usage is the delta of Nova's
//! cumulative `usageEvent` totals, reported on `response.done`.

use std::net::IpAddr;
use std::num::NonZeroU32;

use futures_util::SinkExt;
use futures_util::future::BoxFuture;
use litellm_infra_http::PolicyLookup;
use litellm_infra_providers_aws::{BidiEvents, BidiTarget, BidiTransport, SdkBidiTransport};
use litellm_ports::provider::AwsSessionKeys;
use litellm_ports::session::{ClientFrameBytes, RealtimeProvider, SessionOpen, UpstreamEvent};
use litellm_test_suite::http_fixture::StaticResolver;
use tokio::sync::{mpsc, oneshot};

use super::p5_aws_services::{Rejecting, organization};
use super::*;

const SONIC: &str = "amazon.nova-2-sonic-v1:0";
const RUNTIME: &str = "https://bedrock-runtime.us-east-1.amazonaws.com";

struct Opened {
    region: String,
    endpoint: String,
    model: String,
    access_key_id: String,
    lookup: PolicyLookup,
}

struct Scripted {
    opened: Mutex<Option<Opened>>,
    input: Mutex<Option<mpsc::Receiver<Bytes>>>,
    script: Mutex<Option<(Vec<Value>, oneshot::Receiver<()>)>>,
}

impl Scripted {
    fn new(script: Vec<Value>) -> (Arc<Scripted>, oneshot::Sender<()>) {
        let (release, released) = oneshot::channel();
        let scripted = Arc::new(Scripted {
            opened: Mutex::new(None),
            input: Mutex::new(None),
            script: Mutex::new(Some((script, released))),
        });
        (scripted, release)
    }

    /// Every payload the session sent so far.
    fn sent(&self) -> Vec<Value> {
        let mut input = self.input.lock().unwrap();
        let receiver = input.as_mut().unwrap();
        let mut sent = Vec::new();
        while let Ok(payload) = receiver.try_recv() {
            sent.push(serde_json::from_slice(&payload).unwrap());
        }
        sent
    }
}

impl BidiTransport for Scripted {
    fn open(
        &self,
        target: BidiTarget,
        input: mpsc::Receiver<Bytes>,
    ) -> BoxFuture<'static, Result<BidiEvents, UpstreamError>> {
        *self.opened.lock().unwrap() = Some(Opened {
            region: target.region,
            endpoint: target.endpoint.to_string(),
            model: target.model,
            access_key_id: target.keys.access_key_id,
            lookup: target.lookup,
        });
        *self.input.lock().unwrap() = Some(input);
        let (script, released) = self.script.lock().unwrap().take().unwrap();
        let events = stream::once(released).flat_map(move |_| {
            stream::iter(
                script
                    .iter()
                    .map(|event| Ok(Bytes::from(event.to_string())))
                    .collect::<Vec<_>>(),
            )
        });
        Box::pin(std::future::ready(Ok(events.boxed() as BidiEvents)))
    }
}

fn open(cap: Option<u32>) -> SessionOpen {
    SessionOpen {
        query: vec![("model".to_owned(), "client".to_owned())],
        max_response_output_tokens: cap.and_then(NonZeroU32::new),
        cancel: CancellationToken::new(),
    }
}

fn nova(name: &str, body: Value) -> Value {
    let mut event = serde_json::Map::new();
    event.insert(name.to_owned(), body);
    json!({"event": event})
}

fn names(payloads: &[Value]) -> Vec<String> {
    payloads
        .iter()
        .map(|payload| {
            payload["event"]
                .as_object()
                .unwrap()
                .keys()
                .next()
                .unwrap()
                .clone()
        })
        .collect()
}

fn json_of(event: UpstreamEvent) -> Value {
    match event {
        UpstreamEvent::Event(event) => serde_json::to_value(&*event).unwrap(),
        UpstreamEvent::Binary(_) => panic!("a JSON event, not binary"),
    }
}

fn frame(event: Value) -> ClientFrameBytes {
    ClientFrameBytes(Bytes::from(event.to_string()))
}

fn sonic(script: Vec<Value>) -> (Target, Arc<Scripted>, oneshot::Sender<()>) {
    let (scripted, release) = Scripted::new(script);
    let mut target = Target::new(RUNTIME, SONIC, &[("region", "us-east-1")]);
    target.adapter = adapter().with_bidi(scripted.clone());
    (target, scripted, release)
}

fn usage_event(input: u64, output: u64, speech_in: u64, speech_out: u64) -> Value {
    nova(
        "usageEvent",
        json!({
            "totalInputTokens": input, "totalOutputTokens": output, "totalTokens": input + output,
            "details": {"total": {
                "input": {"speechTokens": speech_in, "textTokens": input - speech_in},
                "output": {"speechTokens": speech_out, "textTokens": output - speech_out},
            }}
        }),
    )
}

/// One assistant turn as the reference's tests script it: an audio block that ends the turn.
fn assistant_turn(usage: Value) -> Vec<Value> {
    vec![
        nova(
            "contentStart",
            json!({"role": "ASSISTANT", "type": "AUDIO"}),
        ),
        nova(
            "audioOutput",
            json!({"role": "ASSISTANT", "content": "UklGRg=="}),
        ),
        usage,
        nova(
            "contentEnd",
            json!({"type": "AUDIO", "stopReason": "END_TURN"}),
        ),
    ]
}

#[tokio::test]
async fn nova_session_signs_with_the_gateway_keys_and_opens_the_prompt_on_first_audio() {
    let (target, scripted, release) = sonic(Vec::new());
    let view = target.view();
    let credentials = sigv4();
    let mut session = target
        .adapter
        .connect(&view, &credentials, open(None))
        .await
        .unwrap();
    let created = json_of(session.events.next().await.unwrap().unwrap());
    assert_eq!(created["type"], "session.created");
    let opened = scripted.opened.lock().unwrap().take().unwrap();
    assert_eq!(
        (opened.region.as_str(), opened.model.as_str()),
        ("us-east-1", SONIC)
    );
    assert_eq!(opened.endpoint, format!("{RUNTIME}/"));
    assert_eq!(opened.access_key_id, ACCESS_KEY);

    session
        .sink
        .send(frame(json!({"type": "session.update", "session": {
            "instructions": "Be brief.", "voice": "tiffany", "temperature": 0.3, "tools": []
        }})))
        .await
        .unwrap();
    assert!(
        scripted.sent().is_empty(),
        "a session.update only records the settings"
    );
    let updated = json_of(session.events.next().await.unwrap().unwrap());
    assert_eq!(updated["type"], "session.updated");
    assert_eq!(updated["session"]["voice"], "tiffany");

    session
        .sink
        .send(frame(
            json!({"type": "input_audio_buffer.append", "audio": "AAAA"}),
        ))
        .await
        .unwrap();
    session
        .sink
        .send(frame(json!({"type": "input_audio_buffer.commit"})))
        .await
        .unwrap();
    let sent = scripted.sent();
    assert_eq!(
        names(&sent),
        [
            "sessionStart",
            "promptStart",
            "contentStart",
            "textInput",
            "contentEnd",
            "contentStart",
            "audioInput",
            "contentEnd"
        ]
    );
    assert_eq!(
        sent[0]["event"]["sessionStart"]["inferenceConfiguration"],
        json!({"maxTokens": 1024, "topP": 0.9, "temperature": 0.3})
    );
    let prompt = &sent[1]["event"]["promptStart"];
    assert_eq!(prompt["audioOutputConfiguration"]["voiceId"], "tiffany");
    assert_eq!(prompt["audioOutputConfiguration"]["sampleRateHertz"], 24000);
    assert!(prompt.get("toolConfiguration").is_none());
    assert_eq!(sent[2]["event"]["contentStart"]["role"], "SYSTEM");
    assert_eq!(sent[3]["event"]["textInput"]["content"], "Be brief.");
    let audio = &sent[5]["event"]["contentStart"];
    assert_eq!(
        (audio["type"].as_str(), audio["role"].as_str()),
        (Some("AUDIO"), Some("USER"))
    );
    assert_eq!(audio["audioInputConfiguration"]["sampleRateHertz"], 16000);
    assert_eq!(sent[6]["event"]["audioInput"]["content"], "AAAA");

    session.close().await;
    assert_eq!(names(&scripted.sent()), ["promptEnd", "sessionEnd"]);
    drop(release);
}

#[tokio::test]
async fn nova_turn_usage_is_the_delta_of_the_cumulative_totals() {
    let mut script = assistant_turn(usage_event(100, 40, 80, 30));
    script.extend(assistant_turn(usage_event(150, 100, 120, 70)));
    let (target, _scripted, release) = sonic(script);
    let view = target.view();
    let credentials = sigv4();
    let session = target
        .adapter
        .connect(&view, &credentials, open(None))
        .await
        .unwrap();
    release.send(()).unwrap();
    let events: Vec<Value> = session
        .events
        .map(|event| json_of(event.unwrap()))
        .collect()
        .await;
    let kinds: Vec<&str> = events
        .iter()
        .filter_map(|event| event["type"].as_str())
        .filter(|kind| *kind != "session.created")
        .collect();
    assert_eq!(
        kinds[..6],
        [
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
            "response.audio.delta",
            "response.audio.done",
            "response.content_part.done"
        ]
    );
    let done: Vec<&Value> = events
        .iter()
        .filter(|event| event["type"] == "response.done")
        .collect();
    assert_eq!(done.len(), 2, "{kinds:?}");
    assert_eq!(
        done[0]["response"]["usage"],
        json!({"input_tokens": 100, "output_tokens": 40, "total_tokens": 140,
               "input_token_details": {"audio_tokens": 80, "text_tokens": 20, "cached_tokens": 0},
               "output_token_details": {"audio_tokens": 30, "text_tokens": 10}})
    );
    assert_eq!(
        done[1]["response"]["usage"],
        json!({"input_tokens": 50, "output_tokens": 60, "total_tokens": 110,
               "input_token_details": {"audio_tokens": 40, "text_tokens": 10, "cached_tokens": 0},
               "output_token_details": {"audio_tokens": 40, "text_tokens": 20}})
    );
}

#[tokio::test]
async fn nova_usage_reported_after_the_last_turn_settles_on_a_final_response_done() {
    let mut script = assistant_turn(usage_event(10, 5, 10, 5));
    script.push(usage_event(12, 9, 12, 9));
    let (target, _scripted, release) = sonic(script);
    let view = target.view();
    let credentials = sigv4();
    let session = target
        .adapter
        .connect(&view, &credentials, open(None))
        .await
        .unwrap();
    release.send(()).unwrap();
    let done: Vec<Value> = session
        .events
        .map(|event| json_of(event.unwrap()))
        .filter(|event| std::future::ready(event["type"] == "response.done"))
        .collect()
        .await;
    assert_eq!(done.len(), 2);
    assert_eq!(done[1]["response"]["usage"]["input_tokens"], 2);
    assert_eq!(done[1]["response"]["usage"]["output_tokens"], 4);
}

#[tokio::test]
async fn nova_user_transcript_streams_deltas_and_completes_without_speculative_text() {
    let script = vec![
        nova(
            "contentStart",
            json!({"role": "USER", "type": "TEXT",
            "additionalModelFields": "{\"generationStage\":\"SPECULATIVE\"}"}),
        ),
        nova("textOutput", json!({"role": "USER", "content": "hel"})),
        nova("contentEnd", json!({"type": "TEXT"})),
        nova(
            "contentStart",
            json!({"role": "USER", "type": "TEXT",
            "additionalModelFields": "{\"generationStage\":\"FINAL\"}"}),
        ),
        nova("textOutput", json!({"role": "USER", "content": "hello"})),
        nova("contentEnd", json!({"type": "TEXT"})),
    ];
    let (target, _scripted, release) = sonic(script);
    let view = target.view();
    let credentials = sigv4();
    let session = target
        .adapter
        .connect(&view, &credentials, open(None))
        .await
        .unwrap();
    release.send(()).unwrap();
    let events: Vec<Value> = session
        .events
        .map(|event| json_of(event.unwrap()))
        .collect()
        .await;
    let deltas: Vec<&Value> = events
        .iter()
        .filter(|event| event["type"] == "conversation.item.input_audio_transcription.delta")
        .collect();
    assert_eq!(deltas.len(), 2);
    let completed: Vec<&Value> = events
        .iter()
        .filter(|event| event["type"] == "conversation.item.input_audio_transcription.completed")
        .collect();
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0]["transcript"], "hello");
}

#[tokio::test]
async fn nova_items_the_engine_does_not_count_as_user_text_are_refused_and_nothing_is_sent() {
    let (target, scripted, release) = sonic(Vec::new());
    let view = target.view();
    let credentials = sigv4();
    let mut session = target
        .adapter
        .connect(&view, &credentials, open(None))
        .await
        .unwrap();
    let _created = session.events.next().await;
    let refused = [
        json!({"type": "function_call_output", "call_id": "t1", "output": "{\"a\":2}"}),
        json!({"type": "message", "role": "system", "content": [{"type": "input_text", "text": "x"}]}),
        json!({"type": "message", "role": "assistant", "content": [{"type": "input_text", "text": "x"}]}),
        json!({"type": "message", "role": "user", "content": [{"type": "input_audio", "audio": "AAAA"}]}),
        json!({"type": "message", "role": "user"}),
        json!({"type": "function_call", "call_id": "t1", "name": "f", "arguments": "{}"}),
    ];
    for item in refused {
        session
            .sink
            .send(frame(
                json!({"type": "conversation.item.create", "event_id": "i", "item": item}),
            ))
            .await
            .unwrap();
        let error = json_of(session.events.next().await.unwrap().unwrap());
        assert_eq!(error["error"]["code"], "invalid_value", "{item}");
        assert_eq!(error["error"]["param"], "item");
    }
    assert!(
        scripted.sent().is_empty(),
        "no prompt was opened and nothing was sent"
    );
    session
        .sink
        .send(frame(
            json!({"type": "conversation.item.create", "item": {"type": "message",
            "role": "user", "content": [{"type": "input_text", "text": "a"},
                                        {"type": "input_audio", "audio": "AAAA"},
                                        {"type": "input_text", "text": "b"}]}}),
        ))
        .await
        .unwrap();
    let sent = scripted.sent();
    let texts: Vec<&Value> = sent
        .iter()
        .filter_map(|payload| payload["event"].get("textInput"))
        .collect();
    assert_eq!(texts.len(), 1, "one counted message is one Nova text input");
    assert_eq!(texts[0]["content"], "a\nb");
    drop(release);
}

#[tokio::test]
async fn nova_session_update_with_tools_is_refused_as_tool_results_are_not_accounted() {
    let (target, _scripted, release) = sonic(Vec::new());
    let view = target.view();
    let credentials = sigv4();
    let mut session = target
        .adapter
        .connect(&view, &credentials, open(None))
        .await
        .unwrap();
    let _created = session.events.next().await;
    session
        .sink
        .send(frame(
            json!({"type": "session.update", "session": {"tools": [
            {"type": "function", "name": "lookup", "parameters": {"type": "object"}}]}}),
        ))
        .await
        .unwrap();
    let error = json_of(session.events.next().await.unwrap().unwrap());
    assert_eq!(error["error"]["code"], "invalid_value");
    assert_eq!(error["error"]["param"], "session.tools");
    drop(release);
}

#[tokio::test]
async fn nova_text_only_response_create_injects_the_ready_trigger_audio() {
    let (target, scripted, release) = sonic(Vec::new());
    let view = target.view();
    let credentials = sigv4();
    let mut session = target
        .adapter
        .connect(&view, &credentials, open(Some(512)))
        .await
        .unwrap();
    session
        .sink
        .send(frame(
            json!({"type": "conversation.item.create", "item": {"type": "message",
            "role": "user", "content": [{"type": "input_text", "text": "hi"}]}}),
        ))
        .await
        .unwrap();
    session
        .sink
        .send(frame(json!({"type": "response.create"})))
        .await
        .unwrap();
    let sent = scripted.sent();
    assert_eq!(
        sent[0]["event"]["sessionStart"]["inferenceConfiguration"]["maxTokens"],
        512
    );
    let user = sent
        .iter()
        .find(|payload| payload["event"]["contentStart"]["role"] == "USER")
        .unwrap();
    assert_eq!(user["event"]["contentStart"]["interactive"], true);
    let audio: Vec<Vec<u8>> = sent
        .iter()
        .filter_map(|payload| payload["event"]["audioInput"]["content"].as_str())
        .map(|content| STANDARD.decode(content).unwrap())
        .collect();
    let total: usize = audio.iter().map(Vec::len).sum();
    // 0.5 s and 3 s of 16 kHz 16-bit silence around the 15990-byte "ready" utterance.
    assert_eq!(total, 16_000 + 15_990 + 96_000);
    assert!(audio.iter().all(|chunk| chunk.len() <= 1024));
    // The session shape declares what went upstream, rounded up to whole seconds (4), so the
    // engine's turn bound and settlement count the trigger audio.
    assert_eq!(
        target.adapter.injected_response_audio_seconds(),
        u64::try_from(total.div_ceil(32_000)).unwrap()
    );
    assert_eq!(target.adapter.injected_response_audio_seconds(), 4);
    drop(release);
}

#[tokio::test]
async fn nova_refuses_locked_changes_after_the_prompt_and_openai_voices() {
    let (target, _scripted, release) = sonic(Vec::new());
    let view = target.view();
    let credentials = sigv4();
    let mut session = target
        .adapter
        .connect(&view, &credentials, open(None))
        .await
        .unwrap();
    let _created = session.events.next().await;
    session
        .sink
        .send(frame(json!({"type": "session.update", "event_id": "e1",
            "session": {"voice": "alloy"}})))
        .await
        .unwrap();
    let error = json_of(session.events.next().await.unwrap().unwrap());
    assert_eq!(error["error"]["code"], "invalid_value");
    assert_eq!(error["error"]["event_id"], "e1");
    session
        .sink
        .send(frame(
            json!({"type": "session.update", "session": {"temperature": "hot"}}),
        ))
        .await
        .unwrap();
    let error = json_of(session.events.next().await.unwrap().unwrap());
    assert_eq!(error["error"]["code"], "invalid_type");
    session
        .sink
        .send(frame(
            json!({"type": "input_audio_buffer.append", "audio": "AAAA"}),
        ))
        .await
        .unwrap();
    session
        .sink
        .send(frame(
            json!({"type": "session.update", "session": {"instructions": "new"}}),
        ))
        .await
        .unwrap();
    let error = json_of(session.events.next().await.unwrap().unwrap());
    assert_eq!(error["error"]["code"], "session_update_not_applied");
    drop(release);
}

#[tokio::test]
async fn nova_refuses_before_dialing_without_sigv4_an_official_host_or_a_sonic_model() {
    let (scripted, _release) = Scripted::new(Vec::new());
    let bearer = ResolvedCredentials::Header {
        name: http::header::AUTHORIZATION,
        value: SecretValue::new("Bearer k"),
    };
    let (_, rejecting) = Rejecting::new();
    let mut private = Target::new(
        "https://bedrock.example.com",
        SONIC,
        &[("region", "us-east-1")],
    );
    organization(&mut private);
    let mut cases = vec![
        (
            Target::new(RUNTIME, SONIC, &[]),
            bearer,
            UpstreamErrorClass::Auth,
        ),
        (
            Target::new(RUNTIME, SONIC, &[]),
            ResolvedCredentials::None,
            UpstreamErrorClass::Auth,
        ),
        (
            Target::new(RUNTIME, SONIC, &[]),
            rejecting,
            UpstreamErrorClass::Auth,
        ),
        (private, sigv4(), UpstreamErrorClass::BadRequest),
        (
            Target::new(RUNTIME, "amazon.nova-pro-v1:0", &[]),
            sigv4(),
            UpstreamErrorClass::BadRequest,
        ),
        // Nova Sonic v1 is not served (user ruling 2026-12-05), bare or behind a profile.
        (
            Target::new(RUNTIME, "amazon.nova-sonic-v1:0", &[]),
            sigv4(),
            UpstreamErrorClass::BadRequest,
        ),
        (
            Target::new(RUNTIME, "us.amazon.nova-sonic-v1:0", &[]),
            sigv4(),
            UpstreamErrorClass::BadRequest,
        ),
    ];
    let mut org_wrong_region = Target::new(RUNTIME, SONIC, &[("region", "eu-west-1")]);
    organization(&mut org_wrong_region);
    cases.push((org_wrong_region, sigv4(), UpstreamErrorClass::BadRequest));
    for (mut target, credentials, class) in cases {
        target.adapter = adapter().with_bidi(scripted.clone());
        let view = target.view();
        let Err(error) = target
            .adapter
            .connect(&view, &credentials, open(None))
            .await
        else {
            panic!("refused: {}", target.row.upstream_model);
        };
        assert_eq!(
            (error.class, error.sent),
            (class, false),
            "{}",
            target.row.upstream_model
        );
    }
    assert!(
        scripted.opened.lock().unwrap().is_none(),
        "nothing was dialed"
    );
}

#[tokio::test]
async fn nova_response_create_while_a_response_is_pending_is_refused_without_more_trigger_audio() {
    let (target, scripted, release) = sonic(Vec::new());
    let view = target.view();
    let credentials = sigv4();
    let mut session = target
        .adapter
        .connect(&view, &credentials, open(None))
        .await
        .unwrap();
    let _created = session.events.next().await;
    session
        .sink
        .send(frame(json!({"type": "response.create"})))
        .await
        .unwrap();
    let first = scripted.sent();
    let trigger_chunks = first
        .iter()
        .filter(|payload| payload["event"].get("audioInput").is_some())
        .count();
    assert!(trigger_chunks > 0);
    for _ in 0..3 {
        session
            .sink
            .send(frame(
                json!({"type": "response.create", "event_id": "again"}),
            ))
            .await
            .unwrap();
        let error = json_of(session.events.next().await.unwrap().unwrap());
        assert_eq!(
            error["error"]["code"],
            "conversation_already_has_active_response"
        );
        assert_eq!(error["error"]["event_id"], "again");
    }
    assert!(scripted.sent().is_empty(), "nothing more went upstream");
    drop(release);
}

/// The stream's client resolves names under the deployment's URL policy: the gateway-wide policy
/// for a gateway deployment (loopback allowed in these tests) and public addresses only for an
/// organization's, whatever the gateway-wide policy allows.
#[tokio::test]
async fn nova_stream_resolves_under_the_deployment_url_policy() {
    for (org, loopback_allowed) in [(false, true), (true, false)] {
        let (scripted, release) = Scripted::new(Vec::new());
        let mut target = Target::new(RUNTIME, SONIC, &[("region", "us-east-1")]);
        if org {
            organization(&mut target);
        }
        target.adapter = adapter().with_bidi(scripted.clone());
        let view = target.view();
        let credentials = sigv4();
        let _session = target
            .adapter
            .connect(&view, &credentials, open(None))
            .await
            .unwrap();
        let lookup = scripted.opened.lock().unwrap().take().unwrap().lookup;
        assert_eq!(
            lookup.resolve("127.0.0.1").await.is_ok(),
            loopback_allowed,
            "org {org}"
        );
        assert!(lookup.resolve("10.0.0.1").await.is_err(), "org {org}");
        drop(release);
    }
}

/// The SDK's HTTP client dials only addresses its policy lookup allows: an endpoint whose name
/// resolves to an address the policy refuses fails before any connection, and the same name is
/// dialed once the policy allows the address (the control that the client resolves through the
/// lookup and nothing else: the name has no answer outside it).
#[tokio::test]
async fn sdk_stream_dials_only_addresses_the_url_policy_allows() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let host = "bedrock-runtime.us-east-1.amazonaws.com";
    let loopback_ip: IpAddr = "127.0.0.1".parse().unwrap();
    let resolver = StaticResolver::new(&[(host, &[loopback_ip])]);
    let http = HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver)).unwrap();
    let target = |policy: UrlPolicy| BidiTarget {
        endpoint: Url::parse(&format!("https://{host}:{port}")).unwrap(),
        region: "us-east-1".to_owned(),
        model: SONIC.to_owned(),
        keys: AwsSessionKeys {
            access_key_id: ACCESS_KEY.to_owned(),
            secret_access_key: SecretValue::new(SECRET_KEY),
            session_token: None,
            expires_at: None,
        },
        lookup: http.policy_lookup(policy),
    };

    let (_input_tx, input) = mpsc::channel(1);
    let Err(error) = SdkBidiTransport
        .open(target(UrlPolicy::public_only()), input)
        .await
    else {
        panic!("a refused address is never dialed");
    };
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Connection, false)
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(200), listener.accept())
            .await
            .is_err(),
        "nothing was dialed"
    );

    // The listener speaks no TLS: it accepts and hangs up, so the handshake and the open fail.
    let dialed = tokio::spawn(async move { listener.accept().await.map(drop) });
    let (_input_tx, input) = mpsc::channel(1);
    let opened = tokio::time::timeout(
        Duration::from_secs(10),
        SdkBidiTransport.open(target(loopback()), input),
    )
    .await
    .expect("the open ends once the listener hangs up");
    assert!(opened.is_err(), "the listener is not Bedrock");
    dialed
        .await
        .unwrap()
        .expect("the allowed address was dialed");
}

/// The adapter with an outbound proxy configured for the gateway's egress.
fn adapter_behind_proxy() -> BedrockAdapter {
    let config = HttpConfig {
        proxy: Some(Url::parse("http://127.0.0.1:3128").unwrap()),
        ..HttpConfig::default()
    };
    BedrockAdapter::new(BedrockDeps {
        http: HttpClients::new(config).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    })
    .unwrap()
}

/// The SDK's client cannot go through the outbound proxy and must never dial AWS directly, so
/// while a proxy is configured every session (gateway-wide or an organization's) is refused as a
/// configuration error before anything is dialed (user ruling 2026-12-05).
#[tokio::test]
async fn nova_sonic_session_is_refused_before_dialing_when_an_outbound_proxy_is_configured() {
    for org in [false, true] {
        let (scripted, _release) = Scripted::new(Vec::new());
        let mut target = Target::new(RUNTIME, SONIC, &[("region", "us-east-1")]);
        if org {
            organization(&mut target);
        }
        target.adapter = adapter_behind_proxy().with_bidi(scripted.clone());
        let view = target.view();
        let credentials = sigv4();
        let Err(error) = target
            .adapter
            .connect(&view, &credentials, open(None))
            .await
        else {
            panic!("refused behind a proxy (org {org})");
        };
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, false),
            "org {org}"
        );
        assert!(
            scripted.opened.lock().unwrap().is_none(),
            "zero connections (org {org})"
        );
    }
}

/// The control: the same sessions with no proxy configured still connect, directly.
#[tokio::test]
async fn nova_sonic_session_without_an_outbound_proxy_still_connects() {
    for org in [false, true] {
        let (scripted, release) = Scripted::new(Vec::new());
        let mut target = Target::new(RUNTIME, SONIC, &[("region", "us-east-1")]);
        if org {
            organization(&mut target);
        }
        target.adapter = adapter().with_bidi(scripted.clone());
        let view = target.view();
        let credentials = sigv4();
        let _session = target
            .adapter
            .connect(&view, &credentials, open(None))
            .await
            .unwrap();
        assert!(
            scripted.opened.lock().unwrap().is_some(),
            "one connection (org {org})"
        );
        drop(release);
    }
}
