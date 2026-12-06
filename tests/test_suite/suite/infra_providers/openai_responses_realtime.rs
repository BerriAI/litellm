//! Task 21b: the OpenAI and Azure OpenAI Realtime adapter (plan Task 21b, design §8.18.5): the
//! handshake it asks the dialer for, how the upstream's frames become session events, and the
//! HTTP helpers below `/realtime`. Responses stay with the compat adapter (SSOT), so this file
//! holds no Responses case. The upstream is a scripted socket or a recording server whose
//! answers the tests write; the server events follow the documented shape
//! (https://platform.openai.com/docs/api-reference/realtime-server-events, checked 2026-11-08,
//! doc example, not recorded). Real provider bytes are `e2e::p4_realtime_live`.

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use litellm_app::session::{RealtimeEndpoint, SessionEndpoint};
use litellm_domain::ids::OrgId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_infra_providers_openai::Flavor;
use litellm_ports::passthrough::{FaultKind, SocketMessage, UpstreamFault, UpstreamScope};
use litellm_ports::provider::{Provider, ResolvedCredentials};
use litellm_ports::session::{
    ClientFrameBytes, HelperRequest, RealtimeHelper, RealtimeProvider, SessionOpen, UpstreamEvent,
};
use litellm_protocol::realtime::ServerEvent;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use serde_json::json;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::wire::{SECRET, ScriptedDialer, Target, bearer, header, openai_adapter, socket};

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

fn pairs(url: &url::Url) -> Vec<(String, String)> {
    url.query_pairs()
        .map(|(name, value)| (name.into_owned(), value.into_owned()))
        .collect()
}

#[tokio::test]
async fn realtime_connect_builds_ws_url_headers_and_model_query() {
    let target = Target::new("openai", "https://api.openai.com/v1", "gpt-realtime");
    let (socket, _) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(socket));
    let adapter = openai_adapter(Flavor::OpenAi, dialer.clone());
    let (view, creds) = (target.view(), bearer());
    let query = [
        ("model", "the-clients-group"),
        ("intent", "transcription"),
        ("api_key", "client-supplied"),
    ];
    adapter.connect(&view, &creds, open(&query)).await.unwrap();
    let dialed = dialer.dialed();
    let request = &dialed[0];
    assert_eq!(request.url.scheme(), "wss");
    assert_eq!(request.url.host_str(), Some("api.openai.com"));
    assert_eq!(request.url.path(), "/v1/realtime");
    assert_eq!(
        pairs(&request.url),
        [
            ("model".to_owned(), "gpt-realtime".to_owned()),
            ("intent".to_owned(), "transcription".to_owned())
        ]
    );
    assert_eq!(request.headers.injected.len(), 1);
    assert_eq!(request.headers.injected[0].0, "authorization");
    assert_eq!(
        request.headers.injected[0].1.expose(),
        format!("Bearer {SECRET}")
    );
    assert!(request.headers.forwarded.is_empty());
    assert!(matches!(request.scope, UpstreamScope::Global));
}

#[tokio::test]
async fn realtime_connect_respects_base_url_override() {
    let target = Target::new(
        "openai",
        "http://gateway.internal:8080/openai/v1/",
        "gpt-realtime",
    );
    let (socket, _) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(socket));
    let adapter = openai_adapter(Flavor::OpenAi, dialer.clone());
    let (view, creds) = (target.view(), bearer());
    adapter.connect(&view, &creds, open(&[])).await.unwrap();
    let dialed = dialer.dialed();
    assert_eq!(dialed[0].url.scheme(), "ws");
    assert_eq!(dialed[0].url.host_str(), Some("gateway.internal"));
    assert_eq!(dialed[0].url.port(), Some(8080));
    assert_eq!(dialed[0].url.path(), "/openai/v1/realtime");
}

#[tokio::test]
async fn azure_realtime_uses_v1_path_and_api_key_header() {
    let target = Target::new("azure", "https://res.openai.azure.com", "my-deployment");
    let (socket, _) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(socket));
    let adapter = openai_adapter(Flavor::Azure, dialer.clone());
    let (view, creds) = (target.view(), header("api-key", SECRET));
    adapter.connect(&view, &creds, open(&[])).await.unwrap();
    let dialed = dialer.dialed();
    assert_eq!(dialed[0].url.path(), "/openai/v1/realtime");
    assert_eq!(
        pairs(&dialed[0].url),
        [("model".to_owned(), "my-deployment".to_owned())]
    );
    assert_eq!(dialed[0].headers.injected[0].0, "api-key");
    assert_eq!(dialed[0].headers.injected[0].1.expose(), SECRET);
}

#[tokio::test]
async fn azure_ad_token_is_sent_as_bearer() {
    let target = Target::new("azure", "https://res.openai.azure.com", "my-deployment");
    let (socket, _) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(socket));
    let adapter = openai_adapter(Flavor::Azure, dialer.clone());
    let view = target.view();
    let creds = ResolvedCredentials::AzureAd(litellm_util::secret::SecretValue::new("tok"));
    adapter.connect(&view, &creds, open(&[])).await.unwrap();
    assert_eq!(
        dialer.dialed()[0].headers.injected[0].1.expose(),
        "Bearer tok"
    );
}

#[tokio::test]
async fn an_org_deployment_without_credentials_is_refused_before_any_dial() {
    let owner = Some(OrgId::new(Ulid::new()));
    let target = Target::owned(
        "openai",
        "https://api.openai.com/v1",
        "gpt-realtime",
        owner,
        DeploymentParams::default(),
    );
    let dialer = ScriptedDialer::with(Err(UpstreamFault {
        kind: FaultKind::Connect,
        sent: false,
    }));
    let adapter = openai_adapter(Flavor::OpenAi, dialer.clone());
    let view = target.view();
    let refused = adapter
        .connect(&view, &ResolvedCredentials::None, open(&[]))
        .await
        .err()
        .unwrap();
    assert_eq!(refused.class, UpstreamErrorClass::Auth);
    assert!(!refused.sent);
    assert!(dialer.dialed().is_empty());
}

#[tokio::test]
async fn an_org_deployment_dials_with_the_org_scope() {
    let owner = Some(OrgId::new(Ulid::new()));
    let target = Target::owned(
        "openai",
        "https://api.openai.com/v1",
        "gpt-realtime",
        owner,
        DeploymentParams::default(),
    );
    let (socket, _) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(socket));
    let adapter = openai_adapter(Flavor::OpenAi, dialer.clone());
    let (view, creds) = (target.view(), bearer());
    adapter.connect(&view, &creds, open(&[])).await.unwrap();
    assert!(matches!(dialer.dialed()[0].scope, UpstreamScope::Org));
}

#[tokio::test]
async fn a_failed_dial_keeps_whether_anything_was_sent() {
    for (kind, sent, class) in [
        (FaultKind::Policy, false, UpstreamErrorClass::Connection),
        (FaultKind::Timeout, true, UpstreamErrorClass::Timeout),
    ] {
        let target = Target::new("openai", "https://api.openai.com/v1", "gpt-realtime");
        let dialer = ScriptedDialer::with(Err(UpstreamFault { kind, sent }));
        let adapter = openai_adapter(Flavor::OpenAi, dialer);
        let (view, creds) = (target.view(), bearer());
        let failed = adapter
            .connect(&view, &creds, open(&[]))
            .await
            .err()
            .unwrap();
        assert_eq!((failed.class, failed.sent), (class, sent));
    }
}

#[tokio::test]
async fn the_session_carries_frames_both_ways() {
    let done = json!({
        "type": "response.done",
        "response": {"id": "resp_1", "status": "completed",
            "usage": {"input_tokens": 12, "output_tokens": 7}}
    });
    let other = json!({"type": "session.created", "session": {}});
    let (socket, sent) = socket(vec![
        SocketMessage::Text(done.to_string()),
        SocketMessage::Text(other.to_string()),
        SocketMessage::Binary(Bytes::from_static(b"\x00\x01")),
    ]);
    let dialer = ScriptedDialer::with(Ok(socket));
    let adapter = openai_adapter(Flavor::OpenAi, dialer);
    let target = Target::new("openai", "https://api.openai.com/v1", "gpt-realtime");
    let (view, creds) = (target.view(), bearer());
    let mut session = adapter.connect(&view, &creds, open(&[])).await.unwrap();
    let frame = br#"{"type":"input_audio_buffer.append","audio":"AAAA"}"#;
    session
        .sink
        .send(ClientFrameBytes(Bytes::from_static(frame)))
        .await
        .unwrap();
    let events: Vec<_> = session.events.collect().await;
    assert_eq!(events.len(), 3);
    match events[0].as_ref().unwrap() {
        UpstreamEvent::Event(event) => match event.as_ref() {
            ServerEvent::ResponseDone(done) => {
                let usage = done.response.usage.value().unwrap();
                assert_eq!(
                    (usage.input_tokens, usage.output_tokens),
                    (Some(12), Some(7))
                );
            }
            _ => panic!("response.done is typed"),
        },
        UpstreamEvent::Binary(_) => panic!("text frame"),
    }
    assert!(matches!(
        events[1].as_ref().unwrap(),
        UpstreamEvent::Event(event) if matches!(event.as_ref(), ServerEvent::Other(_))
    ));
    assert!(matches!(
        events[2].as_ref().unwrap(),
        UpstreamEvent::Binary(bytes) if bytes.as_ref() == b"\x00\x01"
    ));
    let sent = sent.lock().unwrap();
    assert_eq!(sent.len(), 1);
    assert!(matches!(&sent[0], SocketMessage::Text(text) if text.as_bytes() == frame));
}

/// User ruling 2026-12-06 (ruling 123): a `session.update` that names a model goes upstream naming
/// the deployment's model, the one on the upgrade URL; a frame without one goes byte for byte.
#[tokio::test]
async fn a_session_update_naming_another_model_goes_upstream_with_the_deployment_model() {
    let (socket, sent) = socket(Vec::new());
    let dialer = ScriptedDialer::with(Ok(socket));
    let adapter = openai_adapter(Flavor::OpenAi, dialer);
    let target = Target::new("openai", "https://api.openai.com/v1", "gpt-realtime");
    let (view, creds) = (target.view(), bearer());
    let mut session = adapter.connect(&view, &creds, open(&[])).await.unwrap();
    let update = json!({"type": "session.update",
                        "session": {"model": "gpt-4o-realtime-preview", "instructions": "x"}});
    let plain = br#"{"type":"session.update","session":{"instructions":"x"}}"#;
    for frame in [Bytes::from(update.to_string()), Bytes::from_static(plain)] {
        session.sink.send(ClientFrameBytes(frame)).await.unwrap();
    }
    let sent = sent.lock().unwrap();
    let SocketMessage::Text(first) = &sent[0] else {
        panic!("a text frame");
    };
    let first: serde_json::Value = serde_json::from_str(first).unwrap();
    assert_eq!(first["session"]["model"], "gpt-realtime");
    assert_eq!(first["session"]["instructions"], "x");
    assert!(matches!(&sent[1], SocketMessage::Text(text) if text.as_bytes() == plain));
}

#[tokio::test]
async fn a_text_frame_that_is_not_json_ends_the_stream_with_a_malformed_error() {
    let (socket, _) = socket(vec![SocketMessage::Text("not json".to_owned())]);
    let dialer = ScriptedDialer::with(Ok(socket));
    let adapter = openai_adapter(Flavor::OpenAi, dialer);
    let target = Target::new("openai", "https://api.openai.com/v1", "gpt-realtime");
    let (view, creds) = (target.view(), bearer());
    let session = adapter.connect(&view, &creds, open(&[])).await.unwrap();
    let events: Vec<_> = session.events.collect().await;
    let failure = events[0].as_ref().err().unwrap();
    assert_eq!(failure.class, UpstreamErrorClass::Server);
    assert!(failure.sent);
}

fn helper(kind: RealtimeHelper, content_type: &str, body: &'static [u8]) -> HelperRequest {
    HelperRequest {
        helper: kind,
        content_type: content_type.to_owned(),
        body: Bytes::from_static(body),
        query: vec![("model".to_owned(), "the-clients-group".to_owned())],
    }
}

#[tokio::test]
async fn helpers_forward_body_and_content_type_and_answer_with_the_upstreams_type() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({"value": "ek_abc"})));
    server.queue(Reply::bytes("application/sdp", b"v=0 answer"));
    let target = Target::new(
        "openai",
        &format!("{}/v1", server.base_url()),
        "gpt-realtime",
    );
    let adapter = openai_adapter(
        Flavor::OpenAi,
        ScriptedDialer::with(Err(UpstreamFault {
            kind: FaultKind::Connect,
            sent: false,
        })),
    );
    let (view, creds) = (target.view(), bearer());
    let secret = adapter
        .helper(
            &view,
            &creds,
            helper(
                RealtimeHelper::ClientSecret,
                "application/json",
                br#"{"session":{}}"#,
            ),
        )
        .await
        .unwrap();
    assert_eq!(secret.content_type, "application/json");
    let call = adapter
        .helper(
            &view,
            &creds,
            helper(RealtimeHelper::Call, "application/sdp", b"v=0 offer"),
        )
        .await
        .unwrap();
    assert_eq!(call.content_type, "application/sdp");
    assert_eq!(call.body.as_ref(), b"v=0 answer");
    let requests = server.requests();
    assert_eq!(requests[0].path, "/v1/realtime/client_secrets");
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].header("content-type"), Some("application/json"));
    assert_eq!(requests[0].body.as_ref(), br#"{"session":{}}"#);
    assert_eq!(requests[0].query, None);
    assert_eq!(requests[1].path, "/v1/realtime/calls");
    assert_eq!(requests[1].header("content-type"), Some("application/sdp"));
    assert_eq!(requests[1].query.as_deref(), Some("model=gpt-realtime"));
    for request in &requests {
        assert_eq!(
            request.header("authorization"),
            Some(format!("Bearer {SECRET}").as_str())
        );
    }
}

#[tokio::test]
async fn a_helper_failure_is_classified_with_its_status_and_code() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(
        Reply::json(
            429,
            &json!({"error": {"code": "rate_limit_exceeded", "message": "slow down"}}),
        )
        .with_header("retry-after", "7"),
    );
    let target = Target::new(
        "openai",
        &format!("{}/v1", server.base_url()),
        "gpt-realtime",
    );
    let adapter = openai_adapter(
        Flavor::OpenAi,
        ScriptedDialer::with(Err(UpstreamFault {
            kind: FaultKind::Connect,
            sent: false,
        })),
    );
    let (view, creds) = (target.view(), bearer());
    let failed = adapter
        .helper(
            &view,
            &creds,
            helper(
                RealtimeHelper::TranscriptionSession,
                "application/json",
                b"{}",
            ),
        )
        .await
        .unwrap_err();
    assert_eq!(failed.class, UpstreamErrorClass::RateLimited);
    assert_eq!(failed.status, Some(429));
    assert_eq!(failed.provider_code.as_deref(), Some("rate_limit_exceeded"));
    assert_eq!(failed.retry_after, Some(std::time::Duration::from_secs(7)));
    assert!(failed.sent);
}

#[tokio::test]
async fn only_statuses_rejected_before_any_work_are_declared_unbilled() {
    let target = Target::new("openai", "https://api.openai.com/v1", "gpt-realtime");
    let view = target.view();
    for flavor in [Flavor::OpenAi, Flavor::Azure] {
        let (socket, _) = socket(Vec::new());
        let adapter = openai_adapter(flavor, ScriptedDialer::with(Ok(socket)));
        let zero = adapter.proven_zero_statuses(&view);
        for status in [400, 401, 403, 404, 422, 429] {
            assert!(zero.contains(&status), "{status}");
        }
        for status in [500, 502, 503, 504] {
            assert!(!zero.contains(&status), "{status}");
        }
    }
}

fn session_update_of(provider: &str, query: &[(&str, &str)]) -> Option<serde_json::Value> {
    let target = Target::new(provider, "https://api.openai.com/v1", "gpt-realtime");
    let query: Vec<(String, String)> = query
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect();
    let overrides = RealtimeEndpoint::session_overrides(&target.row, &query);
    RealtimeEndpoint::session_setup(&overrides).map(|frame| serde_json::from_slice(&frame).unwrap())
}

#[test]
fn realtime_session_update_disables_auto_reply_when_asked() {
    let manual = json!({"type": "server_vad", "create_response": false});
    for provider in ["openai", "azure"] {
        let update = session_update_of(provider, &[]).unwrap();
        assert_eq!(update["type"], "session.update");
        assert_eq!(update["session"]["turn_detection"], manual, "{provider}");
    }
    assert!(session_update_of("openai", &[("intent", "transcription")]).is_none());
    assert!(session_update_of("some-other-provider", &[]).is_none());
}

#[tokio::test]
async fn realtime_auth_header_is_not_logged() {
    let target = Target::new("openai", "https://api.openai.com/v1", "gpt-realtime");
    let adapter = openai_adapter(
        Flavor::OpenAi,
        ScriptedDialer::with(Err(UpstreamFault {
            kind: FaultKind::Policy,
            sent: false,
        })),
    );
    let (view, creds) = (target.view(), bearer());
    let failed = adapter
        .connect(&view, &creds, open(&[]))
        .await
        .err()
        .unwrap();
    assert!(!format!("{failed:?}").contains(SECRET));
    assert!(!failed.to_string().contains(SECRET));

    for credentials in [
        bearer(),
        ResolvedCredentials::Query {
            name: "key".to_owned(),
            value: litellm_util::secret::SecretValue::new(SECRET),
        },
    ] {
        let (socket, _) = socket(Vec::new());
        let dialer = ScriptedDialer::with(Ok(socket));
        let adapter = openai_adapter(Flavor::OpenAi, dialer.clone());
        adapter
            .connect(&view, &credentials, open(&[]))
            .await
            .unwrap();
        let dialed = dialer.dialed();
        assert!(
            !dialed[0].url.as_str().contains(SECRET),
            "the credential travels beside the URL, never in it"
        );
    }
}
