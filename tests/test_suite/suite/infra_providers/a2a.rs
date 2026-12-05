//! The A2A chat provider (design §7.3.8, §8.23.7): what it sends an agent (`message/send` and
//! `message/stream` of A2A 0.3), how it reads an agent's reply, and what it refuses. The upstream
//! is `RecordingServer`, a local server whose replies these tests write, so what is checked is the
//! adapter's wire behaviour and its bounds, not an agent's own bytes. The reference is the
//! gateway's `litellm/llms/a2a`.

use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use litellm_domain::router::policy::{DeploymentParams, UnsupportedPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_agents::AgentDeps;
use litellm_infra_providers_agents::a2a::{A2aAdapter, PROVIDER_ID};
use litellm_ports::provider::{
    ChatProvider, CostBoundProvider, FrozenBody, Outcome, Protocol, Provider, ResolvedCredentials,
    StreamItem, UpstreamError,
};
use litellm_protocol::chat;
use litellm_test_suite::recording_server::{Recorded, RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::azure_ai::{
    FixedClock, KEY, base_of, call, deployment_row, deployment_view, loopback, with_provider_params,
};
use super::p5_services::frozen;
use super::wire::price;

const PIXEL: &str = "iVBORw0KGgo=";

fn deps(policy: UrlPolicy) -> AgentDeps {
    AgentDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: policy,
        clock: Arc::new(FixedClock),
        ids: Arc::new(litellm_app::UlidGen),
        prices: Arc::new(super::wire::RealCatalog),
    }
}

fn adapter() -> A2aAdapter {
    A2aAdapter::new(deps(loopback()))
}

fn params(pairs: &[(&str, &str)], policy: UnsupportedPolicy) -> DeploymentParams {
    DeploymentParams {
        unsupported_params: policy,
        ..with_provider_params(pairs)
    }
}

fn chat_request(extra: Value) -> chat::Request {
    let mut body = json!({"model": "agent", "messages": [{"role": "user", "content": "hi"}]});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

fn message_reply(text: &str) -> Reply {
    Reply::json(
        200,
        &json!({"jsonrpc": "2.0", "id": "1", "result": {
            "kind": "message", "role": "agent", "messageId": "m",
            "parts": [{"kind": "text", "text": text}]
        }}),
    )
}

async fn open(
    adapter: &A2aAdapter,
    server: &RecordingServer,
    base_path: &str,
    deployment: DeploymentParams,
    request: chat::Request,
) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
    let row = deployment_row(
        PROVIDER_ID,
        &format!("{}{base_path}", server.base_url()),
        "agent",
        deployment,
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let span = tracing::Span::none();
    let mut the_call = call(request, &view, &creds, &span);
    the_call.timeouts = Timeouts {
        idle: Duration::from_secs(5),
        ..Timeouts::default()
    };
    adapter.chat(the_call).await
}

async fn answer(
    adapter: &A2aAdapter,
    server: &RecordingServer,
    request: chat::Request,
) -> Result<(String, Usage), UpstreamError> {
    match open(
        adapter,
        server,
        "",
        params(&[], UnsupportedPolicy::Reject),
        request,
    )
    .await?
    {
        Outcome::Complete(response, usage) => Ok((
            response.choices[0]
                .message
                .content
                .value()
                .cloned()
                .unwrap_or_default(),
            usage,
        )),
        Outcome::Stream(_) => panic!("a complete answer was expected"),
    }
}

fn sent(server: &RecordingServer) -> Recorded {
    let requests = server.requests();
    assert_eq!(requests.len(), 1, "one request to the agent");
    requests.into_iter().next().unwrap()
}

fn refused(error: &UpstreamError) {
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false),
        "{error:?}"
    );
}

#[tokio::test]
async fn a2a_message_conversion_keeps_text_and_files_and_reports_loss() {
    let adapter = adapter();
    let server = RecordingServer::start().await.unwrap();
    server.queue(message_reply("pong"));
    let request = chat_request(json!({"messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [
            {"type": "text", "text": "look "},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{PIXEL}")}}
        ]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "ping"}
    ]}));
    let (text, _) = answer(&adapter, &server, request).await.unwrap();
    assert_eq!(text, "pong");

    let request = sent(&server);
    assert_eq!(request.method, "POST");
    assert_eq!(request.header("authorization"), Some("Bearer test-key"));
    let body = request.json();
    assert_eq!(body["jsonrpc"], "2.0");
    assert_eq!(body["method"], "message/send");
    assert!(!body["id"].as_str().unwrap().is_empty());
    assert_eq!(body["params"]["configuration"], json!({"blocking": true}));
    let message = &body["params"]["message"];
    assert_eq!(message["kind"], "message");
    assert_eq!(message["role"], "user");
    assert!(!message["messageId"].as_str().unwrap().is_empty());
    assert_eq!(
        message["parts"],
        json!([
            {"kind": "text", "text": "system: be brief\nuser: look \nassistant: ok\nuser: ping"},
            {"kind": "file", "file": {"bytes": PIXEL, "mimeType": "image/png"}}
        ])
    );
}

#[tokio::test]
async fn what_an_agent_cannot_carry_is_refused_before_anything_is_sent() {
    let adapter = adapter();
    let server = RecordingServer::start().await.unwrap();
    let bad = [
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.test/cat.png"}}]}]}),
        json!({"messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}]}),
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,***"}}]}]}),
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:text/plain,hello"}}]}]}),
        json!({"messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}]}),
        json!({"messages": [
            {"role": "user", "content": "x"},
            {"role": "tool", "tool_call_id": "c", "content": "result"}]}),
        json!({"messages": []}),
        json!({"messages": [{"role": "user", "content": ""}]}),
    ];
    for extra in bad {
        let error = answer(&adapter, &server, chat_request(extra.clone()))
            .await
            .unwrap_err();
        refused(&error);
    }
    assert!(server.requests().is_empty(), "nothing reached the agent");
}

#[tokio::test]
async fn parameters_the_request_cannot_carry_follow_the_deployments_policy_and_n_is_always_refused()
{
    let adapter = adapter();
    let server = RecordingServer::start().await.unwrap();
    let request = || chat_request(json!({"temperature": 0.2, "max_tokens": 5, "stream": false}));

    let strict = open(
        &adapter,
        &server,
        "",
        params(&[], UnsupportedPolicy::Reject),
        request(),
    )
    .await;
    refused(&strict.err().unwrap());
    assert!(server.requests().is_empty());

    server.queue(message_reply("ok"));
    let dropped = open(
        &adapter,
        &server,
        "",
        params(&[], UnsupportedPolicy::Drop),
        request(),
    )
    .await;
    assert!(matches!(dropped, Ok(Outcome::Complete(..))));
    let body = sent(&server).json();
    assert_eq!(
        body["params"],
        json!({"message": body["params"]["message"], "configuration": {"blocking": true}}),
        "no sampling parameter is sent"
    );

    let many = open(
        &adapter,
        &server,
        "",
        params(&[], UnsupportedPolicy::Drop),
        chat_request(json!({"n": 2})),
    )
    .await;
    refused(&many.err().unwrap());
    assert_eq!(server.requests().len(), 1, "a refused call sends nothing");
}

#[tokio::test]
async fn the_text_of_a_reply_is_read_from_every_shape_the_agents_use() {
    let adapter = adapter();
    let part = |text: &str| json!({"kind": "text", "text": text});
    let replies = [
        (
            json!({"kind": "message", "parts": [part("a"), part("b")]}),
            "a b",
        ),
        (json!({"message": {"parts": [part("nested")]}}), "nested"),
        (
            json!({"kind": "task", "status": {"state": "completed",
                "message": {"parts": [part("from status")]}}}),
            "from status",
        ),
        (
            json!({"kind": "task", "status": {"state": "completed"},
                "artifacts": [{"parts": [part("first")]}, {"parts": [part("second")]}]}),
            "first",
        ),
        (
            json!({"kind": "artifact-update", "artifact": {"parts": [part("streamed")]}}),
            "streamed",
        ),
        (
            json!({"kind": "message", "parts": [part("x"),
                {"kind": "group", "parts": [part("y"), {"parts": [part("z")]}]}]}),
            "x y z",
        ),
        (
            json!({"kind": "task", "status": {"state": "completed"}}),
            "",
        ),
    ];
    for (result, expected) in replies {
        let server = RecordingServer::start().await.unwrap();
        server.queue(Reply::json(
            200,
            &json!({"jsonrpc": "2.0", "id": "1", "result": result}),
        ));
        let (text, _) = answer(&adapter, &server, chat_request(json!({})))
            .await
            .unwrap();
        assert_eq!(text, expected, "{result}");
    }
}

#[tokio::test]
async fn nested_parts_beyond_the_depth_cap_are_not_followed() {
    let adapter = adapter();
    let mut nested = json!({"kind": "text", "text": "too deep"});
    for _ in 0..12 {
        nested = json!({"parts": [nested]});
    }
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"jsonrpc": "2.0", "id": "1", "result": {"kind": "message", "parts": [nested]}}),
    ));
    let (text, _) = answer(&adapter, &server, chat_request(json!({})))
        .await
        .unwrap();
    assert_eq!(text, "");
}

#[tokio::test]
async fn agent_chat_usage_is_estimated_when_the_platform_reports_none() {
    let adapter = adapter();
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"jsonrpc": "2.0", "id": "1", "result": {
            "kind": "message", "parts": [{"kind": "text", "text": "hello"}],
            "usage": {"input_tokens": 99, "output_tokens": 99}}}),
    ));
    let (_, usage) = answer(&adapter, &server, chat_request(json!({})))
        .await
        .unwrap();
    assert_eq!(usage, Usage::estimated());
    assert_eq!(usage.usage_source, UsageSource::Estimated);

    let row = deployment_row(
        PROVIDER_ID,
        "http://127.0.0.1:1",
        "agent",
        params(&[], UnsupportedPolicy::Reject),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let capabilities = adapter.capabilities(&view);
    assert_eq!(
        capabilities.native.iter().collect::<Vec<_>>(),
        [Protocol::Chat]
    );
    assert_eq!(
        capabilities.usage_source[&Protocol::Chat],
        UsageSource::Estimated
    );
}

#[tokio::test]
async fn an_agent_error_or_an_unreadable_answer_is_a_failure_of_the_call() {
    let adapter = adapter();
    let cases = [
        (
            Reply::json(
                200,
                &json!({"jsonrpc": "2.0", "id": "1", "error": {"code": -32602, "message": "bad"}}),
            ),
            UpstreamErrorClass::BadRequest,
        ),
        (
            Reply::json(
                200,
                &json!({"jsonrpc": "2.0", "id": "1", "error": {"code": -32000, "message": "boom"}}),
            ),
            UpstreamErrorClass::Server,
        ),
        (
            Reply::bytes("application/json", b"not json"),
            UpstreamErrorClass::Server,
        ),
        (
            Reply::json(200, &json!({"jsonrpc": "2.0", "id": "1"})),
            UpstreamErrorClass::Server,
        ),
        (
            Reply::json(200, &json!({"jsonrpc": "2.0", "id": "1", "result": "text"})),
            UpstreamErrorClass::Server,
        ),
        (
            Reply::json(
                200,
                &json!({"jsonrpc": "2.0", "id": "1", "result": {
                    "kind": "task", "status": {"state": "failed"}}}),
            ),
            UpstreamErrorClass::Server,
        ),
        (
            Reply::json(401, &json!({"error": "no"})),
            UpstreamErrorClass::Auth,
        ),
        (
            Reply::json(429, &json!({"error": "slow"})),
            UpstreamErrorClass::RateLimited,
        ),
    ];
    for (reply, class) in cases {
        let server = RecordingServer::start().await.unwrap();
        server.queue(reply.clone());
        let error = answer(&adapter, &server, chat_request(json!({})))
            .await
            .unwrap_err();
        assert_eq!((error.class, error.sent), (class, true), "{reply:?}");
    }
}

async fn items(
    outcome: Outcome<chat::Response, chat::Chunk>,
) -> Vec<Result<StreamItem<chat::Chunk>, UpstreamError>> {
    match outcome {
        Outcome::Stream(stream) => stream.collect().await,
        Outcome::Complete(..) => panic!("a stream was expected"),
    }
}

fn text_of(chunk: &chat::Chunk) -> String {
    chunk
        .choices
        .iter()
        .filter_map(|choice| choice.delta.content.value().cloned())
        .collect()
}

fn finish_of(chunk: &chat::Chunk) -> Option<String> {
    chunk.choices[0].finish_reason.value().cloned()
}

#[tokio::test]
async fn a_stream_uses_message_stream_and_ends_with_the_estimated_usage() {
    let adapter = adapter();
    let server = RecordingServer::start().await.unwrap();
    let working = json!({"jsonrpc": "2.0", "id": "1", "result": {
        "kind": "status-update", "final": false, "status": {"state": "working"}}})
    .to_string();
    let first = json!({"jsonrpc": "2.0", "id": "1", "result": {
        "kind": "artifact-update", "artifact": {"parts": [{"kind": "text", "text": "hel"}]}}})
    .to_string();
    let second = json!({"jsonrpc": "2.0", "id": "1", "result": {
        "kind": "artifact-update", "artifact": {"parts": [{"kind": "text", "text": "lo"}]}}})
    .to_string();
    let done = json!({"jsonrpc": "2.0", "id": "1", "result": {
        "kind": "status-update", "final": true, "status": {"state": "completed"}}})
    .to_string();
    server.queue(Reply::sse(&[&working, &first, &second, &done]));

    let outcome = open(
        &adapter,
        &server,
        "",
        params(&[], UnsupportedPolicy::Reject),
        chat_request(json!({"stream": true})),
    )
    .await
    .unwrap();
    let items = items(outcome).await;

    let request = sent(&server);
    assert_eq!(request.header("accept"), Some("text/event-stream"));
    let body = request.json();
    assert_eq!(body["method"], "message/stream");
    assert!(body["params"].get("configuration").is_none());

    let chunks: Vec<&chat::Chunk> = items
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(chunk)) => Some(chunk),
            _ => None,
        })
        .collect();
    assert_eq!(chunks.len(), 3, "the idle status event makes no chunk");
    assert_eq!(
        chunks
            .iter()
            .map(|chunk| text_of(chunk))
            .collect::<Vec<_>>(),
        ["hel", "lo", ""]
    );
    assert_eq!(
        chunks[0].choices[0].delta.role.value().map(String::as_str),
        Some("assistant")
    );
    assert_eq!(finish_of(chunks[1]), None);
    assert_eq!(finish_of(chunks[2]), Some("stop".to_owned()));
    match items.last() {
        Some(Ok(StreamItem::Usage(usage))) => assert_eq!(*usage, Usage::estimated()),
        other => panic!("the stream ends with its usage, got {other:?}"),
    }
}

#[tokio::test]
async fn a_stream_cut_before_the_task_ends_fails_and_an_agent_error_ends_it() {
    let adapter = adapter();
    let open_stream = |events: Vec<String>| {
        let adapter = &adapter;
        async move {
            let server = RecordingServer::start().await.unwrap();
            let refs: Vec<&str> = events.iter().map(String::as_str).collect();
            server.queue(Reply::sse(&refs));
            let outcome = open(
                adapter,
                &server,
                "",
                params(&[], UnsupportedPolicy::Reject),
                chat_request(json!({"stream": true})),
            )
            .await
            .unwrap();
            items(outcome).await
        }
    };
    let text = json!({"jsonrpc": "2.0", "id": "1", "result": {
        "kind": "message", "parts": [{"kind": "text", "text": "partial"}]}})
    .to_string();
    let cut = open_stream(vec![text.clone()]).await;
    assert_eq!(cut.len(), 2);
    assert!(matches!(cut[0], Ok(StreamItem::Event(_))));
    let error = cut[1].as_ref().err().unwrap();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Connection, true)
    );

    let failure =
        json!({"jsonrpc": "2.0", "id": "1", "error": {"code": -32000, "message": "x"}}).to_string();
    let broken = open_stream(vec![text, failure]).await;
    assert_eq!(broken.len(), 2);
    let error = broken[1].as_ref().err().unwrap();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn fake_stream_agents_commit_on_the_first_chunk_and_settle_estimated() {
    let adapter = adapter();
    let server = RecordingServer::start().await.unwrap();
    server.queue(message_reply("whole answer"));
    let outcome = open(
        &adapter,
        &server,
        "",
        params(&[("streaming", "false")], UnsupportedPolicy::Reject),
        chat_request(json!({"stream": true})),
    )
    .await
    .unwrap();
    let items = items(outcome).await;

    let body = sent(&server).json();
    assert_eq!(
        body["method"], "message/send",
        "a card without streaming is asked for one answer"
    );
    assert_eq!(items.len(), 3);
    let Ok(StreamItem::Event(first)) = &items[0] else {
        panic!("the first item is the answer");
    };
    assert_eq!(text_of(first), "whole answer");
    let Ok(StreamItem::Event(last)) = &items[1] else {
        panic!("then the finish");
    };
    assert_eq!(finish_of(last), Some("stop".to_owned()));
    match &items[2] {
        Ok(StreamItem::Usage(usage)) => assert_eq!(*usage, Usage::estimated()),
        other => panic!("usage closes the stream, got {other:?}"),
    }
}

#[tokio::test]
async fn self_hosted_agent_target_to_private_range_is_refused() {
    let adapter = A2aAdapter::new(deps(UrlPolicy::public_only()));
    let server = RecordingServer::start().await.unwrap();
    server.queue(message_reply("never"));
    for stream in [false, true] {
        let error = open(
            &adapter,
            &server,
            "",
            params(&[], UnsupportedPolicy::Reject),
            chat_request(json!({"stream": stream})),
        )
        .await
        .err()
        .unwrap();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Connection, false),
            "stream={stream}"
        );
    }
    assert!(
        server.requests().is_empty(),
        "the private address was never called"
    );
}

#[tokio::test]
async fn the_endpoint_is_the_deployments_url_without_a_trailing_slash() {
    let adapter = adapter();
    let server = RecordingServer::start().await.unwrap();
    server.queue(message_reply("ok"));
    let outcome = open(
        &adapter,
        &server,
        "/agents/echo/",
        params(&[], UnsupportedPolicy::Reject),
        chat_request(json!({})),
    )
    .await
    .unwrap();
    assert!(matches!(outcome, Outcome::Complete(..)));
    assert_eq!(sent(&server).path, "/agents/echo");
}

#[test]
fn an_agent_cannot_be_bounded_for_a_hard_budget() {
    let adapter = adapter();
    let row = deployment_row(
        PROVIDER_ID,
        "http://127.0.0.1:1",
        "agent",
        params(&[], UnsupportedPolicy::Reject),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let request = frozen(FrozenBody::Chat(chat_request(json!({"max_tokens": 5}))));
    let error = adapter.bound(&view, &request, &price()).unwrap_err();
    assert_eq!(error.reason, "output_cap_not_enforced");
}

#[test]
fn credentials_are_a_bearer_header_and_the_adapter_serves_chat_only() {
    let adapter = adapter();
    let ResolvedCredentials::Header { name, value } =
        adapter.credentials_for(&SecretValue::new("k")).unwrap()
    else {
        panic!("a header credential");
    };
    assert_eq!(name.as_str(), "authorization");
    assert_eq!(value.expose(), "Bearer k");
    let ports = litellm_infra_providers_agents::all(deps(loopback()));
    assert_eq!(ports.len(), 5);
    let ports = ports
        .iter()
        .find(|ports| ports.provider().id().0 == PROVIDER_ID)
        .expect("the a2a adapter is registered");
    assert!(ports.chat.is_some());
    assert!(ports.messages.is_none() && ports.responses.is_none() && ports.completions.is_none());
}
