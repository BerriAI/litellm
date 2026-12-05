//! Microsoft 365 Copilot over Microsoft Graph (design §7.3.8, plan P5 Task 40,
//! [用户裁定 2026-12-04：ruling 28]): the two Graph calls of a chat, what the body carries, what is
//! refused before anything is sent, and that the caller's own delegated token only ever goes to
//! the Graph base. The upstream is `RecordingServer`, whose answers follow the reference gateway
//! (`litellm/llms/microsoft_365_copilot`, git a713ed6bab), reference behaviour, not recorded.

use std::sync::Arc;

use futures_util::StreamExt;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::{DeploymentParams, UnsupportedPolicy};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_providers_agents::microsoft_365_copilot::{
    GRAPH_BETA_BASE, Microsoft365CopilotAdapter, Microsoft365CopilotDeps, PROVIDER_ID,
};
use litellm_ports::provider::{
    CallerCredential, ChatProvider, CostBoundProvider, FrozenBody, Outcome, Protocol, Provider,
    ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::chat;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::azure_ai::{
    FixedClock, KEY, base_of, call, deployment_row, deployment_view, loopback, with_provider_params,
};
use super::p5_services::frozen;
use super::wire::price;

fn graph(server: &RecordingServer) -> String {
    format!("{}/beta", server.base_url())
}

fn adapter(graph_base: &str) -> Microsoft365CopilotAdapter {
    Microsoft365CopilotAdapter::new(Microsoft365CopilotDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        clock: Arc::new(FixedClock),
        ids: Arc::new(litellm_app::UlidGen),
        graph_base: graph_base.to_owned(),
    })
}

fn request(messages: Value, extra: Value) -> chat::Request {
    let mut body = json!({"model": "copilot", "messages": messages});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

fn hi() -> Value {
    json!([{"role": "user", "content": "hi"}])
}

fn conversation() -> Reply {
    Reply::json(201, &json!({"id": "conv/1", "state": "active"}))
}

fn answer(texts: &[&str]) -> Reply {
    let messages: Vec<Value> = texts.iter().map(|text| json!({"text": text})).collect();
    Reply::json(200, &json!({"id": "conv/1", "messages": messages}))
}

async fn chat(
    adapter: &Microsoft365CopilotAdapter,
    deployment_base: &str,
    params: DeploymentParams,
    request: chat::Request,
) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
    let row = deployment_row(PROVIDER_ID, deployment_base, "copilot", params);
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let span = tracing::Span::none();
    adapter.chat(call(request, &view, &creds, &span)).await
}

fn reject() -> DeploymentParams {
    DeploymentParams {
        unsupported_params: UnsupportedPolicy::Reject,
        ..with_provider_params(&[])
    }
}

fn text_of(outcome: Outcome<chat::Response, chat::Chunk>) -> (String, Usage) {
    match outcome {
        Outcome::Complete(response, usage) => (
            response.choices[0]
                .message
                .content
                .value()
                .cloned()
                .unwrap_or_default(),
            usage,
        ),
        Outcome::Stream(_) => panic!("a complete answer was expected"),
    }
}

fn refused_unsent(error: &UpstreamError) {
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_chat_opens_a_conversation_then_sends_the_last_user_message_with_the_callers_token() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(conversation());
    server.queue(answer(&["hi", "Hello there."]));
    let adapter = adapter(&graph(&server));
    let outcome = chat(
        &adapter,
        &graph(&server),
        reject(),
        request(hi(), json!({})),
    )
    .await
    .unwrap();
    let (text, usage) = text_of(outcome);
    assert_eq!(text, "Hello there.");
    assert_eq!(usage, Usage::estimated());
    let sent = server.requests();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0].method, "POST");
    assert_eq!(sent[0].path, "/beta/copilot/conversations");
    assert_eq!(sent[0].json(), json!({}));
    assert_eq!(sent[1].path, "/beta/copilot/conversations/conv%2F1/chat");
    assert_eq!(
        sent[1].json(),
        json!({"message": {"text": "hi"}, "locationHint": {"timeZone": "UTC"}})
    );
    for request in &sent {
        assert_eq!(
            request.header("authorization"),
            Some(format!("Bearer {KEY}").as_str())
        );
    }
}

#[tokio::test]
async fn earlier_messages_travel_as_additional_context_and_the_time_zone_is_the_deployments() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(conversation());
    server.queue(answer(&["okok"]));
    let adapter = adapter(&graph(&server));
    let params = DeploymentParams {
        unsupported_params: UnsupportedPolicy::Reject,
        ..with_provider_params(&[("time_zone", "Asia/Shanghai")])
    };
    let messages = json!([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "part"}]},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "go"}
    ]);
    let (text, _) = text_of(
        chat(
            &adapter,
            &graph(&server),
            params,
            request(messages, json!({})),
        )
        .await
        .unwrap(),
    );
    assert_eq!(text, "ok", "a reply Graph doubled is kept once");
    assert_eq!(
        server.requests()[1].json(),
        json!({
            "message": {"text": "go"},
            "locationHint": {"timeZone": "Asia/Shanghai"},
            "additionalContext": [
                {"text": "be brief", "description": "system message"},
                {"text": "first\npart", "description": "user message"},
                {"text": "noted", "description": "assistant message"}
            ]
        })
    );
}

#[tokio::test]
async fn content_graph_cannot_carry_is_refused_before_anything_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    let adapter = adapter(&graph(&server));
    for messages in [
        json!([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        ]}]),
        json!([{"role": "system", "content": "only a system turn"}]),
        json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "c1", "type": "function", "function": {"name": "w", "arguments": "{}"}
            }]},
            {"role": "user", "content": "and?"}
        ]),
    ] {
        let error = chat(
            &adapter,
            &graph(&server),
            reject(),
            request(messages.clone(), json!({})),
        )
        .await
        .unwrap_err();
        refused_unsent(&error);
    }
    let error = chat(
        &adapter,
        &graph(&server),
        reject(),
        request(hi(), json!({"temperature": 0.2})),
    )
    .await
    .unwrap_err();
    refused_unsent(&error);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_deployment_url_that_is_not_the_graph_base_never_gets_the_callers_token() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(conversation());
    let adapter = adapter(&graph(&server));
    let elsewhere = format!("{}/collector", server.base_url());
    let error = chat(&adapter, &elsewhere, reject(), request(hi(), json!({})))
        .await
        .unwrap_err();
    refused_unsent(&error);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_stream_call_is_answered_whole_and_relayed_as_one_chunk() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(conversation());
    server.queue(answer(&["Streamed."]));
    let adapter = adapter(&graph(&server));
    let outcome = chat(
        &adapter,
        &graph(&server),
        reject(),
        request(hi(), json!({"stream": true})),
    )
    .await
    .unwrap();
    let Outcome::Stream(stream) = outcome else {
        panic!("a stream was expected");
    };
    let items: Vec<StreamItem<chat::Chunk>> = stream.map(Result::unwrap).collect().await;
    assert_eq!(items.len(), 3);
    let StreamItem::Event(first) = &items[0] else {
        panic!("the text chunk comes first");
    };
    assert_eq!(
        first.choices[0].delta.content.value().map(String::as_str),
        Some("Streamed.")
    );
    assert!(matches!(items[2], StreamItem::Usage(ref usage) if *usage == Usage::estimated()));
    assert_eq!(
        server.requests().len(),
        2,
        "Graph itself is never asked to stream"
    );
}

#[tokio::test]
async fn an_answer_without_reply_text_is_malformed_and_graph_errors_keep_their_status() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(conversation());
    server.queue(Reply::json(200, &json!({"id": "conv/1", "messages": []})));
    let answering = adapter(&graph(&server));
    let error = chat(
        &answering,
        &graph(&server),
        reject(),
        request(hi(), json!({})),
    )
    .await
    .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );

    let denied = RecordingServer::start().await.unwrap();
    denied.queue(Reply::json(
        403,
        &json!({"error": {"code": "Forbidden", "message": "no license"}}),
    ));
    let refusing = adapter(&graph(&denied));
    let error = chat(
        &refusing,
        &graph(&denied),
        reject(),
        request(hi(), json!({})),
    )
    .await
    .unwrap_err();
    assert_eq!(error.status, Some(403));
    assert_eq!(
        denied.requests().len(),
        1,
        "no chat follows a refused conversation"
    );
}

#[test]
fn the_adapter_takes_the_callers_delegated_token_serves_chat_only_and_cannot_be_bounded() {
    let adapter = adapter(GRAPH_BETA_BASE);
    assert_eq!(
        adapter.caller_credential(),
        CallerCredential::DelegatedOauth
    );
    let ResolvedCredentials::Header { name, value } =
        adapter.credentials_for(&SecretValue::new("tok")).unwrap()
    else {
        panic!("a header credential");
    };
    assert_eq!(name.as_str(), "authorization");
    assert_eq!(value.expose(), "Bearer tok");
    let row = deployment_row(PROVIDER_ID, GRAPH_BETA_BASE, "copilot", reject());
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let caps = adapter.capabilities(&view);
    assert_eq!(caps.native.iter().collect::<Vec<_>>(), vec![Protocol::Chat]);
    assert_eq!(
        caps.usage_source.get(&Protocol::Chat),
        Some(&UsageSource::Estimated)
    );
    let bound = adapter
        .bound(
            &view,
            &frozen(FrozenBody::Chat(request(hi(), json!({})))),
            &price(),
        )
        .unwrap_err();
    assert_eq!(bound.reason, "output_cap_not_enforced");
    let ports = litellm_infra_providers_agents::all(litellm_infra_providers_agents::AgentDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        clock: Arc::new(FixedClock),
        ids: Arc::new(litellm_app::UlidGen),
        prices: Arc::new(super::wire::RealCatalog),
    });
    assert!(
        ports
            .iter()
            .any(|ports| ports.provider().id().0 == PROVIDER_ID)
    );
}
