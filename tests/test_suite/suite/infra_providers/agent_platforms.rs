//! LangGraph, Langflow and Databricks ResponsesAgent endpoints as chat providers (design §7.3.8,
//! user ruling 28 of 2026-12-04): what each adapter sends, how it reads the answer, what it bills
//! and what it refuses. The upstream is `RecordingServer`, whose replies these tests write; the
//! wire shapes are those of the references `litellm/llms/langgraph`, `litellm/llms/langflow` and
//! `litellm/llms/databricks/agent`.

use std::sync::Arc;

use futures_util::StreamExt;
use litellm_domain::cost::bound::{PRICE_REQUIRED, Unboundable, UpperBound};
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::meter::{InputUnit, Meter};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::{DeploymentParams, UnsupportedPolicy};
use litellm_domain::usage::Usage;
use litellm_infra_providers_agents::AgentDeps;
use litellm_infra_providers_agents::platforms::{
    DATABRICKS_AGENT_ID, LANGFLOW_ID, LANGGRAPH_ID, Platform, PlatformAdapter,
};
use litellm_ports::provider::{
    ChatProvider, CostBoundProvider, FrozenBody, Outcome, PriceLookup, Provider, ProviderId,
    ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::chat;
use litellm_test_suite::recording_server::{Recorded, RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::azure_ai::{KEY, base_of, call, deployment_row, deployment_view};
use super::p5_services::frozen;
use super::wire::{FixedClock, Ulids, http, loopback, price};

/// Prices from an inline catalog document.
pub(super) struct InlinePrices(CatalogDocument);

impl PriceLookup for InlinePrices {
    fn model(
        &self,
        _: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        litellm_app::catalog::lookup(&self.0, &provider.0, model)
            .cloned()
            .map(Arc::new)
    }
}

pub(super) fn prices(doc: Value) -> InlinePrices {
    InlinePrices(parse_document(doc.to_string().as_bytes()).unwrap())
}

/// The catalog these tests price with: one request of each agent, and the tokens of the
/// Databricks endpoint `priced-ep`.
fn catalog() -> InlinePrices {
    prices(json!({
        "langgraph/assistant-1": {"litellm_provider": "langgraph", "mode": "chat",
            "input_cost_per_request": 0.01},
        "langflow/flow-1": {"litellm_provider": "langflow", "mode": "chat",
            "input_cost_per_request": 0.02},
        "databricks_agent/requests-only": {"litellm_provider": "databricks_agent", "mode": "chat",
            "input_cost_per_request": 0.03},
        "databricks_agent/priced-ep": {"litellm_provider": "databricks_agent", "mode": "chat",
            "input_cost_per_request": 0.03, "input_cost_per_token": 0.000001,
            "output_cost_per_token": 0.000002}
    }))
}

fn adapter(platform: Platform) -> PlatformAdapter {
    PlatformAdapter::new(
        platform,
        AgentDeps {
            http: http(),
            global_policy: loopback(),
            clock: Arc::new(FixedClock),
            ids: Arc::new(Ulids),
            prices: Arc::new(catalog()),
        },
    )
}

fn reject() -> DeploymentParams {
    DeploymentParams {
        unsupported_params: UnsupportedPolicy::Reject,
        ..DeploymentParams::default()
    }
}

fn request(body: Value) -> chat::Request {
    serde_json::from_value(body).unwrap()
}

fn conversation(extra: Value) -> chat::Request {
    let mut body = json!({"model": "agent", "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "second"}]}
    ]});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    request(body)
}

async fn run(
    platform: Platform,
    server: &RecordingServer,
    base_path: &str,
    model: &str,
    request: chat::Request,
) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
    let adapter = adapter(platform);
    let row = deployment_row(
        platform.id(),
        &format!("{}{base_path}", server.base_url()),
        model,
        reject(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let span = tracing::Span::none();
    adapter.chat(call(request, &view, &creds, &span)).await
}

async fn complete(
    platform: Platform,
    server: &RecordingServer,
    base_path: &str,
    model: &str,
    request: chat::Request,
) -> Result<(String, Usage), UpstreamError> {
    match run(platform, server, base_path, model, request).await? {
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

fn only_request(server: &RecordingServer) -> Recorded {
    let mut sent = server.requests();
    assert_eq!(sent.len(), 1, "one request is sent");
    sent.remove(0)
}

fn one_request() -> Usage {
    Usage {
        requests: 1,
        ..Usage::default()
    }
}

#[tokio::test]
async fn langgraph_waits_for_a_run_of_the_deployment_assistant_with_human_roles() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"messages": [
            {"type": "human", "content": "second"},
            {"type": "ai", "content": [{"type": "text", "text": "the answer"}]}
        ]}),
    ));
    let (text, usage) = complete(
        Platform::Langgraph,
        &server,
        "/lg/",
        "assistant-1",
        conversation(json!({})),
    )
    .await
    .unwrap();
    assert_eq!(text, "the answer");
    assert_eq!(usage, one_request(), "langgraph reports no tokens");
    let sent = only_request(&server);
    assert_eq!(sent.method, "POST");
    assert_eq!(sent.path, "/lg/runs/wait");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {KEY}").as_str())
    );
    assert_eq!(
        sent.json(),
        json!({"assistant_id": "assistant-1", "input": {"messages": [
            {"role": "system", "content": "be brief"},
            {"role": "human", "content": "first"},
            {"role": "assistant", "content": "ok"},
            {"role": "human", "content": "second"}
        ]}})
    );
}

#[tokio::test]
async fn langgraph_reads_the_last_ai_message_of_the_run_values() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"values": {"messages": [
            {"type": "ai", "content": "older"},
            {"type": "ai", "content": "newest"}
        ]}}),
    ));
    let (text, _) = complete(
        Platform::Langgraph,
        &server,
        "",
        "assistant-1",
        conversation(json!({})),
    )
    .await
    .unwrap();
    assert_eq!(text, "newest");
}

#[tokio::test]
async fn langgraph_answer_without_an_ai_message_is_malformed() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"messages": [{"type": "human", "content": "x"}]}),
    ));
    let error = complete(
        Platform::Langgraph,
        &server,
        "",
        "assistant-1",
        conversation(json!({})),
    )
    .await
    .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
    assert!(error.sent);
}

#[tokio::test]
async fn langflow_runs_the_deployment_flow_with_the_last_user_message_and_the_key_header() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"outputs": [{"outputs": [{"results": {"message": {"text": "flowed"}}}]}]}),
    ));
    let (text, usage) = complete(
        Platform::Langflow,
        &server,
        "",
        "flow-1",
        conversation(json!({})),
    )
    .await
    .unwrap();
    assert_eq!(text, "flowed");
    assert_eq!(usage, one_request(), "langflow reports no tokens");
    let sent = only_request(&server);
    assert_eq!(sent.path, "/api/v1/run/flow-1");
    assert_eq!(sent.header("x-api-key"), Some(KEY));
    assert_eq!(sent.header("authorization"), None);
    assert_eq!(
        sent.json(),
        json!({"input_value": "second", "input_type": "chat", "output_type": "chat"})
    );
}

#[tokio::test]
async fn langflow_flow_id_is_one_encoded_path_segment() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"outputs": [{"outputs": [{"outputs": {"chat": {"message": {"text": "x"}}}}]}]}),
    ));
    let (text, _) = complete(
        Platform::Langflow,
        &server,
        "",
        "a/../b",
        conversation(json!({})),
    )
    .await
    .unwrap();
    assert_eq!(text, "x", "the first message text among the outputs");
    assert_eq!(only_request(&server).path, "/api/v1/run/a%2F..%2Fb");
}

#[tokio::test]
async fn langflow_answer_without_a_chat_output_is_malformed() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"outputs": [{"outputs": [{"results": {}}]}]}),
    ));
    let error = complete(
        Platform::Langflow,
        &server,
        "",
        "flow-1",
        conversation(json!({})),
    )
    .await
    .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

#[tokio::test]
async fn databricks_agent_invokes_the_named_endpoint_and_settles_the_reported_tokens() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "one"}]},
                {"type": "function_call", "name": "x"},
                {"type": "message", "content": [{"type": "output_text", "text": "two"}]}
            ],
            "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
        }),
    ));
    let (text, usage) = complete(
        Platform::DatabricksAgent,
        &server,
        "/",
        "priced-ep",
        conversation(json!({"temperature": 0.5, "max_tokens": 64})),
    )
    .await
    .unwrap();
    assert_eq!(text, "one\n\ntwo");
    assert_eq!(
        usage,
        Usage {
            input_uncached: 11,
            output_text: 7,
            ..Usage::default()
        }
    );
    let sent = only_request(&server);
    assert_eq!(sent.path, "/serving-endpoints/priced-ep/invocations");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {KEY}").as_str())
    );
    assert_eq!(
        sent.json(),
        json!({
            "input": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "second"}
            ],
            "temperature": 0.5,
            "max_output_tokens": 64
        })
    );
}

#[tokio::test]
async fn databricks_agent_answer_without_usage_settles_one_request() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"output": [{"type": "message", "content": [{"type": "output_text", "text": "hi"}]}]}),
    ));
    let (_, usage) = complete(
        Platform::DatabricksAgent,
        &server,
        "",
        "requests-only",
        conversation(json!({})),
    )
    .await
    .unwrap();
    assert_eq!(usage, one_request());
}

#[tokio::test]
async fn databricks_agent_unified_address_names_the_endpoint_in_the_body() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({"output": []})));
    complete(
        Platform::DatabricksAgent,
        &server,
        "/serving-endpoints/responses",
        "priced-ep",
        conversation(json!({})),
    )
    .await
    .unwrap();
    let sent = only_request(&server);
    assert_eq!(sent.path, "/serving-endpoints/responses");
    assert_eq!(sent.json()["model"], json!("priced-ep"));
}

#[tokio::test]
async fn databricks_agent_answer_without_an_output_list_is_malformed() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({"choices": []})));
    let error = complete(
        Platform::DatabricksAgent,
        &server,
        "",
        "priced-ep",
        conversation(json!({})),
    )
    .await
    .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

#[tokio::test]
async fn a_stream_request_is_relayed_as_one_chunk_then_the_settled_usage() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"messages": [{"type": "ai", "content": "whole"}]}),
    ));
    let outcome = run(
        Platform::Langgraph,
        &server,
        "",
        "assistant-1",
        conversation(json!({"stream": true})),
    )
    .await
    .unwrap();
    let Outcome::Stream(stream) = outcome else {
        panic!("a stream was asked for");
    };
    let items: Vec<_> = stream.collect().await;
    let texts: Vec<String> = items
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(chunk)) => chunk.choices[0].delta.content.value().cloned(),
            _ => None,
        })
        .collect();
    assert_eq!(texts, vec!["whole".to_owned()]);
    assert!(matches!(items.last(), Some(Ok(StreamItem::Usage(usage))) if *usage == one_request()));
    assert_eq!(
        only_request(&server).path,
        "/runs/wait",
        "the whole answer is asked for"
    );
}

#[tokio::test]
async fn a_parameter_the_platform_does_not_take_is_refused_before_anything_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    for platform in [Platform::Langgraph, Platform::Langflow] {
        let error = complete(
            platform,
            &server,
            "",
            "assistant-1",
            conversation(json!({"temperature": 0.2})),
        )
        .await
        .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{platform:?}");
        assert!(!error.sent);
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_tool_message_or_a_non_text_part_is_refused_before_anything_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    let tool_call = request(json!({"model": "agent", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function",
            "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "r"}
    ]}));
    let image = request(json!({"model": "agent", "messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}
    ]}));
    for platform in Platform::ALL {
        for body in [tool_call.clone(), image.clone()] {
            let error = complete(platform, &server, "", "priced-ep", body)
                .await
                .unwrap_err();
            assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{platform:?}");
        }
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn databricks_agent_refuses_a_role_the_responses_agent_does_not_take() {
    let server = RecordingServer::start().await.unwrap();
    let body = request(json!({"model": "agent", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "function", "name": "f", "content": "x"}
    ]}));
    let error = complete(Platform::DatabricksAgent, &server, "", "priced-ep", body)
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[test]
fn langflow_takes_its_key_in_a_header_and_the_others_a_bearer_token() {
    let header = |platform| match adapter(platform).credentials_for(&SecretValue::new("k")) {
        Some(ResolvedCredentials::Header { name, value }) => {
            (name.as_str().to_owned(), value.expose().to_owned())
        }
        other => panic!("{other:?}"),
    };
    assert_eq!(
        header(Platform::Langflow),
        ("x-api-key".to_owned(), "k".to_owned())
    );
    for platform in [Platform::Langgraph, Platform::DatabricksAgent] {
        assert_eq!(
            header(platform),
            ("authorization".to_owned(), "Bearer k".to_owned())
        );
    }
    let ids: Vec<String> = Platform::ALL
        .into_iter()
        .map(|platform| adapter(platform).id().0)
        .collect();
    assert_eq!(ids, [LANGGRAPH_ID, LANGFLOW_ID, DATABRICKS_AGENT_ID]);
}

fn bound_of(platform: Platform, model: &str) -> Result<UpperBound, Unboundable> {
    let row = deployment_row(platform.id(), "http://127.0.0.1:1", model, reject());
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let frozen = frozen(FrozenBody::Chat(conversation(json!({}))));
    adapter(platform).bound(&view, &frozen, &price())
}

#[test]
fn an_agent_deployment_is_bounded_by_one_request_at_its_catalog_price() {
    for (platform, model) in [
        (Platform::Langgraph, "assistant-1"),
        (Platform::Langflow, "flow-1"),
    ] {
        let bound = bound_of(platform, model).unwrap();
        assert!(
            bound.units.contains_key(&Meter::Input(InputUnit::Request)),
            "{platform:?}: {bound:?}"
        );
    }
}

#[test]
fn an_agent_deployment_without_a_per_request_price_is_refused_under_every_scope() {
    for platform in Platform::ALL {
        let refusal = bound_of(platform, "unpriced").unwrap_err();
        assert_eq!(refusal.reason, PRICE_REQUIRED, "{platform:?}");
        assert!(refusal.refused_under_every_scope());
    }
}

#[test]
fn a_databricks_agent_without_token_prices_is_refused_under_every_scope() {
    let refusal = bound_of(Platform::DatabricksAgent, "requests-only").unwrap_err();
    assert_eq!(refusal.unit, "output_text_tokens");
    assert!(refusal.refused_under_every_scope());
}

#[test]
fn a_fully_priced_databricks_agent_is_refused_only_under_a_hard_budget() {
    let refusal = bound_of(Platform::DatabricksAgent, "priced-ep").unwrap_err();
    assert_eq!(refusal.reason, "output_cap_not_enforced");
    assert!(!refusal.refused_under_every_scope());
}
