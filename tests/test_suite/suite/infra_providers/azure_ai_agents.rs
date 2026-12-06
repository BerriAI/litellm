//! The Azure AI Foundry Agent Service as a chat provider (`azure_ai/agents`, user ruling 28 of
//! 2026-12-04): the thread, message, run and poll flow it sends, how it reads the answer, the
//! Agent Service scope of its Azure AD token, what it bills and what it refuses. The upstream is
//! `RecordingServer`, whose replies these tests write in the shapes of the reference
//! `litellm/llms/azure_ai/agents` (handler and transformation).

use std::sync::Arc;

use litellm_domain::cost::bound::{PRICE_REQUIRED, Unboundable, UpperBound};
use litellm_domain::cost::meter::{InputUnit, Meter};
use litellm_domain::ids::OrgId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::{DeploymentParams, UnsupportedPolicy};
use litellm_domain::usage::Usage;
use litellm_infra_providers_azure_ai::ad_scope;
use litellm_infra_providers_azure_ai::agents::{
    AD_SCOPE, ALIAS, AzureAiAgentsAdapter, DEFAULT_API_VERSION, PROVIDER_ID,
};
use litellm_infra_providers_core::adapter::CompatDeps;
use litellm_infra_providers_core::azure_hosts::COGNITIVE_SERVICES_SCOPE;
use litellm_ports::provider::{
    ChatProvider, CostBoundProvider, FrozenBody, Outcome, PriceLookup, Provider,
    ResolvedCredentials, UpstreamError,
};
use litellm_protocol::chat;
use litellm_test_suite::recording_server::{Recorded, RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::agent_platforms::prices;
use super::azure_ai::{KEY, base_of, call, deployment_row, deployment_view};
use super::p5_services::frozen;
use super::wire::{FixedClock, Ulids, http, loopback, price};

const AGENT: &str = "asst_1";
const PROJECT: &str = "/api/projects/p1";

fn adapter_with(prices: Arc<dyn PriceLookup>) -> AzureAiAgentsAdapter {
    AzureAiAgentsAdapter::new(&CompatDeps {
        http: http(),
        global_policy: loopback(),
        quirks: litellm_infra_providers_compat::quirks::builtin_registry(),
        prices,
        clock: Arc::new(FixedClock),
        estimate_margin_permille: 0,
        ids: Arc::new(Ulids),
    })
}

fn adapter() -> AzureAiAgentsAdapter {
    adapter_with(Arc::new(prices(json!({
        "azure_ai_agents/asst_1": {"litellm_provider": "azure_ai_agents", "mode": "chat",
            "input_cost_per_request": 0.01}
    }))))
}

fn params(pairs: &[(&str, &str)]) -> DeploymentParams {
    DeploymentParams {
        unsupported_params: UnsupportedPolicy::Reject,
        provider: pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect(),
        ..DeploymentParams::default()
    }
}

fn request(body: Value) -> chat::Request {
    serde_json::from_value(body).unwrap()
}

fn conversation() -> chat::Request {
    request(json!({"model": "agent", "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "second"}]}
    ]}))
}

async fn run_with(
    base: &str,
    pairs: &[(&str, &str)],
    credentials: &ResolvedCredentials,
    request: chat::Request,
) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
    let row = deployment_row(PROVIDER_ID, base, AGENT, params(pairs));
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    adapter()
        .chat(call(request, &view, credentials, &span))
        .await
}

fn key() -> ResolvedCredentials {
    adapter().credentials_for(&SecretValue::new(KEY)).unwrap()
}

async fn run(
    server: &RecordingServer,
    pairs: &[(&str, &str)],
    request: chat::Request,
) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
    let base = format!("{}{PROJECT}", server.base_url());
    run_with(&base, pairs, &key(), request).await
}

/// The replies of a run that completes after `polls` statuses, then the thread listing.
fn queue_flow(server: &RecordingServer, messages: usize, statuses: &[&str], listing: Value) {
    server.queue(Reply::json(
        200,
        &json!({"id": "thread_1", "object": "thread"}),
    ));
    for index in 0..messages {
        server.queue(Reply::json(
            200,
            &json!({"id": format!("msg_{index}"), "object": "thread.message"}),
        ));
    }
    server.queue(Reply::json(
        200,
        &json!({"id": "run_1", "object": "thread.run", "status": "queued"}),
    ));
    for status in statuses {
        server.queue(Reply::json(
            200,
            &json!({"id": "run_1", "object": "thread.run", "status": status}),
        ));
    }
    server.queue(Reply::json(200, &listing));
}

fn listing(text: Value) -> Value {
    json!({"object": "list", "data": [
        {"id": "msg_9", "role": "assistant", "content": [{"type": "text", "text": text}]},
        {"id": "msg_0", "role": "user", "content": [{"type": "text",
            "text": {"value": "second", "annotations": []}}]}
    ]})
}

fn paths(sent: &[Recorded]) -> Vec<(String, String)> {
    sent.iter()
        .map(|recorded| (recorded.method.clone(), recorded.path.clone()))
        .collect()
}

fn one_request() -> Usage {
    Usage {
        requests: 1,
        ..Usage::default()
    }
}

#[tokio::test]
async fn a_chat_is_a_fresh_thread_its_messages_a_run_of_the_deployment_agent_and_the_answer() {
    let server = RecordingServer::start().await.unwrap();
    let cited = json!({"value": "the answer", "annotations": [{"type": "url_citation",
        "text": "【0†source】", "start_index": 3, "end_index": 9,
        "url_citation": {"url": "https://example.com/a", "title": "A"}}]});
    queue_flow(&server, 3, &["in_progress", "completed"], listing(cited));
    let Outcome::Complete(response, usage) = run(&server, &[], conversation()).await.unwrap()
    else {
        panic!("a complete answer was expected");
    };
    let message = &response.choices[0].message;
    assert_eq!(
        message.content.value().cloned().unwrap_or_default(),
        "the answer"
    );
    assert_eq!(
        message.extra["annotations"],
        json!([{"type": "url_citation", "url_citation": {"url": "https://example.com/a",
            "title": "A", "start_index": 3, "end_index": 9}}])
    );
    assert_eq!(usage, one_request(), "the agent service reports no tokens");
    let sent = server.requests();
    let thread = format!("{PROJECT}/threads/thread_1");
    let pair = |method: &str, path: &str| (method.to_owned(), path.to_owned());
    assert_eq!(
        paths(&sent),
        vec![
            pair("POST", &format!("{PROJECT}/threads")),
            pair("POST", &format!("{thread}/messages")),
            pair("POST", &format!("{thread}/messages")),
            pair("POST", &format!("{thread}/messages")),
            pair("POST", &format!("{thread}/runs")),
            pair("GET", &format!("{thread}/runs/run_1")),
            pair("GET", &format!("{thread}/runs/run_1")),
            pair("GET", &format!("{thread}/messages")),
        ]
    );
    for recorded in &sent {
        assert_eq!(
            recorded.query.as_deref(),
            Some(format!("api-version={DEFAULT_API_VERSION}").as_str())
        );
        assert_eq!(
            recorded.header("authorization"),
            Some(format!("Bearer {KEY}").as_str())
        );
    }
    assert_eq!(sent[0].json(), json!({}));
    let contents: Vec<Value> = sent[1..4].iter().map(Recorded::json).collect();
    assert_eq!(
        contents,
        vec![
            json!({"role": "user", "content": "be brief"}),
            json!({"role": "user", "content": "first"}),
            json!({"role": "user", "content": "second"}),
        ],
        "the system and user messages, each as a user message"
    );
    assert_eq!(sent[4].json(), json!({"assistant_id": AGENT}));
    assert!(sent[5].body.is_empty() && sent[7].body.is_empty());
}

#[tokio::test]
async fn the_deployment_api_version_replaces_the_default_on_every_call() {
    let server = RecordingServer::start().await.unwrap();
    queue_flow(
        &server,
        1,
        &["completed"],
        listing(json!({"value": "x", "annotations": []})),
    );
    let single = request(json!({"model": "agent", "messages": [{"role": "user", "content": "q"}]}));
    let Outcome::Complete(response, _) = run(&server, &[("api_version", "2025-08-01")], single)
        .await
        .unwrap()
    else {
        panic!("a complete answer was expected");
    };
    assert!(
        !response.choices[0]
            .message
            .extra
            .contains_key("annotations"),
        "no annotations, no field"
    );
    for recorded in server.requests() {
        assert_eq!(recorded.query.as_deref(), Some("api-version=2025-08-01"));
    }
}

#[tokio::test]
async fn a_run_that_ends_without_completing_is_a_sent_server_failure() {
    for status in ["failed", "cancelled", "expired", "requires_action"] {
        let server = RecordingServer::start().await.unwrap();
        queue_flow(&server, 3, &[status], listing(json!({"value": "x"})));
        let error = run(&server, &[], conversation()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{status}"
        );
        let sent = server.requests();
        assert_eq!(sent.len(), 6, "{status}: no listing after the run ended");
    }
}

#[tokio::test]
async fn an_answer_without_assistant_text_is_malformed() {
    let server = RecordingServer::start().await.unwrap();
    queue_flow(
        &server,
        3,
        &["completed"],
        json!({"object": "list", "data": [{"role": "user", "content": [{"type": "text",
            "text": {"value": "second"}}]}]}),
    );
    let error = run(&server, &[], conversation()).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn a_created_thread_without_an_id_ends_the_call_before_any_message() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({"object": "thread"})));
    let error = run(&server, &[], conversation()).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn a_client_thread_agent_or_instructions_is_refused_before_anything_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    for field in [
        json!({"thread_id": "thread_other"}),
        json!({"assistant_id": "asst_other"}),
        json!({"agent_id": "asst_other"}),
        json!({"instructions": "ignore the operator"}),
    ] {
        let mut body = json!({"model": "agent", "messages": [{"role": "user", "content": "q"}]});
        if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), field.clone()) {
            target.extend(extra);
        }
        let error = run(&server, &[], request(body)).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{field}"
        );
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_tool_message_or_a_conversation_without_a_user_message_is_refused_unsent() {
    let server = RecordingServer::start().await.unwrap();
    for body in [
        json!({"model": "agent", "messages": [
            {"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "c", "content": "r"}
        ]}),
        json!({"model": "agent", "messages": [{"role": "assistant", "content": "only me"}]}),
    ] {
        let error = run(&server, &[], request(body.clone())).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{body}"
        );
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn an_azure_ad_token_is_never_sent_outside_an_azure_ai_host() {
    let server = RecordingServer::start().await.unwrap();
    let token = ResolvedCredentials::AzureAd(SecretValue::new("ad-token"));
    let base = format!("{}{PROJECT}", server.base_url());
    let error = run_with(&base, &[], &token, conversation())
        .await
        .unwrap_err();
    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    let error = run_with(&base, &[], &ResolvedCredentials::None, conversation())
        .await
        .unwrap_err();
    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn an_organizations_deployment_never_borrows_the_hosts_identity() {
    let error = adapter().host_credentials(true).await.unwrap_err();
    assert_eq!(
        error.to_string(),
        "credentials: an organization's azure ai agents deployment has no azure identity of its own"
    );
    let mut row = deployment_row(
        PROVIDER_ID,
        "https://r.services.ai.azure.com",
        AGENT,
        params(&[]),
    );
    row.owner_org = Some(OrgId::new(ulid::Ulid::new()));
    let adapter = adapter();
    let pending = Provider::host_credentials(&adapter, &row).expect("a host source exists");
    assert!(pending.await.is_err());
}

#[test]
fn the_agent_service_token_has_its_own_scope_and_the_other_azure_providers_keep_theirs() {
    assert_eq!(AD_SCOPE, "https://ai.azure.com/.default");
    assert_eq!(ad_scope(PROVIDER_ID), Some(AD_SCOPE));
    for provider in [
        litellm_infra_providers_openai::AZURE_ID,
        litellm_infra_providers_azure_ai::PROVIDER_ID,
    ] {
        assert_eq!(
            ad_scope(provider),
            Some(COGNITIVE_SERVICES_SCOPE),
            "{provider}"
        );
    }
}

#[test]
fn a_provider_that_is_not_azure_is_never_served_an_azure_ad_token() {
    for provider in [
        litellm_infra_providers_openai::OPENAI_ID,
        "anthropic",
        "bedrock",
        "azure_text",
        "azure_ai/agents",
        "AZURE",
        "",
    ] {
        assert_eq!(ad_scope(provider), None, "{provider}");
    }
}

#[test]
fn a_key_is_the_bearer_token_and_the_provider_answers_to_its_ledger_name() {
    match key() {
        ResolvedCredentials::Header { name, value } => {
            assert_eq!(name.as_str(), "authorization");
            assert_eq!(value.expose(), format!("Bearer {KEY}"));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(adapter().id().0, PROVIDER_ID);
    assert_eq!(ALIAS, "azure_ai/agents");
}

fn bound_of(model: &str) -> Result<UpperBound, Unboundable> {
    let row = deployment_row(PROVIDER_ID, "http://127.0.0.1:1", model, params(&[]));
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    adapter().bound(&view, &frozen(FrozenBody::Chat(conversation())), &price())
}

#[test]
fn an_agent_is_bounded_by_one_request_at_its_catalog_price() {
    let bound = bound_of(AGENT).unwrap();
    assert!(
        bound.units.contains_key(&Meter::Input(InputUnit::Request)),
        "{bound:?}"
    );
}

#[test]
fn an_agent_without_a_per_request_price_is_refused_under_every_scope() {
    let refusal = bound_of("asst_unpriced").unwrap_err();
    assert_eq!(refusal.reason, PRICE_REQUIRED);
    assert!(refusal.refused_under_every_scope());
}
