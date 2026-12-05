//! Vertex AI Agent Engine as a chat provider (`vertex_ai/agent_engine`, user ruling 28 of
//! 2026-12-04): the `:streamQuery` request a chat becomes, how the newline-delimited JSON answer
//! is read and billed, and what is refused. The upstream is the parent module's `Upstream`, whose
//! bodies follow the event shapes of the reference `litellm/llms/vertex_ai/agent_engine`
//! (transformation and SSE iterator); doc example, not recorded.

use litellm_domain::cost::bound::PRICE_REQUIRED;
use litellm_domain::ids::OrgId;
use litellm_infra_providers_google::agent_engine::{ALIAS, AgentEngineAdapter, PROVIDER_ID};

use super::super::agent_platforms::prices;
use super::*;

const ENGINE: &str = "1234567890";
const STREAM_QUERY: &str =
    "/v1beta1/projects/proj-1/locations/us-central1/reasoningEngines/1234567890:streamQuery";

fn engine(deps: GoogleDeps) -> AgentEngineAdapter {
    AgentEngineAdapter::new(VertexAdapter::new(deps))
}

fn target(base: &str, model: &str) -> Target {
    let mut target = Target::vertex(base, model, &[]);
    target.row.provider = PROVIDER_ID.to_owned();
    target
}

fn ndjson(events: &[Value]) -> Reply {
    Reply {
        status: 200,
        content_type: "application/json",
        body: events.iter().map(|event| format!("{event}\n")).collect(),
        headers: Vec::new(),
    }
}

fn conversation(extra: Value) -> chat::Request {
    let mut body = json!({"model": "agent", "messages": [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "the question"}
    ]});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

async fn ask_with(
    adapter: &AgentEngineAdapter,
    target: &Target,
    request: chat::Request,
) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    adapter.chat(call(request, &view, &creds, &span)).await
}

async fn answer(upstream: &Upstream) -> Result<(String, Usage), UpstreamError> {
    let target = target(&upstream.base(), ENGINE);
    match ask_with(&engine(deps()), &target, conversation(json!({}))).await? {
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

fn text_event(text: &str) -> Value {
    json!({"content": {"role": "model", "parts": [{"text": text}]}, "author": "agent"})
}

fn one_request() -> Usage {
    Usage {
        requests: 1,
        ..Usage::default()
    }
}

#[tokio::test]
async fn a_chat_is_one_stream_query_of_the_last_message_under_a_gateway_user() {
    let upstream = Upstream::start(ndjson(&[
        json!({"content": {"parts": [{"function_call": {"name": "lookup"}}]}}),
        text_event("the answer"),
    ]))
    .await;
    let (text, usage) = answer(&upstream).await.unwrap();
    assert_eq!(text, "the answer");
    assert_eq!(
        usage,
        one_request(),
        "an answer without usage is one request"
    );
    let sent = upstream.only_request();
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", STREAM_QUERY)
    );
    assert_eq!(
        sent.headers.get("authorization").unwrap(),
        &format!("Bearer {TOKEN}")
    );
    assert_eq!(sent.body["class_method"], json!("stream_query"));
    assert_eq!(sent.body["input"]["message"], json!("the question"));
    let user = sent.body["input"]["user_id"].as_str().unwrap();
    let ulid = user.strip_prefix("litellm-user-").unwrap_or_default();
    assert_eq!(ulid.len(), 26, "{user}");
    let input = sent.body["input"].as_object().unwrap();
    assert_eq!(
        input.keys().map(String::as_str).collect::<Vec<_>>(),
        ["message", "user_id"],
        "no session id is sent"
    );
}

#[tokio::test]
async fn the_last_event_with_text_is_the_answer_and_a_state_delta_counts_as_text() {
    let upstream = Upstream::start(ndjson(&[
        text_event("first"),
        json!({"actions": {"state_delta": {"empty": "", "summary": "from state"}}}),
        json!({"content": {"parts": []}}),
    ]))
    .await;
    let (text, _) = answer(&upstream).await.unwrap();
    assert_eq!(text, "from state");
}

#[tokio::test]
async fn the_usage_of_every_model_turn_is_settled_as_their_sum() {
    let upstream = Upstream::start(ndjson(&[
        json!({"content": {"parts": [{"text": "thinking"}]}, "usage_metadata": {
            "prompt_token_count": 10, "candidates_token_count": 2, "thoughts_token_count": 3}}),
        json!({"content": {"parts": [{"text": "done"}]}, "usage_metadata": {
            "prompt_token_count": 20, "candidates_token_count": 4}}),
    ]))
    .await;
    let (text, usage) = answer(&upstream).await.unwrap();
    assert_eq!(text, "done");
    assert_eq!(
        usage,
        Usage {
            input_uncached: 30,
            output_text: 9,
            ..Usage::default()
        }
    );
}

#[tokio::test]
async fn an_error_event_a_line_that_is_not_json_or_an_answer_without_text_fails() {
    for events in [
        "{\"error\": {\"code\": 429, \"message\": \"quota\"}}\n".to_owned(),
        format!("{}\nnot json\n", text_event("partial")),
        "{\"content\": {\"parts\": []}}\n".to_owned(),
    ] {
        let upstream = Upstream::start(Reply {
            status: 200,
            content_type: "application/json",
            body: events.clone(),
            headers: Vec::new(),
        })
        .await;
        let error = answer(&upstream).await.unwrap_err();
        assert!(error.sent, "{events}");
        assert_ne!(error.class, UpstreamErrorClass::BadRequest, "{events}");
    }
}

#[tokio::test]
async fn a_stream_request_is_relayed_as_one_chunk_then_the_usage() {
    let upstream = Upstream::start(ndjson(&[text_event("whole")])).await;
    let target = target(&upstream.base(), ENGINE);
    let Outcome::Stream(stream) = ask_with(
        &engine(deps()),
        &target,
        conversation(json!({"stream": true})),
    )
    .await
    .unwrap() else {
        panic!("a stream was asked for");
    };
    let items: Vec<_> = stream.collect().await;
    assert!(matches!(items.last(), Some(Ok(StreamItem::Usage(usage))) if *usage == one_request()));
    assert_eq!(upstream.requests(), 1);
}

#[tokio::test]
async fn an_engine_off_a_google_endpoint_is_refused_before_the_token_leaves() {
    let upstream = Upstream::start(ndjson(&[text_event("x")])).await;
    let mut strict = deps();
    strict.extra_token_hosts = Vec::new();
    let target = target(&upstream.base(), ENGINE);
    let error = ask_with(&engine(strict), &target, conversation(json!({})))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn an_engine_id_that_is_not_one_path_segment_is_refused_before_anything_is_sent() {
    let upstream = Upstream::start(ndjson(&[text_event("x")])).await;
    for model in ["", "a/b", "1234:query", "a?b", "../x"] {
        let target = target(&upstream.base(), model);
        let error = ask_with(&engine(deps()), &target, conversation(json!({})))
            .await
            .unwrap_err();
        assert!(!error.sent, "{model}");
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn a_client_session_user_or_parameter_is_refused_before_anything_is_sent() {
    let upstream = Upstream::start(ndjson(&[text_event("x")])).await;
    let mut target = target(&upstream.base(), ENGINE);
    target.row.params.unsupported_params = UnsupportedPolicy::Reject;
    for extra in [
        json!({"session_id": "someone-else"}),
        json!({"user_id": "someone-else"}),
        json!({"temperature": 0.1}),
    ] {
        let error = ask_with(&engine(deps()), &target, conversation(extra.clone()))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn an_organizations_engine_never_borrows_the_hosts_identity() {
    let adapter = engine(deps());
    let mut row = target("https://us-central1-aiplatform.googleapis.com", ENGINE).row;
    row.owner_org = Some(OrgId::new(Ulid::new()));
    let pending = Provider::host_credentials(&adapter, &row).expect("a host source exists");
    assert!(pending.await.is_err());
}

#[test]
fn a_client_key_is_an_access_token_and_a_stored_key_is_not_taken() {
    let adapter = engine(deps());
    assert!(matches!(
        adapter.credentials_for(&SecretValue::new(TOKEN)),
        Some(ResolvedCredentials::GcpToken(_))
    ));
    assert!(!adapter.takes_stored_api_key());
    assert_eq!(adapter.id().0, PROVIDER_ID);
    assert_eq!(ALIAS, "vertex_ai/agent_engine");
}

fn bound_with(deps: GoogleDeps) -> Result<UpperBound, litellm_domain::cost::bound::Unboundable> {
    let target = target("https://us-central1-aiplatform.googleapis.com", ENGINE);
    let frozen = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Chat(conversation(json!({}))),
        raw: bytes::Bytes::new(),
        input_tokens: Some(10),
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    engine(deps).bound(&target.view(), &frozen, &price())
}

#[test]
fn an_engine_without_a_per_request_price_is_refused_under_every_scope() {
    let refusal = bound_with(deps()).unwrap_err();
    assert_eq!(refusal.reason, PRICE_REQUIRED);
    assert!(refusal.refused_under_every_scope());
}

#[test]
fn an_engine_priced_per_request_without_token_prices_is_refused_under_every_scope() {
    let mut priced = deps();
    priced.prices = Arc::new(prices(json!({
        "vertex_ai_agent_engine/1234567890": {"litellm_provider": "vertex_ai_agent_engine",
            "mode": "chat", "input_cost_per_request": 0.01}
    })));
    let refusal = bound_with(priced).unwrap_err();
    assert!(refusal.refused_under_every_scope(), "{refusal:?}");
}

#[test]
fn a_fully_priced_engine_is_refused_only_under_a_hard_budget() {
    let mut priced = deps();
    priced.prices = Arc::new(prices(json!({
        "vertex_ai_agent_engine/1234567890": {"litellm_provider": "vertex_ai_agent_engine",
            "mode": "chat", "input_cost_per_request": 0.01, "input_cost_per_token": 0.000001,
            "output_cost_per_token": 0.000002}
    })));
    let refusal = bound_with(priced).unwrap_err();
    assert_eq!(refusal.reason, "output_cap_not_enforced");
    assert!(!refusal.refused_under_every_scope());
}
