//! The `agentcore` chat adapter (Bedrock AgentCore runtime; user ruling 28 of 2026-12-04). The
//! reference is `litellm/llms/bedrock/chat/agentcore/transformation.py`; the upstream is the
//! `Fake` of the parent module, whose bodies follow the reference's documented shapes.

use litellm_domain::cost::bound::PRICE_REQUIRED;
use litellm_infra_providers_aws::{AGENTCORE_ID, AgentCoreAdapter, PARAM_SESSION_ID};

use super::p5_aws_services::{organization, unsent};
use super::*;

const ARN: &str = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/agent_1-x";
const ENCODED_PATH: &str = "/runtimes/arn%3Aaws%3Abedrock-agentcore%3Aus-east-1%3A123456789012%3Aruntime%2Fagent_1-x/invocations";
const SESSION: &str = "x-amzn-bedrock-agentcore-runtime-session-id";

fn agentcore() -> AgentCoreAdapter {
    AgentCoreAdapter::new(BedrockDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    })
    .unwrap()
}

fn runtime(base: &str, model: &str, params: &[(&str, &str)]) -> Target {
    let mut target = Target::new(base, model, params);
    target.row.provider = AGENTCORE_ID.to_owned();
    target
}

fn conversation(stream: bool) -> chat::Request {
    serde_json::from_value(json!({
        "model": "agent",
        "stream": stream,
        "messages": [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "the question"}
        ]
    }))
    .unwrap()
}

async fn ask(
    target: &Target,
    credentials: &ResolvedCredentials,
    request: chat::Request,
) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    agentcore()
        .chat(call(request, &view, credentials, &span))
        .await
}

async fn answer(
    target: &Target,
    credentials: &ResolvedCredentials,
) -> Result<(String, Usage), UpstreamError> {
    match ask(target, credentials, conversation(false)).await? {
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

fn one_request() -> Usage {
    Usage {
        requests: 1,
        ..Usage::default()
    }
}

#[tokio::test]
async fn the_last_message_is_the_prompt_of_a_signed_invocation_with_a_fresh_session() {
    let fake = Fake::start(vec![json_reply(
        &json!({"result": {"role": "assistant", "content": [{"text": "the answer"}]}}),
    )])
    .await;
    let target = runtime(&fake.base, ARN, &[]);
    let (text, usage) = answer(&target, &sigv4()).await.unwrap();
    assert_eq!(text, "the answer");
    assert_eq!(usage, one_request(), "a JSON answer reports no tokens");
    let sent = fake.only();
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", ENCODED_PATH)
    );
    assert_eq!(sent.json(), json!({"prompt": "the question"}));
    let authorization = &sent.headers["authorization"];
    assert!(
        authorization.contains("/us-east-1/bedrock-agentcore/aws4_request"),
        "{authorization}"
    );
    let session = sent.headers[SESSION].clone();
    let ulid = session.strip_prefix("litellm-session-").unwrap_or_default();
    assert!(ulid.len() == 26 && session.len() >= 33, "{session}");
}

#[tokio::test]
async fn the_operator_can_pin_the_runtime_session() {
    let pinned = "tenant_session-0123456789-0123456789-ab";
    let fake = Fake::start(vec![json_reply(&json!({"response": "pinned"}))]).await;
    let target = runtime(&fake.base, ARN, &[(PARAM_SESSION_ID, pinned)]);
    answer(&target, &sigv4()).await.unwrap();
    assert_eq!(fake.only().headers[SESSION], pinned);
}

#[tokio::test]
async fn every_documented_json_answer_shape_is_read() {
    let replies = [
        (
            json!({"jsonrpc": "2.0", "id": "1", "result": {"kind": "message", "role": "agent",
                "messageId": "m", "parts": [{"kind": "text", "text": "a2a"}]}}),
            "a2a",
        ),
        (
            json!({"response": [{"text": "strands"}, {"text": " blocks"}]}),
            "strands blocks",
        ),
        (json!({"result": "plain"}), "plain"),
        (json!({"response": "also plain"}), "also plain"),
    ];
    for (reply, expected) in replies {
        let fake = Fake::start(vec![json_reply(&reply)]).await;
        let target = runtime(&fake.base, ARN, &[]);
        let (text, _) = answer(&target, &sigv4()).await.unwrap();
        assert_eq!(text, expected, "{reply}");
    }
}

#[tokio::test]
async fn a_json_answer_of_no_documented_shape_is_malformed() {
    let fake = Fake::start(vec![json_reply(&json!({"output": "?"}))]).await;
    let target = runtime(&fake.base, ARN, &[]);
    let error = answer(&target, &sigv4()).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn an_sse_answer_is_its_deltas_and_settles_the_tokens_it_reports() {
    let body = [
        "data: \"a json string is skipped\"",
        "data: {\"event\": {\"contentBlockDelta\": {\"delta\": {\"text\": \"Hel\"}}}}",
        "data: {\"event\": {\"contentBlockDelta\": {\"delta\": {\"text\": \"lo\"}}}}",
        "data: {\"event\": {\"metadata\": {\"usage\": {\"inputTokens\": 12, \"outputTokens\": 3, \"totalTokens\": 15}}}}",
        "data: {\"message\": {\"role\": \"assistant\", \"content\": [{\"text\": \"Hello\"}]}}",
        "",
    ]
    .join("\n\n");
    let fake = Fake::start(vec![Behavior::Reply {
        status: 200,
        headers: vec![("content-type", "text/event-stream".to_owned())],
        body: body.into_bytes(),
    }])
    .await;
    let target = runtime(&fake.base, ARN, &[]);
    let (text, usage) = answer(&target, &sigv4()).await.unwrap();
    assert_eq!(text, "Hello");
    assert_eq!(
        usage,
        Usage {
            input_uncached: 12,
            output_text: 3,
            ..Usage::default()
        }
    );
}

#[tokio::test]
async fn a_stream_request_is_relayed_as_one_chunk_then_the_usage() {
    let fake = Fake::start(vec![json_reply(&json!({"result": "whole"}))]).await;
    let target = runtime(&fake.base, ARN, &[]);
    let Outcome::Stream(stream) = ask(&target, &sigv4(), conversation(true)).await.unwrap() else {
        panic!("a stream was asked for");
    };
    let items: Vec<_> = stream.collect().await;
    assert!(matches!(items.last(), Some(Ok(StreamItem::Usage(usage))) if *usage == one_request()));
    assert_eq!(fake.requests().len(), 1);
}

#[tokio::test]
async fn a_model_that_is_not_a_runtime_arn_is_refused_before_anything_is_sent() {
    let fake = Fake::start(vec![json_reply(&json!({"result": "x"}))]).await;
    for model in [
        "agent",
        "arn:aws:bedrock:us-east-1:123456789012:runtime/agent",
        "arn:aws:bedrock-agentcore:us-east-1:12345:runtime/agent",
    ] {
        let target = runtime(&fake.base, model, &[]);
        let error = answer(&target, &sigv4()).await.unwrap_err();
        assert!(!error.sent, "{model}");
    }
    let target = runtime(&fake.base, ARN, &[("region", "us-west-2")]);
    assert!(!answer(&target, &sigv4()).await.unwrap_err().sent);
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn an_organization_without_a_credential_never_falls_back_to_a_platform_one() {
    let fake = Fake::start(vec![json_reply(&json!({"result": "x"}))]).await;
    let mut target = runtime(
        "https://bedrock-agentcore.us-east-1.amazonaws.com",
        ARN,
        &[],
    );
    organization(&mut target);
    let error = answer(&target, &ResolvedCredentials::None)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn a_deployment_key_is_sent_as_the_bearer_and_the_request_is_not_signed() {
    let fake = Fake::start(vec![json_reply(&json!({"result": "x"}))]).await;
    let target = runtime(&fake.base, ARN, &[]);
    let credentials = agentcore()
        .credentials_for(&SecretValue::new("runtime-key"))
        .unwrap();
    answer(&target, &credentials).await.unwrap();
    let sent = fake.only();
    assert_eq!(sent.headers["authorization"], "Bearer runtime-key");
    assert!(!sent.headers.contains_key("x-amz-date"));
}

#[tokio::test]
async fn a_tool_message_is_refused_before_anything_is_sent() {
    let fake = Fake::start(vec![json_reply(&json!({"result": "x"}))]).await;
    let target = runtime(&fake.base, ARN, &[]);
    let request: chat::Request = serde_json::from_value(json!({"model": "agent", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "c", "content": "r"}
    ]}))
    .unwrap();
    let error = ask(&target, &sigv4(), request).await.unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert!(fake.requests().is_empty());
}

#[test]
fn a_runtime_without_a_per_request_price_is_refused_under_every_scope() {
    let target = runtime("http://127.0.0.1:1", ARN, &[]);
    let frozen = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Chat(conversation(false)),
        raw: Bytes::new(),
        input_tokens: Some(10),
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let refusal = agentcore()
        .bound(&target.view(), &frozen, &price())
        .unwrap_err();
    assert_eq!(refusal.reason, PRICE_REQUIRED);
    assert!(refusal.refused_under_every_scope());
}
