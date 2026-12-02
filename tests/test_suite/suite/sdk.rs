//! Gateway error contracts as the official Node SDKs parse them (design §11, plan Task 29).
//!
//! Each contract has two tests. `*_wire` reads the error off the wire and needs no Node. `*_sdk`
//! has the official SDK parse the same failure and is skipped without `LITELLM_TEST_NETWORK=1`
//! (it installs the locked packages with `npm ci --ignore-scripts`). The gateway has no
//! upstream: each error here is raised before a call would leave it.

use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy, RateLimits};
use litellm_domain::money::Money;
use litellm_test_suite::fake_anthropic::{FakeAnthropic, documented_stream};
use litellm_test_suite::fake_ollama::{Behavior, FakeOllama, Step};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::sdk;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use serial_test::serial;
use std::time::Duration;
use url::Url;

use crate::e2e::ollama::{
    Gateway as StreamGateway, Group, frame, last, quick_stream, reason_of, usage_of,
};
use crate::server::p3_wiring::{Gateway, Reply, UPSTREAM_KEY, post_request, send, test_key};

const NO_UPSTREAM: &str = "http://127.0.0.1:9/v1";
const MODEL: &str = "chat-main";
const REASONING_MODEL: &str = "mistral-small-latest";
const NON_REASONING_MODEL: &str = "ministral-3-3b-2512";
const BOGUS_CONTROL: &str = "x-litellm-bogus-control";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const UNBOUNDED_MESSAGE: &str = "reasoning_not_in_cap";
const BUDGET_MESSAGE: &str = "budget";

fn chat_body() -> String {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 16})
        .to_string()
}

fn messages_body() -> String {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16})
        .to_string()
}

fn rpm_policy(rpm: u64) -> LimitPolicy {
    LimitPolicy {
        rate: Some(RateLimits {
            rpm: Some(rpm),
            ..RateLimits::default()
        }),
        ..LimitPolicy::default()
    }
}

fn hard_budget(limit: Decimal) -> LimitPolicy {
    LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(Money::new(limit)),
            soft_limit: None,
            period: BudgetPeriod::Month,
        }),
        ..LimitPolicy::default()
    }
}

async fn open(case: &str, model: &str, policy: Option<LimitPolicy>) -> Gateway {
    Gateway::open_with_policy(case, NO_UPSTREAM, model, policy, |_| {}).await
}

/// The reasoning model's cost bound cannot cover its reasoning tokens, so any hard budget is
/// refused as `cost_unbounded` (design: an unboundable request is refused with 402).
async fn cost_unbounded_gateway(case: &str) -> Gateway {
    open(case, REASONING_MODEL, Some(hard_budget(Decimal::ZERO))).await
}

/// The bound of one request to the non-reasoning model is its whole context window at the input
/// price, far above this limit, so the reservation cannot fit the budget.
async fn budget_exceeded_gateway(case: &str) -> Gateway {
    open(
        case,
        NON_REASONING_MODEL,
        Some(hard_budget(Decimal::new(1, 3))),
    )
    .await
}

async fn rate_limited_gateway(case: &str) -> Gateway {
    let gateway = open(case, REASONING_MODEL, Some(rpm_policy(1))).await;
    let reply = openai_wire(&gateway, gateway.key(), &[]).await;
    assert_ne!(
        reply.status, 429,
        "the first request is admitted: {}",
        reply.body
    );
    gateway
}

async fn openai_wire(gateway: &Gateway, key: &str, extra: &[(&str, &str)]) -> Reply {
    send(
        gateway.port(),
        &post_request("/v1/chat/completions", Some(key), extra, &chat_body()),
    )
    .await
}

async fn anthropic_wire(gateway: &Gateway, key: &str, extra: &[(&str, &str)]) -> Reply {
    let mut headers = vec![("x-api-key", key), ("anthropic-version", ANTHROPIC_VERSION)];
    headers.extend_from_slice(extra);
    send(
        gateway.port(),
        &post_request("/v1/messages", None, &headers, &messages_body()),
    )
    .await
}

fn assert_openai_wire(reply: &Reply, status: u16, error_type: &str, code: &str) {
    let body = reply.json();
    assert_eq!(reply.status, status, "{}", reply.body);
    assert_eq!(body["error"]["type"], error_type, "{body}");
    assert_eq!(body["error"]["code"], code, "{body}");
}

fn assert_anthropic_wire(reply: &Reply, status: u16, error_type: &str) {
    let body = reply.json();
    assert_eq!(reply.status, status, "{}", reply.body);
    assert_eq!(body["type"], "error", "{body}");
    assert_eq!(body["error"]["type"], error_type, "{body}");
}

fn assert_message_contains(message: &Value, needle: &str) {
    let text = message.as_str().unwrap_or_default();
    assert!(text.contains(needle), "`{text}` lacks `{needle}`");
}

fn retry_after_ms(reply: &Reply) -> u64 {
    reply
        .header("retry-after-ms")
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("no numeric retry-after-ms header: {:?}", reply.headers))
}

/// What a case script reports; `None` when the SDK half is skipped.
fn sdk_report(
    test: &str,
    script: &str,
    gateway: &Gateway,
    key: &str,
    args: Value,
) -> Option<Value> {
    if !sdk::ensure_installed(test).unwrap() {
        return None;
    }
    let base = Url::parse(&format!("http://127.0.0.1:{}", gateway.port())).unwrap();
    Some(sdk::run_case(script, &base, &SecretValue::new(key), &args).unwrap())
}

fn model_args() -> Value {
    json!({"model": MODEL})
}

/// The SDK saw a positive `retry-after-ms` and an integer `Retry-After` (ADR-010 F10).
fn assert_retry_headers(report: &Value) {
    let millis: u64 = report["retry_after_ms"]
        .as_str()
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("the SDK saw no retry-after-ms: {report}"));
    assert!(millis > 0, "{report}");
    assert!(
        report["retry_after"]
            .as_str()
            .is_some_and(|value| value.parse::<u64>().is_ok()),
        "the SDK saw no integer retry-after: {report}"
    );
}

fn assert_openai_report(report: &Value, class: &str, status: u16, error_type: &str, code: &str) {
    assert_eq!(report["class"], class, "{report}");
    assert_eq!(report["status"], status, "{report}");
    assert_eq!(report["type"], error_type, "{report}");
    assert_eq!(report["code"], code, "{report}");
}

fn assert_anthropic_report(report: &Value, class: &str, status: u16, error_type: &str) {
    assert_eq!(report["class"], class, "{report}");
    assert_eq!(report["status"], status, "{report}");
    assert_eq!(report["envelope_type"], "error", "{report}");
    assert_eq!(report["type"], error_type, "{report}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_rate_limit_wire() {
    let gateway = rate_limited_gateway("sdk_openai_rate_limit_wire").await;
    let wire = openai_wire(&gateway, gateway.key(), &[]).await;
    assert_openai_wire(&wire, 429, "rate_limit_error", "rate_limited");
    assert!(retry_after_ms(&wire) > 0);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_rate_limit_parsed() {
    let gateway = rate_limited_gateway("sdk_openai_rate_limit").await;
    let args = model_args();
    let Some(report) = sdk_report(
        "sdk::errors_openai_rate_limit_parsed",
        "errors_openai",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_openai_report(
        &report,
        "RateLimitError",
        429,
        "rate_limit_error",
        "rate_limited",
    );
    assert_retry_headers(&report);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_cost_unbounded_402_wire() {
    let gateway = cost_unbounded_gateway("sdk_openai_unbounded_wire").await;
    let wire = openai_wire(&gateway, gateway.key(), &[]).await;
    assert_openai_wire(&wire, 402, "insufficient_quota", "cost_unbounded");
    assert_message_contains(&wire.json()["error"]["message"], UNBOUNDED_MESSAGE);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_cost_unbounded_402() {
    let gateway = cost_unbounded_gateway("sdk_openai_unbounded").await;
    let args = model_args();
    let Some(report) = sdk_report(
        "sdk::errors_openai_cost_unbounded_402",
        "errors_openai",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_openai_report(
        &report,
        "APIError",
        402,
        "insufficient_quota",
        "cost_unbounded",
    );
    assert_eq!(report["is_api_error"], true, "{report}");
    assert_message_contains(&report["message"], UNBOUNDED_MESSAGE);
    assert!(report["retry_after_ms"].is_null(), "{report}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_budget_exceeded_402_wire() {
    let gateway = budget_exceeded_gateway("sdk_openai_budget_wire").await;
    let wire = openai_wire(&gateway, gateway.key(), &[]).await;
    assert_openai_wire(&wire, 402, "insufficient_quota", "budget_exceeded");
    assert_message_contains(&wire.json()["error"]["message"], BUDGET_MESSAGE);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_budget_exceeded_402() {
    let gateway = budget_exceeded_gateway("sdk_openai_budget").await;
    let args = model_args();
    let Some(report) = sdk_report(
        "sdk::errors_openai_budget_exceeded_402",
        "errors_openai",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_openai_report(
        &report,
        "APIError",
        402,
        "insufficient_quota",
        "budget_exceeded",
    );
    assert_eq!(report["is_api_error"], true, "{report}");
    assert_message_contains(&report["message"], BUDGET_MESSAGE);
    assert!(report["retry_after_ms"].is_null(), "{report}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_auth_401_wire() {
    let gateway = open("sdk_openai_auth_wire", REASONING_MODEL, None).await;
    let wire = openai_wire(&gateway, &test_key(), &[]).await;
    assert_openai_wire(&wire, 401, "authentication_error", "unauthenticated");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_auth_401() {
    let gateway = open("sdk_openai_auth", REASONING_MODEL, None).await;
    let args = model_args();
    let Some(report) = sdk_report(
        "sdk::errors_openai_auth_401",
        "errors_openai",
        &gateway,
        &test_key(),
        args,
    ) else {
        return;
    };
    assert_openai_report(
        &report,
        "AuthenticationError",
        401,
        "authentication_error",
        "unauthenticated",
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_anthropic_rate_limit_wire() {
    let gateway = rate_limited_gateway("sdk_anthropic_rate_limit_wire").await;
    let wire = anthropic_wire(&gateway, gateway.key(), &[]).await;
    assert_anthropic_wire(&wire, 429, "rate_limit_error");
    assert!(retry_after_ms(&wire) > 0);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_anthropic_rate_limit_parsed() {
    let gateway = rate_limited_gateway("sdk_anthropic_rate_limit").await;
    let args = model_args();
    let Some(report) = sdk_report(
        "sdk::errors_anthropic_rate_limit_parsed",
        "errors_anthropic",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_anthropic_report(&report, "RateLimitError", 429, "rate_limit_error");
    assert_retry_headers(&report);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_anthropic_billing_cost_unbounded_402_wire() {
    let gateway = cost_unbounded_gateway("sdk_anthropic_unbounded_wire").await;
    let wire = anthropic_wire(&gateway, gateway.key(), &[]).await;
    assert_anthropic_wire(&wire, 402, "billing_error");
    assert_message_contains(&wire.json()["error"]["message"], UNBOUNDED_MESSAGE);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_anthropic_billing_cost_unbounded_402() {
    let gateway = cost_unbounded_gateway("sdk_anthropic_unbounded").await;
    let args = model_args();
    let Some(report) = sdk_report(
        "sdk::errors_anthropic_billing_cost_unbounded_402",
        "errors_anthropic",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_anthropic_report(&report, "APIError", 402, "billing_error");
    assert_eq!(report["is_api_error"], true, "{report}");
    assert_message_contains(&report["message"], UNBOUNDED_MESSAGE);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_anthropic_billing_budget_exceeded_402_wire() {
    let gateway = budget_exceeded_gateway("sdk_anthropic_budget_wire").await;
    let wire = anthropic_wire(&gateway, gateway.key(), &[]).await;
    assert_anthropic_wire(&wire, 402, "billing_error");
    assert_message_contains(&wire.json()["error"]["message"], BUDGET_MESSAGE);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_anthropic_billing_budget_exceeded_402() {
    let gateway = budget_exceeded_gateway("sdk_anthropic_budget").await;
    let args = model_args();
    let Some(report) = sdk_report(
        "sdk::errors_anthropic_billing_budget_exceeded_402",
        "errors_anthropic",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_anthropic_report(&report, "APIError", 402, "billing_error");
    assert_eq!(report["is_api_error"], true, "{report}");
    assert_message_contains(&report["message"], BUDGET_MESSAGE);
}

/// The Anthropic error envelope has no `param`, so only its message names the control.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_invalid_control_400_names_param_wire() {
    let gateway = open("sdk_invalid_control_wire", REASONING_MODEL, None).await;
    let extra = [(BOGUS_CONTROL, "1")];
    let wire = openai_wire(&gateway, gateway.key(), &extra).await;
    assert_openai_wire(&wire, 400, "invalid_request_error", "invalid_control");
    assert_eq!(wire.json()["error"]["param"], BOGUS_CONTROL);
    let anthropic = anthropic_wire(&gateway, gateway.key(), &extra).await;
    assert_anthropic_wire(&anthropic, 400, "invalid_request_error");
    assert_message_contains(&anthropic.json()["error"]["message"], BOGUS_CONTROL);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_invalid_control_400_names_param() {
    let gateway = open("sdk_invalid_control", REASONING_MODEL, None).await;
    let args = json!({"model": MODEL, "headers": {BOGUS_CONTROL: "1"}});
    let Some(openai) = sdk_report(
        "sdk::errors_invalid_control_400_names_param",
        "errors_openai",
        &gateway,
        gateway.key(),
        args.clone(),
    ) else {
        return;
    };
    assert_openai_report(
        &openai,
        "BadRequestError",
        400,
        "invalid_request_error",
        "invalid_control",
    );
    assert_eq!(openai["param"], BOGUS_CONTROL, "{openai}");
    let Some(anthropic) = sdk_report(
        "sdk::errors_invalid_control_400_names_param",
        "errors_anthropic",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_anthropic_report(&anthropic, "BadRequestError", 400, "invalid_request_error");
    assert_message_contains(&anthropic["message"], BOGUS_CONTROL);
}

const STREAM_CHAT: &str = "/v1/chat/completions";
const STREAM_GROUP: &str = "local";
const CUT_AFTER_FRAMES: u32 = 3;

fn cut_script() -> Behavior {
    Behavior::Stream(vec![
        frame("one "),
        frame("two "),
        frame("three "),
        frame("four "),
        frame("five"),
        last(11, 5),
    ])
}

async fn stream_gateway(case: &str, upstream: &str) -> StreamGateway {
    StreamGateway::open(case, &[Group::new(STREAM_GROUP, &[upstream])], |_| {}).await
}

async fn cut_gateway(case: &str) -> (StreamGateway, FakeOllama, FaultProxy) {
    let upstream = FakeOllama::start(cut_script()).await.unwrap();
    let proxy = FaultProxy::start(upstream.addr(), Fault::CutAfterFrames(CUT_AFTER_FRAMES))
        .await
        .unwrap();
    let gateway = stream_gateway(case, &format!("http://{}", proxy.addr())).await;
    (gateway, upstream, proxy)
}

async fn stream_openai_wire(gateway: &StreamGateway) -> Reply {
    let body = json!({
        "model": STREAM_GROUP,
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "hi"}],
    })
    .to_string();
    send(
        gateway.port(),
        &post_request(STREAM_CHAT, Some(&gateway.key), &[], &body),
    )
    .await
}

fn data_frames(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|data| data.trim().to_owned())
        .collect()
}

fn stream_report(test: &str, script: &str, gateway: &StreamGateway, args: Value) -> Option<Value> {
    if !sdk::ensure_installed(test).unwrap() {
        return None;
    }
    let base = Url::parse(&format!("http://127.0.0.1:{}", gateway.port())).unwrap();
    Some(sdk::run_case(script, &base, &SecretValue::new(gateway.key.clone()), &args).unwrap())
}

fn stream_args() -> Value {
    json!({"model": STREAM_GROUP})
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn stream_openai_wire_parses_chunks_and_usage() {
    let upstream = FakeOllama::start(quick_stream()).await.unwrap();
    let gateway = stream_gateway("sdk_stream_openai_wire", &upstream.base_url()).await;
    let reply = stream_openai_wire(&gateway).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let frames = data_frames(&reply.body);
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "{}",
        reply.body
    );
    let chunks: Vec<Value> = frames
        .iter()
        .filter(|frame| frame.as_str() != "[DONE]")
        .map(|frame| serde_json::from_str(frame).unwrap())
        .collect();
    let text: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "hello world");
    let usage = chunks
        .iter()
        .find(|chunk| chunk["usage"].is_object())
        .unwrap_or_else(|| panic!("no usage chunk: {}", reply.body));
    assert_eq!(usage["usage"]["prompt_tokens"], 11);
    assert_eq!(usage["usage"]["completion_tokens"], 3);
    gateway.wait_settled(1).await;
    let events = gateway.events().await;
    assert_eq!(usage_of(&events[0]), (Some(11), Some(3)));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn stream_openai_parses_chunks_and_usage() {
    let upstream = FakeOllama::start(quick_stream()).await.unwrap();
    let gateway = stream_gateway("sdk_stream_openai", &upstream.base_url()).await;
    let Some(report) = stream_report(
        "sdk::stream_openai_parses_chunks_and_usage",
        "stream_openai",
        &gateway,
        stream_args(),
    ) else {
        return;
    };
    assert_eq!(report["class"], Value::Null, "{report}");
    assert_eq!(report["text"], "hello world", "{report}");
    assert_eq!(report["usage"]["prompt_tokens"], 11, "{report}");
    assert_eq!(report["usage"]["completion_tokens"], 3, "{report}");
    gateway.wait_settled(1).await;
    let events = gateway.events().await;
    assert_eq!(usage_of(&events[0]), (Some(11), Some(3)));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn stream_post_commit_error_openai_wire() {
    let (gateway, _upstream, _proxy) = cut_gateway("sdk_stream_error_openai_wire").await;
    let reply = stream_openai_wire(&gateway).await;
    assert_eq!(
        reply.status, 200,
        "the status was sent before the cut: {}",
        reply.body
    );
    let frames = data_frames(&reply.body);
    assert!(
        frames.iter().any(|frame| frame.contains("\"error\"")),
        "{}",
        reply.body
    );
    assert!(
        !frames.iter().any(|frame| frame == "[DONE]"),
        "{}",
        reply.body
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn stream_post_commit_error_openai() {
    let (gateway, _upstream, _proxy) = cut_gateway("sdk_stream_error_openai").await;
    let Some(report) = stream_report(
        "sdk::stream_post_commit_error_openai",
        "stream_openai",
        &gateway,
        stream_args(),
    ) else {
        return;
    };
    assert_ne!(
        report["class"],
        Value::Null,
        "the SDK threw while iterating: {report}"
    );
    assert_eq!(report["is_api_error"], true, "{report}");
    assert!(
        report["text"]
            .as_str()
            .is_some_and(|text| text.starts_with("one")),
        "{report}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn cancel_mid_stream_settles_partial() {
    let upstream = FakeOllama::start(Behavior::Stream(vec![
        frame("first "),
        Step::Pause(Duration::from_millis(100)),
        frame("second "),
        Step::Hang,
    ]))
    .await
    .unwrap();
    let gateway = stream_gateway("sdk_stream_cancel", &upstream.base_url()).await;
    let args = json!({"model": STREAM_GROUP, "abort_after_text": true});
    let Some(report) = stream_report(
        "sdk::cancel_mid_stream_settles_partial",
        "stream_openai",
        &gateway,
        args,
    ) else {
        return;
    };
    assert_eq!(report["aborted"], true, "{report}");
    let ops = gateway.wait_settled(1).await;
    assert_eq!(ops[0].basis.as_deref(), Some("partial_evidence"));
    assert_eq!(reason_of(&ops[0]), Some("client_cancelled"));
}

fn anthropic_seed(upstream: &str) -> String {
    format!(
        r#"
[[credentials]]
name = "anthropic-main"
kind = "api_key"
payload = {{ api_key = "{UPSTREAM_KEY}" }}

[[model_groups]]
name = "{MODEL}"

[[deployments]]
model_group = "{MODEL}"
provider = "anthropic"
endpoint = {{ kind = "url", base_url = "{upstream}" }}
upstream_model = "claude-sonnet-4-20250514"
credential = "anthropic-main"
"#
    )
}

async fn anthropic_gateway(case: &str, upstream: &str) -> Gateway {
    Gateway::open_seeded(case, &anthropic_seed(upstream), None, |_| {}).await
}

fn anthropic_report(test: &str, gateway: &Gateway) -> Option<Value> {
    if !sdk::ensure_installed(test).unwrap() {
        return None;
    }
    let base = Url::parse(&format!("http://127.0.0.1:{}", gateway.port())).unwrap();
    let args = json!({"model": MODEL});
    Some(
        sdk::run_case(
            "stream_anthropic",
            &base,
            &SecretValue::new(gateway.key().to_owned()),
            &args,
        )
        .unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn stream_anthropic_parses_events() {
    let upstream = FakeAnthropic::start(documented_stream(11, 3))
        .await
        .unwrap();
    let gateway = anthropic_gateway("sdk_stream_anthropic", &upstream.base_url()).await;
    let Some(report) = anthropic_report("sdk::stream_anthropic_parses_events", &gateway) else {
        return;
    };
    assert_eq!(report["class"], Value::Null, "{report}");
    assert_eq!(report["text"], "Hello world", "{report}");
    let events: Vec<&str> = report["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(events.first().copied(), Some("message_start"), "{report}");
    assert_eq!(events.last().copied(), Some("message_stop"), "{report}");
    assert_eq!(report["usage"]["output_tokens"], 3, "{report}");
    assert_eq!(upstream.requests().len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn stream_post_commit_error_anthropic() {
    let upstream = FakeAnthropic::start(documented_stream(11, 3))
        .await
        .unwrap();
    // The cut passes the response head and the first events, so the client has content and the
    // stream is past its commit point when the connection is reset.
    let proxy = FaultProxy::start(upstream.addr(), Fault::CutAfterFrames(CUT_AFTER_FRAMES))
        .await
        .unwrap();
    let gateway = anthropic_gateway(
        "sdk_stream_error_anthropic",
        &format!("http://{}", proxy.addr()),
    )
    .await;
    let Some(report) = anthropic_report("sdk::stream_post_commit_error_anthropic", &gateway) else {
        return;
    };
    assert_ne!(
        report["class"],
        Value::Null,
        "the SDK threw while iterating: {report}"
    );
    assert_eq!(report["is_api_error"], true, "{report}");
    let events: Vec<&str> = report["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(!events.contains(&"message_stop"), "{report}");
}
