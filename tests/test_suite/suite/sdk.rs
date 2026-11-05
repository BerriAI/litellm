//! Gateway error contracts as the official Node SDKs parse them (design §11, plan Task 29).
//!
//! Every test first reads the error off the wire, which needs no Node, and then has the SDK
//! parse the same failure. The SDK half is skipped without `LITELLM_TEST_NETWORK=1` (it installs
//! the locked packages with `npm ci --ignore-scripts`). The gateway has no upstream: each error
//! here is raised before a call would leave it.

use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy, RateLimits};
use litellm_domain::money::Money;
use litellm_test_suite::sdk;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use serial_test::serial;
use url::Url;

use crate::server::p3_wiring::{Gateway, Reply, post_request, send, test_key};

const NO_UPSTREAM: &str = "http://127.0.0.1:9/v1";
const MODEL: &str = "chat-main";
/// The cost bound of the seeded model group cannot cover its reasoning tokens, so an exhausted
/// budget is refused as `cost_unbounded` before the budget itself is compared.
const BUDGET_CODES: [&str; 2] = ["budget_exceeded", "cost_unbounded"];
const BOGUS_CONTROL: &str = "x-litellm-bogus-control";
const ANTHROPIC_VERSION: &str = "2023-06-01";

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

fn exhausted_budget() -> LimitPolicy {
    LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(Money::new(Decimal::ZERO)),
            soft_limit: None,
            period: BudgetPeriod::Month,
        }),
        ..LimitPolicy::default()
    }
}

async fn open(case: &str, policy: Option<LimitPolicy>) -> Gateway {
    Gateway::open_with_policy(case, NO_UPSTREAM, policy, |_| {}).await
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

/// Spends the single request a key limited to one per minute has.
async fn spend_the_only_request(gateway: &Gateway) {
    let reply = openai_wire(gateway, gateway.key(), &[]).await;
    assert_ne!(
        reply.status, 429,
        "the first request is admitted: {}",
        reply.body
    );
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

fn assert_retry_headers(report: &Value) {
    let millis: u64 = report["retry_after_ms"]
        .as_str()
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("the SDK saw no retry-after-ms: {report}"));
    assert!(millis > 0, "{report}");
    let seconds: u64 = report["retry_after"]
        .as_str()
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("the SDK saw no retry-after: {report}"));
    assert_eq!(seconds, millis.div_ceil(1_000), "{report}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_rate_limit_parsed() {
    let gateway = open("sdk_openai_rate_limit", Some(rpm_policy(1))).await;
    spend_the_only_request(&gateway).await;
    let wire = openai_wire(&gateway, gateway.key(), &[]).await;
    assert_openai_wire(&wire, 429, "rate_limit_error", "rate_limited");
    assert!(retry_after_ms(&wire) > 0);
    let args = json!({"model": MODEL});
    let Some(report) = sdk_report(
        "sdk::errors_openai_rate_limit_parsed",
        "errors_openai",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_eq!(report["class"], "RateLimitError", "{report}");
    assert_eq!(report["status"], 429, "{report}");
    assert_eq!(report["type"], "rate_limit_error", "{report}");
    assert_eq!(report["code"], "rate_limited", "{report}");
    assert_retry_headers(&report);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_budget_402() {
    let gateway = open("sdk_openai_budget", Some(exhausted_budget())).await;
    let wire = openai_wire(&gateway, gateway.key(), &[]).await;
    let code = wire.json()["error"]["code"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(BUDGET_CODES.contains(&code.as_str()), "{}", wire.body);
    assert_openai_wire(&wire, 402, "insufficient_quota", &code);
    let args = json!({"model": MODEL});
    let Some(report) = sdk_report(
        "sdk::errors_openai_budget_402",
        "errors_openai",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_eq!(report["is_api_error"], true, "{report}");
    assert_eq!(report["status"], 402, "{report}");
    assert_eq!(report["type"], "insufficient_quota", "{report}");
    assert_eq!(report["code"], code.as_str(), "{report}");
    assert!(report["retry_after_ms"].is_null(), "{report}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_openai_auth_401() {
    let gateway = open("sdk_openai_auth", None).await;
    let wrong_key = test_key();
    let wire = openai_wire(&gateway, &wrong_key, &[]).await;
    assert_openai_wire(&wire, 401, "authentication_error", "unauthenticated");
    let args = json!({"model": MODEL});
    let Some(report) = sdk_report(
        "sdk::errors_openai_auth_401",
        "errors_openai",
        &gateway,
        &wrong_key,
        args,
    ) else {
        return;
    };
    assert_eq!(report["class"], "AuthenticationError", "{report}");
    assert_eq!(report["status"], 401, "{report}");
    assert_eq!(report["type"], "authentication_error", "{report}");
    assert_eq!(report["code"], "unauthenticated", "{report}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_anthropic_rate_limit_parsed() {
    let gateway = open("sdk_anthropic_rate_limit", Some(rpm_policy(1))).await;
    spend_the_only_request(&gateway).await;
    let wire = anthropic_wire(&gateway, gateway.key(), &[]).await;
    assert_anthropic_wire(&wire, 429, "rate_limit_error");
    assert!(retry_after_ms(&wire) > 0);
    let args = json!({"model": MODEL});
    let Some(report) = sdk_report(
        "sdk::errors_anthropic_rate_limit_parsed",
        "errors_anthropic",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_eq!(report["class"], "RateLimitError", "{report}");
    assert_eq!(report["status"], 429, "{report}");
    assert_eq!(report["type"], "rate_limit_error", "{report}");
    assert_retry_headers(&report);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_anthropic_billing_402() {
    let gateway = open("sdk_anthropic_billing", Some(exhausted_budget())).await;
    let wire = anthropic_wire(&gateway, gateway.key(), &[]).await;
    assert_anthropic_wire(&wire, 402, "billing_error");
    let args = json!({"model": MODEL});
    let Some(report) = sdk_report(
        "sdk::errors_anthropic_billing_402",
        "errors_anthropic",
        &gateway,
        gateway.key(),
        args,
    ) else {
        return;
    };
    assert_eq!(report["is_api_error"], true, "{report}");
    assert_eq!(report["status"], 402, "{report}");
    assert_eq!(report["type"], "billing_error", "{report}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn errors_invalid_control_400_names_param() {
    let gateway = open("sdk_invalid_control", None).await;
    let extra = [(BOGUS_CONTROL, "1")];
    let wire = openai_wire(&gateway, gateway.key(), &extra).await;
    assert_openai_wire(&wire, 400, "invalid_request_error", "invalid_control");
    assert_eq!(wire.json()["error"]["param"], BOGUS_CONTROL);
    let anthropic_wire = anthropic_wire(&gateway, gateway.key(), &extra).await;
    assert_anthropic_wire(&anthropic_wire, 400, "invalid_request_error");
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
    assert_eq!(openai["class"], "BadRequestError", "{openai}");
    assert_eq!(openai["status"], 400, "{openai}");
    assert_eq!(openai["type"], "invalid_request_error", "{openai}");
    assert_eq!(openai["code"], "invalid_control", "{openai}");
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
    assert_eq!(anthropic["class"], "BadRequestError", "{anthropic}");
    assert_eq!(anthropic["status"], 400, "{anthropic}");
    assert_eq!(anthropic["type"], "invalid_request_error", "{anthropic}");
    let message = anthropic["message"].as_str().unwrap_or_default();
    assert!(message.contains(BOGUS_CONTROL), "{anthropic}");
}
