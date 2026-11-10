//! `count_tokens` (plan Task 23; design §7.2, §8.2): counted in the request rate and nothing else,
//! never billed, asked of a native adapter once or estimated with a public tokenizer.
//!
//! D2 exception (plan E-T21-1, control-side ruling): the native adapter is a typed
//! `CountTokensProvider` stub (`rig::StubCount`) answering a number the tests choose, only to
//! check that the pipeline asks it once and returns its answer unmarked. The estimate runs the
//! real compat adapter and the real tokenizer.

use std::sync::atomic::Ordering;

use litellm_app::auth::AuthError;
use litellm_app::auth::Credentials;
use litellm_app::error::AppError;
use litellm_app::inference::count_tokens::{CountTokens, Counted};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_infra_tokenizer::{Encoding, TiktokenTokenizer};
use litellm_ports::provider::UpstreamError;
use litellm_ports::tokenizer::Tokenizer;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::prelude::ToPrimitive;
use serde_json::{Value, json};

use super::metrics::{has_series, tokens_series, value_of};
use super::rig::{COUNTED, Rig, STUB_COUNT, TOKENIZING, closed_base, public_base};
use crate::app::admission::e2e::{Setup, policy, rates};
use crate::support::bounded;

fn quick(edit: impl FnOnce(&mut RoutingPolicy)) -> GroupPolicy {
    let mut routing = RoutingPolicy::default();
    routing.retry.base_ms = 1;
    routing.retry.max_ms = 1;
    edit(&mut routing);
    GroupPolicy {
        routing,
        ..GroupPolicy::default()
    }
}

fn count_body(model: &str, text: &str) -> Value {
    json!({ "model": model, "messages": [{ "role": "user", "content": text }] })
}

async fn count(rig: &Rig, body: Value) -> Result<Counted, AppError> {
    CountTokens::new(rig.services())
        .run(rig.inbound(body, &[]))
        .await
}

async fn native_group(rig: &mut Rig, name: &str) {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    rig.deployment(group, STUB_COUNT, closed_base(), "claude-x")
        .await;
    rig.publish().await;
}

pub(super) fn limited(rpm: u64) -> Setup {
    Setup {
        team_policy: Some(policy(None, Some(rates(Some(rpm), Some(100_000), Some(5))))),
        ..Setup::default()
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn counts_rpm_only_no_operation() {
    bounded(async {
        let mut rig = Rig::open("ct_rpm", limited(100)).await;
        native_group(&mut rig, "counted").await;
        let scope = rig.stack.team_scope();
        let counted = count(&rig, count_body("counted", "hello")).await.unwrap();
        assert_eq!(counted.response.input_tokens, COUNTED);
        assert!(!counted.estimated, "a native count is exact");
        assert_eq!(
            rig.stack.counters(&scope).await,
            (1, 0, 0),
            "one request, no tokens, no permit"
        );
        assert_eq!(rig.stack.operations().await, 0, "nothing is billed");
        assert!(
            rig.plans
                .lock()
                .unwrap()
                .iter()
                .all(|plan| plan.ops.is_empty())
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn estimated_header_for_non_native() {
    bounded(async {
        let mut rig = Rig::open("ct_estimate", limited(100)).await;
        let group = rig
            .group("estimated", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(group, TOKENIZING, closed_base(), "mistral-small-latest")
            .await;
        rig.publish().await;
        let tokenizer = TiktokenTokenizer::new(Encoding::O200kBase).unwrap();
        let short = count(&rig, count_body("estimated", "hello")).await.unwrap();
        let long_text = "the quick brown fox jumps over the lazy dog ".repeat(40);
        let long = count(&rig, count_body("estimated", &long_text))
            .await
            .unwrap();
        assert!(short.estimated && long.estimated);
        let messages = |text: &str| {
            let parsed: litellm_protocol::messages::CountTokensRequest =
                serde_json::from_value(count_body("estimated", text)).unwrap();
            serde_json::to_string(&parsed.messages).unwrap()
        };
        assert_eq!(
            short.response.input_tokens,
            tokenizer.count(&messages("hello")).unwrap(),
            "the real tokenizer counts the request's messages"
        );
        assert_eq!(
            long.response.input_tokens,
            tokenizer.count(&messages(&long_text)).unwrap()
        );
        assert!(long.response.input_tokens > short.response.input_tokens);
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_failed_native_count_is_returned_without_retry_or_fallback() {
    bounded(async {
        let mut rig = Rig::open("ct_fail", limited(100)).await;
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(backup, STUB_COUNT, closed_base(), "claude-x")
            .await;
        let primary = rig
            .group(
                "primary",
                ModelGroupKind::Exact,
                quick(|r| r.fallbacks.generic = vec![backup]),
            )
            .await;
        rig.deployment(primary, STUB_COUNT, closed_base(), "claude-x")
            .await;
        rig.publish().await;
        *rig.stub_count.fail.lock().unwrap() = Some(UpstreamError {
            class: UpstreamErrorClass::Server,
            status: Some(500),
            provider_code: Some("secret-internal-code".to_owned()),
            retry_after: None,
            sent: true,
        });
        let outcome = count(&rig, count_body("primary", "hello")).await;
        assert!(
            matches!(&outcome, Err(AppError::Upstream(_))),
            "{outcome:?}"
        );
        assert_eq!(rig.stub_count.calls.load(Ordering::SeqCst), 1);
        let rendered = litellm_api_http::error::render(
            &outcome.unwrap_err(),
            litellm_api_http::error::ErrorProtocol::Anthropic,
        );
        let text = String::from_utf8_lossy(&rendered.2).to_lowercase();
        assert!(!text.contains("secret-internal-code"), "{text}");
        assert!(!text.contains("stubcount"), "{text}");
        assert_eq!(
            rig.stack.counters(&rig.stack.team_scope()).await,
            (1, 0, 0),
            "a count that failed still used a request"
        );
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_litellm_controls_never_reach_the_adapter() {
    bounded(async {
        let mut rig = Rig::open("ct_controls", limited(100)).await;
        native_group(&mut rig, "counted").await;
        let mut body = count_body("counted", "hello");
        body["litellm"] = json!({"credentials": {"api_key": "caller-own-key"}});
        count(&rig, body).await.unwrap();
        let seen = rig.stub_count.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        let sent = serde_json::to_string(&seen[0]).unwrap();
        assert!(
            !sent.contains("caller-own-key") && !sent.contains("litellm"),
            "{sent}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn count_tokens_needs_authentication() {
    bounded(async {
        let mut rig = Rig::open("ct_auth", limited(100)).await;
        native_group(&mut rig, "counted").await;
        let mut inbound = rig.inbound(count_body("counted", "hello"), &[]);
        inbound.creds = None;
        let outcome = CountTokens::new(rig.services()).run(inbound).await;
        assert!(
            matches!(outcome, Err(AppError::Auth(AuthError::Unauthenticated))),
            "{outcome:?}"
        );
        let mut inbound = rig.inbound(count_body("counted", "hello"), &[]);
        inbound.creds = Some(Credentials::Bearer(litellm_util::secret::SecretValue::new(
            "sk-not-a-key",
        )));
        let outcome = CountTokens::new(rig.services()).run(inbound).await;
        assert!(matches!(outcome, Err(AppError::Auth(_))), "{outcome:?}");
        assert_eq!(rig.stub_count.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rig.stack.counters(&rig.stack.team_scope()).await, (0, 0, 0));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_request_rate_limit_applies() {
    bounded(async {
        let mut rig = Rig::open("ct_throttle", limited(1)).await;
        native_group(&mut rig, "counted").await;
        count(&rig, count_body("counted", "hello")).await.unwrap();
        let second = count(&rig, count_body("counted", "hello")).await;
        assert!(
            matches!(
                second,
                Err(AppError::Admission(
                    litellm_app::admission::AdmissionFailure::RateLimited(_)
                ))
            ),
            "{second:?}"
        );
        assert_eq!(
            rig.stub_count.calls.load(Ordering::SeqCst),
            1,
            "the refused count reached no upstream"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_models_and_private_groups_gate_counts_like_calls() {
    bounded(async {
        let mut rig = Rig::open(
            "ct_authz",
            Setup {
                key_models: vec!["somewhere-else".to_owned()],
                ..limited(100)
            },
        )
        .await;
        native_group(&mut rig, "counted").await;
        let other = rig.other_org().await;
        let theirs = rig.private_group(other, "theirs").await;
        rig.deployment(theirs, STUB_COUNT, public_base(), "claude-x")
            .await;
        rig.bump_org(other).await;
        rig.publish().await;
        let refused = count(&rig, count_body("counted", "hello")).await;
        assert!(
            matches!(
                refused,
                Err(AppError::ModelNotFound | AppError::Admission(_))
            ),
            "{refused:?}"
        );
        let private = count(&rig, count_body("theirs", "hello")).await;
        assert!(
            matches!(private, Err(AppError::ModelNotFound)),
            "{private:?}"
        );
        assert_eq!(rig.stub_count.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn malformed_counts_are_refused() {
    bounded(async {
        let mut rig = Rig::open("ct_malformed", limited(100)).await;
        native_group(&mut rig, "counted").await;
        for body in [
            json!("not an object"),
            json!({"model": "counted"}),
            json!([]),
        ] {
            let outcome = count(&rig, body).await;
            assert!(
                matches!(outcome, Err(AppError::InvalidRequest { .. })),
                "{outcome:?}"
            );
        }
        let unknown = count(&rig, count_body("nobody", "hello")).await;
        assert!(
            matches!(unknown, Err(AppError::ModelNotFound)),
            "{unknown:?}"
        );
        assert_eq!(rig.stub_count.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_count_is_a_request_of_its_own_surface() {
    bounded(async {
        let mut rig = Rig::open("ct_metrics", Setup::default()).await;
        native_group(&mut rig, "counted").await;
        count(&rig, count_body("counted", "hello")).await.unwrap();
        let text = rig.metrics.render();
        let group = r#"model_group="counted",org="global",protocol="count_tokens",provider="none""#;
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_requests_total{{{group},status_class=\"2xx\"}}")
            ),
            1.0,
            "{text}"
        );
        assert_eq!(
            value_of(
                &text,
                &tokens_series("input", "counted", "count_tokens", "none")
            ),
            COUNTED.to_f64().unwrap(),
            "{text}"
        );
        assert!(!has_series(&text, "litellm_requests_total{model_group=\"counted\",org=\"global\",protocol=\"messages\""), "{text}");
        assert_eq!(
            value_of(
                &text,
                r#"litellm_spend_total{model_group="counted",protocol="count_tokens",provider="none"}"#
            ),
            0.0,
            "a count costs nothing: {text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_count_the_upstream_refuses_is_a_failed_request() {
    bounded(async {
        let mut rig = Rig::open("ct_metrics_fail", Setup::default()).await;
        native_group(&mut rig, "counted").await;
        *rig.stub_count.fail.lock().unwrap() = Some(UpstreamError {
            class: UpstreamErrorClass::Overloaded,
            status: Some(529),
            provider_code: None,
            retry_after: None,
            sent: true,
        });
        assert!(count(&rig, count_body("counted", "hello")).await.is_err());
        let text = rig.metrics.render();
        assert_eq!(
            value_of(
                &text,
                r#"litellm_request_failures_total{model_group="counted",org="global",protocol="count_tokens",provider="none",status_class="5xx"}"#
            ),
            1.0,
            "{text}"
        );
        rig.close().await;
    })
    .await;
}
