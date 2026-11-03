//! The `D-*` rows of design appendix A.3.3.1 that P3 answers over HTTP (plan Task 24): the same
//! scenarios and numbers as `infra_redis::limiter_diff::d_*`, now from a `CallPipeline` call to
//! the rendered response (status, `code`, `Retry-After`, `x-ratelimit-*`).
//!
//! Upstreams are the closed-port providers of the pipeline rig. Success paths use the
//! `StubChat` of the D2 exception (plan E-T21-1): its usage only drives this repository's
//! settlement and header arithmetic and imitates no provider's bytes.

use std::time::Duration;

use axum::body::Bytes;
use axum::http::{HeaderMap, StatusCode};
use futures_util::future::join_all;
use litellm_api_http::error::{ErrorProtocol, ratelimit_headers, render};
use litellm_app::error::AppError;
use litellm_app::inference::{CallResponse, ChatEndpoint};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::admission::priority::class_limit;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::limits::{LimitPolicy, TpmBasis};
use litellm_domain::ratelimit::reserved_tokens;
use litellm_domain::resource::ResourceRef;
use litellm_infra_redis::KeySpace;
use litellm_infra_redis::limiter::keys::ScopeKeys;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use std::sync::atomic::Ordering;

use crate::app::admission::e2e::{RedisChoice, Setup, policy, rates};
use crate::app::inference::rig::{Rig, STUB, chat, closed_base};
use crate::infra_postgres::billing::monthly;
use crate::infra_redis::limiter::{WINDOW_MS, redis_now_ms, wait_until_elapsed};
use crate::support::bounded;

const PRICED_MODEL: &str = "gpt-4o";
const LONG_CASE: Duration = Duration::from_secs(150);

type Called = Result<CallResponse<ChatEndpoint>, AppError>;

async fn stubbed(rig: &mut Rig, name: &str) -> (ModelGroupId, DeploymentId) {
    let group = rig
        .group(name, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let deployment = rig
        .deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
    (group, deployment)
}

fn refused(outcome: Called) -> (StatusCode, HeaderMap, Value) {
    let error = outcome.unwrap_err();
    let (status, headers, body) = render(&error, ErrorProtocol::OpenAi);
    (status, headers, json_of(&body))
}

fn json_of(bytes: &Bytes) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).map(|v| v.to_str().unwrap())
}

fn team_rpm(limit: u64) -> Setup {
    Setup {
        team_policy: Some(policy(None, Some(rates(Some(limit), None, None)))),
        ..Setup::default()
    }
}

/// D-W1: rpm 10, ten requests at second 58 of window 0, one at second 1 of window 1. v1 reset at
/// the minute boundary and admitted it; the sliding count still holds about `10 x (1 - 1/60)`, so
/// the request is a 429 whose `Retry-After` is the whole seconds until it fits (5), not a
/// boundary float.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn d_w1_the_sliding_window_refuses_across_the_boundary() {
    tokio::time::timeout(LONG_CASE, async {
        let mut rig = Rig::open("adm_http_w1", team_rpm(10)).await;
        stubbed(&mut rig, "w1").await;
        let mut raw = rig.stack.redis.connection().await.unwrap();

        wait_until_elapsed(&mut raw, 58_000, 58_500).await;
        let first = redis_now_ms(&mut raw).await / WINDOW_MS;
        let batch = join_all((0..10).map(|_| rig.call(chat("w1"), &[]))).await;
        assert_eq!(
            redis_now_ms(&mut raw).await / WINDOW_MS,
            first,
            "the batch left window 0"
        );
        for answered in batch {
            assert_eq!(answered.unwrap().status, 200);
        }

        wait_until_elapsed(&mut raw, 1_000, 1_400).await;
        let (status, headers, body) = refused(rig.call(chat("w1"), &[]).await);
        assert_eq!(redis_now_ms(&mut raw).await / WINDOW_MS, first + 1);

        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body["error"]["type"], "rate_limit_error");
        assert_eq!(body["error"]["code"], "rate_limited");
        assert_eq!(body["error"]["scope"]["type"], "team");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Limit type: requests"),
            "{body}"
        );
        assert_eq!(header(&headers, "retry-after"), Some("5"));
        assert_eq!(header(&headers, "retry-after-ms"), Some("5000"));
        assert_eq!(header(&headers, "x-ratelimit-limit-requests"), Some("10"));
        assert_eq!(
            header(&headers, "x-ratelimit-remaining-requests"),
            Some("0")
        );
        assert!(header(&headers, "x-ratelimit-reset-requests").is_some_and(|v| v.ends_with("ms")));
        assert_eq!(header(&headers, "rate_limit_type"), Some("requests"));
        assert!(
            header(&headers, "reset_at").is_some_and(|v| v.ends_with('Z')),
            "{headers:?}"
        );
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            10,
            "the refused call was dispatched"
        );
        rig.close().await;
    })
    .await
    .expect("D-W1 exceeded its bound");
}

/// D-T1: tpm 1000, input about 900 tokens, max_tokens 500. v1 admitted (0 < 1000) and counted
/// 1400 afterwards; the reservation of the whole input plus the capped output is refused up
/// front with a 429 on tokens, nothing is counted for it, and a request that fits is served
/// with the remaining tokens in its headers.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn d_t1_the_reservation_of_input_and_output_is_refused_up_front() {
    bounded(async {
        let mut rig = Rig::open(
            "adm_http_t1",
            Setup {
                team_policy: Some(policy(None, Some(rates(None, Some(1_000), None)))),
                ..Setup::default()
            },
        )
        .await;
        stubbed(&mut rig, "t1").await;
        let big = json!({"model": "t1", "max_tokens": 500,
                         "messages": [{"role": "user", "content": "hello ".repeat(900)}]});

        let (status, headers, body) = refused(rig.call(big, &[]).await);

        let plan = rig.plans.lock().unwrap().last().cloned().unwrap();
        assert!(plan.input.uncached >= 900, "{plan:?}");
        assert_eq!(plan.max_output, 500);
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body["error"]["code"], "rate_limited");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Limit type: tokens"),
            "{body}"
        );
        assert_eq!(header(&headers, "x-ratelimit-limit-tokens"), Some("1000"));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);

        let small = json!({"model": "t1", "max_tokens": 500,
                           "messages": [{"role": "user", "content": "hi"}]});
        let served = rig.call(small, &[]).await.unwrap();
        assert_eq!(served.status, 200);
        let plan = rig.plans.lock().unwrap().last().cloned().unwrap();
        let reserved =
            reserved_tokens(TpmBasis::Total, false, plan.input, plan.max_output, plan.n).unwrap();
        assert!(reserved < 1_000, "{reserved}");
        let headers = ratelimit_headers(&served.headers.ratelimit);
        assert_eq!(header(&headers, "x-ratelimit-limit-tokens"), Some("1000"));
        assert_eq!(
            header(&headers, "x-ratelimit-remaining-tokens"),
            Some((1_000 - reserved).to_string().as_str()),
            "the refused reservation was counted"
        );
        rig.close().await;
    })
    .await;
}

/// D-R1: Redis down. v1 and v3 let traffic through; the default here is fail-closed, answered
/// 503 `ratelimit_unavailable` with `Retry-After`, and the upstream is never reached.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn d_r1_a_redis_outage_is_a_503_by_default() {
    bounded(async {
        let mut rig = Rig::open(
            "adm_http_r1_closed",
            Setup {
                redis: RedisChoice::Unreachable,
                ..team_rpm(10)
            },
        )
        .await;
        stubbed(&mut rig, "r1").await;

        let (status, headers, body) = refused(rig.call(chat("r1"), &[]).await);

        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["type"], "server_error");
        assert_eq!(body["error"]["code"], "ratelimit_unavailable");
        assert_eq!(header(&headers, "retry-after"), Some("1"));
        assert_eq!(header(&headers, "retry-after-ms"), Some("1000"));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

/// D-R1, the explicit `fail_open` configuration: the instance judges the limit itself and the
/// call is served.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn d_r1_fail_open_serves_from_the_instance_window() {
    bounded(async {
        let mut rig = Rig::open(
            "adm_http_r1_open",
            Setup {
                redis: RedisChoice::Unreachable,
                fail_open: true,
                ..team_rpm(10)
            },
        )
        .await;
        stubbed(&mut rig, "r1").await;

        let served = rig.call(chat("r1"), &[]).await.unwrap();

        assert_eq!(served.status, 200);
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

/// D-H1: a successful response carries the generic headers of the tightest scope (v1 sent the
/// key's only) and one family per scope name, and the refused call after the limit shows the
/// same scope. Key rpm 10 and team rpm 6, five calls.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn d_h1_success_headers_carry_the_tightest_scope_and_every_scope() {
    bounded(async {
        let mut rig = Rig::open(
            "adm_http_h1",
            Setup {
                key_policy: Some(policy(None, Some(rates(Some(10), None, None)))),
                team_policy: Some(policy(None, Some(rates(Some(6), Some(100_000), None)))),
                ..Setup::default()
            },
        )
        .await;
        stubbed(&mut rig, "h1").await;
        let mut raw = rig.stack.redis.connection().await.unwrap();
        wait_until_elapsed(&mut raw, 0, 50_000).await;

        let mut last = None;
        for _ in 0..5 {
            last = Some(rig.call(chat("h1"), &[]).await.unwrap());
        }
        let headers = ratelimit_headers(&last.unwrap().headers.ratelimit);

        assert_eq!(header(&headers, "x-ratelimit-limit-requests"), Some("6"));
        assert_eq!(
            header(&headers, "x-ratelimit-remaining-requests"),
            Some("1")
        );
        let reset = header(&headers, "x-ratelimit-reset-requests").unwrap();
        let millis: u64 = reset.strip_suffix("ms").unwrap().parse().unwrap();
        assert!(millis <= WINDOW_MS, "{reset}");
        assert_eq!(
            header(&headers, "x-ratelimit-api_key-limit-requests"),
            Some("10")
        );
        assert_eq!(
            header(&headers, "x-ratelimit-api_key-remaining-requests"),
            Some("5")
        );
        assert_eq!(
            header(&headers, "x-ratelimit-team-limit-requests"),
            Some("6")
        );
        assert_eq!(
            header(&headers, "x-ratelimit-team-remaining-requests"),
            Some("1")
        );
        assert_eq!(header(&headers, "x-ratelimit-limit-tokens"), Some("100000"));
        let left: u64 = header(&headers, "x-ratelimit-remaining-tokens")
            .unwrap()
            .parse()
            .unwrap();
        assert!(left < 100_000, "{left}");

        assert_eq!(rig.call(chat("h1"), &[]).await.unwrap().status, 200);
        let (status, headers, body) = refused(rig.call(chat("h1"), &[]).await);
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body["error"]["scope"]["type"], "team");
        assert_eq!(header(&headers, "x-ratelimit-limit-requests"), Some("6"));
        assert_eq!(
            header(&headers, "x-ratelimit-remaining-requests"),
            Some("0")
        );
        assert_eq!(
            header(&headers, "x-ratelimit-team-limit-requests"),
            Some("6")
        );
        assert_eq!(
            header(&headers, "x-ratelimit-team-remaining-requests"),
            Some("0")
        );
        rig.close().await;
    })
    .await;
}

/// D-H2: a 429's `Retry-After` is the earliest whole second the request is admissible again (v1:
/// float seconds to the minute boundary, v3: always the window length), and the request is
/// admitted once it has passed. The window counters are seeded like the limiter case so the wait
/// is about 2.5 s.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn d_h2_retry_after_is_the_real_earliest_second() {
    bounded(async {
        let mut rig = Rig::open("adm_http_h2", team_rpm(1_000)).await;
        stubbed(&mut rig, "h2").await;
        let mut raw = rig.stack.redis.connection().await.unwrap();
        let keys = ScopeKeys::new(
            &KeySpace::new(rig.stack.redis.prefix()),
            &rig.stack.team_scope(),
        );
        let limit = 1_000;
        wait_until_elapsed(&mut raw, 0, 50_000).await;

        let seeded = redis_now_ms(&mut raw).await;
        let elapsed = seeded % WINDOW_MS;
        let room = (57_500 - elapsed) / 60;
        redis::cmd("HSET")
            .arg(&keys.rpm)
            .arg("w")
            .arg(seeded / WINDOW_MS)
            .arg("cur")
            .arg(limit - 1 - room)
            .arg("prev")
            .arg(limit)
            .query_async::<i64>(&mut raw)
            .await
            .unwrap();
        let recovery = seeded + (WINDOW_MS - elapsed) - room * WINDOW_MS / limit;

        let (status, headers, _) = refused(rig.call(chat("h2"), &[]).await);
        let rejected_at = redis_now_ms(&mut raw).await;

        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            header(&headers, "retry-after"),
            Some("3"),
            "whole seconds, rounded up from ~2.5 s"
        );
        assert_eq!(header(&headers, "retry-after-ms"), Some("3000"));
        assert!(header(&headers, "x-ratelimit-reset-requests").is_some_and(|v| v.ends_with("ms")));
        assert_eq!(header(&headers, "rate_limit_type"), Some("requests"));
        assert!(
            header(&headers, "reset_at").is_some_and(|v| v.ends_with('Z')),
            "{headers:?}"
        );
        let reset_at = rejected_at + 3_000;
        assert!(reset_at >= recovery);
        while redis_now_ms(&mut raw).await < reset_at {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(rig.call(chat("h2"), &[]).await.unwrap().status, 200);
        rig.close().await;
    })
    .await;
}

/// D-B2: a per-model budget with less left than the request's bound. v1 admitted (spend < max)
/// and overspent afterwards; the reservation fails with a 402 and nothing is reserved or sent,
/// while the same request under a roomy budget is served.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn d_b2_a_bound_above_the_remaining_budget_is_a_402() {
    bounded(async {
        let mut rig = Rig::open("adm_http_b2", Setup::default()).await;
        let (group, _) = stubbed(&mut rig, "b2").await;
        let model_budget = |hard: &str| LimitPolicy {
            resource_budgets: [(ResourceRef::ModelGroup(group), monthly(hard))].into(),
            ..LimitPolicy::default()
        };
        rig.stack.set_team(&model_budget("0.005"), None).await;

        let (status, headers, body) = refused(rig.call(chat("b2"), &[]).await);

        assert_eq!(status, StatusCode::PAYMENT_REQUIRED);
        assert_eq!(body["error"]["type"], "insufficient_quota");
        assert_eq!(body["error"]["code"], "budget_exceeded");
        assert!(!headers.contains_key("retry-after"));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            rig.stack.operations().await,
            0,
            "the refused bound was reserved"
        );

        rig.stack.set_team(&model_budget("1.00"), None).await;
        assert_eq!(rig.call(chat("b2"), &[]).await.unwrap().status, 200);
        rig.close().await;
    })
    .await;
}

/// D-PTU1: a team `ptu_share` over a provisioned deployment: an estimate above the share is a
/// 400 `request_exceeds_ptu_share`, one within it is served.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn d_ptu1_an_estimate_above_the_ptu_share_is_a_400() {
    bounded(async {
        let mut rig = Rig::open("adm_http_ptu1", Setup::default()).await;
        let (_, deployment) = stubbed(&mut rig, "ptu1").await;
        rig.stack.make_ptu(deployment).await;
        let share = Decimal::new(1, 3);
        rig.stack
            .set_team(&LimitPolicy::default(), Some(share))
            .await;
        let allowed = class_limit(90_000, share);
        assert!((50..250).contains(&allowed), "{allowed}");
        let asking = |max_tokens: u64| {
            json!({"model": "ptu1", "max_tokens": max_tokens,
                   "messages": [{"role": "user", "content": "hi"}]})
        };

        let (status, headers, body) = refused(rig.call(asking(allowed + 200), &[]).await);

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "request_exceeds_ptu_share");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains(&format!("PTU share of {allowed}")),
            "{body}"
        );
        assert!(!headers.contains_key("retry-after"));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);

        let served = rig.call(asking(allowed / 2), &[]).await.unwrap();
        assert_eq!(served.status, 200);
        rig.close().await;
    })
    .await;
}
