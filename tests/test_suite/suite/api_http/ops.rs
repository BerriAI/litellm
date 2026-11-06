//! `/health/backlog`, `/health/drain` and `/health/shared-status` (plan Task 25, D34) over the
//! real router and pipeline rig. Success paths use the `StubChat` of the D2 exception (plan
//! E-T21-1): its usage only drives this repository's settlement arithmetic.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::StatusCode;
use litellm_api_http::ops::DrainState;
use litellm_app::ops::RedisHealth;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::inference::{Site, header_of, json_of, request, trip, with_headers};
use super::send;
use crate::app::admission::e2e::{Setup, policy, rates};
use crate::app::inference::rig::{STUB, chat, closed_base};
use crate::support::bounded;

const DRAIN: &str = "/health/drain";
const TOKEN: &str = "s3cret-drain-token";

fn chat_request(key: &str, stream: bool) -> axum::http::Request<Body> {
    let mut body = chat("alpha");
    body["stream"] = Value::Bool(stream);
    let mut req = request(
        "POST",
        "/v1/chat/completions",
        Some(key),
        Body::from(body.to_string()),
    );
    req.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    req
}

fn drain_request(token: Option<&str>) -> axum::http::Request<Body> {
    let req = request("GET", DRAIN, None, Body::empty());
    match token {
        Some(token) => with_headers(req, &[("x-drain-token", token)]),
        None => req,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn drain_disabled_404_wrong_token_401_drains_inflight() {
    bounded(async {
        let mut site = Site::open("http_drain", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key().to_owned();

        let (status, _, _) = send(&site.app, drain_request(Some(TOKEN))).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "without a configured token the route does not exist"
        );

        let state = DrainState::new();
        let app = site.app_with(Arc::clone(&state), Some(TOKEN), Duration::from_millis(400));
        for wrong in [
            None,
            Some("wrong"),
            Some("s3cret-drain-toke"),
            Some("s3cret-drain-token "),
        ] {
            let (status, _, body) = send(&app, drain_request(wrong)).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "token {wrong:?}");
            assert_eq!(json_of(&body)["error"]["code"], "unauthenticated");
        }
        assert!(
            !state.is_draining(),
            "a refused drain request drains nothing"
        );
        assert_eq!(
            send(&app, chat_request(&key, false)).await.0,
            StatusCode::OK
        );

        site.rig.stall_next_stream();
        let response = tower::ServiceExt::oneshot(app.clone(), chat_request(&key, true))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let held = response.into_body();
        let (status, _, body) = send(&app, drain_request(Some(TOKEN))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            json_of(&body),
            json!({"status": "timeout", "drained_requests": 0, "remaining_requests": 1}),
            "a stream still open outlasts the grace period"
        );
        assert!(state.is_draining());
        let (status, headers, body) = send(&app, chat_request(&key, false)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(json_of(&body)["error"]["code"], "shutting_down");
        assert!(headers.contains_key("retry-after"));
        drop(held);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn drain_waits_for_the_call_in_flight() {
    bounded(async {
        let mut site = Site::open("http_drain_wait", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key().to_owned();
        let state = DrainState::new();
        let app = site.app_with(Arc::clone(&state), Some(TOKEN), Duration::from_secs(30));

        site.rig.pause_next_call();
        let call = tokio::spawn({
            let app = app.clone();
            let req = chat_request(&key, false);
            async move { send(&app, req).await }
        });
        site.rig.call_entered().await;
        assert_eq!(state.in_flight(), 1);

        let drain = tokio::spawn({
            let app = app.clone();
            async move { send(&app, drain_request(Some(TOKEN))).await }
        });
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            !drain.is_finished(),
            "the drain waits while a call is in flight"
        );
        assert!(state.is_draining());

        site.rig.release_call();
        let (status, _, body) = drain.await.unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            json_of(&body),
            json!({"status": "drained", "drained_requests": 1})
        );
        assert_eq!(
            call.await.unwrap().0,
            StatusCode::OK,
            "the call in flight is served to its end"
        );
        assert_eq!(state.in_flight(), 0);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn backlog_counts() {
    bounded(async {
        let mut site = Site::open(
            "http_backlog",
            Setup {
                team_policy: Some(policy(None, Some(rates(Some(1), None, None)))),
                ..Setup::default()
            },
            100,
        )
        .await;
        site.stub_group("alpha").await;
        let key = site.key().to_owned();
        let ops = site.app_with(Arc::clone(&site.drain), Some(TOKEN), Duration::from_secs(1));
        let backlog = || {
            let req = with_headers(
                request("GET", "/health/backlog", None, Body::empty()),
                &[("x-drain-token", TOKEN)],
            );
            send(&ops, req)
        };

        let (status, headers, _) = send(
            &site.app,
            request("GET", "/health/backlog", None, Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert!(header_of(&headers, "x-request-id").starts_with("req_"));
        let (status, _, _) = send(
            &site.app,
            request("GET", "/health/backlog", Some(&key), Body::empty()),
        )
        .await;
        assert!(
            [StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN].contains(&status),
            "an ordinary tenant key does not read the instance's counters: {status}"
        );
        assert_eq!(
            json_of(&backlog().await.2),
            json!({"in_flight_requests": 0, "admitted_requests": 0, "rejected_requests": 0})
        );

        site.rig.pause_next_call();
        let first = tokio::spawn({
            let app = site.app.clone();
            let req = chat_request(&key, false);
            async move { send(&app, req).await }
        });
        site.rig.call_entered().await;
        assert_eq!(
            json_of(&backlog().await.2),
            json!({"in_flight_requests": 1, "admitted_requests": 0, "rejected_requests": 0})
        );

        let (status, _, _) = send(&site.app, chat_request(&key, false)).await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "rpm 1 is used up by the first call"
        );
        site.rig.release_call();
        assert_eq!(first.await.unwrap().0, StatusCode::OK);
        assert_eq!(
            json_of(&backlog().await.2),
            json!({"in_flight_requests": 0, "admitted_requests": 1, "rejected_requests": 1})
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn shared_status_reports_redis() {
    bounded(async {
        let mut site = Site::open("http_shared_status", Setup::default(), 100).await;
        let group = site
            .rig
            .group("alpha", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let cooling = site
            .rig
            .deployment(group, STUB, closed_base(), "gpt-4o")
            .await;
        site.rig
            .deployment(group, STUB, closed_base(), "gpt-4o")
            .await;
        site.rig.publish().await;
        let key = site.key().to_owned();
        let ops = site.app_with(Arc::clone(&site.drain), Some(TOKEN), Duration::from_secs(1));
        let status_of = || {
            let req = with_headers(
                request("GET", "/health/shared-status", None, Body::empty()),
                &[("x-drain-token", TOKEN)],
            );
            send(&ops, req)
        };

        let (status, _, _) = send(
            &site.app,
            request("GET", "/health/shared-status", None, Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, _) = send(
            &site.app,
            request("GET", "/health/shared-status", Some(&key), Body::empty()),
        )
        .await;
        assert!(
            [StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN].contains(&status),
            "an ordinary tenant key does not read the instance's status: {status}"
        );

        site.readiness_writer.set_redis(RedisHealth::Up);
        trip(&site, cooling, 60_000).await;
        let (status, _, body) = status_of().await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            json_of(&body),
            json!({"shared_health_enabled": true, "redis_available": true, "cooling_deployments": 1})
        );

        site.readiness_writer.set_redis(RedisHealth::Down);
        assert_eq!(json_of(&status_of().await.2)["redis_available"], false);
        site.close().await;
    })
    .await;
}

mod token_throttle {
    use std::net::{IpAddr, Ipv4Addr};
    use std::time::{Duration, Instant};

    use litellm_api_http::ops::{ThrottleLimits, TokenThrottle};

    const WINDOW: Duration = Duration::from_secs(60);

    fn address(n: u32) -> IpAddr {
        IpAddr::V4(Ipv4Addr::from(0x0a00_0000 + n))
    }

    fn throttle(per_address: u32, global: u32, tracked_addresses: usize) -> TokenThrottle {
        TokenThrottle::new(ThrottleLimits {
            per_address,
            global,
            window: WINDOW,
            tracked_addresses,
        })
    }

    #[test]
    fn an_address_is_refused_after_its_budget_and_free_again_after_the_window() {
        let throttle = throttle(2, 1_000, 8);
        let start = Instant::now();
        let one = address(1);
        assert_eq!(throttle.refused(one, start), None);
        throttle.failed(one, start);
        assert_eq!(
            throttle.refused(one, start),
            None,
            "one failure is within the budget"
        );
        throttle.failed(one, start);
        let wait = throttle
            .refused(one, start + Duration::from_secs(10))
            .unwrap();
        assert_eq!(wait, WINDOW - Duration::from_secs(10));
        assert_eq!(
            throttle.refused(address(2), start),
            None,
            "another address is unaffected"
        );
        assert_eq!(throttle.refused(one, start + WINDOW), None);
        throttle.failed(one, start + WINDOW);
        assert_eq!(
            throttle.refused(one, start + WINDOW),
            None,
            "the window restarted with one failure"
        );
    }

    #[test]
    fn many_source_addresses_do_not_reset_the_record_of_a_refused_one() {
        let throttle = throttle(2, 1_000_000, 4);
        let start = Instant::now();
        let culprit = address(1);
        throttle.failed(culprit, start);
        throttle.failed(culprit, start);
        assert!(throttle.refused(culprit, start).is_some());
        for n in 100..140 {
            throttle.failed(address(n), start + Duration::from_secs(1));
        }
        assert!(
            throttle
                .refused(culprit, start + Duration::from_secs(2))
                .is_some(),
            "forty other addresses filled the table of four"
        );
    }

    #[test]
    fn a_full_table_of_refused_addresses_leaves_new_ones_untracked() {
        let throttle = throttle(1, 1_000_000, 2);
        let start = Instant::now();
        throttle.failed(address(1), start);
        throttle.failed(address(2), start);
        throttle.failed(address(3), start);
        assert!(throttle.refused(address(1), start).is_some());
        assert!(throttle.refused(address(2), start).is_some());
        assert_eq!(
            throttle.refused(address(3), start),
            None,
            "no room: the refused ones keep their place"
        );
    }

    #[test]
    fn windows_that_ended_make_room_for_new_addresses() {
        let throttle = throttle(1, 1_000_000, 2);
        let start = Instant::now();
        throttle.failed(address(1), start);
        throttle.failed(address(2), start);
        let later = start + WINDOW + Duration::from_secs(1);
        throttle.failed(address(3), later);
        assert!(throttle.refused(address(3), later).is_some());
        assert_eq!(throttle.refused(address(1), later), None);
    }

    #[test]
    fn the_global_budget_refuses_every_wrong_token_when_it_is_used_up() {
        let throttle = throttle(100, 3, 8);
        let start = Instant::now();
        for n in 1..=3 {
            assert_eq!(throttle.refused(address(n), start), None);
            throttle.failed(address(n), start);
        }
        let wait = throttle
            .refused(address(9), start + Duration::from_secs(5))
            .unwrap();
        let left = WINDOW - Duration::from_secs(5);
        assert!(
            wait <= left && wait > left - Duration::from_secs(1),
            "the global window opened when the throttle was built, a moment before `start`: {wait:?}"
        );
        assert_eq!(throttle.refused(address(9), start + WINDOW), None);
    }
}
