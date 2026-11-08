//! `GET /v1/sessions/{session_id}/summary` (plan P8 Task 17b, design §8.26.3) over the real
//! router, authenticator, admission and Redis summary store. Calls are served by the typed
//! `StubChat` of the D2 exception (plan E-T21-1): its usage only drives this repository's
//! settlement and cost arithmetic and imitates no provider's bytes.

use std::collections::BTreeSet;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, Request, StatusCode, header};
use litellm_ports::session_summary::SessionSummary;
use serde_json::Value;

use super::inference::{Site, json_of, request, with_headers};
use super::send;
use crate::app::admission::e2e::{Setup, policy, rates};
use crate::app::inference::rig::{Holder, chat};
use crate::support::bounded;

const CHAT: &str = "/v1/chat/completions";
const SESSION_HEADER: &str = "x-litellm-session-id";

fn summary_path(session: &str) -> String {
    format!("/v1/sessions/{session}/summary")
}

fn post_chat(key: &str, session: &str) -> Request<Body> {
    let mut req = request(
        "POST",
        CHAT,
        Some(key),
        Body::from(chat("alpha").to_string()),
    );
    req.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    with_headers(req, &[(SESSION_HEADER, session)])
}

async fn read(site: &Site, key: Option<&str>, session: &str) -> (StatusCode, HeaderMap, Bytes) {
    send(
        &site.app,
        request("GET", &summary_path(session), key, Body::empty()),
    )
    .await
}

async fn serve(site: &Site, key: &str, session: &str) {
    let (status, _, _) = send(&site.app, post_chat(key, session)).await;
    assert_eq!(status, StatusCode::OK);
}

async fn until_requests(site: &Site, key: &str, session: &str, requests: u64) -> Value {
    for _ in 0..200 {
        let (status, _, body) = read(site, Some(key), session).await;
        if status == StatusCode::OK && json_of(&body)["requests"] == requests {
            return json_of(&body);
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("session {session} never reached {requests} requests");
}

fn shape(
    response: &(StatusCode, HeaderMap, Bytes),
) -> (StatusCode, Bytes, Option<String>, Option<String>) {
    let (status, headers, body) = response;
    let text = |name: &str| {
        headers
            .get(name)
            .map(|value| value.to_str().unwrap().to_owned())
    };
    (
        *status,
        body.clone(),
        text("content-type"),
        text("cache-control"),
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn route_returns_the_callers_own_session() {
    bounded(async {
        let mut site = Site::open("http_sess_own", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key().to_owned();
        serve(&site, &key, "sess-1").await;
        serve(&site, &key, "sess-1").await;

        let body = until_requests(&site, &key, "sess-1", 2).await;
        assert_eq!(body["session_id"], "sess-1");
        assert_eq!(body["last_served_model"], "alpha");
        assert!(
            body["cost_display"]
                .as_str()
                .unwrap()
                .parse::<f64>()
                .unwrap()
                > 0.0
        );
        let (_, headers, _) = read(&site, Some(&key), "sess-1").await;
        assert_eq!(headers.get("cache-control").unwrap(), "no-store");

        let sibling = site
            .rig
            .key_of(Holder::SameOwnerSecondKey, "sess-sib")
            .await;
        let (status, _, other) = read(&site, Some(sibling.expose()), "sess-1").await;
        assert_eq!(status, StatusCode::OK, "another key of the same owner user");
        assert_eq!(json_of(&other)["requests"], 2);
        let bot = site.rig.key_of(Holder::ServiceAccount, "sess-sa").await;
        let (status, _, _) = read(&site, Some(bot.expose()), "sess-1").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn other_owner_gets_404_identical_to_missing() {
    bounded(async {
        let mut site = Site::open("http_sess_foreign", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key().to_owned();
        serve(&site, &key, "sess-1").await;
        until_requests(&site, &key, "sess-1", 1).await;

        let missing = read(&site, Some(&key), "sess-never-written").await;
        assert_eq!(missing.0, StatusCode::NOT_FOUND);
        let baseline = shape(&missing);
        let mut table = Vec::new();
        for (label, holder) in [
            ("team mate", Holder::TeamMate),
            ("service account", Holder::ServiceAccount),
            ("other organization", Holder::OtherOrg),
        ] {
            let secret = site.rig.key_of(holder, label).await;
            table.push((label.to_owned(), secret));
        }
        for (label, secret) in &table {
            let foreign = read(&site, Some(secret.expose()), "sess-1").await;
            assert_eq!(
                shape(&foreign),
                baseline,
                "{label} reading the owner's session"
            );
        }
        let too_long = "a".repeat(257);
        assert_eq!(shape(&read(&site, Some(&key), &too_long).await), baseline);
        assert_eq!(shape(&read(&site, Some(&key), "%20").await), baseline);

        let body: Value = json_of(&baseline.1);
        assert_eq!(body["error"]["code"], "session_not_found");
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_session_id_sent_by_another_principal_cannot_poison_the_owners_summary() {
    bounded(async {
        let mut site = Site::open("http_sess_poison", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key().to_owned();
        serve(&site, &key, "sess-1").await;
        let before = until_requests(&site, &key, "sess-1", 1).await;

        let mut writers = Vec::new();
        for (label, holder) in [
            ("mate", Holder::TeamMate),
            ("bot", Holder::ServiceAccount),
            ("outsider", Holder::OtherOrg),
        ] {
            writers.push((label, site.rig.key_of(holder, label).await));
        }
        for (label, secret) in &writers {
            let (status, _, body) = send(&site.app, post_chat(secret.expose(), "sess-1")).await;
            if *label == "outsider" {
                assert_eq!(status, StatusCode::NOT_FOUND, "{label}: {body:?}");
                let (status, _, _) = read(&site, Some(secret.expose()), "sess-1").await;
                assert_eq!(status, StatusCode::NOT_FOUND, "{label} wrote nothing");
                continue;
            }
            assert_eq!(status, StatusCode::OK, "{label}: {body:?}");
            let theirs = until_requests(&site, secret.expose(), "sess-1", 1).await;
            assert_eq!(theirs["requests"], 1);
        }
        let after = read(&site, Some(&key), "sess-1").await;
        assert_eq!(after.0, StatusCode::OK);
        assert_eq!(json_of(&after.2), before);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn response_has_no_content_or_identity_fields() {
    bounded(async {
        let mut site = Site::open("http_sess_fields", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key().to_owned();
        serve(&site, &key, "sess-1").await;
        let body = until_requests(&site, &key, "sess-1", 1).await;

        let fields: BTreeSet<&str> = body
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            fields,
            BTreeSet::from([
                "session_id",
                "requests",
                "cost_display",
                "last_served_model"
            ])
        );
        let text = body.to_string();
        let org = site.rig.org().to_string();
        for forbidden in [key.as_str(), org.as_str()] {
            assert!(!text.contains(forbidden), "{forbidden} leaked");
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unauthenticated_is_401_and_route_counts_against_rpm() {
    bounded(async {
        let site = Site::open(
            "http_sess_rpm",
            Setup {
                team_policy: Some(policy(None, Some(rates(Some(2), None, None)))),
                ..Setup::default()
            },
            100,
        )
        .await;
        let key = site.key().to_owned();
        let (status, _, _) = read(&site, None, "sess-1").await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, _) = read(&site, Some("sk-not-a-key"), "sess-1").await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        let mut statuses = Vec::new();
        for _ in 0..6 {
            statuses.push(read(&site, Some(&key), "sess-1").await.0);
        }
        assert_eq!(statuses[0], StatusCode::NOT_FOUND);
        assert_eq!(statuses[1], StatusCode::NOT_FOUND);
        assert!(
            statuses.contains(&StatusCode::TOO_MANY_REQUESTS),
            "{statuses:?}"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn redis_miss_with_default_fallback_is_404_and_fallback_port_is_consulted() {
    bounded(async {
        let mut site = Site::open("http_sess_fallback", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key().to_owned();

        let (status, _, _) = read(&site, Some(&key), "sess-lost").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            site.rig
                .session_fallback
                .asked
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );

        site.rig
            .session_fallback
            .answer_with(Some(SessionSummary::from_tally(
                "sess-lost",
                7,
                1_500_000_000_000,
                "alpha".to_owned(),
            )));
        let (status, _, body) = read(&site, Some(&key), "sess-lost").await;
        assert_eq!(status, StatusCode::OK);
        let body = json_of(&body);
        assert_eq!(body["requests"], 7);
        assert_eq!(body["cost_display"], "1.5");
        site.close().await;
    })
    .await;
}
