//! The Responses read routes over HTTP (plan P4 Task 8; design §8.15, §8.18.4.2, Review Focus 1):
//! `GET`, `DELETE` and `input_items` under the three prefixes, `input_tokens`, `compact`, and
//! the one 404 every id a caller may not address gets. The router is the real one over the
//! pipeline rig; the upstream is the typed stub of the plan's OD-8 exception.

use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::ResponseId;
use litellm_domain::router::policy::DeploymentParams;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};
use ulid::Ulid;

use super::inference::{Site, json_of, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{STUB_RESPONSES, closed_base};
use crate::app::responses::{member_key, other_team_key};
use crate::support::bounded;

const MODEL: &str = "resp-model";
const PRICED_MODEL: &str = "gpt-4o";

async fn site(case: &str) -> Site {
    site_with(case, &DeploymentParams::default()).await
}

/// A site whose one deployment of [`MODEL`] carries `params`.
async fn site_with(case: &str, params: &DeploymentParams) -> Site {
    let mut site = Site::open(case, Setup::default(), 100).await;
    let group = site
        .rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    site.rig
        .deployment_with(group, STUB_RESPONSES, closed_base(), PRICED_MODEL, params)
        .await;
    site.rig.publish().await;
    site
}

fn post(path: &str, key: &str, body: &Value) -> axum::http::Request<Body> {
    let mut req = request("POST", path, Some(key), Body::from(body.to_string()));
    req.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    req
}

async fn created(site: &Site, body: Value) -> String {
    let (status, _, bytes) = send(&site.app, post("/v1/responses", site.key(), &body)).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    json_of(&bytes)["id"].as_str().unwrap().to_owned()
}

async fn get(site: &Site, path: &str, key: &str) -> (StatusCode, HeaderMap, axum::body::Bytes) {
    send(&site.app, request("GET", path, Some(key), Body::empty())).await
}

#[tokio::test]
async fn reads_are_served_under_every_prefix() {
    bounded(async {
        let site = site("http_resp_prefixes").await;
        let id = created(&site, json!({"model": MODEL, "input": "hi"})).await;
        for prefix in ["/v1", "", "/openai/v1"] {
            let (status, headers, body) =
                get(&site, &format!("{prefix}/responses/{id}"), site.key()).await;
            assert_eq!(status, StatusCode::OK, "{prefix}");
            assert!(headers.contains_key("x-request-id"));
            let body = json_of(&body);
            assert_eq!(body["id"], id.as_str());
            assert_eq!(body["status"], "completed");

            let (status, _, body) = get(
                &site,
                &format!("{prefix}/responses/{id}/input_items?order=asc&limit=5"),
                site.key(),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{prefix} input_items");
            let page = json_of(&body);
            assert_eq!(page["object"], "list");
            assert_eq!(page["data"][0]["content"], "hi");
            assert_eq!(page["has_more"], false);
        }

        let delete = request(
            "DELETE",
            &format!("/openai/v1/responses/{id}"),
            Some(site.key()),
            Body::empty(),
        );
        let (status, _, body) = send(&site.app, delete).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            json_of(&body),
            json!({"id": id, "object": "response.deleted", "deleted": true})
        );
        let (status, _, _) = get(&site, &format!("/v1/responses/{id}"), site.key()).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn reads_need_authentication_and_valid_queries() {
    bounded(async {
        let site = site("http_resp_auth").await;
        let id = created(&site, json!({"model": MODEL, "input": "hi"})).await;
        let anonymous = request("GET", &format!("/v1/responses/{id}"), None, Body::empty());
        assert_eq!(send(&site.app, anonymous).await.0, StatusCode::UNAUTHORIZED);
        let (status, _, _) = get(&site, &format!("/v1/responses/{id}"), "sk-not-a-key").await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        for bad in ["limit=0", "limit=101", "order=sideways", "after=nope"] {
            let (status, _, body) = get(
                &site,
                &format!("/v1/responses/{id}/input_items?{bad}"),
                site.key(),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
            assert_eq!(json_of(&body)["error"]["code"], "invalid_request");
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn not_found_bodies_are_byte_identical_and_timing_within_bound() {
    bounded(async {
        let mut site = site("http_resp_uniform").await;
        let kept = created(&site, json!({"model": MODEL, "input": "kept"})).await;
        let deleted = created(&site, json!({"model": MODEL, "input": "deleted"})).await;
        let expired = created(&site, json!({"model": MODEL, "input": "expired"})).await;
        let unstored = created(
            &site,
            json!({"model": MODEL, "input": "unstored", "store": false}),
        )
        .await;
        let outsider = other_team_key(&mut site.rig, "elsewhere").await;
        let colleague = member_key(&site.rig, "colleague@example.test").await;

        let delete = request(
            "DELETE",
            &format!("/v1/responses/{deleted}"),
            Some(site.key()),
            Body::empty(),
        );
        assert_eq!(send(&site.app, delete).await.0, StatusCode::OK);
        sqlx::query!(
            "UPDATE responses SET expires_at = now() - interval '1 hour' WHERE id = $1",
            expired
        )
        .execute(site.rig.pools().admission())
        .await
        .unwrap();
        let unknown = ResponseId::from_ulid(Ulid::new()).to_string();

        let cases: [(&str, String, String); 7] = [
            ("unknown", unknown.clone(), site.key().to_owned()),
            ("foreign team", kept.clone(), outsider.expose().to_owned()),
            (
                "not the creator",
                kept.clone(),
                colleague.expose().to_owned(),
            ),
            ("deleted", deleted, site.key().to_owned()),
            ("expired", expired, site.key().to_owned()),
            ("store=false", unstored, site.key().to_owned()),
            (
                "legacy id",
                "resp_67ccd2bed1ec8190b14f964abc0542670bb6a6b452d3795b".to_owned(),
                site.key().to_owned(),
            ),
        ];
        let mut bodies = Vec::new();
        let mut medians = Vec::new();
        for (label, id, key) in &cases {
            for suffix in ["", "/input_items"] {
                let (status, _, body) =
                    get(&site, &format!("/v1/responses/{id}{suffix}"), key).await;
                assert_eq!(status, StatusCode::NOT_FOUND, "{label}{suffix}");
                bodies.push((format!("{label}{suffix}"), body));
            }
            let delete = request(
                "DELETE",
                &format!("/v1/responses/{id}"),
                Some(key),
                Body::empty(),
            );
            let (status, _, body) = send(&site.app, delete).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{label} delete");
            bodies.push((format!("{label} delete"), body));

            let mut times = Vec::new();
            for _ in 0..7 {
                let started = Instant::now();
                get(&site, &format!("/v1/responses/{id}"), key).await;
                times.push(started.elapsed());
            }
            times.sort();
            medians.push((label, times[3]));
        }
        let (first_label, first) = &bodies[0];
        for (label, body) in &bodies {
            assert_eq!(body, first, "{label} differs from {first_label}");
        }
        assert_eq!(json_of(first)["error"]["code"], "not_found");

        let fastest = medians.iter().map(|(_, t)| *t).min().unwrap();
        let slowest = medians.iter().map(|(_, t)| *t).max().unwrap();
        assert!(
            slowest <= fastest * 10 + Duration::from_millis(25),
            "the causes are told apart by time: {medians:?}"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn input_tokens_is_served_under_every_prefix() {
    bounded(async {
        let site = site("http_resp_input_tokens").await;
        for prefix in ["/v1", "", "/openai/v1"] {
            let req = post(
                &format!("{prefix}/responses/input_tokens"),
                site.key(),
                &json!({"model": MODEL, "input": "how many tokens is this"}),
            );
            let (status, headers, body) = send(&site.app, req).await;
            assert_eq!(status, StatusCode::OK, "{prefix}");
            let body = json_of(&body);
            assert_eq!(body["object"], "response.input_tokens");
            assert!(body["input_tokens"].as_u64().unwrap() > 0);
            assert_eq!(
                headers
                    .get("x-litellm-token-count")
                    .map(|v| v.to_str().unwrap()),
                Some("estimated")
            );
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn compact_without_a_declaring_deployment_is_400() {
    bounded(async {
        let site = site("http_resp_compact").await;
        for prefix in ["/v1", "", "/openai/v1"] {
            let req = post(
                &format!("{prefix}/responses/compact"),
                site.key(),
                &json!({"model": MODEL, "input": "a long history"}),
            );
            let (status, _, body) = send(&site.app, req).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{prefix}");
            assert_eq!(json_of(&body)["error"]["type"], "invalid_request_error");
        }
        site.close().await;
    })
    .await;
}

/// Waits until at least `n` billing operations of the site are settled.
async fn settled(site: &Site, n: i64) {
    for _ in 0..500 {
        if site.rig.stack.in_state("settled").await >= n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{n} operations were not settled in time");
}

/// Design §8.18.4.4 and §8.18.3 A: a deployment that declares `CompactProvider` serves
/// `POST /responses/compact` under the three prefixes, after authentication, as one billed call
/// per request that stores nothing; the history of `previous_response_id` is read under the
/// Responses visibility rule, so a colleague who did not create it gets the one 404.
#[tokio::test]
async fn compact_is_served_under_every_prefix_by_the_declaring_deployment_as_one_billed_call() {
    bounded(async {
        let params = DeploymentParams {
            compact: true,
            ..DeploymentParams::default()
        };
        let site = site_with("http_resp_compact_served", &params).await;
        let first = created(&site, json!({"model": MODEL, "input": "hi"})).await;
        settled(&site, 1).await;
        let before = site.rig.stack.operations().await;
        let body = json!({"model": MODEL, "input": "and then?", "previous_response_id": first});
        for prefix in ["/v1", "", "/openai/v1"] {
            let path = format!("{prefix}/responses/compact");
            let anonymous = request("POST", &path, None, Body::from(body.to_string()));
            assert_eq!(
                send(&site.app, anonymous).await.0,
                StatusCode::UNAUTHORIZED,
                "{path}"
            );
            let (status, headers, answer) = send(&site.app, post(&path, site.key(), &body)).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&answer)
            );
            assert!(headers.contains_key("x-request-id"), "{path}");
            let compacted = json_of(&answer);
            assert_eq!(compacted["object"], "response.compaction", "{path}");
            assert_eq!(
                compacted["output"][0]["content"][0]["text"], "compacted",
                "{path}"
            );
        }
        settled(&site, 4).await;
        assert_eq!(
            site.rig.stack.operations().await,
            before + 3,
            "every compaction is one billed operation"
        );

        let colleague = member_key(&site.rig, "colleague@example.test").await;
        let (status, _, _) = send(
            &site.app,
            post("/v1/responses/compact", colleague.expose(), &body),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "another member does not compact the creator's history"
        );
        let (status, _, read) = get(&site, &format!("/v1/responses/{first}"), site.key()).await;
        assert_eq!(status, StatusCode::OK, "the compacted parent is unchanged");
        assert_eq!(json_of(&read)["id"], first.as_str());
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn background_controls_exist_under_every_prefix_with_the_read_visibility_rule() {
    bounded(async {
        let site = site("http_resp_background").await;
        let finished = created(&site, json!({"model": MODEL, "input": "hi"})).await;
        let outsider_missing = ResponseId::from_ulid(Ulid::new());
        for prefix in ["/v1", "", "/openai/v1"] {
            let cancel = |id: &str| {
                post(
                    &format!("{prefix}/responses/{id}/cancel"),
                    site.key(),
                    &json!({}),
                )
            };
            let (status, _, _) = send(&site.app, cancel(&outsider_missing.to_string())).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{prefix} unknown id");
            let (status, _, body) = send(&site.app, cancel(&finished)).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{prefix} a terminal resource is returned"
            );
            assert_eq!(json_of(&body)["status"], "completed");

            let (status, _, body) = get(
                &site,
                &format!("{prefix}/responses/{finished}?stream=true&starting_after=abc"),
                site.key(),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{prefix} {body:?}");
            let (status, _, _) = get(
                &site,
                &format!("{prefix}/responses/{finished}?stream=true&starting_after=0"),
                site.key(),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{prefix} only a background response streams"
            );
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn create_is_served_under_every_prefix_and_authenticates_first() {
    bounded(async {
        let site = site("http_resp_create").await;
        for prefix in ["/v1", "", "/openai/v1"] {
            let path = format!("{prefix}/responses");
            let body = json!({"model": MODEL, "input": "hi"});
            let anonymous = request("POST", &path, None, Body::from(body.to_string()));
            assert_eq!(
                send(&site.app, anonymous).await.0,
                StatusCode::UNAUTHORIZED,
                "{path}"
            );

            let (status, headers, answer) = send(&site.app, post(&path, site.key(), &body)).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&answer)
            );
            assert!(headers.contains_key("x-request-id"), "{path}");
            let created = json_of(&answer);
            assert_eq!(created["object"], "response", "{path}");
            let id = created["id"].as_str().unwrap();
            let (status, _, read) = get(&site, &format!("/v1/responses/{id}"), site.key()).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: the created response is stored"
            );
            assert_eq!(json_of(&read)["id"], id);

            let unknown = json!({"model": "no-such-model", "input": "hi"});
            let (status, _, _) = send(&site.app, post(&path, site.key(), &unknown)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}: an unknown model");
        }
        site.close().await;
    })
    .await;
}
