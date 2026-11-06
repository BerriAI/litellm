//! The assistants, threads, containers, evals and skills routes over HTTP (plan P4 Task 15;
//! design §8.18.3 C): every route under the `/v1`, bare and `/openai/v1` prefixes reaches the one
//! handler, authenticates before anything else, answers every id the caller may not address
//! with the same 404, and refuses an update body field the gateway does not forward.

use axum::body::Body;
use axum::http::{StatusCode, header};
use litellm_domain::managed::ManagedId;
use serde_json::{Value, json};
use ulid::Ulid;

use super::inference::{Site, json_of, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const PREFIXES: [&str; 3] = ["/v1", "", "/openai/v1"];

fn id(prefix: &str) -> String {
    ManagedId::generate(prefix, Ulid::new())
        .unwrap()
        .to_string()
}

fn post(path: &str, key: &str, body: &Value) -> axum::http::Request<Body> {
    let mut req = request("POST", path, Some(key), Body::from(body.to_string()));
    req.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    req
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn legacy_per_provider_alias_routes_resolve_to_same_handler() {
    bounded(async {
        let site = Site::open("http_misc_prefixes", Setup::default(), 100).await;
        let (asst, thread, message, container, file, eval, run, skill) = (
            id("asst"),
            id("thread"),
            id("msg"),
            id("ctr"),
            id("cfile"),
            id("eval"),
            id("evalrun"),
            id("skill"),
        );
        let routes: Vec<(&str, String)> = vec![
            ("GET", format!("/assistants/{asst}")),
            ("DELETE", format!("/assistants/{asst}")),
            ("GET", format!("/threads/{thread}")),
            ("DELETE", format!("/threads/{thread}")),
            ("GET", format!("/threads/{thread}/messages")),
            ("GET", format!("/threads/{thread}/messages/{message}")),
            ("DELETE", format!("/threads/{thread}/messages/{message}")),
            ("GET", format!("/containers/{container}")),
            ("DELETE", format!("/containers/{container}")),
            ("GET", format!("/containers/{container}/files")),
            ("GET", format!("/containers/{container}/files/{file}")),
            ("DELETE", format!("/containers/{container}/files/{file}")),
            ("GET", format!("/evals/{eval}")),
            ("DELETE", format!("/evals/{eval}")),
            ("GET", format!("/evals/{eval}/runs")),
            ("GET", format!("/evals/{eval}/runs/{run}")),
            ("DELETE", format!("/evals/{eval}/runs/{run}")),
            ("GET", format!("/skills/{skill}")),
            ("DELETE", format!("/skills/{skill}")),
        ];
        for (method, tail) in &routes {
            let mut answers = Vec::new();
            for prefix in PREFIXES {
                let path = format!("{prefix}{tail}");
                let anonymous = request(method, &path, None, Body::empty());
                let (status, _, _) = send(&site.app, anonymous).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
                let (status, _, body) = send(
                    &site.app,
                    request(method, &path, Some(site.key()), Body::empty()),
                )
                .await;
                assert_eq!(status, StatusCode::NOT_FOUND, "{method} {path}");
                let body = json_of(&body);
                assert!(body.get("error").is_some(), "{method} {path}: {body}");
                answers.push(body);
            }
            assert!(
                answers.windows(2).all(|pair| pair[0] == pair[1]),
                "{method} {tail}: {answers:?}"
            );
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn update_bodies_with_a_field_the_gateway_does_not_forward_are_400_before_any_lookup() {
    bounded(async {
        let site = Site::open("http_misc_update_fields", Setup::default(), 100).await;
        let (asst, thread, message, eval) = (id("asst"), id("thread"), id("msg"), id("eval"));
        let updates: Vec<(String, Value)> = vec![
            (format!("/assistants/{asst}"), json!({"model": "gpt-4o"})),
            (
                format!("/assistants/{asst}"),
                json!({"file_ids": ["file-abc"]}),
            ),
            (format!("/threads/{thread}"), json!({"messages": []})),
            (
                format!("/threads/{thread}/messages/{message}"),
                json!({"content": "rewritten"}),
            ),
            (format!("/evals/{eval}"), json!({"data_source_config": {}})),
        ];
        for prefix in PREFIXES {
            for (tail, body) in &updates {
                let path = format!("{prefix}{tail}");
                let (status, _, answer) = send(&site.app, post(&path, site.key(), body)).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {body}");
                let text = json_of(&answer).to_string();
                assert!(text.contains("unknown field"), "{path}: {text}");
            }
        }
        let (status, _, _) = send(
            &site.app,
            post(
                &format!("/v1/assistants/{asst}"),
                site.key(),
                &json!({"name": "ok"}),
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "a listed field gets as far as the lookup"
        );
        site.close().await;
    })
    .await;
}
