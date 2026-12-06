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

#[tokio::test]
async fn every_vector_store_route_authenticates_first_and_answers_a_foreign_id_with_one_404() {
    bounded(async {
        let site = Site::open("http_vector_store_routes", Setup::default(), 100).await;
        let (store, file) = (id("vs"), id("file"));
        let routes: Vec<(&str, String, Value)> = vec![
            ("POST", "/vector_stores".to_owned(), json!({"name": "n"})),
            ("GET", "/vector_stores".to_owned(), Value::Null),
            ("GET", format!("/vector_stores/{store}"), Value::Null),
            (
                "POST",
                format!("/vector_stores/{store}"),
                json!({"name": "n"}),
            ),
            ("DELETE", format!("/vector_stores/{store}"), Value::Null),
            (
                "POST",
                format!("/vector_stores/{store}/search"),
                json!({"query": "q"}),
            ),
            (
                "POST",
                format!("/vector_stores/{store}/files"),
                json!({"file_id": file}),
            ),
            ("GET", format!("/vector_stores/{store}/files"), Value::Null),
            (
                "GET",
                format!("/vector_stores/{store}/files/{file}"),
                Value::Null,
            ),
            (
                "DELETE",
                format!("/vector_stores/{store}/files/{file}"),
                Value::Null,
            ),
            // [用户裁定 2026-12-06：ruling 91] file update and content.
            (
                "POST",
                format!("/vector_stores/{store}/files/{file}"),
                json!({"attributes": {"team": "red"}}),
            ),
            (
                "GET",
                format!("/vector_stores/{store}/files/{file}/content"),
                Value::Null,
            ),
        ];
        for (method, tail, body) in &routes {
            let mut answers = Vec::new();
            for prefix in PREFIXES {
                for base in ["", "/indexes"] {
                    let tail = if base.is_empty() {
                        tail.clone()
                    } else {
                        tail.replacen("/vector_stores", base, 1)
                    };
                    let path = format!("{prefix}{tail}");
                    let anonymous = request(method, &path, None, Body::empty());
                    let (status, _, _) = send(&site.app, anonymous).await;
                    assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
                    let text = if body.is_null() {
                        Body::empty()
                    } else {
                        Body::from(body.to_string())
                    };
                    let mut req = request(method, &path, Some(site.key()), text);
                    req.headers_mut().insert(
                        header::CONTENT_TYPE,
                        header::HeaderValue::from_static("application/json"),
                    );
                    let (status, _, answer) = send(&site.app, req).await;
                    if tail.ends_with("/vector_stores") || tail.ends_with("/indexes") {
                        assert_ne!(
                            status,
                            StatusCode::NOT_FOUND,
                            "{method} {path}: the route exists"
                        );
                        continue;
                    }
                    assert_eq!(status, StatusCode::NOT_FOUND, "{method} {path}");
                    answers.push(json_of(&answer));
                }
            }
            assert!(
                answers.windows(2).all(|pair| pair[0] == pair[1]),
                "{method} {tail}: {answers:?}"
            );
        }
        // A file update carries `attributes` and nothing else: any other field is refused before
        // the store is looked up, so it can never travel upstream.
        let widened = json!({"attributes": {"team": "red"}, "file_id": "file-other"});
        let mut req = request(
            "POST",
            &format!("/v1/vector_stores/{store}/files/{file}"),
            Some(site.key()),
            Body::from(widened.to_string()),
        );
        req.headers_mut().insert(
            header::CONTENT_TYPE,
            header::HeaderValue::from_static("application/json"),
        );
        let (status, _, _) = send(&site.app, req).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn collection_routes_authenticate_first_list_what_the_caller_owns_and_refuse_a_malformed_body()
 {
    bounded(async {
        let site = Site::open("http_resource_collections", Setup::default(), 100).await;
        let (thread, message, eval) = (id("thread"), id("msg"), id("eval"));
        let collections = ["/assistants", "/containers", "/evals"];
        for prefix in PREFIXES {
            for tail in collections {
                let path = format!("{prefix}{tail}");
                let anonymous = request("GET", &path, None, Body::empty());
                assert_eq!(
                    send(&site.app, anonymous).await.0,
                    StatusCode::UNAUTHORIZED,
                    "GET {path}"
                );
                let (status, _, body) = send(
                    &site.app,
                    request("GET", &path, Some(site.key()), Body::empty()),
                )
                .await;
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "GET {path}: {}",
                    String::from_utf8_lossy(&body)
                );
                assert!(json_of(&body)["data"].is_array(), "GET {path}");
            }
            for tail in ["/assistants", "/containers", "/evals", "/threads"] {
                let path = format!("{prefix}{tail}");
                let anonymous = request("POST", &path, None, Body::from("{}"));
                assert_eq!(
                    send(&site.app, anonymous).await.0,
                    StatusCode::UNAUTHORIZED,
                    "POST {path}"
                );
                let mut malformed =
                    request("POST", &path, Some(site.key()), Body::from("not json"));
                malformed.headers_mut().insert(
                    header::CONTENT_TYPE,
                    header::HeaderValue::from_static("application/json"),
                );
                let (status, _, body) = send(&site.app, malformed).await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "POST {path}: {}",
                    String::from_utf8_lossy(&body)
                );
                assert!(json_of(&body).get("error").is_some(), "POST {path}");
            }
            let nested = [
                (
                    format!("{prefix}/threads/{thread}/messages"),
                    json!({"role": "user", "content": "hi"}),
                ),
                (
                    format!("{prefix}/evals/{eval}/runs"),
                    // `data_source` is required: the body is read before the eval is looked up.
                    json!({"name": "run", "data_source": {"type": "jsonl"}}),
                ),
                (format!("{prefix}/evals/{eval}"), json!({"name": "renamed"})),
                (
                    format!("{prefix}/threads/{thread}/messages/{message}"),
                    json!({"metadata": {}}),
                ),
            ];
            for (path, body) in &nested {
                let (status, _, _) = send(&site.app, post(path, "sk-not-a-key", body)).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "POST {path}");
                let (status, _, answer) = send(&site.app, post(path, site.key(), body)).await;
                assert_eq!(
                    status,
                    StatusCode::NOT_FOUND,
                    "POST {path}: {}",
                    String::from_utf8_lossy(&answer)
                );
            }
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_resource_list_limit_of_zero_or_above_one_hundred_is_a_bad_request_not_clamped() {
    bounded(async {
        let site = Site::open("http_resource_list_limit", Setup::default(), 100).await;
        for tail in ["/assistants", "/containers", "/evals"] {
            for limit in [0, 101] {
                let path = format!("/v1{tail}?limit={limit}");
                let (status, _, body) = send(
                    &site.app,
                    request("GET", &path, Some(site.key()), Body::empty()),
                )
                .await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "GET {path}: {}",
                    String::from_utf8_lossy(&body)
                );
            }
            let path = format!("/v1{tail}?limit=100");
            let (status, _, _) = send(
                &site.app,
                request("GET", &path, Some(site.key()), Body::empty()),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "GET {path}: the cap is served");
        }
        site.close().await;
    })
    .await;
}
