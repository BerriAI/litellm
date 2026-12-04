use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use futures_util::StreamExt as _;
use http::Method;
use litellm_client::{ClientBuilder, ClientError, IdempotencyKey, WriteOptions};
use serde::Deserialize;
use serde_json::{Value, json};

use super::fixture::{Reply, Script, TOKEN, client_for};

async fn get_value(client: &litellm_client::Client, path: &str) -> Result<Value, ClientError> {
    client
        .request_json(Method::GET, path, None::<&()>, &WriteOptions::default())
        .await
}

async fn post_value(
    client: &litellm_client::Client,
    path: &str,
    opts: &WriteOptions,
) -> Result<Value, ClientError> {
    client
        .request_json(Method::POST, path, Some(&json!({"a": 1})), opts)
        .await
}

#[tokio::test]
async fn authorization_header_is_bearer_and_never_in_debug_output() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let client = script.client();
    get_value(&client, "/ping").await.unwrap();
    let seen = script.seen();
    assert_eq!(seen[0].headers["authorization"], format!("Bearer {TOKEN}"));
    assert!(!format!("{client:?}").contains(TOKEN));
}

#[tokio::test]
async fn cross_origin_redirect_drops_credentials() {
    let target = Script::start(|_| Reply::json(200, "{}")).await;
    let location = format!("{}x", target.url());
    let origin = Script::start(move |_| Reply::json(302, "").with("location", &location)).await;
    let result = get_value(&origin.client(), "/start").await;
    assert!(
        matches!(result, Err(ClientError::Transport(_))),
        "{result:?}"
    );
    assert!(
        target.seen().is_empty(),
        "the redirect target received a request"
    );
}

#[tokio::test]
async fn write_sends_if_match_and_idempotency_key_headers() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let opts = WriteOptions {
        if_match: Some(7),
        idempotency_key: Some(IdempotencyKey::from_text("row-1")),
    };
    let client = script.client();
    let _: Value = client
        .request_json(Method::PATCH, "/admin/v1/keys/k", Some(&json!({})), &opts)
        .await
        .unwrap();
    let seen = script.seen();
    assert_eq!(seen[0].headers["if-match"], "\"7\"");
    assert_eq!(seen[0].headers["idempotency-key"], "row-1");
    assert_eq!(seen[0].headers["content-type"], "application/json");
}

#[tokio::test]
async fn post_without_idempotency_key_is_never_retried_and_with_key_is() {
    let script = Script::start(|_| Reply::json(503, "{}")).await;
    let client = script.client();
    let result = post_value(&client, "/p", &WriteOptions::default()).await;
    assert!(matches!(result, Err(ClientError::Server { status: 503 })));
    assert_eq!(script.seen().len(), 1);

    let keyed = WriteOptions {
        if_match: None,
        idempotency_key: Some(IdempotencyKey::new_random()),
    };
    let result = post_value(&client, "/p", &keyed).await;
    assert!(matches!(result, Err(ClientError::Server { status: 503 })));
    // The first request above plus one attempt and three retries.
    assert_eq!(script.seen().len(), 1 + 4);
}

#[tokio::test]
async fn retry_after_is_honored_for_429() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let script = Script::start(move |_| {
        if counter.fetch_add(1, Ordering::SeqCst) == 0 {
            Reply::json(429, "{}").with("retry-after", "1")
        } else {
            Reply::json(200, "{}")
        }
    })
    .await;
    let started = Instant::now();
    get_value(&script.client(), "/limited").await.unwrap();
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct Shape {
    a: u32,
    b: String,
}

#[tokio::test]
async fn unknown_response_fields_are_ignored_and_missing_required_fields_fail_with_path() {
    let script = Script::start(|seen| {
        if seen.target == "/full" {
            Reply::json(200, r#"{"a":1,"b":"x","unknown":{"deep":true}}"#)
        } else {
            Reply::json(200, r#"{"a":1}"#)
        }
    })
    .await;
    let client = script.client();
    let full: Shape = client
        .request_json(Method::GET, "/full", None::<&()>, &WriteOptions::default())
        .await
        .unwrap();
    assert_eq!(full.a, 1);
    let missing: Result<Shape, ClientError> = client
        .request_json(Method::GET, "/short", None::<&()>, &WriteOptions::default())
        .await;
    assert_eq!(
        missing.unwrap_err(),
        ClientError::Decode { path: "b".into() }
    );
}

#[tokio::test]
async fn status_codes_map_to_error_variants() {
    let script = Script::start(|seen| {
        let status: u16 = seen.target.trim_start_matches('/').parse().unwrap();
        let code = if status == 409 {
            "version_conflict"
        } else {
            "some_code"
        };
        Reply::json(
            status,
            &format!(r#"{{"error":{{"code":"{code}","message":"fixed text"}}}}"#),
        )
        .with("x-request-id", "req-1")
    })
    .await;
    let client = script.client();
    let call = |status: u16| {
        let client = client.clone();
        async move {
            post_value(&client, &format!("/{status}"), &WriteOptions::default())
                .await
                .unwrap_err()
        }
    };
    assert!(matches!(call(401).await, ClientError::Unauthenticated(_)));
    assert!(matches!(call(403).await, ClientError::Forbidden(_)));
    let not_found = call(404).await;
    assert!(matches!(not_found, ClientError::NotFound(_)));
    let api = not_found.api_error().unwrap();
    assert_eq!(api.code, "some_code");
    assert_eq!(api.message, "fixed text");
    assert_eq!(api.request_id.as_deref(), Some("req-1"));
    assert!(matches!(call(409).await, ClientError::VersionConflict(_)));
    assert!(matches!(
        call(412).await,
        ClientError::PreconditionFailed(_)
    ));
    assert!(matches!(
        call(428).await,
        ClientError::PreconditionFailed(_)
    ));
    assert!(matches!(call(429).await, ClientError::RateLimited { .. }));
    assert!(matches!(
        call(500).await,
        ClientError::Server { status: 500 }
    ));
    assert!(matches!(call(422).await, ClientError::Api(e) if e.status == 422));
}

#[tokio::test]
async fn error_text_never_contains_token_or_query_string() {
    let closed = client_for(url::Url::parse("http://127.0.0.1:1").unwrap());
    let error = get_value(&closed, "/x?secret=query-value")
        .await
        .unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(matches!(error, ClientError::Transport(_)));
    assert!(
        !text.contains(TOKEN) && !text.contains("query-value"),
        "{text}"
    );

    let script = Script::start(|_| Reply::json(500, "{}")).await;
    let error = get_value(&script.client(), "/x?secret=query-value")
        .await
        .unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(
        !text.contains(TOKEN) && !text.contains("query-value"),
        "{text}"
    );
}

#[tokio::test]
async fn paginate_follows_cursors_until_exhausted_and_stops_on_error() {
    let script = Script::start(|seen| {
        if seen.target.contains("cursor=c2") {
            Reply::json(500, "{}")
        } else if seen.target.contains("cursor=c1") {
            Reply::json(200, r#"{"items":[3],"next_cursor":"c2"}"#)
        } else {
            Reply::json(200, r#"{"items":[1,2],"next_cursor":"c1"}"#)
        }
    })
    .await;
    let client = script.client();
    let admin = client.admin();
    let collected: Vec<Result<Value, ClientError>> = admin
        .list("/admin/v1/things", &[("limit", "2")])
        .collect()
        .await;
    assert_eq!(collected.len(), 4);
    assert_eq!(collected[0].as_ref().unwrap(), &json!(1));
    assert_eq!(collected[2].as_ref().unwrap(), &json!(3));
    assert!(matches!(
        collected[3],
        Err(ClientError::Server { status: 500 })
    ));
    let targets: Vec<String> = script.seen().iter().map(|s| s.target.clone()).collect();
    assert_eq!(targets[0], "/admin/v1/things?limit=2");
    assert_eq!(targets[1], "/admin/v1/things?limit=2&cursor=c1");
}

#[tokio::test]
async fn admin_calls_outside_the_management_prefixes_are_refused() {
    let script = Script::start(|_| Reply::json(200, "{}")).await;
    let client = ClientBuilder::new(script.url()).build().unwrap();
    let error = client.admin().get("/v1/models").await.unwrap_err();
    assert!(matches!(error, ClientError::InvalidPath(_)));
    let error = client
        .admin()
        .get("/admin/v1/../v1/models")
        .await
        .unwrap_err();
    assert!(matches!(error, ClientError::InvalidPath(_)));
    assert!(script.seen().is_empty());
}
