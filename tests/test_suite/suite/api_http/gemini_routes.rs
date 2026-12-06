//! The Gemini native routes and the `/utils/*` routes over HTTP (plan Task 22): the model and the
//! streaming choice come from the path, `x-goog-api-key` authenticates, a stream goes out as
//! server-sent events with `alt=sse` and as one JSON array without it, and every refusal is in
//! Google's error dialect on the Gemini routes.
//!
//! D2 exception: the upstream is the typed `StubGemini` of the pipeline rig.

use std::sync::atomic::Ordering;

use axum::body::Body;
use axum::http::{StatusCode, header};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_ports::provider::StreamItem;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::inference::{Site, json_of, request, with_headers};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::inference::gemini_native::{STUB_GEMINI, text_chunk};
use crate::app::inference::rig::{STUB_COUNT, closed_base};
use crate::support::bounded;

const PRICED: &str = "gpt-4o";

async fn gemini_site(case: &str) -> Site {
    let mut site = Site::open(case, Setup::default(), 100).await;
    let group = site
        .rig
        .group("gem", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    site.rig
        .deployment(group, STUB_GEMINI, closed_base(), PRICED)
        .await;
    site.rig.publish().await;
    site
}

fn post(path: &str, key: Option<&str>, body: &Value) -> axum::http::Request<Body> {
    let mut req = request("POST", path, None, Body::from(body.to_string()));
    if let Some(key) = key {
        req = with_headers(req, &[("x-goog-api-key", key)]);
    }
    req
}

fn contents() -> Value {
    json!([{ "role": "user", "parts": [{ "text": "hi" }] }])
}

#[tokio::test]
async fn generate_content_route_takes_model_from_the_path_and_key_from_goog_header() {
    bounded(async {
        let site = gemini_site("gc_http_generate").await;
        let key = site.key().to_owned();
        let path = "/v1beta/models/gem:generateContent";

        let (status, _, body) = send(
            &site.app,
            post(path, Some(&key), &json!({ "contents": contents() })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert!(json_of(&body)["candidates"][0]["content"]["parts"].is_array());
        let sent = site.rig.stub_gemini.last_request();
        assert!(!sent.stream, "the path method says not to stream");
        assert_eq!(sent.model, "gem");

        let (status, _, body) = send(
            &site.app,
            post(path, None, &json!({ "contents": contents() })),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(json_of(&body)["error"]["status"], "UNAUTHENTICATED");
        assert_eq!(json_of(&body)["error"]["code"], 401);

        let conflict = json!({ "model": "other", "contents": contents() });
        let (status, _, body) = send(&site.app, post(path, Some(&key), &conflict)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json_of(&body)["error"]["status"], "INVALID_ARGUMENT");
        let streaming = json!({ "stream": true, "contents": contents() });
        let (status, _, _) = send(&site.app, post(path, Some(&key), &streaming)).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "the body cannot flip the path's choice"
        );

        let unknown = "/v1beta/models/gem:embedContent";
        let (status, _, body) = send(&site.app, post(unknown, Some(&key), &json!({}))).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(json_of(&body)["error"]["status"], "NOT_FOUND");
        let (status, _, _) = send(
            &site.app,
            post(
                "/v1beta/models/missing:generateContent",
                Some(&key),
                &json!({ "contents": contents() }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(site.rig.stub_gemini.calls(), 1);
        site.close().await;
    })
    .await;
}

fn frames_script() -> Vec<
    Result<
        StreamItem<litellm_protocol::generate_content::Chunk>,
        litellm_ports::provider::UpstreamError,
    >,
> {
    vec![
        Ok(StreamItem::Event(text_chunk("alpha", false))),
        Ok(StreamItem::Event(text_chunk("beta", true))),
    ]
}

#[tokio::test]
async fn stream_alt_sse_and_json_array_both_commit_correctly() {
    bounded(async {
        let site = gemini_site("gc_http_stream").await;
        let key = site.key().to_owned();
        let body = json!({ "contents": contents() });

        site.rig.stub_gemini.script(frames_script());
        let path = "/v1beta/models/gem:streamGenerateContent?alt=sse";
        let (status, headers, bytes) = send(&site.app, post(path, Some(&key), &body)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "text/event-stream");
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let events: Vec<Value> = text
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        assert_eq!(events.len(), 2, "{text}");
        assert_eq!(
            events[0]["candidates"][0]["content"]["parts"][0]["text"],
            "alpha"
        );

        site.rig.stub_gemini.script(frames_script());
        let path = "/v1beta/models/gem:streamGenerateContent";
        let (status, headers, bytes) = send(&site.app, post(path, Some(&key), &body)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "application/json");
        let array: Value = serde_json::from_slice(&bytes).unwrap();
        let array = array.as_array().expect("one JSON array");
        assert_eq!(array.len(), 2, "{}", String::from_utf8_lossy(&bytes));
        assert_eq!(
            array[1]["candidates"][0]["content"]["parts"][0]["text"],
            "beta"
        );
        assert_eq!(array[1]["candidates"][0]["finishReason"], "STOP");
        assert!(site.rig.stub_gemini.last_request().stream);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn count_tokens_and_utils_routes_need_a_key_and_answer_in_their_shapes() {
    bounded(async {
        let mut site = gemini_site("gc_http_utils").await;
        let group = site
            .rig
            .group("native", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        site.rig
            .deployment(group, STUB_COUNT, closed_base(), "claude-x")
            .await;
        site.rig.publish().await;
        let key = site.key().to_owned();

        let count = "/v1beta/models/gem:countTokens";
        let (status, headers, body) = send(
            &site.app,
            post(count, Some(&key), &json!({ "contents": contents() })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert!(json_of(&body)["totalTokens"].as_u64().unwrap() > 0);
        assert_eq!(headers["x-litellm-token-count"], "estimated");
        assert_eq!(
            site.rig.stub_gemini.calls(),
            0,
            "a count never reaches the upstream"
        );
        let (status, _, body) = send(
            &site.app,
            post(count, None, &json!({ "contents": contents() })),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(json_of(&body)["error"]["status"], "UNAUTHENTICATED");

        let bearer = |path: &str, method: &str, body: Option<&Value>| {
            let mut req = request(
                method,
                path,
                Some(&key),
                Body::from(body.map(Value::to_string).unwrap_or_default()),
            );
            req.headers_mut().insert(
                header::CONTENT_TYPE,
                header::HeaderValue::from_static("application/json"),
            );
            req
        };
        let counter =
            json!({ "model": "gem", "messages": [{ "role": "user", "content": "hello" }] });
        let (status, _, body) = send(
            &site.app,
            bearer("/v1/utils/token_counter", "POST", Some(&counter)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let answer = json_of(&body);
        assert_eq!(answer["method"], "estimated");
        assert!(answer["tokens"].as_u64().unwrap() > 0);
        assert!(answer["tokenizer"].is_string());

        let (status, _, body) = send(
            &site.app,
            bearer("/utils/model_info?model=gem", "GET", None),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let shown = String::from_utf8_lossy(&body).into_owned();
        assert!(shown.contains("gem") && !shown.contains("127.0.0.1"));
        let (status, _, _) = send(
            &site.app,
            bearer("/utils/model_info?model=missing", "GET", None),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, _, body) = send(
            &site.app,
            bearer("/v1/utils/supported_params?model=gem", "GET", None),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert_eq!(json_of(&body)["model"], "gem");
        let (status, _, _) = send(
            &site.app,
            bearer("/v1/utils/supported_params", "GET", None),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        for (path, method) in [
            ("/v1/utils/token_counter", "POST"),
            ("/v1/utils/transform_request", "POST"),
            ("/v1/utils/tokenize", "POST"),
            ("/v1/utils/detokenize", "POST"),
            ("/v1/utils/cost", "POST"),
            ("/v1/utils/supported_params?model=gem", "GET"),
            ("/utils/model_info", "GET"),
        ] {
            let bare = request(method, path, None, Body::empty());
            let (status, _, _) = send(&site.app, bare).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
        }
        assert_eq!(site.rig.stub_gemini.calls.load(Ordering::SeqCst), 0);
        site.close().await;
    })
    .await;
}

/// The reference also mounts the three methods without `/v1beta` ([用户裁定 2026-12-06：ruling 91]):
/// the same handler, key rules, streaming forms and refusals answer there.
#[tokio::test]
async fn unprefixed_model_routes_serve_the_three_methods_under_the_same_rules() {
    bounded(async {
        let site = gemini_site("gc_http_unprefixed").await;
        let key = site.key().to_owned();
        let body = json!({ "contents": contents() });

        let (status, _, bytes) = send(
            &site.app,
            post("/models/gem:generateContent", Some(&key), &body),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert!(json_of(&bytes)["candidates"][0]["content"]["parts"].is_array());
        let sent = site.rig.stub_gemini.last_request();
        assert!(!sent.stream, "the path method says not to stream");
        assert_eq!(sent.model, "gem");

        site.rig.stub_gemini.script(frames_script());
        let (status, headers, bytes) = send(
            &site.app,
            post(
                "/models/gem:streamGenerateContent?alt=sse",
                Some(&key),
                &body,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "text/event-stream");
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let frames = text
            .split("\n\n")
            .filter(|frame| frame.starts_with("data: "))
            .count();
        assert_eq!(frames, 2, "{text}");
        site.rig.stub_gemini.script(frames_script());
        let (status, headers, bytes) = send(
            &site.app,
            post("/models/gem:streamGenerateContent", Some(&key), &body),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "application/json");
        let array: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(array.as_array().map(Vec::len), Some(2));
        assert!(site.rig.stub_gemini.last_request().stream);
        let calls = site.rig.stub_gemini.calls();

        let (status, headers, bytes) = send(
            &site.app,
            post("/models/gem:countTokens", Some(&key), &body),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert!(json_of(&bytes)["totalTokens"].as_u64().unwrap() > 0);
        assert_eq!(headers["x-litellm-token-count"], "estimated");
        assert_eq!(
            site.rig.stub_gemini.calls(),
            calls,
            "a count never reaches the upstream"
        );

        for method in ["generateContent", "streamGenerateContent", "countTokens"] {
            let path = format!("/models/gem:{method}");
            let (status, _, bytes) = send(&site.app, post(&path, None, &body)).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
            assert_eq!(
                json_of(&bytes)["error"]["status"],
                "UNAUTHENTICATED",
                "{path}"
            );
        }
        let streaming = json!({ "stream": true, "contents": contents() });
        let (status, _, bytes) = send(
            &site.app,
            post("/models/gem:generateContent", Some(&key), &streaming),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "the body cannot flip the path's choice"
        );
        assert_eq!(json_of(&bytes)["error"]["status"], "INVALID_ARGUMENT");
        let (status, _, bytes) = send(
            &site.app,
            post("/models/gem:embedContent", Some(&key), &json!({})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(json_of(&bytes)["error"]["status"], "NOT_FOUND");
        let (status, _, _) = send(
            &site.app,
            post("/models/missing:generateContent", Some(&key), &body),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            site.rig.stub_gemini.calls(),
            calls,
            "no refused request reached the upstream"
        );
        site.close().await;
    })
    .await;
}
