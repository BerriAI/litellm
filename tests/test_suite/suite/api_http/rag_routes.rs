//! `POST /v1/rag/query` and `/rag/query` over HTTP (design §8.23.8): both paths are the same
//! route, authentication is the chat route's own, and a body that is not a retrieval query is
//! refused as a 400 before the chat pipeline runs.
//!
//! Depends on the unmerged lane `feature/rag-pipeline` (`litellm_api_http::rag`, the
//! `Edge::rag_limits` field of the router rig). The pipeline behaviour behind the route is covered
//! by the lane's `app::inference::rag_query` and `app::resources::vector_stores::rag_retrieval`.

use axum::http::StatusCode;
use serde_json::{Value, json};

use super::inference::{Site, json_of, post_json};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const PATHS: [&str; 2] = ["/v1/rag/query", "/rag/query"];

fn message_of(body: &Value) -> &str {
    body["error"]["message"].as_str().unwrap_or_default()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_query_without_a_key_is_401_on_both_paths() {
    bounded(async {
        let mut site = Site::open("http_rag_auth", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let body = json!({
            "model": "alpha",
            "messages": [{"role": "user", "content": "q"}],
            "retrieval_config": {"vector_store_id": "vs"}
        });
        for path in PATHS {
            let (status, _, _) = send(&site.app, post_json(path, None, &body)).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_body_that_is_not_a_retrieval_query_is_400_on_both_paths_before_the_pipeline_runs() {
    bounded(async {
        let mut site = Site::open("http_rag_shape", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key().to_owned();
        let user = json!([{"role": "user", "content": "q"}]);
        let cases = [
            (
                "no retrieval_config",
                json!({"model": "alpha", "messages": user}),
            ),
            (
                "no model",
                json!({"messages": user, "retrieval_config": {"vector_store_id": "vs"}}),
            ),
            (
                "no messages",
                json!({"model": "alpha", "retrieval_config": {"vector_store_id": "vs"}}),
            ),
            (
                "last message is not from the user",
                json!({
                    "model": "alpha",
                    "messages": [{"role": "assistant", "content": "a"}],
                    "retrieval_config": {"vector_store_id": "vs"}
                }),
            ),
            (
                "retrieval setting outside the allowlist",
                json!({
                    "model": "alpha",
                    "messages": user,
                    "retrieval_config": {"vector_store_id": "vs", "api_key": "inline-secret"}
                }),
            ),
        ];
        for path in PATHS {
            for (case, body) in &cases {
                let (status, _, bytes) = send(&site.app, post_json(path, Some(&key), body)).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {case}");
                assert!(
                    !message_of(&json_of(&bytes)).is_empty(),
                    "{path}: {case} names its reason"
                );
                assert!(
                    !String::from_utf8_lossy(&bytes).contains("inline-secret"),
                    "{path}: {case} never echoes a refused value"
                );
            }
        }
        assert_eq!(
            site.rig
                .stub
                .calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "no refused query reached the provider"
        );
        site.close().await;
    })
    .await;
}
