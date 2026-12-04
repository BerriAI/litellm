mod support;

use axum::response::Response;
use litellm_inference_responses::ids::wrap_encrypted_content;
use rstest::rstest;
use serde_json::{Value, json};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

/// Encrypted reasoning as the proxy's Responses adapter hands it back in a thinking block, wrapped
/// behind the deployment that produced it.
fn reasoning_from(deployment: &str) -> String {
    format!(
        "litellm_encrypted_reasoning:{}",
        wrap_encrypted_content("gAAAA", deployment)
    )
}

fn replaying(block: Value) -> Value {
    json!({
        "model": "public/model",
        "max_tokens": 8,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [block, {"type": "text", "text": "hello"}]},
            {"role": "user", "content": "again"},
        ],
    })
}

fn replaying_thinking_from(deployment: &str) -> Value {
    replaying(
        json!({"type": "thinking", "thinking": "hmm", "signature": reasoning_from(deployment)}),
    )
}

async fn answering(status: u16) -> MockServer {
    let upstream = MockServer::start().await;
    let body = match status {
        200 => json!({
            "id": "msg_test", "type": "message", "role": "assistant", "model": "test-model",
            "content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 10},
        }),
        _ => json!({"type": "error", "error": {"type": "api_error", "message": "down"}}),
    };
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(status).set_body_json(body))
        .mount(&upstream)
        .await;
    upstream
}

fn deployment(group: &str, id: &str, upstream: &MockServer, weight: u32) -> Value {
    json!({"model_name": group, "model_info": {"id": id},
        "litellm_params": {"model": "anthropic/test-model", "api_base": upstream.uri(),
            "api_key": "test-key", "timeout": 5, "weight": weight}})
}

/// The shuffle only ever picks the deployment with a weight, while both are candidates.
fn weighted(usual: (&MockServer, u32), origin: (&MockServer, u32)) -> Value {
    json!([
        deployment("public/model", "usual", usual.0, usual.1),
        deployment("public/model", "origin", origin.0, origin.1),
    ])
}

/// `usual` takes every pick the shuffle makes, so only a pin reaches `origin`.
fn model_list(usual: &MockServer, origin: &MockServer) -> Value {
    weighted((usual, 1), (origin, 0))
}

fn declaring(boundary: &str, mut deployment: Value) -> Value {
    deployment["model_info"]["encrypted_content_boundary"] = json!(boundary);
    deployment
}

fn served_by(response: &Response) -> (u16, Option<&str>) {
    (
        response.status().as_u16(),
        response
            .headers()
            .get("x-litellm-model-id")
            .and_then(|id| id.to_str().ok()),
    )
}

#[rstest]
#[case::a_thinking_block(json!({"type": "thinking", "thinking": "hmm", "signature": reasoning_from("origin")}))]
#[case::a_redacted_thinking_block(json!({"type": "redacted_thinking", "data": reasoning_from("origin")}))]
#[tokio::test]
async fn a_turn_replaying_encrypted_reasoning_is_served_by_the_deployment_that_produced_it(
    #[case] block: Value,
) {
    let (usual, origin) = (answering(200).await, answering(200).await);
    let app = support::app_with_models(
        model_list(&usual, &origin),
        json!({"optional_pre_call_checks": ["encrypted_content_affinity"]}),
    );

    let response = support::post(app, "/v1/messages", replaying(block)).await;

    assert_eq!(served_by(&response), (200, Some("origin")));
}

#[rstest]
#[case::without_the_check(json!({}), "origin")]
#[case::naming_a_deployment_the_group_lacks(
    json!({"optional_pre_call_checks": ["encrypted_content_affinity"]}),
    "elsewhere"
)]
#[tokio::test]
async fn a_turn_no_deployment_is_pinned_for_is_picked_as_any_other(
    #[case] router_settings: Value,
    #[case] named: &str,
) {
    let (usual, origin) = (answering(200).await, answering(200).await);
    let app = support::app_with_models(model_list(&usual, &origin), router_settings);

    let response = support::post(app, "/v1/messages", replaying_thinking_from(named)).await;

    assert_eq!(served_by(&response), (200, Some("usual")));
}

#[rstest]
#[case::for_the_shuffles_usual_pick(1, 0)]
#[case::though_the_shuffle_would_pick_it_again(0, 1)]
#[tokio::test]
async fn a_retry_leaves_the_deployment_that_produced_the_reasoning_once_it_failed(
    #[case] usual_weight: u32,
    #[case] origin_weight: u32,
) {
    let (usual, origin) = (answering(200).await, answering(500).await);
    let app = support::app_with_models(
        weighted((&usual, usual_weight), (&origin, origin_weight)),
        json!({
            "optional_pre_call_checks": ["encrypted_content_affinity"],
            "num_retries": 1,
            "disable_cooldowns": true,
        }),
    );

    let response = support::post(app, "/v1/messages", replaying_thinking_from("origin")).await;

    assert_eq!(
        (
            served_by(&response),
            origin.received_requests().await.unwrap().len(),
        ),
        ((200, Some("usual")), 1)
    );
}

/// `origin` serves another group, so the turn can only go to a deployment of its own group. `peer`
/// is never the shuffle's pick, and `usual` calls another `api_base`.
#[rstest]
#[case::calling_the_same_endpoint_with_the_same_key(None, None, "peer")]
#[case::declaring_the_same_boundary(Some("account-a"), Some("account-a"), "peer")]
#[case::declaring_another_boundary(Some("account-a"), Some("account-b"), "usual")]
#[tokio::test]
async fn a_turn_replaying_another_groups_reasoning_is_served_on_its_encryption_boundary(
    #[case] origin_declares: Option<&str>,
    #[case] peer_declares: Option<&str>,
    #[case] served: &str,
) {
    let (usual, shared) = (answering(200).await, answering(200).await);
    let declared = |boundary: Option<&str>, deployment: Value| match boundary {
        Some(boundary) => declaring(boundary, deployment),
        None => deployment,
    };
    let app = support::app_with_models(
        json!([
            deployment("public/model", "usual", &usual, 1),
            declared(
                peer_declares,
                deployment("public/model", "peer", &shared, 0)
            ),
            declared(
                origin_declares,
                deployment("other/model", "origin", &shared, 1)
            ),
        ]),
        json!({"optional_pre_call_checks": ["encrypted_content_affinity"]}),
    );

    let response = support::post(app, "/v1/messages", replaying_thinking_from("origin")).await;

    assert_eq!(served_by(&response), (200, Some(served)));
}
