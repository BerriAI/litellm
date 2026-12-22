mod support;

use std::time::Duration;

use rstest::rstest;
use serde_json::{Value, json};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

/// Three calls at once to a deployment that answers slowly.
#[rstest]
#[case::its_own_limit(json!({"max_parallel_requests": 2}), [200, 200, 429])]
#[case::the_limit_its_rpm_sets(json!({"rpm": 1}), [200, 429, 429])]
#[case::no_limit(json!({}), [200, 200, 200])]
#[tokio::test]
async fn a_call_that_finds_no_free_slot_answers_429_without_a_provider_call(
    #[case] limits: Value,
    #[case] expected: [u16; 3],
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(Duration::from_millis(500))
                .set_body_json(json!({
                    "id": "msg_test", "type": "message", "role": "assistant", "model": "test-model",
                    "content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 10},
                })),
        )
        .mount(&upstream)
        .await;
    let app = support::app_with_router_settings(
        "anthropic/test-model",
        &upstream.uri(),
        limits,
        json!({"num_retries": 0}),
    );
    let call = || {
        support::post(
            app.clone(),
            "/v1/messages",
            json!({
                "model": "public/model", "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
    };

    let (first, second, third) = tokio::join!(call(), call(), call());
    let mut answered = [first, second, third].map(|response| response.status().as_u16());
    answered.sort_unstable();
    let after = call().await.status().as_u16();

    let served = expected.iter().filter(|status| **status == 200).count();
    assert_eq!(
        (
            answered,
            after,
            upstream.received_requests().await.unwrap().len(),
        ),
        (expected, 200, served + 1)
    );
}
