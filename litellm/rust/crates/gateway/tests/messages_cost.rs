use std::convert::Infallible;

use axum::{
    Router,
    body::{Body, Bytes, to_bytes},
    http::{Request, Response, StatusCode},
    routing::post,
};
use futures_util::stream;
use litellm_config::{Config, Environment};
use litellm_gateway::{Admit, AppState, StoredConfig};
use litellm_model_catalog::{CostMap, IntegrityLimits};
use rstest::rstest;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tower::ServiceExt;

const MESSAGE_SSE: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_test\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"test-model\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":4,\"output_tokens\":0}}}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":2}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

async fn provider(request: Request<Body>) -> Response<Body> {
    let request = to_bytes(request.into_body(), usize::MAX).await.unwrap();
    let request: Value = serde_json::from_slice(&request).unwrap();
    if request["stream"].as_bool() != Some(true) {
        return Response::builder()
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"id":"msg_test","type":"message","role":"assistant","model":"test-model","content":[],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":4,"output_tokens":2}}"#,
            ))
            .unwrap();
    }

    let (before_delta, after_event_name) = MESSAGE_SSE.split_once("event: message_delta").unwrap();
    let (delta, after_delta) = after_event_name.split_once("event: message_stop").unwrap();
    let chunks = stream::iter([
        Ok::<_, Infallible>(Bytes::copy_from_slice(before_delta.as_bytes())),
        Ok(Bytes::from_static(b"event: message_delta")),
        Ok(Bytes::copy_from_slice(delta.as_bytes())),
        Ok(Bytes::from_static(b"event: message_stop")),
        Ok(Bytes::copy_from_slice(after_delta.as_bytes())),
    ]);
    Response::builder()
        .header("content-type", "text/event-stream")
        .body(Body::from_stream(chunks))
        .unwrap()
}

#[rstest]
#[case::enabled_stream(Some(true), Some(true), Some(0.5), false)]
#[case::disabled_stream(Some(false), Some(true), None, false)]
#[case::disabled_non_stream(Some(false), Some(false), None, false)]
#[case::disabled_default_stream(Some(false), None, None, false)]
#[case::unset_stream(None, Some(true), None, false)]
#[case::unset_non_stream(None, Some(false), None, false)]
#[case::unset_default_stream(None, None, None, false)]
#[case::enabled_non_stream(Some(true), Some(false), None, false)]
#[case::enabled_default_stream(Some(true), None, None, false)]
#[case::enabled_continued_stream(Some(true), Some(true), Some(0.5), true)]
#[tokio::test]
async fn global_cost_setting_reaches_admitted_messages_streams(
    #[case] include_cost: Option<bool>,
    #[case] streaming: Option<bool>,
    #[case] expected_cost: Option<f64>,
    #[case] continued: bool,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let upstream = tokio::spawn(async move {
        axum::serve(
            listener,
            Router::new().route("/v1/messages", post(provider)),
        )
        .await
        .unwrap();
    });
    let litellm_settings = include_cost.map_or_else(String::new, |enabled| {
        format!("litellm_settings:\n  include_cost_in_streaming_usage: {enabled}\n")
    });
    let config = Config::from_yaml(&format!(
        "model_list:\n  - model_name: public/model\n    litellm_params:\n      model: anthropic/test-model\n      api_key: test-key\n      api_base: \"{api_base}\"\ngeneral_settings:\n  master_key: sk-master\n{litellm_settings}"
    ))
    .unwrap()
    .with_environment(&|_: &str| None::<String>);
    let state = AppState::build(&config, &Environment::default())
        .await
        .unwrap();
    state.inference.install(
        CostMap::read(
            br#"{"test-model":{"litellm_provider":"anthropic","input_cost_per_token":0.5,"output_cost_per_token":0.25}}"#,
            None,
            IntegrityLimits::UNCHECKED,
        )
        .unwrap(),
    );
    let messages = if continued {
        json!([
            {"role": "user", "content": "Reply exactly with the word amber."},
            {"role": "assistant", "content": "amber"},
            {"role": "user", "content": "Reply exactly with the word blue."}
        ])
    } else {
        json!([{"role": "user", "content": "hi"}])
    };
    let request_body = match streaming {
        Some(streaming) => {
            json!({"model": "public/model", "messages": messages,
            "max_tokens": 16, "stream": streaming})
        }
        None => json!({"model": "public/model", "messages": messages,
            "max_tokens": 16}),
    };
    let request = Request::post("/v1/messages")
        .header("authorization", "Bearer sk-master")
        .header("content-type", "application/json")
        .body(Body::from(request_body.to_string()))
        .unwrap();
    let admitted = std::sync::Arc::new(Admit::new(&config, &state, StoredConfig::Unused))
        .admit(request)
        .await
        .unwrap_or_else(|_| panic!("the configured request should be admitted"));
    let response = litellm_gateway::router(state, &config)
        .oneshot(admitted)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = String::from_utf8(
        to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let actual_cost = if streaming == Some(true) {
        let data = body
            .split("event: message_delta\n")
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap()
            .strip_prefix("data: ")
            .unwrap();
        serde_json::from_str::<Value>(data).unwrap()["usage"]["cost"].as_f64()
    } else {
        serde_json::from_str::<Value>(&body).unwrap()["usage"]["cost"].as_f64()
    };
    assert_eq!(actual_cost, expected_cost);
    upstream.abort();
}
