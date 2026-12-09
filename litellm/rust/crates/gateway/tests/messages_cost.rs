use std::{convert::Infallible, sync::Arc};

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

const STREAM: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_test\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"test-model\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":4,\"output_tokens\":0}}}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":2}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

/// Streams [`STREAM`] in reads that end mid-event.
async fn provider() -> Response<Body> {
    let reads: Vec<Result<Bytes, Infallible>> = STREAM
        .as_bytes()
        .chunks(7)
        .map(|read| Ok(Bytes::copy_from_slice(read)))
        .collect();
    Response::builder()
        .header("content-type", "text/event-stream")
        .body(Body::from_stream(stream::iter(reads)))
        .unwrap()
}

const STREAM_COST: &str = "litellm_settings:\n  include_cost_in_streaming_usage: true\n";

#[rstest]
#[case::the_setting(STREAM_COST, None, Some(0.5))]
#[case::the_setting_beside_a_header_off(STREAM_COST, Some("false"), Some(0.5))]
#[case::the_header("", Some("yes"), Some(0.5))]
#[case::the_header_off("", Some("false"), None)]
#[case::neither("", None, None)]
#[tokio::test]
async fn the_setting_or_the_calls_header_puts_the_cost_on_an_admitted_messages_stream(
    #[case] litellm_settings: &str,
    #[case] header: Option<&str>,
    #[case] cost: Option<f64>,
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
    let config = Config::from_yaml(&format!(
        "model_list:\n  - model_name: public/model\n    litellm_params:\n      model: anthropic/test-model\n      api_key: test-key\n      api_base: \"{api_base}\"\ngeneral_settings:\n  master_key: sk-master\n{litellm_settings}"
    ))
    .unwrap();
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
    let request = header
        .into_iter()
        .fold(Request::post("/v1/messages"), |request, value| {
            request.header("x-litellm-include-cost-in-streaming-usage", value)
        })
        .header("authorization", "Bearer sk-master")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "public/model", "max_tokens": 16, "stream": true,
                "messages": [{"role": "user", "content": "hi"}]})
            .to_string(),
        ))
        .unwrap();
    let admitted = Arc::new(Admit::new(
        &config,
        &state,
        StoredConfig::Unused(Some(litellm_repositories::StoredObjects::default())),
        litellm_gateway::Companion::Python,
    ))
    .admit(request)
    .await
    .unwrap_or_else(|_| panic!("the request should be admitted"));

    let response = litellm_gateway::router(state, &config)
        .oneshot(admitted)
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let delta_cost = std::str::from_utf8(&body)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .find(|event| event["type"] == "message_delta")
        .map(|event| event["usage"]["cost"].as_f64());
    assert_eq!(delta_cost, Some(cost));
    upstream.abort();
}
