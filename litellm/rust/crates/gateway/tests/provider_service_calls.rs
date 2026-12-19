//! `prometheus_system`'s `self` service through the Rust app: each HTTP exchange `/v1/messages`
//! makes with a provider is one success with its latency, an exchange the provider refuses and
//! each retried attempt included, timed until a stream's head arrives and otherwise until its body
//! is read.

use std::time::Duration;

use axum::{
    body::Body,
    http::{Request, Response},
};
use litellm_config::{Config, Environment};
use litellm_gateway::AppState;
use rstest::rstest;
use serde_json::json;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

const MASTER_KEY: &str = "gateway-key";

const BODY_DELAY: Duration = Duration::from_millis(700);

const MESSAGE: &str = r#"{"id":"msg_test","type":"message","role":"assistant","model":"claude-unlisted-9","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":5}}"#;

const DOWN: &str = r#"{"type":"error","error":{"type":"api_error","message":"down"}}"#;

const STREAM: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_test\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-unlisted-9\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":4,\"output_tokens\":0}}}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":2}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

fn config(api_base: &str, num_retries: u8) -> Config {
    Config::from_yaml(&format!(
        "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-unlisted-9\n      api_base: {api_base}\n      api_key: test-key\n    model_info:\n      id: claude-1\nrouter_settings:\n  num_retries: {num_retries}\nlitellm_settings:\n  callbacks: [prometheus]\n  service_callback: [prometheus_system]\ngeneral_settings:\n  master_key: {MASTER_KEY}\n"
    ))
    .unwrap()
}

async fn app(config: &Config) -> axum::Router {
    let state = AppState::build(config, &Environment::default())
        .await
        .unwrap();
    litellm_gateway::router(state, config)
}

fn messages_request(stream: bool) -> Request<Body> {
    Request::post("/v1/messages")
        .header("authorization", format!("Bearer {MASTER_KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "claude",
                "max_tokens": 8,
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}]
            })
            .to_string(),
        ))
        .unwrap()
}

async fn call(app: &axum::Router, stream: bool) -> u16 {
    let response: Response<Body> = app.clone().oneshot(messages_request(stream)).await.unwrap();
    let status = response.status().as_u16();
    let _ = axum::body::to_bytes(response.into_body(), 1 << 20).await;
    status
}

async fn scrape(app: &axum::Router) -> String {
    let request = Request::get("/metrics/")
        .header("authorization", format!("Bearer {MASTER_KEY}"))
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let body = axum::body::to_bytes(response.into_body(), 1 << 24)
        .await
        .unwrap();
    String::from_utf8(body.to_vec()).unwrap()
}

fn sample<'a>(text: &'a str, series: &str) -> Option<&'a str> {
    text.lines()
        .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
}

const TOTAL: &str = "litellm_self_total_requests_total{self=\"self\"}";
const LATENCY_COUNT: &str = "litellm_self_latency_count{self=\"self\"}";
const WITHIN_HALF_A_SECOND: &str = "litellm_self_latency_bucket{le=\"0.5\",self=\"self\"}";

#[rstest]
#[case::served(200, MESSAGE)]
#[case::refused_by_the_provider(
    400,
    r#"{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}"#
)]
#[case::failed_by_the_provider(500, DOWN)]
#[tokio::test]
async fn each_exchange_with_the_provider_counts_one_success_however_it_ended(
    #[case] status: u16,
    #[case] body: &'static str,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(status).set_body_raw(body, "application/json"))
        .mount(&upstream)
        .await;
    let app = app(&config(&upstream.uri(), 0)).await;

    assert_eq!(call(&app, false).await, status);

    let text = scrape(&app).await;
    assert_eq!(sample(&text, TOTAL), Some("1.0"), "{text}");
    assert_eq!(sample(&text, LATENCY_COUNT), Some("1.0"), "{text}");
    assert!(
        !text.contains("litellm_self_failed_requests_total{"),
        "{text}"
    );
}

#[rstest]
#[tokio::test]
async fn each_retried_attempt_is_its_own_exchange() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_raw(DOWN, "application/json"))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(MESSAGE, "application/json"))
        .mount(&upstream)
        .await;
    let app = app(&config(&upstream.uri(), 1)).await;

    assert_eq!(call(&app, false).await, 200);

    let text = scrape(&app).await;
    assert_eq!(sample(&text, TOTAL), Some("2.0"), "{text}");
    assert_eq!(sample(&text, LATENCY_COUNT), Some("2.0"), "{text}");
}

/// A provider that sends its response's head at once and its body [`BODY_DELAY`] later.
async fn slow_body_provider(content_type: &'static str, body: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            tokio::spawn(async move {
                let mut request = [0_u8; 1 << 16];
                let _ = socket.read(&mut request).await;
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                socket.write_all(head.as_bytes()).await.unwrap();
                socket.flush().await.unwrap();
                tokio::time::sleep(BODY_DELAY).await;
                let _ = socket.write_all(body.as_bytes()).await;
            });
        }
    });
    format!("http://{address}")
}

#[rstest]
#[case::a_stream_until_its_head_arrives(true, "text/event-stream", STREAM, "1.0")]
#[case::a_message_until_its_body_is_read(false, "application/json", MESSAGE, "0.0")]
#[tokio::test]
async fn an_exchange_is_timed_as_python_times_its_post(
    #[case] stream: bool,
    #[case] content_type: &'static str,
    #[case] body: &'static str,
    #[case] within_half_a_second: &str,
) {
    let app = app(&config(&slow_body_provider(content_type, body).await, 0)).await;

    assert_eq!(call(&app, stream).await, 200);

    let text = scrape(&app).await;
    assert_eq!(sample(&text, LATENCY_COUNT), Some("1.0"), "{text}");
    assert_eq!(
        sample(&text, WITHIN_HALF_A_SECOND),
        Some(within_half_a_second),
        "{text}"
    );
}
