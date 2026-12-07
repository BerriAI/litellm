//! A `/v1/messages` call the provider fails writes its failure row to the spend logs, buffered in
//! Redis or not, unless `general_settings.disable_error_logs` turns error logs off.

use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use litellm_config::{Config, Environment};
use litellm_db_testing::MigratedPostgres;
use litellm_gateway::{AppState, middleware};
use litellm_license::Entitlements;
use litellm_redis_testing::RedisServer;
use rstest::rstest;
use serde_json::json;
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

async fn failing_provider() -> MockServer {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({
            "type": "error",
            "error": {"type": "api_error", "message": "Internal server error"}
        })))
        .mount(&upstream)
        .await;
    upstream
}

fn messages() -> Request<Body> {
    Request::post("/v1/messages")
        .header("authorization", "Bearer gateway-key")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "claude", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
        ))
        .unwrap()
}

#[rstest]
#[case::omitted("", 1)]
#[case::off("  disable_error_logs: false\n", 1)]
#[case::on("  disable_error_logs: true\n", 0)]
#[tokio::test]
async fn a_provider_failure_writes_one_failure_row_unless_error_logs_are_off(
    #[case] flag: &str,
    #[case] rows: i64,
    #[values(false, true)] buffered: bool,
) {
    litellm_gateway::install_crypto_provider();
    let postgres = MigratedPostgres::start().await.unwrap();
    let redis = RedisServer::start().await.unwrap();
    let upstream = failing_provider().await;
    let buffer = if buffered {
        format!(
            "  use_redis_transaction_buffer: true\n  coordination_redis:\n    host: 127.0.0.1\n    port: {}\n",
            redis.port()
        )
    } else {
        String::new()
    };
    let config = Config::from_yaml(&format!(
        "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_base: {}\n      api_key: test-key\ngeneral_settings:\n  master_key: gateway-key\n  database_url: {}\n{flag}{buffer}",
        upstream.uri(),
        postgres.url(),
    ))
    .unwrap();
    let state = AppState::build(&config, &Environment::default())
        .await
        .unwrap();
    let app = middleware::global(
        litellm_gateway::router(state.clone(), &config),
        &middleware::Settings::default(),
        Arc::new(Entitlements::Community),
        &middleware::InFlight::new(),
        state.gateway_requests.clone(),
    );

    let status = app.oneshot(messages()).await.unwrap().status();
    state.close().await;

    #[expect(
        clippy::disallowed_methods,
        reason = "Fixture reads are outside the compile-checked query set"
    )]
    let (failed,): (i64,) =
        sqlx::query_as(r#"SELECT COUNT(*) FROM "LiteLLM_SpendLogs" WHERE status = 'failure'"#)
            .fetch_one(postgres.pool())
            .await
            .unwrap();
    let counted = redis
        .cli(&["LLEN", "litellm_request_errors_buffer"])
        .await
        .unwrap();
    assert_eq!(
        (status, failed, counted.trim()),
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            rows,
            if buffered {
                rows.to_string()
            } else {
                "0".to_owned()
            }
            .as_str()
        )
    );
}
