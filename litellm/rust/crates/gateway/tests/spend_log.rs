//! Spend rows persisted for requests served by the gateway.

mod keys;
mod support;

use axum::http::StatusCode;
use litellm_config::{Config, Environment};
use litellm_gateway::AppState;
use litellm_gateway_auth_core::Token;
use rstest::rstest;
use serde_json::json;
use uuid::Uuid;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::body_partial_json};

#[rstest]
#[tokio::test]
async fn a_provider_failure_and_a_success_each_write_one_spend_row_for_the_key() {
    litellm_gateway::install_crypto_provider();
    let key = format!("sk-{}", Uuid::new_v4());
    let held = keys::Held::holding(&key, json!({})).await;
    let pool = sqlx::PgPool::connect(held.url()).await.unwrap();
    let upstream = MockServer::start().await;
    Mock::given(body_partial_json(json!({"max_tokens": 8})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_success", "model": "claude-haiku-5-5", "role": "assistant", "type": "message",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })))
        .expect(1)
        .mount(&upstream).await;
    Mock::given(body_partial_json(json!({"max_tokens": 9})))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "type": "error", "error": {"type": "invalid_request_error", "message": "provider refused"}
        })))
        .expect(1)
        .mount(&upstream)
        .await;
    let config = Config::from_yaml(&format!(
        "model_list:
  - model_name: test
    litellm_params:
      model: anthropic/claude-haiku-5-5
      api_base: {}
      api_key: fixture
general_settings:
  master_key: fixture-admin
  database_url: {}
",
        upstream.uri(),
        held.url()
    ))
    .unwrap();
    let state = AppState::build(&config, &Environment::default())
        .await
        .unwrap();
    let app = litellm_gateway::router(state.clone(), &config);

    let failure = support::send_as(&app, &key, support::messages_body("test", Some(9))).await;
    assert_eq!(failure.status(), StatusCode::BAD_REQUEST);
    let success = support::send_as(&app, &key, support::messages_body("test", Some(8))).await;
    assert_eq!(success.status(), StatusCode::OK);
    litellm_call_scope::wait_until_settled().await;
    state.close().await;

    #[expect(
        clippy::disallowed_methods,
        reason = "Reads the test database after the writer drains"
    )]
    let rows: Vec<String> = sqlx::query_scalar(
        r#"SELECT status FROM "LiteLLM_SpendLogs" WHERE api_key = $1 ORDER BY status"#,
    )
    .bind(Token::new(key).hash().as_str())
    .fetch_all(&pool)
    .await
    .unwrap();

    assert_eq!(rows, ["failure", "success"]);
}
