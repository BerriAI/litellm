//! A `/v1/messages` stream that ends on the provider's error event or a broken connection, after
//! the provider started billing it, charges what it billed by then: on its failure row, or with
//! `general_settings.disable_error_logs` on, without one.

use std::{sync::Arc, time::Duration};

use axum::{
    Router,
    body::{Body, Bytes, to_bytes},
    http::{Request, Response},
    routing::post,
};
use futures_util::{StreamExt, stream};
use litellm_config::{Config, Environment};
use litellm_db_testing::MigratedPostgres;
use litellm_gateway::{AppState, middleware};
use litellm_license::Entitlements;
use litellm_model_catalog::{CostMap, IntegrityLimits};
use litellm_redis_testing::RedisServer;
use rstest::rstest;
use serde_json::json;
use tokio::net::TcpListener;
use tower::ServiceExt;

const INPUT_TOKENS: u32 = 1000;
const INPUT_COST_PER_TOKEN: f64 = 0.5;

#[derive(Clone, Copy)]
enum Ending {
    ErrorEvent,
    BrokenConnection,
}

/// A billable start of an answer, then the error event or, once those frames went out, a broken
/// connection in place of its end.
fn provider(ending: Ending) -> Response<Body> {
    let started = [
        json!({"type": "message_start", "message": {"id": "msg_1", "type": "message",
            "role": "assistant", "model": "claude-haiku-5-5", "content": [], "stop_reason": null,
            "stop_sequence": null, "usage": {"input_tokens": INPUT_TOKENS, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0,
            "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": "The quick brown fox jumps over the lazy dog."}}),
    ];
    let error =
        json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}});
    let events: Vec<&serde_json::Value> = match ending {
        Ending::ErrorEvent => started.iter().chain([&error]).collect(),
        Ending::BrokenConnection => started.iter().collect(),
    };
    let frames = events.into_iter().map(|event| {
        Ok::<_, std::io::Error>(Bytes::from(format!(
            "event: {}\ndata: {event}\n\n",
            event["type"].as_str().unwrap()
        )))
    });
    let cut = match ending {
        Ending::ErrorEvent => None,
        Ending::BrokenConnection => Some(Err(std::io::Error::other("connection reset"))),
    };
    let after_the_frames_went_out = stream::once(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        cut
    })
    .filter_map(std::future::ready);
    Response::builder()
        .header("content-type", "text/event-stream")
        .body(Body::from_stream(
            stream::iter(frames.collect::<Vec<_>>()).chain(after_the_frames_went_out),
        ))
        .unwrap()
}

async fn spends(postgres: &MigratedPostgres, query: &'static str) -> Vec<f64> {
    #[expect(
        clippy::disallowed_methods,
        reason = "Fixture reads are outside the compile-checked query set"
    )]
    let rows: Vec<(f64,)> = sqlx::query_as(query)
        .fetch_all(postgres.pool())
        .await
        .unwrap();
    rows.into_iter().map(|(spend,)| spend).collect()
}

#[rstest]
#[case::on_the_providers_error_event(Ending::ErrorEvent)]
#[case::on_a_broken_connection(Ending::BrokenConnection)]
#[tokio::test]
async fn a_stream_that_breaks_after_billing_charges_its_input_and_output_with_or_without_its_row(
    #[case] ending: Ending,
    #[values(false, true)] error_logs_off: bool,
) {
    litellm_gateway::install_crypto_provider();
    let postgres = MigratedPostgres::start().await.unwrap();
    let redis = RedisServer::start().await.unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_base = format!("http://{}", listener.local_addr().unwrap());
    let upstream = tokio::spawn(async move {
        axum::serve(
            listener,
            Router::new().route(
                "/v1/messages",
                post(move || async move { provider(ending) }),
            ),
        )
        .await
        .unwrap();
    });
    let config = Config::from_yaml(&format!(
        "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_base: {api_base}\n      api_key: test-key\ngeneral_settings:\n  master_key: gateway-key\n  database_url: {}\n  disable_error_logs: {error_logs_off}\n  use_redis_transaction_buffer: true\n  coordination_redis:\n    host: 127.0.0.1\n    port: {}\n",
        postgres.url(),
        redis.port(),
    ))
    .unwrap();
    let state = AppState::build(&config, &Environment::default())
        .await
        .unwrap();
    state.inference.install(
        CostMap::read(
            format!(
                r#"{{"claude-haiku-5-5":{{"litellm_provider":"anthropic","input_cost_per_token":{INPUT_COST_PER_TOKEN},"output_cost_per_token":0.25}}}}"#
            )
            .as_bytes(),
            None,
            IntegrityLimits::UNCHECKED,
        )
        .unwrap(),
    );
    let app = middleware::global(
        litellm_gateway::router(state.clone(), &config),
        &middleware::Settings::default(),
        Arc::new(Entitlements::Community),
        &middleware::InFlight::new(),
        state.gateway_requests.clone(),
    );
    let request = Request::post("/v1/messages")
        .header("authorization", "Bearer gateway-key")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "claude", "max_tokens": 64, "stream": true,
                "messages": [{"role": "user", "content": "hi"}]})
            .to_string(),
        ))
        .unwrap();

    let response = app.oneshot(request).await.unwrap();
    let _ = to_bytes(response.into_body(), usize::MAX).await;
    state.close().await;
    upstream.abort();

    let rows = spends(
        &postgres,
        r#"SELECT spend FROM "LiteLLM_SpendLogs" WHERE status = 'failure'"#,
    )
    .await;
    let [charged]: [f64; 1] = spends(
        &postgres,
        r#"SELECT (accounting_payload->>'spend')::float8 FROM "LiteLLM_SpendLogDelivery""#,
    )
    .await
    .try_into()
    .unwrap();
    assert!(
        charged > f64::from(INPUT_TOKENS) * INPUT_COST_PER_TOKEN,
        "the charge bills the input and the output streamed before the break, got {charged}"
    );
    assert_eq!(
        rows,
        if error_logs_off {
            vec![]
        } else {
            vec![charged]
        }
    );
}
