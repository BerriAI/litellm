//! The Prometheus logger through the Rust app: a served call and a failed one are recorded off
//! the logging payload, `/metrics` writes them for a proxy admin, a reload keeps them, and
//! `prometheus_emit_stream_label` labels the proxy's request count with the call's stream.

mod keys;

use std::{io::Read, net::SocketAddr, sync::Arc, time::Duration};

use axum::{
    body::Body,
    extract::ConnectInfo,
    http::{Request, StatusCode},
    response::{IntoResponse, Response},
};
use flate2::read::GzDecoder;
use litellm_config::{Config, Environment};
use litellm_gateway::{Admit, AppState, Refused, StoredConfig, host::auth::AuthStore};
use litellm_gateway_auth_core::Token;
use litellm_redis_store::auth_cache::AuthObject;
use rstest::rstest;
use serde_json::json;
use tower::ServiceExt;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_partial_json, method},
};

const MASTER_KEY: &str = "gateway-key";

fn config(upstream: &MockServer) -> Config {
    configured(upstream, "[prometheus]", "")
}

/// The config of one deployment at `upstream`, with `callbacks` and more `general_settings`.
fn configured(upstream: &MockServer, callbacks: &str, general: &str) -> Config {
    Config::from_yaml(&format!(
        "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-unlisted-9\n      api_base: {}\n      api_key: test-key\n    model_info:\n      id: claude-1\nrouter_settings:\n  num_retries: 0\nlitellm_settings:\n  callbacks: {callbacks}\ngeneral_settings:\n  master_key: {MASTER_KEY}\n{general}",
        upstream.uri()
    ))
    .unwrap()
}

/// What the gateway answers standalone, as `main` serves it there: `admit` first, and a 501 for
/// what it refuses, since nothing else can serve it.
async fn standalone(config: &Config, request: Request<Body>) -> Response {
    let state = state(config).await;
    let admit = Arc::new(Admit::new(
        config,
        &state,
        StoredConfig::Unused,
        litellm_gateway::Companion::Alone,
    ));
    match admit.admit(request).await {
        Ok(admitted) => litellm_gateway::router(state, config)
            .oneshot(admitted)
            .await
            .unwrap(),
        Err(_) => StatusCode::NOT_IMPLEMENTED.into_response(),
    }
}

fn from_peer(mut request: Request<Body>, peer: &str) -> Request<Body> {
    let peer: SocketAddr = format!("{peer}:50000").parse().unwrap();
    request.extensions_mut().insert(ConnectInfo(peer));
    request
}

fn messages_request() -> Request<Body> {
    Request::post("/v1/messages")
        .header("authorization", format!("Bearer {MASTER_KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "claude", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
        ))
        .unwrap()
}

/// A provider that answers every call.
async fn upstream_server() -> MockServer {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-unlisted-9",
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 5}
        })))
        .mount(&upstream)
        .await;
    upstream
}

async fn state(config: &Config) -> AppState {
    AppState::build(config, &Environment::default())
        .await
        .unwrap()
}

async fn app(config: &Config) -> axum::Router {
    litellm_gateway::router(state(config).await, config)
}

async fn call(app: &axum::Router) -> u16 {
    let response = app.clone().oneshot(messages_request()).await.unwrap();
    let status = response.status().as_u16();
    let _ = axum::body::to_bytes(response.into_body(), 1 << 20).await;
    status
}

async fn scrape(app: &axum::Router, request: Request<Body>) -> (u16, Option<String>, Vec<u8>) {
    let response: Response = app.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let encoding = response
        .headers()
        .get("content-encoding")
        .map(|value| value.to_str().unwrap().to_owned());
    let body = axum::body::to_bytes(response.into_body(), 1 << 24)
        .await
        .unwrap();
    (status, encoding, body.to_vec())
}

fn scraped(path: &str) -> Request<Body> {
    Request::get(path)
        .header("authorization", format!("Bearer {MASTER_KEY}"))
        .body(Body::empty())
        .unwrap()
}

fn samples<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    text.lines()
        .filter(|line| line.starts_with(&format!("{name}{{")))
        .collect()
}

/// The scrape once the success log, which runs after the answer goes out, recorded `name`.
async fn once_logged(app: &axum::Router, name: &str) -> String {
    for _ in 0..100 {
        let (status, _, body) = scrape(app, scraped("/metrics/")).await;
        assert_eq!(status, 200);
        let text = String::from_utf8(body).unwrap();
        if !samples(&text, name).is_empty() {
            return text;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{name} was never recorded");
}

fn value(line: &str) -> &str {
    line.rsplit(' ').next().unwrap()
}

#[rstest]
#[tokio::test]
async fn a_served_call_is_counted_by_the_deployment_that_served_it() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-unlisted-9",
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 5}
        })))
        .mount(&upstream)
        .await;
    let app = app(&config(&upstream)).await;

    assert_eq!(call(&app).await, 200);
    let text = once_logged(&app, "litellm_proxy_total_requests_metric_total").await;

    let requests = samples(&text, "litellm_proxy_total_requests_metric_total");
    assert_eq!(requests.len(), 1, "{text}");
    assert!(
        requests[0].contains("hashed_api_key=\"litellm_proxy_master_key\""),
        "{text}"
    );
    assert!(requests[0].contains("model_id=\"claude-1\""), "{text}");
    assert_eq!(
        samples(&text, "litellm_requests_metric_total")
            .iter()
            .filter(|line| line.contains("model=\"claude-unlisted-9\""))
            .count(),
        1,
        "{text}"
    );
    assert_eq!(value(requests[0]), "1.0");
    let input = samples(&text, "litellm_input_tokens_metric_total");
    assert_eq!(
        input.iter().map(|line| value(line)).collect::<Vec<_>>(),
        ["3.0"],
        "{text}"
    );
    let output = samples(&text, "litellm_output_tokens_metric_total");
    assert_eq!(
        output.iter().map(|line| value(line)).collect::<Vec<_>>(),
        ["5.0"],
        "{text}"
    );
    let deployment = samples(&text, "litellm_deployment_success_responses_total");
    assert_eq!(deployment.len(), 1, "{text}");
    assert!(
        deployment[0].contains(&format!("api_base=\"{}/v1/messages\"", upstream.uri())),
        "{text}"
    );
    assert_eq!(
        samples(&text, "litellm_llm_api_latency_metric_count").len(),
        1,
        "{text}"
    );
    let misses = samples(&text, "litellm_cache_misses_metric_total");
    assert_eq!(
        misses.iter().map(|line| value(line)).collect::<Vec<_>>(),
        ["1.0"],
        "{text}"
    );
    assert!(
        samples(&text, "litellm_cache_hits_metric_total").is_empty(),
        "{text}"
    );
}

#[rstest]
#[tokio::test]
async fn a_served_call_is_labelled_as_the_logging_payload_logs_it() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-unlisted-9",
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 5}
        })))
        .mount(&upstream)
        .await;
    let app = app(&config(&upstream)).await;

    assert_eq!(call(&app).await, 200);
    let text = once_logged(&app, "litellm_deployment_success_responses_total").await;

    let deployment = samples(&text, "litellm_deployment_success_responses_total");
    for label in [
        "litellm_model_name=\"claude-unlisted-9\"".to_owned(),
        format!("api_base=\"{}/v1/messages\"", upstream.uri()),
        "model_id=\"claude-1\"".to_owned(),
    ] {
        assert!(deployment[0].contains(&label), "{label} in {text}");
    }
}

#[rstest]
#[tokio::test]
async fn a_reload_keeps_what_was_recorded() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-unlisted-9",
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 5}
        })))
        .mount(&upstream)
        .await;
    let config = config(&upstream);
    let first = state(&config).await;
    let app = litellm_gateway::router(first.clone(), &config);
    assert_eq!(call(&app).await, 200);
    once_logged(&app, "litellm_proxy_total_requests_metric_total").await;

    let reloaded = litellm_gateway::router(first.next(&config).await.unwrap(), &config);
    assert_eq!(call(&reloaded).await, 200);
    for _ in 0..100 {
        let (_, _, body) = scrape(&reloaded, scraped("/metrics/")).await;
        let text = String::from_utf8(body).unwrap();
        if samples(&text, "litellm_proxy_total_requests_metric_total")
            .first()
            .is_some_and(|line| value(line) == "2.0")
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the reload lost the first call");
}

#[rstest]
#[tokio::test]
async fn a_failed_call_is_counted_as_a_failed_llm_call() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "type": "error", "error": {"type": "invalid_request_error", "message": "bad"}
        })))
        .mount(&upstream)
        .await;
    let app = app(&config(&upstream)).await;

    assert_eq!(call(&app).await, 400);
    let (_, _, body) = scrape(&app, scraped("/metrics/")).await;
    let text = String::from_utf8(body).unwrap();

    let failed = samples(&text, "litellm_llm_api_failed_requests_metric_total");
    assert_eq!(
        failed.iter().map(|line| value(line)).collect::<Vec<_>>(),
        ["1.0"],
        "{text}"
    );
    assert!(
        samples(&text, "litellm_requests_metric_total").is_empty(),
        "{text}"
    );
    let deployment = samples(&text, "litellm_deployment_failure_responses_total");
    assert_eq!(deployment.len(), 1, "{text}");
    for label in [
        "exception_class=\"Anthropic.BadRequestError\"",
        "exception_status=\"400\"",
        "model_id=\"claude-1\"",
        "requested_model=\"claude\"",
    ] {
        assert!(deployment[0].contains(label), "{label} in {text}");
    }
    assert_eq!(
        samples(&text, "litellm_deployment_total_requests_total").len(),
        1,
        "{text}"
    );
    assert!(
        samples(&text, "litellm_deployment_state")[0].ends_with(" 1.0"),
        "{text}"
    );
    let proxy = samples(&text, "litellm_proxy_failed_requests_metric_total");
    assert_eq!(proxy.len(), 1, "{text}");
    for label in [
        "exception_status=\"400\"",
        "route=\"/v1/messages\"",
        "requested_model=\"claude\"",
    ] {
        assert!(proxy[0].contains(label), "{label} in {text}");
    }
    let total = samples(&text, "litellm_proxy_total_requests_metric_total");
    assert!(total[0].contains("status_code=\"400\""), "{text}");
}

#[rstest]
#[tokio::test]
async fn a_call_for_a_model_the_router_does_not_know_is_counted_as_other() {
    let upstream = MockServer::start().await;
    let app = app(&config(&upstream)).await;
    let request = Request::post("/v1/messages")
        .header("authorization", format!("Bearer {MASTER_KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "no-such-model", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
        ))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status().as_u16(), 400);

    let (_, _, body) = scrape(&app, scraped("/metrics/")).await;
    let text = String::from_utf8(body).unwrap();
    let proxy = samples(&text, "litellm_proxy_failed_requests_metric_total");
    assert_eq!(proxy.len(), 1, "{text}");
    assert!(proxy[0].contains("requested_model=\"other\""), "{text}");
}

#[rstest]
#[case::no_key(None)]
#[case::a_wrong_key(Some("Bearer not-the-key"))]
#[tokio::test]
async fn a_scrape_the_auth_refuses_is_answered_401_as_the_proxy_answers_it(
    #[case] authorization: Option<&str>,
) {
    let upstream = MockServer::start().await;
    let app = app(&config(&upstream)).await;
    let request = authorization
        .into_iter()
        .fold(Request::get("/metrics/"), |request, value| {
            request.header("authorization", value)
        })
        .body(Body::empty())
        .unwrap();

    let (status, _, body) = scrape(&app, request).await;
    let message: String = serde_json::from_slice(&body).unwrap();

    assert_eq!(status, 401);
    assert!(
        message.starts_with("Unauthorized access to metrics endpoint: "),
        "{message}"
    );
    assert!(message.ends_with(
        "To allow unauthenticated access, set `litellm_settings.require_auth_for_metrics_endpoint: false` in your proxy_config.yaml."
    ));
}

#[rstest]
#[case::off("false", 200)]
#[case::on("true", 401)]
#[case::off_as_text("\"false\"", 401)]
#[tokio::test]
async fn a_scrape_needs_no_key_only_when_the_config_turns_the_auth_off(
    #[case] require_auth: &str,
    #[case] expected: u16,
) {
    let upstream = MockServer::start().await;
    let yaml = format!(
        "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-unlisted-9\n      api_base: {}\n      api_key: test-key\nlitellm_settings:\n  callbacks: [prometheus]\n  require_auth_for_metrics_endpoint: {require_auth}\ngeneral_settings:\n  master_key: {MASTER_KEY}\n",
        upstream.uri()
    );
    let app = app(&Config::from_yaml(&yaml).unwrap()).await;

    let (status, _, _) = scrape(&app, Request::get("/metrics/").body(Body::empty()).unwrap()).await;

    assert_eq!(status, expected);
}

#[rstest]
#[tokio::test]
async fn a_scrape_is_restricted_by_name_and_gzipped_when_the_client_accepts_it() {
    let upstream = MockServer::start().await;
    let app = app(&config(&upstream)).await;
    let request = Request::get("/metrics/?name[]=litellm_total_users")
        .header("authorization", format!("Bearer {MASTER_KEY}"))
        .header("accept-encoding", "deflate, gzip;q=0.5")
        .body(Body::empty())
        .unwrap();

    let (status, encoding, body) = scrape(&app, request).await;
    let mut text = String::new();
    GzDecoder::new(body.as_slice())
        .read_to_string(&mut text)
        .unwrap();

    assert_eq!((status, encoding.as_deref()), (200, Some("gzip")));
    assert_eq!(
        text,
        "# HELP litellm_total_users Total number of users in LiteLLM\n# TYPE litellm_total_users gauge\nlitellm_total_users 0.0\n"
    );
}

#[rstest]
#[tokio::test]
async fn a_scrape_without_the_slash_is_redirected_to_the_mount() {
    let upstream = MockServer::start().await;
    let app = app(&config(&upstream)).await;
    let request = Request::get("/metrics?name[]=x")
        .header("authorization", format!("Bearer {MASTER_KEY}"))
        .header("host", "gateway:4000")
        .body(Body::empty())
        .unwrap();

    let response = app.oneshot(request).await.unwrap();

    assert_eq!(
        (
            response.status().as_u16(),
            response
                .headers()
                .get("location")
                .unwrap()
                .to_str()
                .unwrap()
        ),
        (307, "metrics/?name[]=x")
    );
}

/// The state `main` builds in front of the Python proxy at `python`.
async fn in_front_of_python(config: &Config, python: &str) -> AppState {
    let python = python.to_owned();
    let lookup = move |name: &str| (name == "LITELLM_FORWARD_UPSTREAM").then(|| python.clone());
    let resources = litellm_gateway::Resources::over(config, Arc::new(lookup)).unwrap();
    AppState::over(config, &Environment::default(), &resources)
        .await
        .unwrap()
}

#[rstest]
#[tokio::test]
async fn in_front_of_python_a_call_is_recorded_and_the_scrape_is_left_to_python() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-unlisted-9",
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 5}
        })))
        .mount(&upstream)
        .await;
    let config = config(&upstream);
    let state = in_front_of_python(&config, "http://127.0.0.1:1").await;
    let app = litellm_gateway::router(state.clone(), &config);

    let admit = Arc::new(Admit::new(
        &config,
        &state,
        StoredConfig::Unused,
        litellm_gateway::Companion::Python,
    ));

    assert_eq!(call(&app).await, 200);
    let left = admit
        .admit(scraped("/metrics/"))
        .await
        .err()
        .map(|(_, reason)| reason.why);
    let (status, _, _) = scrape(&app, scraped("/metrics/")).await;

    assert_eq!((left, status), (Some(Refused::Route), 200));
    for _ in 0..100 {
        let text = state.metrics.scrape(Vec::new());
        if samples(&text, "litellm_proxy_total_requests_metric_total")
            .first()
            .is_some_and(|line| value(line) == "1.0")
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the call was never recorded");
}

#[rstest]
#[tokio::test]
async fn supervised_messages_aggregate_without_excluded_labels_or_families() {
    let upstream = answering_streams().await;
    let config = configured(
        &upstream,
        "[prometheus]\n  prometheus_emit_stream_label: true\n  prometheus_exclude_labels: [stream, hashed_api_key, api_provider]\n  prometheus_exclude_metrics: [litellm_input_tokens_metric]\n  prometheus_initialize_budget_metrics: false",
        "",
    );
    let state = in_front_of_python(&config, "http://127.0.0.1:1").await;
    let admit = Arc::new(Admit::new(
        &config,
        &state,
        StoredConfig::Unused,
        litellm_gateway::Companion::Python,
    ));
    let app = litellm_gateway::router(state.clone(), &config);
    let initial = state.metrics.scrape(Vec::new());
    assert!(!initial.contains("litellm_input_tokens_metric"));
    assert!(initial.contains("litellm_provider_remaining_budget_metric 0.0\n"));
    assert!(samples(&initial, "litellm_remaining_team_budget_metric").is_empty());

    let first = admit.clone().admit(sent("claude", None)).await.unwrap();
    assert_eq!(answered(&app, first).await, 200);
    let second = admit.admit(sent("claude", Some(true))).await.unwrap();
    assert_eq!(answered(&app, second).await, 200);
    state.close().await;
    let text = state.metrics.scrape(Vec::new());

    let requests = samples(&text, "litellm_proxy_total_requests_metric_total");
    assert_eq!(requests.len(), 1);
    assert_eq!(value(requests[0]), "2.0");
    assert!(requests[0].contains("model_id=\"claude-1\""));
    assert!(!text.contains("litellm_input_tokens_metric"));
    assert!(!text.contains("hashed_api_key=\""));
    assert!(!text.contains("api_provider=\""));
    assert!(!text.contains("stream=\""));
    assert_eq!(
        samples(&text, "litellm_llm_api_latency_metric_count")
            .iter()
            .map(|line| value(line))
            .collect::<Vec<_>>(),
        ["2.0"]
    );
}

#[rstest]
#[tokio::test]
async fn reloading_different_exclusions_leaves_messages_to_python() {
    let upstream = MockServer::start().await;
    let first = in_front_of_python(&config(&upstream), "http://127.0.0.1:1").await;
    let changed = configured(
        &upstream,
        "[prometheus]\n  prometheus_exclude_labels: [team]",
        "",
    );
    let next = first.next(&changed).await.unwrap();
    let admit = Arc::new(Admit::new(
        &changed,
        &next,
        StoredConfig::Unused,
        litellm_gateway::Companion::Python,
    ));

    let (_, reason) = admit.admit(messages_request()).await.unwrap_err();
    assert_eq!(reason.why, Refused::Settings);
    assert_eq!(&*reason.over, "litellm_settings.prometheus_exclude_labels");
}

#[rstest]
#[case::unknown_metric(
    "prometheus_exclude_metrics: [litellm_total_users]",
    "prometheus_exclude_metrics"
)]
#[case::unknown_label("prometheus_exclude_labels: [unknown]", "prometheus_exclude_labels")]
#[case::malformed_list("prometheus_exclude_labels: team", "prometheus_exclude_labels")]
#[case::initialize(
    "prometheus_initialize_budget_metrics: true",
    "prometheus_initialize_budget_metrics"
)]
#[case::quoted_flag(
    "prometheus_initialize_budget_metrics: 'false'",
    "prometheus_initialize_budget_metrics"
)]
#[case::service_callback("service_callback: [prometheus_system]", "service_callback")]
#[tokio::test]
async fn unsupported_prometheus_settings_leave_messages_to_python(
    #[case] setting: &str,
    #[case] key: &str,
) {
    let upstream = MockServer::start().await;
    let config = configured(&upstream, &format!("[prometheus]\n  {setting}"), "");
    let state = in_front_of_python(&config, "http://127.0.0.1:1").await;
    let admit = Arc::new(Admit::new(
        &config,
        &state,
        StoredConfig::Unused,
        litellm_gateway::Companion::Python,
    ));
    let (_, reason) = admit.admit(messages_request()).await.unwrap_err();
    assert_eq!(reason.why, Refused::Settings);
    assert_eq!(&*reason.over, format!("litellm_settings.{key}"));
}

#[rstest]
#[tokio::test]
async fn no_metrics_are_served_when_the_config_does_not_list_the_logger() {
    let upstream = MockServer::start().await;
    let config = Config::from_yaml(&format!(
        "model_list: []\ngeneral_settings:\n  master_key: {MASTER_KEY}\n"
    ))
    .unwrap();
    let _ = upstream;
    let app = app(&config).await;

    let (status, _, _) = scrape(&app, scraped("/metrics/")).await;

    assert_eq!(status, 404);
}

#[rstest]
#[tokio::test]
async fn a_call_served_by_a_fallback_is_counted_for_the_group_it_asked_for() {
    let failing = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({
            "type": "error", "error": {"type": "api_error", "message": "down"}
        })))
        .mount(&failing)
        .await;
    let backup = upstream_server().await;
    let config = Config::from_yaml(&format!(
        "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-unlisted-9\n      api_base: {}\n      api_key: test-key\n    model_info:\n      id: claude-1\n  - model_name: backup\n    litellm_params:\n      model: anthropic/claude-unlisted-8\n      api_base: {}\n      api_key: test-key\n    model_info:\n      id: backup-1\nrouter_settings:\n  num_retries: 0\n  fallbacks: [{{claude: [backup]}}]\nlitellm_settings:\n  callbacks: [prometheus]\ngeneral_settings:\n  master_key: {MASTER_KEY}\n",
        failing.uri(),
        backup.uri()
    ))
    .unwrap();
    let app = app(&config).await;

    assert_eq!(call(&app).await, 200);
    let text = once_logged(&app, "litellm_proxy_total_requests_metric_total").await;

    let requests = samples(&text, "litellm_proxy_total_requests_metric_total");
    assert_eq!(requests.len(), 1, "{text}");
    for label in ["requested_model=\"claude\"", "model_id=\"backup-1\""] {
        assert!(requests[0].contains(label), "{label} in {text}");
    }
}

const ALLOWED_PEER: &str = "  allowed_ips: [10.0.0.1]\n";
const ALLOWED_ROUTE: &str = "  allowed_routes: [/metrics/]\n";
const OTHER_ROUTE: &str = "  allowed_routes: [/v1/messages]\n";

#[rstest]
#[case::a_listed_peer(ALLOWED_PEER, "10.0.0.1", Ok(()))]
#[case::an_unlisted_peer(
    ALLOWED_PEER,
    "10.0.0.9",
    Err("Access forbidden: IP address 10.0.0.9 not allowed.")
)]
#[case::a_listed_route(ALLOWED_ROUTE, "10.0.0.9", Ok(()))]
#[case::an_unlisted_route(
    OTHER_ROUTE,
    "10.0.0.9",
    Err("Access forbidden: Route /metrics/ not allowed")
)]
#[tokio::test]
async fn a_scrape_the_allowlists_leave_out_is_refused_before_its_key_is_read(
    #[case] general: &str,
    #[case] peer: &str,
    #[case] expected: Result<(), &str>,
) {
    let upstream = MockServer::start().await;
    let config = configured(&upstream, "[prometheus]", general);

    let response = standalone(&config, from_peer(scraped("/metrics/"), peer)).await;
    let status = response.status().as_u16();
    let body = axum::body::to_bytes(response.into_body(), 1 << 24)
        .await
        .unwrap();

    match expected {
        Ok(()) => assert_eq!(status, 200),
        Err(why) => assert_eq!(
            (status, serde_json::from_slice::<String>(&body).unwrap()),
            (
                401,
                format!(
                    "Unauthorized access to metrics endpoint: {why} To allow unauthenticated access, set `litellm_settings.require_auth_for_metrics_endpoint: false` in your proxy_config.yaml."
                )
            )
        ),
    }
}

#[rstest]
#[case::an_unlisted_peer(ALLOWED_PEER)]
#[case::an_unlisted_route(OTHER_ROUTE)]
#[tokio::test]
async fn a_scrape_the_config_opens_is_checked_against_no_allowlist(#[case] general: &str) {
    let config = Config::from_yaml(&format!(
        "model_list: []\nlitellm_settings:\n  callbacks: [prometheus]\n  require_auth_for_metrics_endpoint: false\ngeneral_settings:\n  master_key: {MASTER_KEY}\n{general}"
    ))
    .unwrap();

    let request = from_peer(
        Request::get("/metrics/").body(Body::empty()).unwrap(),
        "10.0.0.9",
    );
    let response = standalone(&config, request).await;

    assert_eq!(response.status().as_u16(), 200);
}

#[rstest]
#[case::with_the_logger("[prometheus]")]
#[case::without_it("[]")]
#[tokio::test]
async fn standalone_a_call_forwarded_for_a_client_is_answered_alike_with_the_logger(
    #[case] callbacks: &str,
) {
    let upstream = upstream_server().await;
    let config = configured(&upstream, callbacks, "");
    let mut request = from_peer(messages_request(), "10.0.0.1");
    request
        .headers_mut()
        .insert("x-forwarded-for", "203.0.113.7".parse().unwrap());

    let response = standalone(&config, request).await;

    assert_eq!(response.status().as_u16(), 200);
}

const LIMITED_KEY: &str = "sk-limited";

/// The gateway's state with [`LIMITED_KEY`] in its auth cache, limited to 10 requests and 1000
/// tokens a minute and, on the `claude` group, 5 requests and 500 tokens, over a database every
/// read of which fails, so the key is served from the cache alone.
async fn holding_a_limited_key(config: &Config) -> AppState {
    let cache = keys::memory_cache();
    let hash = Token::new(LIMITED_KEY).hash().to_string();
    let entry = json!({
        "token": hash,
        "rpm_limit": 10,
        "tpm_limit": 1000,
        "metadata": {"model_rpm_limit": {"claude": 5}, "model_tpm_limit": {"claude": 500}},
    });
    cache
        .set_local(
            &AuthObject::Key(hash),
            litellm_python_compat::json::loads(&entry.to_string()).unwrap(),
            None,
        )
        .unwrap();
    AppState {
        auth_store: Some(Arc::new(AuthStore::new(cache, keys::unreachable()))),
        ..state(config).await
    }
}

/// The response header `name` as the number it reads.
fn header_number(response: &Response, name: &str) -> f64 {
    response
        .headers()
        .get(name)
        .unwrap_or_else(|| panic!("{name} in {:?}", response.headers()))
        .to_str()
        .unwrap()
        .parse()
        .unwrap()
}

/// The value of the one sample of `name` whose labels hold every one of `labels`.
fn gauge(text: &str, name: &str, labels: &[&str]) -> Option<f64> {
    let found: Vec<&str> = samples(text, name)
        .into_iter()
        .filter(|line| labels.iter().all(|label| line.contains(label)))
        .collect();
    assert!(found.len() <= 1, "{name} {labels:?} in {text}");
    found.first().map(|line| value(line).parse().unwrap())
}

/// The limiter's counts reach the logger through the logging payload's `additional_headers`, as
/// Python's limiter mirrors them there, so a limited key's call sets its remaining and allowed
/// gauges to what the limiter answered rather than leaving them unset or at the maximum.
#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn a_limited_keys_call_sets_the_rate_limit_gauges_to_the_limiters_counts() {
    let upstream = upstream_server().await;
    let config = configured(
        &upstream,
        "[prometheus]",
        "environment_variables:\n  LITELLM_LICENSE: any\n",
    );
    let app = litellm_gateway::router(holding_a_limited_key(&config).await, &config);

    let response = app
        .clone()
        .oneshot(
            Request::post("/v1/messages")
                .header("authorization", format!("Bearer {LIMITED_KEY}"))
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"model": "claude", "max_tokens": 8,
                        "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let remaining_requests =
        header_number(&response, "x-ratelimit-model_per_key-remaining-requests");
    let remaining_tokens = header_number(&response, "x-ratelimit-model_per_key-remaining-tokens");
    let key_remaining_requests = header_number(&response, "x-ratelimit-api_key-remaining-requests");
    let key_remaining_tokens = header_number(&response, "x-ratelimit-api_key-remaining-tokens");
    let _ = axum::body::to_bytes(response.into_body(), 1 << 20).await;
    let text = once_logged(&app, "litellm_api_key_rate_limit_allowed_metric").await;

    let hashed = format!(
        "hashed_api_key=\"{}\"",
        Token::new(LIMITED_KEY).hash().as_str()
    );
    let model = "model=\"claude\"";
    let requests = "rate_limit_type=\"requests\"";
    let tokens = "rate_limit_type=\"tokens\"";
    assert_eq!(
        (
            remaining_requests,
            gauge(
                &text,
                "litellm_remaining_api_key_requests_for_model",
                &[&hashed, model]
            ),
            gauge(
                &text,
                "litellm_remaining_api_key_tokens_for_model",
                &[&hashed, model]
            ),
        ),
        (4.0, Some(remaining_requests), Some(remaining_tokens)),
        "{text}"
    );
    assert_eq!(
        (
            gauge(
                &text,
                "litellm_api_key_rate_limit_allowed_metric",
                &[&hashed, requests]
            ),
            gauge(
                &text,
                "litellm_api_key_rate_limit_used_metric",
                &[&hashed, requests]
            ),
            gauge(
                &text,
                "litellm_api_key_rate_limit_allowed_metric",
                &[&hashed, tokens]
            ),
            gauge(
                &text,
                "litellm_api_key_rate_limit_used_metric",
                &[&hashed, tokens]
            ),
        ),
        (
            Some(10.0),
            Some(10.0 - key_remaining_requests),
            Some(1000.0),
            Some(1000.0 - key_remaining_tokens),
        ),
        "{text}"
    );
}

const STREAMED: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-unlisted-9\",\"content\":[],\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
);

/// A provider that answers a streamed call with its events and any other with one message.
async fn answering_streams() -> MockServer {
    let upstream = upstream_server().await;
    Mock::given(method("POST"))
        .and(body_partial_json(json!({"stream": true})))
        .respond_with(ResponseTemplate::new(200).set_body_raw(STREAMED, "text/event-stream"))
        .with_priority(1)
        .mount(&upstream)
        .await;
    upstream
}

/// The Prometheus logger's config with `prometheus_emit_stream_label` written as `emit`.
fn stream_labelled(upstream: &MockServer, emit: &str) -> Config {
    configured(
        upstream,
        &format!("[prometheus]\n  prometheus_emit_stream_label: {emit}"),
        "",
    )
}

fn sent(model: &str, stream: Option<bool>) -> Request<Body> {
    let body = stream.into_iter().fold(
        json!({"model": model, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
        |mut body, stream| {
            body["stream"] = json!(stream);
            body
        },
    );
    Request::post("/v1/messages")
        .header("authorization", format!("Bearer {MASTER_KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn answered(app: &axum::Router, request: Request<Body>) -> u16 {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let _ = axum::body::to_bytes(response.into_body(), 1 << 20).await;
    status
}

#[rstest]
#[case::streamed(Some(true), "stream=\"True\"")]
#[case::not_streamed(None, "stream=\"None\"")]
#[case::stream_sent_false(Some(false), "stream=\"None\"")]
#[tokio::test]
async fn a_served_call_is_counted_by_its_stream_when_the_config_asks_for_the_label(
    #[case] stream: Option<bool>,
    #[case] expected: &str,
) {
    let upstream = answering_streams().await;
    let app = app(&stream_labelled(&upstream, "true")).await;

    assert_eq!(answered(&app, sent("claude", stream)).await, 200);
    let text = once_logged(&app, "litellm_proxy_total_requests_metric_total").await;

    let total = samples(&text, "litellm_proxy_total_requests_metric_total");
    assert_eq!(total.len(), 1, "{text}");
    assert!(total[0].contains(expected), "{expected} in {text}");
    assert!(
        samples(&text, "litellm_requests_metric_total")
            .iter()
            .all(|line| !line.contains("stream=")),
        "{text}"
    );
}

#[rstest]
#[case::off("false")]
#[case::off_as_text("\"false\"")]
#[case::a_word_that_is_no_flag("maybe")]
#[tokio::test]
async fn a_served_call_is_not_counted_by_its_stream_when_the_label_is_off(#[case] emit: &str) {
    let upstream = answering_streams().await;
    let app = app(&stream_labelled(&upstream, emit)).await;

    assert_eq!(answered(&app, sent("claude", Some(true))).await, 200);
    let text = once_logged(&app, "litellm_proxy_total_requests_metric_total").await;

    let total = samples(&text, "litellm_proxy_total_requests_metric_total");
    assert!(!total[0].contains("stream="), "{text}");
}

#[rstest]
#[tokio::test]
async fn a_served_call_is_not_counted_by_its_stream_when_the_config_leaves_the_label_out() {
    let upstream = answering_streams().await;
    let app = app(&config(&upstream)).await;

    assert_eq!(answered(&app, sent("claude", Some(true))).await, 200);
    let text = once_logged(&app, "litellm_proxy_total_requests_metric_total").await;

    let total = samples(&text, "litellm_proxy_total_requests_metric_total");
    assert!(!total[0].contains("stream="), "{text}");
}

#[rstest]
#[case::streamed(Some(true), "stream=\"True\"")]
#[case::sent_false(Some(false), "stream=\"False\"")]
#[case::not_sent(None, "stream=\"None\"")]
#[tokio::test]
async fn a_refused_call_is_counted_by_the_stream_it_sent_when_the_config_asks_for_the_label(
    #[case] stream: Option<bool>,
    #[case] expected: &str,
) {
    let upstream = MockServer::start().await;
    let app = app(&stream_labelled(&upstream, "true")).await;

    assert_eq!(answered(&app, sent("no-such-model", stream)).await, 400);
    let (_, _, body) = scrape(&app, scraped("/metrics/")).await;
    let text = String::from_utf8(body).unwrap();

    let total = samples(&text, "litellm_proxy_total_requests_metric_total");
    assert_eq!(total.len(), 1, "{text}");
    assert!(total[0].contains(expected), "{expected} in {text}");
    let failed = samples(&text, "litellm_proxy_failed_requests_metric_total");
    assert!(!failed[0].contains("stream="), "{text}");
}

#[rstest]
#[case::streamed(Some(true), "stream=\"True\"")]
#[case::sent_false(Some(false), "stream=\"False\"")]
#[case::not_sent(None, "stream=\"None\"")]
#[tokio::test]
async fn a_call_its_provider_fails_is_counted_by_the_stream_it_sent_when_the_config_asks_for_the_label(
    #[case] stream: Option<bool>,
    #[case] expected: &str,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({
            "type": "error", "error": {"type": "api_error", "message": "down"}
        })))
        .mount(&upstream)
        .await;
    let app = app(&stream_labelled(&upstream, "true")).await;

    assert_eq!(answered(&app, sent("claude", stream)).await, 500);
    let text = once_logged(&app, "litellm_proxy_total_requests_metric_total").await;

    let total = samples(&text, "litellm_proxy_total_requests_metric_total");
    assert_eq!(total.len(), 1, "{text}");
    assert!(total[0].contains(expected), "{expected} in {text}");
}

#[rstest]
#[case::known_tier(Some("flex"), "service_tier=\"flex\"")]
#[case::uppercase_tier(Some("Priority"), "service_tier=\"priority\"")]
#[case::unknown_tier(Some("attacker-tier"), "service_tier=\"None\"")]
#[case::not_sent(None, "service_tier=\"None\"")]
#[tokio::test]
async fn a_pre_attempt_refused_call_labels_bounded_service_tier(
    #[case] service_tier: Option<&str>,
    #[case] expected: &str,
) {
    let upstream = MockServer::start().await;
    let app = app(&stream_labelled(&upstream, "false")).await;
    let mut body = json!({
        "model": "no-such-model",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    });
    if let Some(tier) = service_tier {
        body["service_tier"] = json!(tier);
    }
    let request = Request::post("/v1/messages")
        .header("authorization", format!("Bearer {MASTER_KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();

    assert_eq!(answered(&app, request).await, 400);
    let (_, _, scraped_body) = scrape(&app, scraped("/metrics/")).await;
    let text = String::from_utf8(scraped_body).unwrap();

    let failed = samples(&text, "litellm_proxy_failed_requests_metric_total");
    assert_eq!(failed.len(), 1, "{text}");
    assert!(failed[0].contains(expected), "{expected} in {text}");
}

async fn holding_an_over_budget_key(config: &Config) -> AppState {
    let cache = keys::memory_cache();
    let hash = Token::new(LIMITED_KEY).hash().to_string();
    let entry = json!({
        "token": hash,
        "max_budget": 10.0,
        "spend": 12.5,
    });
    cache
        .set_local(
            &AuthObject::Key(hash),
            litellm_python_compat::json::loads(&entry.to_string()).unwrap(),
            None,
        )
        .unwrap();
    AppState {
        auth_store: Some(Arc::new(AuthStore::new(cache, keys::unreachable()))),
        ..state(config).await
    }
}

#[rstest]
#[case::known_tier(Some("flex"), "service_tier=\"flex\"")]
#[case::uppercase_tier(Some("Standard_Only"), "service_tier=\"standard_only\"")]
#[case::unknown_tier(Some("attacker-tier"), "service_tier=\"None\"")]
#[case::not_sent(None, "service_tier=\"None\"")]
#[tokio::test(flavor = "multi_thread")]
async fn a_budget_rejected_call_labels_bounded_service_tier(
    #[case] service_tier: Option<&str>,
    #[case] expected: &str,
) {
    let upstream = MockServer::start().await;
    let config = configured(
        &upstream,
        "[prometheus]",
        "  disable_budget_reservation: true\n",
    );
    let app = litellm_gateway::router(holding_an_over_budget_key(&config).await, &config);
    let mut body = json!({
        "model": "claude",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    });
    if let Some(tier) = service_tier {
        body["service_tier"] = json!(tier);
    }
    let request = Request::post("/v1/messages")
        .header("authorization", format!("Bearer {LIMITED_KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();

    assert_eq!(answered(&app, request).await, 422);
    let (_, _, scraped_body) = scrape(&app, scraped("/metrics/")).await;
    let text = String::from_utf8(scraped_body).unwrap();

    let failed = samples(&text, "litellm_proxy_failed_requests_metric_total");
    assert_eq!(failed.len(), 1, "{text}");
    assert!(failed[0].contains(expected), "{expected} in {text}");
}
