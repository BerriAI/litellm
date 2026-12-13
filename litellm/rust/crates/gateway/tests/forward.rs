mod keys;

use std::{fmt, io::Write, net::SocketAddr, sync::Arc, time::Duration};

use axum::{
    Router,
    body::{Body, Bytes},
    extract::Request,
    http::{HeaderMap, Method, StatusCode, header},
    response::Response,
};
use flate2::{Compression, write::GzEncoder};
use http_body_util::BodyExt;
use hyper_util::{client::legacy::Client, rt::TokioExecutor};
use litellm_config::{Config, Environment};
use litellm_gateway::host::auth::AuthStore;
use litellm_gateway::middleware;
use litellm_gateway_forward::SERVED_BY_HEADER;
use litellm_license::Entitlements;
use rstest::rstest;
use tokio::{net::TcpListener, sync::mpsc};
use tower::Layer;

const CALL_ID: &str = "x-litellm-call-id";

struct Received {
    path: String,
    headers: HeaderMap,
    body: Bytes,
}

struct Refused;

impl fmt::Display for Refused {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("refused by the test")
    }
}

impl From<Refused> for &'static str {
    fn from(_: Refused) -> Self {
        "test"
    }
}

async fn python() -> (SocketAddr, mpsc::UnboundedReceiver<Received>) {
    let (sender, receiver) = mpsc::unbounded_channel();
    let app = Router::new().fallback(move |request: Request| {
        let sender = sender.clone();
        async move {
            let (parts, body) = request.into_parts();
            let body = body.collect().await.unwrap().to_bytes();
            sender
                .send(Received {
                    path: parts.uri.path().to_owned(),
                    headers: parts.headers,
                    body,
                })
                .unwrap();
            "python"
        }
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (address, receiver)
}

/// The Rust gateway under `root_path` with its global middleware, in front of `python`,
/// admitting every request or refusing every one.
async fn gateway(python: SocketAddr, admits: bool, root_path: &str) -> SocketAddr {
    let config = Config::from_yaml("model_list: []").unwrap();
    let litellm_gateway::Inference {
        gateway: inference,
        key_limiter,
        ..
    } = litellm_gateway::build_inference(
        &config,
        &Environment::default(),
        &litellm_gateway::Resources::build(&config).unwrap(),
        litellm_gateway_inference::RoutingCache::new(
            None,
            litellm_gateway_inference::RouterTiers::default(),
        ),
        &litellm_gateway::RedisClients::default(),
        None,
    )
    .await
    .unwrap();
    let rust = middleware::root_path::layer(middleware::root_path::Settings::from_environment(
        &Environment {
            server_root_path: root_path.into(),
            ..Environment::default()
        },
    ))
    .layer(middleware::global(
        litellm_gateway::router(
            litellm_gateway::AppState {
                key_limiter,
                inference,
                redis: litellm_gateway::RedisClients::default(),
                database: None,
                database_unread: false,
                auth_store: None,
                jwt_io: Arc::new(litellm_gateway::JwtIo::new(litellm_http::Client::for_test())),
                spend_logs: None,
                entitlements: Arc::new(Entitlements::Community),
                environment: Arc::new(litellm_env::ProcessEnvironment),
                counters: litellm_gateway::parallel_request_limiter::counters(None),
                variables: Environment::default(),
                gateway_requests: None,
                gateway_requests_flush: None,
                flushes: litellm_gateway::FlushSupervisor::default(),
                mcp_servers: litellm_gateway::McpServers::default(),
                metrics: litellm_gateway::Metrics::new(
                    &|_: &str| None::<String>,
                    &Environment::default(),
                    &config,
                )
                .unwrap(),
                services: None,
            },
            &config,
        ),
        &middleware::Settings::default(),
        Arc::new(Entitlements::Community),
        &middleware::InFlight::new(),
        None,
    ));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(litellm_gateway_forward::serve(
        listener,
        format!("http://{python}").parse().unwrap(),
        Duration::from_secs(5),
        Duration::from_secs(1),
        rust,
        move |request: Request| async move {
            if admits {
                Ok(request)
            } else {
                Err((Box::new(request), Refused))
            }
        },
        std::future::pending(),
    ));
    address
}

fn gzip(body: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(body).unwrap();
    encoder.finish().unwrap()
}

async fn send(gateway: SocketAddr, method: Method, path: &str, gzipped: &[u8]) -> Response {
    let request = Request::builder()
        .method(method)
        .uri(format!("http://{gateway}{path}"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, "gzip")
        .body(Body::from(gzipped.to_vec()))
        .unwrap();
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        Client::builder(TokioExecutor::new())
            .build_http()
            .request(request),
    )
    .await
    .unwrap()
    .unwrap();
    response.map(Body::new)
}

#[rstest]
#[case::no_rust_route(Method::POST, "", "/only/python")]
#[case::wrong_method_on_a_rust_route(Method::PUT, "", "/v1/messages")]
#[case::rust_route(Method::POST, "", "/v1/messages")]
#[case::rust_route_under_a_root_path(Method::POST, "/api", "/api/v1/messages")]
#[tokio::test]
async fn python_answers_a_refused_request_as_the_client_sent_it(
    #[case] method: Method,
    #[case] root_path: &str,
    #[case] path: &str,
) {
    let (upstream, mut received) = python().await;
    let gateway = gateway(upstream, false, root_path).await;
    let gzipped = gzip(br#"{"model":"m"}"#);

    let response = send(gateway, method, path, &gzipped).await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[SERVED_BY_HEADER], "python; reason=test");
    assert!(!response.headers().contains_key(CALL_ID));
    assert!(!response.headers().contains_key(header::X_FRAME_OPTIONS));
    assert_eq!(
        response.into_body().collect().await.unwrap().to_bytes(),
        "python"
    );
    let python = received.recv().await.unwrap();
    assert_eq!(python.path, path);
    assert_eq!(python.headers[header::CONTENT_ENCODING], "gzip");
    assert_eq!(python.body, gzipped);
}

#[rstest]
#[case::at_the_root("", "/v1/messages")]
#[case::under_a_root_path("/api", "/api/v1/messages")]
#[tokio::test]
async fn an_admitted_request_gets_the_rust_layers_and_never_reaches_python(
    #[case] root_path: &str,
    #[case] path: &str,
) {
    let (upstream, mut received) = python().await;
    let gateway = gateway(upstream, true, root_path).await;

    let response = send(gateway, Method::POST, path, &gzip(br#"{"model":"m"}"#)).await;

    assert_eq!(response.headers()[SERVED_BY_HEADER], "rust");
    assert!(response.headers().contains_key(CALL_ID));
    assert_eq!(response.headers()[header::X_FRAME_OPTIONS], "DENY");
    assert!(received.try_recv().is_err());
}

#[rstest]
#[tokio::test]
async fn an_admitted_request_gets_the_rust_404_when_no_route_takes_it() {
    let (upstream, mut received) = python().await;
    let gateway = gateway(upstream, true, "").await;

    let response = send(
        gateway,
        Method::POST,
        "/only/python",
        &gzip(br#"{"model":"m"}"#),
    )
    .await;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_eq!(response.headers()[SERVED_BY_HEADER], "rust");
    assert!(received.try_recv().is_err());
}

const MASTER_KEY: &str = "Bearer gateway-key";

/// The Rust gateway built from `config` the way `main` builds it in front of `python`, with the
/// real `Admit` and only `LITELLM_FORWARD_UPSTREAM` in its environment.
async fn configured_gateway(python: SocketAddr, config: &str) -> SocketAddr {
    holding_keys(python, config, None).await
}

/// [`configured_gateway`] whose database holds `keys`.
async fn holding_keys(python: SocketAddr, config: &str, keys: Option<AuthStore>) -> SocketAddr {
    litellm_gateway::install_crypto_provider();
    let config = Config::from_yaml(config).unwrap();
    let upstream = format!("http://{python}");
    let in_front_of_python =
        move |name: &str| (name == "LITELLM_FORWARD_UPSTREAM").then(|| upstream.clone());
    let resources =
        litellm_gateway::Resources::over(&config, Arc::new(in_front_of_python)).unwrap();
    let state = litellm_gateway::AppState::over(&config, &Environment::default(), &resources)
        .await
        .unwrap();
    let state = litellm_gateway::AppState {
        auth_store: keys.map(Arc::new).or(state.auth_store.clone()),
        ..state
    };
    let admit = Arc::new(litellm_gateway::Admit::new(
        &config,
        &state,
        litellm_gateway::StoredConfig::Unused,
        litellm_gateway::Companion::Python,
    ));
    let rust = middleware::global(
        litellm_gateway::router(state, &config),
        &middleware::Settings::default(),
        Arc::new(Entitlements::Community),
        &middleware::InFlight::new(),
        None,
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(litellm_gateway_forward::serve(
        listener,
        format!("http://{python}").parse().unwrap(),
        Duration::from_secs(5),
        Duration::from_secs(1),
        rust,
        move |request: Request| {
            let admit = admit.clone();
            async move {
                admit
                    .admit(request)
                    .await
                    .map_err(|(request, reason)| (request, reason.why))
            }
        },
        std::future::pending(),
    ));
    address
}

const CLAUDE: &str =
    r#"{"model":"claude","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#;

async fn post_as(gateway: SocketAddr, path: &str, authorization: &str) -> Response {
    post(gateway, path, authorization, CLAUDE).await
}

async fn post(
    gateway: SocketAddr,
    path: &str,
    authorization: &str,
    body: &'static str,
) -> Response {
    let request = Request::post(format!("http://{gateway}{path}"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, authorization)
        .body(Body::from(body))
        .unwrap();
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        Client::builder(TokioExecutor::new())
            .build_http()
            .request(request),
    )
    .await
    .unwrap()
    .unwrap();
    response.map(Body::new)
}

async fn provider() -> wiremock::MockServer {
    let provider = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("POST"))
        .respond_with(
            wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_test", "type": "message", "role": "assistant",
                "model": "claude-haiku-5-5", "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}
            })),
        )
        .mount(&provider)
        .await;
    provider
}

/// `claude` on the provider, and `gpt` on a provider the Rust route is not compared on.
fn serving(provider: &wiremock::MockServer, settings: &str) -> String {
    format!(
        "model_list:\n  - model_name: claude\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_base: {base}\n      api_key: provider-key\n    model_info:\n      id: claude-a\n  - model_name: gpt\n    litellm_params:\n      model: openai/gpt-5.5\n      api_base: {base}\n      api_key: provider-key\n    model_info:\n      id: gpt-a\ngeneral_settings:\n  master_key: gateway-key\n{settings}",
        base = provider.uri()
    )
}

const REGISTERED_ROUTES: &str = "  pass_through_endpoints: [{path: /external, target: https://upstream.invalid, include_subpath: true}]\nsearch_tools: [{search_tool_name: docs, litellm_params: {search_provider: tavily}}]";

#[rstest]
#[case::no_registrations("")]
#[case::beside_registered_routes(REGISTERED_ROUTES)]
#[case::general_search_tools(
    "  search_tools: [{search_tool_name: docs, litellm_params: {search_provider: tavily}}]"
)]
#[case::another_segment(
    "  pass_through_endpoints: [{path: /v, target: https://upstream.invalid, include_subpath: true}]"
)]
#[case::parent_without_subpaths(
    "  pass_through_endpoints: [{path: /v1, target: https://upstream.invalid}]"
)]
#[case::integer_parameter(
    "  pass_through_endpoints: [{path: '/v1/{id:int}', target: https://upstream.invalid}]"
)]
#[case::pass_through_under_a_root_with_a_trailing_slash(
    "  pass_through_endpoints: [{path: /messages, target: https://upstream.invalid}]\nenvironment_variables: {SERVER_ROOT_PATH: /v1/}"
)]
#[tokio::test]
async fn a_master_key_callers_messages_request_is_answered_in_rust(#[case] settings: &str) {
    let (python, mut received) = python().await;
    let provider = provider().await;
    let gateway = configured_gateway(python, &serving(&provider, settings)).await;

    let response = post_as(gateway, "/v1/messages", MASTER_KEY).await;

    assert_eq!(
        (
            response.status(),
            response.headers()[SERVED_BY_HEADER].to_str().unwrap(),
            response.headers()["x-litellm-model-id"].to_str().unwrap(),
        ),
        (StatusCode::OK, "rust", "claude-a")
    );
    let body: serde_json::Value =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["model"], "claude");
    assert!(received.try_recv().is_err());
}

const REACHING_ONLY_GPT: &str = "router_settings:\n  model_group_affinity_config:\n    gpt: [deployment_affinity]\n  routing_groups:\n    - group_name: pool\n      models: [gpt]\n      routing_strategy: least-busy\n";

/// The Rust router is built from the settings as written, and asks its host for no step on a
/// call a host-only setting does not reach.
#[rstest]
#[tokio::test]
async fn a_group_no_host_only_router_setting_reaches_is_answered_in_rust() {
    let (python, mut received) = python().await;
    let provider = provider().await;
    let gateway = configured_gateway(python, &serving(&provider, REACHING_ONLY_GPT)).await;

    let response = post_as(gateway, "/v1/messages", MASTER_KEY).await;

    assert_eq!(
        (
            response.status(),
            response.headers()[SERVED_BY_HEADER].to_str().unwrap(),
        ),
        (StatusCode::OK, "rust")
    );
    assert!(received.try_recv().is_err());
}

const WITH_A_PROXY_PARAM: &str = r#"{"model":"claude","max_tokens":8,"user":"end-user","messages":[{"role":"user","content":"hi"}]}"#;
const GPT: &str = r#"{"model":"gpt","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#;
const NOPE: &str = r#"{"model":"nope","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#;

#[rstest]
#[case::pass_through_under_the_server_root(
    "  pass_through_endpoints: [{path: /messages, target: https://upstream.invalid}]\nenvironment_variables: {SERVER_ROOT_PATH: /v1}",
    "/v1/messages",
    MASTER_KEY,
    CLAUDE,
    "python; reason=route"
)]
#[case::registered_search(
    REGISTERED_ROUTES,
    "/v1/search/docs",
    MASTER_KEY,
    "{}",
    "python; reason=route"
)]
#[case::registered_pass_through(
    REGISTERED_ROUTES,
    "/external",
    MASTER_KEY,
    "{}",
    "python; reason=route"
)]
#[case::registered_child(
    REGISTERED_ROUTES,
    "/external/nested",
    MASTER_KEY,
    "{}",
    "python; reason=route"
)]
#[case::exact_overlap(
    "  pass_through_endpoints: [{path: /v1/messages, target: https://upstream.invalid}]",
    "/v1/messages",
    MASTER_KEY,
    CLAUDE,
    "python; reason=settings"
)]
#[case::matching_auth_without_a_target(
    "  pass_through_endpoints: [{path: /v1/messages, methods: [GET]}]",
    "/v1/messages",
    MASTER_KEY,
    CLAUDE,
    "python; reason=settings"
)]
#[case::parameter_overlap(
    "  pass_through_endpoints: [{path: '/v1/{action}', target: https://upstream.invalid}]",
    "/v1/messages",
    MASTER_KEY,
    CLAUDE,
    "python; reason=settings"
)]
#[case::catch_all(
    "  pass_through_endpoints: [{path: '/{rest:path}', target: https://upstream.invalid}]",
    "/v1/messages",
    MASTER_KEY,
    CLAUDE,
    "python; reason=settings"
)]
#[case::templated_subtree(
    "  pass_through_endpoints: [{path: '/{version}', target: https://upstream.invalid, include_subpath: true}]",
    "/v1/messages",
    MASTER_KEY,
    CLAUDE,
    "python; reason=settings"
)]
#[case::search_interception(
    "search_tools: [{search_tool_name: docs}]\nlitellm_settings: {callbacks: [websearch_interception]}",
    "/v1/messages",
    MASTER_KEY,
    r#"{"model":"claude","messages":[],"tools":[{"type":"web_search_20250305","name":"web_search"}]}"#,
    "python; reason=settings"
)]
#[case::another_route("", "/v1/chat/completions", MASTER_KEY, CLAUDE, "python; reason=route")]
#[case::another_caller(
    "",
    "/v1/messages",
    "Bearer sk-virtual",
    CLAUDE,
    "python; reason=credential"
)]
#[case::a_setting_only_python_honors(
    "litellm_settings:\n  callbacks: [langfuse]\n",
    "/v1/messages",
    MASTER_KEY,
    CLAUDE,
    "python; reason=settings"
)]
#[case::a_param_only_python_reads(
    "",
    "/v1/messages",
    MASTER_KEY,
    WITH_A_PROXY_PARAM,
    "python; reason=body"
)]
#[case::a_group_of_a_provider_off_the_list(
    "",
    "/v1/messages",
    MASTER_KEY,
    GPT,
    "python; reason=model"
)]
#[case::a_model_the_config_does_not_name(
    "",
    "/v1/messages",
    MASTER_KEY,
    NOPE,
    "python; reason=model"
)]
#[tokio::test]
async fn python_answers_what_the_rust_app_would_not_answer_the_same(
    #[case] settings: &str,
    #[case] path: &str,
    #[case] authorization: &str,
    #[case] body: &'static str,
    #[case] served_by: &str,
) {
    let (python, mut received) = python().await;
    let provider = provider().await;
    let gateway = configured_gateway(python, &serving(&provider, settings)).await;

    let response = post(gateway, path, authorization, body).await;

    assert_eq!(response.headers()[SERVED_BY_HEADER], served_by);
    let received = received.recv().await.unwrap();
    assert_eq!(
        (received.path.as_str(), &received.body[..]),
        (path, body.as_bytes())
    );
    assert!(provider.received_requests().await.unwrap().is_empty());
}

#[rstest]
#[case::unset("")]
#[case::timing_enabled("  prometheus_callback_execution_metrics: true\n")]
#[case::timing_disabled("  prometheus_callback_execution_metrics: false\n")]
#[tokio::test]
async fn with_the_metrics_logger_a_call_stays_rust_and_python_answers_the_scrape(
    #[case] timing: &str,
) {
    let (python, mut received) = python().await;
    let provider = provider().await;
    let gateway = configured_gateway(
        python,
        &serving(
            &provider,
            &format!("litellm_settings:\n  callbacks: [prometheus]\n{timing}"),
        ),
    )
    .await;

    let call = post_as(gateway, "/v1/messages", MASTER_KEY).await;
    let scrape = tokio::time::timeout(
        Duration::from_secs(5),
        Client::builder(TokioExecutor::new()).build_http().request(
            Request::get(format!("http://{gateway}/metrics/"))
                .header(header::AUTHORIZATION, MASTER_KEY)
                .body(Body::empty())
                .unwrap(),
        ),
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(
        (
            call.status(),
            call.headers()[SERVED_BY_HEADER].to_str().unwrap(),
            scrape.headers()[SERVED_BY_HEADER].to_str().unwrap(),
        ),
        (StatusCode::OK, "rust", "python; reason=route")
    );
    assert_eq!(received.recv().await.unwrap().path, "/metrics/");
}

const PROVIDER_STREAM: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-haiku-5-5\",\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
);

/// The milestone's config: two weighted deployments of `claude`, and `claude-down`, which
/// points at a closed port and falls back to `claude`. The provider is handed back so it
/// outlives the gateway that calls it.
async fn milestone_gateway(python: SocketAddr) -> (SocketAddr, wiremock::MockServer) {
    let provider = provider().await;
    wiremock::Mock::given(wiremock::matchers::body_partial_json(
        serde_json::json!({"stream": true}),
    ))
    .respond_with(
        wiremock::ResponseTemplate::new(200).set_body_raw(PROVIDER_STREAM, "text/event-stream"),
    )
    .with_priority(1)
    .mount(&provider)
    .await;
    let closed = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap();
    let deployment = |name: &str, id: &str, base: &str, rpm: &str| {
        format!(
            "  - model_name: {name}\n    litellm_params:\n      model: anthropic/claude-haiku-5-5\n      api_key: provider-key\n      api_base: {base}\n{rpm}    model_info:\n      id: {id}\n"
        )
    };
    let config = format!(
        "model_list:\n{}{}{}router_settings:\n  routing_strategy: simple-shuffle\n  num_retries: 1\n  fallbacks:\n    - claude-down: [claude]\ngeneral_settings:\n  master_key: gateway-key\n",
        deployment("claude", "claude-a", &provider.uri(), "      rpm: 300\n"),
        deployment("claude", "claude-b", &provider.uri(), "      rpm: 100\n"),
        deployment(
            "claude-down",
            "claude-down",
            &format!("http://{closed}"),
            ""
        ),
    );
    (configured_gateway(python, &config).await, provider)
}

/// One milestone call: its status, who answered, the routing headers and its body.
async fn milestone_call(
    gateway: SocketAddr,
    model: &str,
    stream: bool,
) -> (u16, String, Option<String>, Option<String>, String) {
    let request = Request::post(format!("http://{gateway}/v1/messages"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, MASTER_KEY)
        .body(Body::from(
            serde_json::json!({"model": model, "max_tokens": 16, "stream": stream,
                "messages": [{"role": "user", "content": "hi"}]})
            .to_string(),
        ))
        .unwrap();
    let response = Client::builder(TokioExecutor::new())
        .build_http()
        .request(request)
        .await
        .unwrap();
    let text = |name: &str| {
        response
            .headers()
            .get(name)
            .map(|value| value.to_str().unwrap().to_owned())
    };
    let (status, served_by, group, fallbacks) = (
        response.status().as_u16(),
        text(SERVED_BY_HEADER).unwrap(),
        text("x-litellm-model-group"),
        text("x-litellm-attempted-fallbacks"),
    );
    let body = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        served_by,
        group,
        fallbacks,
        String::from_utf8(body.to_vec()).unwrap(),
    )
}

#[rstest]
#[case::shuffle("claude", false, 200, Some(("claude", "0")), r#""model":"claude""#)]
#[case::streamed_shuffle("claude", true, 200, Some(("claude", "0")), r#""model":"claude""#)]
#[case::fallback(
    "claude-down",
    false,
    200,
    Some(("claude", "1")),
    r#""model":"claude-haiku-5-5""#
)]
#[case::streamed_fallback(
    "claude-down",
    true,
    200,
    Some(("claude", "1")),
    r#""model":"claude-down""#
)]
#[tokio::test]
async fn the_milestone_config_is_answered_in_rust(
    #[case] model: &str,
    #[case] stream: bool,
    #[case] status: u16,
    #[case] routed: Option<(&str, &str)>,
    #[case] reports: &str,
) {
    let (python, mut received) = python().await;
    let (gateway, _provider) = milestone_gateway(python).await;

    let (status_code, served_by, group, fallbacks, body) =
        milestone_call(gateway, model, stream).await;

    assert_eq!(
        (
            status_code,
            served_by.as_str(),
            group.as_deref().zip(fallbacks.as_deref())
        ),
        (status, "rust", routed)
    );
    assert!(body.contains(reports), "{body}");
    assert!(received.try_recv().is_err());
}

#[rstest]
#[tokio::test]
async fn the_milestone_shuffle_follows_the_deployments_weights() {
    let (python, _received) = python().await;
    let (gateway, _provider) = milestone_gateway(python).await;
    let client = Client::builder(TokioExecutor::new()).build_http();
    let served_by = |_: usize| {
        let request = Request::post(format!("http://{gateway}/v1/messages"))
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::AUTHORIZATION, MASTER_KEY)
            .body(Body::from(
                r#"{"model":"claude","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let client = client.clone();
        async move {
            let response = client.request(request).await.unwrap();
            response.headers()["x-litellm-model-id"]
                .to_str()
                .unwrap()
                .to_owned()
        }
    };

    let served: Vec<String> = futures_util::future::join_all((0..400).map(served_by)).await;

    let by_the_heavier = served.iter().filter(|id| *id == "claude-a").count();
    assert!(
        (250..=350).contains(&by_the_heavier),
        "claude-a holds 3 of the 4 parts of the weight and answered {by_the_heavier} of 400"
    );
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn an_admitted_virtual_key_is_looked_up_once() {
    let (python, mut received) = python().await;
    let provider = provider().await;
    let held = keys::Held::holding("sk-virtual", serde_json::json!({})).await;
    let keys = AuthStore::new(keys::memory_cache(), held.database());
    let gateway = holding_keys(python, &serving(&provider, ""), Some(keys)).await;

    let response = post_as(gateway, "/v1/messages", "Bearer sk-virtual").await;

    assert_eq!(
        (
            response.status(),
            response.headers()[SERVED_BY_HEADER].to_str().unwrap()
        ),
        (StatusCode::OK, "rust")
    );
    assert_eq!(held.key_reads(), 1);
    assert!(received.try_recv().is_err());
}

/// Caches the customer app definition Python read before the outage.
async fn cache_apps(
    cache: &litellm_redis_store::auth_cache::AuthCache,
    resource_type: Option<&str>,
) {
    let definition =
        litellm_python_compat::json::from_json(serde_json::json!({"resource_type": resource_type}));
    cache
        .set(
            None,
            &litellm_redis_store::auth_cache::AuthObject::CustomerAppDefinition,
            definition,
            None,
        )
        .await
        .unwrap();
}

#[rstest]
#[case::allowed_while_the_database_is_unavailable(
    "  allow_requests_on_db_unavailable: true\n",
    None,
    "rust",
    1
)]
#[case::not_allowed("", None, "python; reason=credential", 0)]
#[case::allowed_while_customer_apps_are_defined(
    "  allow_requests_on_db_unavailable: true\n",
    Some("team"),
    "python; reason=settings",
    0
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_key_first_presented_during_an_outage_is_served_in_rust_only_when_the_operator_allows_it(
    #[case] settings: &str,
    #[case] apps_over: Option<&str>,
    #[case] served_by: &str,
    #[case] provider_calls: usize,
) {
    let (python, mut forwarded) = python().await;
    let provider = provider().await;
    let cache = keys::memory_cache();
    cache_apps(&cache, apps_over).await;
    let store = AuthStore::new(cache, keys::unreachable());
    let gateway = holding_keys(python, &serving(&provider, settings), Some(store)).await;
    let credential = format!("Bearer {}", ["sk", "unread"].join("-"));

    let response = post_as(gateway, "/v1/messages", &credential).await;

    assert_eq!(
        (
            response.status(),
            response.headers()[SERVED_BY_HEADER].to_str().unwrap()
        ),
        (StatusCode::OK, served_by)
    );
    assert_eq!(
        (
            provider.received_requests().await.unwrap().len(),
            forwarded.try_recv().is_ok()
        ),
        (provider_calls, provider_calls == 0)
    );
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn a_blocked_key_whose_object_permission_is_unread_during_an_outage_stays_blocked() {
    let (python, mut forwarded) = python().await;
    let provider = provider().await;
    let token = ["sk", "blocked"].join("-");
    let held = keys::Held::start().await;
    held.insert_named(
        "LiteLLM_ObjectPermissionTable",
        &serde_json::json!({"object_permission_id": "permission-1"}),
    )
    .await;
    held.key(
        &token,
        serde_json::json!({"blocked": true, "object_permission_id": "permission-1"}),
    )
    .await;
    let cache = keys::memory_cache();
    cache_apps(&cache, None).await;
    let gateway = holding_keys(
        python,
        &serving(&provider, "  allow_requests_on_db_unavailable: true\n"),
        Some(AuthStore::new(cache, held.database())),
    )
    .await;
    let _locked = held.locking("LiteLLM_ObjectPermissionTable").await;
    let credential = format!("Bearer {token}");
    let response = tokio::spawn(async move { post_as(gateway, "/v1/messages", &credential).await });
    while !response.is_finished() {
        held.end_reads_waiting_on("LiteLLM_ObjectPermissionTable")
            .await;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let response = response.await.unwrap();

    assert_eq!(
        (
            response.status(),
            response.headers()[SERVED_BY_HEADER].to_str().unwrap()
        ),
        (StatusCode::UNAUTHORIZED, "rust")
    );
    assert!(forwarded.try_recv().is_err());
    assert!(provider.received_requests().await.unwrap().is_empty());
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn a_cached_key_whose_owner_is_unread_uses_the_companion_for_outage_handling() {
    let (python, mut forwarded) = python().await;
    let provider = provider().await;
    let token = ["sk", "unresolved"].join("-");
    let cache = keys::memory_cache();
    let hash = litellm_gateway_auth_core::Token::new(token.clone()).hash();
    let object = litellm_redis_store::auth_cache::AuthObject::Key(hash.as_str().to_owned());
    let entry = litellm_python_compat::json::from_json(
        serde_json::json!({"token": hash.as_str(), "user_id": "owner"}),
    );
    cache.set(None, &object, entry, None).await.unwrap();
    let store = AuthStore::new(cache, keys::unreachable());
    let gateway = holding_keys(
        python,
        &serving(&provider, "  allow_requests_on_db_unavailable: true\n"),
        Some(store),
    )
    .await;
    let credential = format!("Bearer {token}");
    let response = post_as(gateway, "/v1/messages", &credential).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[SERVED_BY_HEADER],
        "python; reason=credential"
    );
    let request = forwarded.try_recv().unwrap();
    assert_eq!(request.headers[header::AUTHORIZATION], credential);
    assert_eq!(request.body.as_ref(), CLAUDE.as_bytes());
    assert!(provider.received_requests().await.unwrap().is_empty());
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn only_a_verified_cached_key_reaches_the_provider_during_an_outage() {
    let (python, mut forwarded) = python().await;
    let provider = provider().await;
    let token = ["sk", "cached"].join("-");
    let hash = litellm_gateway_auth_core::Token::new(token.clone()).hash();
    let cache = keys::memory_cache();
    let object = litellm_redis_store::auth_cache::AuthObject::Key(hash.as_str().to_owned());
    let entry = litellm_python_compat::json::from_json(
        serde_json::json!({"token": hash.as_str(), "models": ["claude"]}),
    );
    cache.set(None, &object, entry, None).await.unwrap();
    cache_apps(&cache, None).await;
    let gateway = holding_keys(
        python,
        &serving(&provider, "  allow_requests_on_db_unavailable: true\n"),
        Some(AuthStore::new(cache, keys::unreachable())),
    )
    .await;
    let credential = format!("Bearer {token}");
    let allowed = post_as(gateway, "/v1/messages", &credential).await;
    let unresolved = post(gateway, "/v1/messages", &credential,
        r#"{"model":"claude","max_tokens":8,"metadata":{"user_id":"uncached"},"messages":[{"role":"user","content":"hi"}]}"#).await;
    assert_eq!(allowed.status(), StatusCode::OK);
    assert_eq!(allowed.headers()[SERVED_BY_HEADER], "rust");
    assert_eq!(unresolved.status(), StatusCode::OK);
    assert_eq!(
        unresolved.headers()[SERVED_BY_HEADER],
        "python; reason=body"
    );
    assert_eq!(forwarded.try_recv().unwrap().path, "/v1/messages");
    assert!(forwarded.try_recv().is_err());
    assert_eq!(provider.received_requests().await.unwrap().len(), 1);
}

/// The status, type, `litellm_error_type` and message opening Python's exception handler
/// answers each refusal with.
#[rstest]
#[case::a_blocked_key(
    serde_json::json!({"blocked": true}),
    StatusCode::UNAUTHORIZED,
    "authentication_error",
    "auth_error",
    "Authentication Error, Key is blocked. Update via `/key/unblock` if you're an admin."
)]
#[case::an_expired_key(
    serde_json::json!({"expires": "2000-01-01T00:00:00+00:00"}),
    StatusCode::UNAUTHORIZED,
    "authentication_error",
    "expired_key",
    "Authentication Error - Expired Key. Key Expiry time "
)]
#[case::a_model_the_key_may_not_call(
    serde_json::json!({"models": ["gpt"]}),
    StatusCode::FORBIDDEN,
    "permission_error",
    "key_model_access_denied",
    "The requested model 'claude' is not available for this API key, or the model name is invalid. \
     Check the models available to you and try again."
)]
#[tokio::test(flavor = "multi_thread")]
async fn a_messages_caller_refused_in_rust_gets_the_anthropic_error_envelope(
    #[case] columns: serde_json::Value,
    #[case] status: StatusCode,
    #[case] error_type: &str,
    #[case] litellm_error_type: &str,
    #[case] message: &str,
) {
    let (python, mut forwarded) = python().await;
    let provider = provider().await;
    let token = ["sk", "refused"].join("-");
    let hash = litellm_gateway_auth_core::Token::new(token.clone()).hash();
    let cache = keys::memory_cache();
    let object = litellm_redis_store::auth_cache::AuthObject::Key(hash.as_str().to_owned());
    let mut row = columns;
    row["token"] = serde_json::json!(hash.as_str());
    let entry = litellm_python_compat::json::from_json(row);
    cache.set(None, &object, entry, None).await.unwrap();
    let gateway = holding_keys(
        python,
        &serving(&provider, "  allow_requests_on_db_unavailable: true\n"),
        Some(AuthStore::new(cache, keys::unreachable())),
    )
    .await;

    let response = post_as(gateway, "/v1/messages", &format!("Bearer {token}")).await;

    assert_eq!(response.status(), status);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
    let body: serde_json::Value =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        (
            &body["type"],
            &body["error"]["type"],
            &body["error"]["litellm_error_type"],
        ),
        (
            &serde_json::json!("error"),
            &serde_json::json!(error_type),
            &serde_json::json!(litellm_error_type),
        )
    );
    let said = body["error"]["message"].as_str().unwrap();
    assert!(said.starts_with(message), "{said}");
    assert!(forwarded.try_recv().is_err());
    assert!(provider.received_requests().await.unwrap().is_empty());
}
