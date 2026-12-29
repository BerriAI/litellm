mod support;

use std::time::Duration;

use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use rstest::rstest;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, header, method, path},
};

const MESSAGE_SSE: &str = "event: message_start\ndata: {\"type\":\"message_start\"}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

#[rstest]
#[case::anthropic("anthropic/claude-test-model", "/v1/messages", true)]
#[case::azure("azure_ai/claude-test-model", "/anthropic/v1/messages", false)]
#[case::deepseek("deepseek/claude-test-model", "/anthropic/v1/messages", true)]
#[tokio::test]
async fn messages_reaches_the_provider_and_preserves_json_or_sse(
    #[case] model: &str,
    #[case] upstream_path: &str,
    #[case] anthropic_headers: bool,
    #[values(false, true)] streaming: bool,
) {
    let upstream = MockServer::start().await;
    let message = json!({"id": "msg_test", "type": "message", "role": "assistant",
        "model": "claude-test-model", "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}});
    let sse = MESSAGE_SSE;
    let template = if streaming {
        ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
    } else {
        ResponseTemplate::new(200).set_body_json(message.clone())
    };
    let messages = json!([{"role": "user", "content": "hi"}]);
    let mut mock = Mock::given(method("POST"))
        .and(path(upstream_path))
        .and(header("x-api-key", "test-key"));
    if anthropic_headers {
        mock = mock
            .and(header("anthropic-beta", "test-feature"))
            .and(header("anthropic-version", "test-version"));
    }
    mock.and(body_json(
        json!({"model": "claude-test-model", "messages": messages, "max_tokens": 16, "stream": streaming}),
    ))
    .respond_with(template)
    .expect(1)
    .mount(&upstream)
    .await;
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json").header("anthropic-beta", "test-feature")
        .header("anthropic-version", "test-version")
        .header("x-api-key", "caller-key")
        .header("authorization", "Bearer proxy-key")
        .header("x-request-id", "caller-request")
        .body(Body::from(json!({"model": "public/model", "messages": messages, "max_tokens": 16, "stream": streaming}).to_string())).unwrap();
    let response = support::app(model, &upstream.uri())
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    if streaming {
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        assert_eq!(to_bytes(response.into_body(), 4096).await.unwrap(), sse);
    } else {
        let body = support::json(response).await;
        assert_eq!(body["content"], message["content"]);
        assert_eq!(body["usage"], message["usage"]);
    }
    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    assert!(!requests[0].headers.contains_key("authorization"));
    assert!(!requests[0].headers.contains_key("x-request-id"));
}

const CREDENTIAL_AND_CONTROL_HEADERS: [(&str, &str); 9] = [
    ("x-litellm-api-key", "sk-litellm-key"),
    ("authorization", "Bearer sk-litellm-key"),
    ("x-api-key", "sk-caller-key"),
    ("api-key", "caller-azure-key"),
    ("x-goog-api-key", "AIza-caller"),
    ("ocp-apim-subscription-key", "caller-apim-key"),
    ("x-mcp-auth", "Bearer mcp-token"),
    ("x-stainless-os", "Linux"),
    ("litellm-disable-message-redaction", "true"),
];
const FORWARDED_HEADERS: [(&str, &str); 2] =
    [("x-app", "cli"), ("x-claude-code-session-id", "abc")];

#[rstest]
#[case::anthropic("anthropic/claude-test-model", "/v1/messages")]
#[case::azure_ai("azure_ai/claude-test-model", "/anthropic/v1/messages")]
#[tokio::test]
async fn forwarding_client_headers_sends_only_what_python_forwards_beside_the_deployments_key(
    #[case] model: &str,
    #[case] upstream_path: &str,
    #[values(false, true)] forward: bool,
    #[values(false, true)] streaming: bool,
) {
    let upstream = MockServer::start().await;
    let template = if streaming {
        ResponseTemplate::new(200).set_body_raw(MESSAGE_SSE, "text/event-stream")
    } else {
        message_response()
    };
    Mock::given(method("POST"))
        .and(path(upstream_path))
        .respond_with(template)
        .expect(1)
        .mount(&upstream)
        .await;
    let request = CREDENTIAL_AND_CONTROL_HEADERS
        .iter()
        .chain(&FORWARDED_HEADERS)
        .fold(
            Request::post("/v1/messages").header("content-type", "application/json"),
            |request, (name, value)| request.header(*name, *value),
        )
        .body(Body::from(
            messages_request(
                "public/model",
                json!({"stream": streaming, "max_tokens": 16}),
            )
            .to_string(),
        ))
        .unwrap();

    let response = support::app_forwarding_client_headers(model, &upstream.uri(), forward)
        .oneshot(request)
        .await
        .unwrap();

    assert_eq!(response.status(), 200);
    let sent = &upstream.received_requests().await.unwrap()[0];
    let received = |name: &str| sent.headers.get(name).map(|value| value.to_str().unwrap());
    assert_eq!(
        (
            received("x-api-key"),
            CREDENTIAL_AND_CONTROL_HEADERS
                .iter()
                .filter(|(name, _)| *name != "x-api-key")
                .filter_map(|(name, _)| received(name))
                .collect::<Vec<_>>(),
            FORWARDED_HEADERS
                .iter()
                .filter_map(|(name, _)| received(name))
                .collect::<Vec<_>>(),
        ),
        (
            Some("test-key"),
            vec![],
            if forward { vec!["cli", "abc"] } else { vec![] }
        )
    );
}

#[rstest]
#[case::the_defaults_fill_what_the_client_omits(
    json!({}),
    json!({"temperature": 0.2, "top_p": 0.9, "top_k": 5, "max_tokens": 7, "stop_sequences": ["default"]}),
)]
#[case::client_values_win(
    json!({"temperature": 0.7, "top_p": 0.8, "top_k": 6, "max_tokens": 16, "stop_sequences": ["client"]}),
    json!({"temperature": 0.7, "top_p": 0.8, "top_k": 6, "max_tokens": 16, "stop_sequences": ["client"]}),
)]
#[case::a_client_null_clears_each_default(
    json!({"temperature": null, "top_p": null, "top_k": null, "stop_sequences": null, "max_tokens": 16}),
    json!({"max_tokens": 16}),
)]
#[tokio::test]
async fn deployment_sampling_params_sit_under_the_client_body(
    #[case] client_params: Value,
    #[case] expected_params: Value,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(messages_request("test-model", expected_params)))
        .respond_with(message_response())
        .expect(1)
        .mount(&upstream)
        .await;
    let app = support::app_with_litellm_params(
        "anthropic/test-model",
        &upstream.uri(),
        json!({
            "model": "anthropic/test-model",
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 5,
            "max_tokens": 7,
            "stop_sequences": ["default"],
            "a_litellm_only_setting": "stays-out-of-the-provider-body",
        }),
    );

    let response = support::post(
        app,
        "/v1/messages",
        messages_request("public/model", client_params),
    )
    .await;

    assert_eq!(response.status(), 200);
}

#[rstest]
#[case::text(false, json!("be terse"), json!("more"))]
#[case::drop_malformed_trailing_blocks(
    true,
    json!([{"type":"text","text":"be terse"},{"type":"text","text":5}]),
    json!([{"type":"text","text":"more"},{"type":"text","text":5}]),
)]
#[case::cache_surviving_system_text_after_malformed_first_block(
    true,
    json!([{"type":"text","text":7},{"type":"text","text":"be terse"}]),
    json!("more"),
)]
#[tokio::test]
async fn deployment_cache_points_reach_the_provider_as_breakpoints(
    #[case] drop_params: bool,
    #[case] system: Value,
    #[case] last_user: Value,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "test-model",
            "max_tokens": 16,
            "system": [{"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
                {"role": "user", "content": [{"type": "text", "text": "more", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]},
            ],
        })))
        .respond_with(message_response())
        .expect(1)
        .mount(&upstream)
        .await;
    let app = support::app_with_litellm_params(
        "anthropic/test-model",
        &upstream.uri(),
        json!({
            "model": "anthropic/test-model",
            "drop_params": drop_params,
            "cache_control_injection_points": [
                {"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}},
                {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "5m"}},
            ],
        }),
    );

    let response = support::post(
        app,
        "/v1/messages",
        json!({
            "model": "public/model",
            "max_tokens": 16,
            "system": system,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": last_user},
            ],
        }),
    )
    .await;

    assert_eq!(response.status(), 200);
}

#[rstest]
#[tokio::test]
async fn automatic_caching_the_client_asks_for_leaves_three_breakpoints_for_the_deployments_points()
{
    let upstream = MockServer::start().await;
    let marked = |text: &str| json!([{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]);
    let unmarked = |text: &str| json!([{"type": "text", "text": text}]);
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "test-model",
            "max_tokens": 16,
            "cache_control": {"type": "ephemeral"},
            "messages": [
                {"role": "user", "content": unmarked("1")},
                {"role": "user", "content": unmarked("2")},
                {"role": "user", "content": marked("3")},
                {"role": "user", "content": marked("4")},
                {"role": "user", "content": marked("5")},
            ],
        })))
        .respond_with(message_response())
        .expect(1)
        .mount(&upstream)
        .await;
    let app = support::app_with_litellm_params(
        "anthropic/test-model",
        &upstream.uri(),
        json!({
            "model": "anthropic/test-model",
            "cache_control_injection_points": [{"location": "message", "role": "user"}],
        }),
    );

    let response = support::post(
        app,
        "/v1/messages",
        json!({
            "model": "public/model",
            "max_tokens": 16,
            "cache_control": {"type": "ephemeral"},
            "messages": [
                {"role": "user", "content": "1"},
                {"role": "user", "content": "2"},
                {"role": "user", "content": "3"},
                {"role": "user", "content": "4"},
                {"role": "user", "content": "5"},
            ],
        }),
    )
    .await;

    assert_eq!(response.status(), 200);
}

#[tokio::test]
async fn a_tool_config_point_marks_the_last_tool_the_provider_caches() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "test-model",
            "max_tokens": 16,
            "tools": [
                {"name": "a", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                {"name": "b", "input_schema": {"type": "object"}, "defer_loading": true},
            ],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        })))
        .respond_with(message_response())
        .expect(1)
        .mount(&upstream)
        .await;
    let app = support::app_with_litellm_params(
        "anthropic/test-model",
        &upstream.uri(),
        json!({
            "model": "anthropic/test-model",
            "cache_control_injection_points": [
                {"location": "tool_config", "control": {"type": "ephemeral", "ttl": "1h"}},
            ],
        }),
    );

    let response = support::post(
        app,
        "/v1/messages",
        json!({
            "model": "public/model",
            "max_tokens": 16,
            "tools": [
                {"name": "a", "input_schema": {"type": "object"}},
                {"name": "b", "input_schema": {"type": "object"}, "defer_loading": true},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;

    assert_eq!(response.status(), 200);
}

#[rstest]
#[case::max_tokens("max_tokens", json!(7))]
#[case::metadata("metadata", json!({"user_id": "deployment-user"}))]
#[case::stop_sequences("stop_sequences", json!(["default"]))]
#[case::stream("stream", json!(false))]
#[case::system("system", json!("Answer in one word."))]
#[case::temperature("temperature", json!(0.2))]
#[case::thinking("thinking", json!({"type": "enabled", "budget_tokens": 1024}))]
#[case::tool_choice("tool_choice", json!({"type": "auto"}))]
#[case::top_k("top_k", json!(5))]
#[case::inference_geo("inference_geo", json!("us"))]
#[case::top_p("top_p", json!(0.9))]
#[case::mcp_servers(
    "mcp_servers",
    json!([{"type": "url", "url": "https://mcp.example.com/sse", "name": "example"}]),
)]
#[case::context_management(
    "context_management",
    json!({"edits": [{"type": "clear_tool_uses_20250919"}]}),
)]
#[case::compaction("compaction", json!({"type": "summarize"}))]
#[case::container(
    "container",
    json!({"skills": [{"type": "anthropic", "skill_id": "pptx", "version": "latest"}]}),
)]
#[case::output_format(
    "output_format",
    json!({"type": "json_schema", "schema": {"type": "object", "properties": {}}}),
)]
#[case::speed("speed", json!("fast"))]
#[case::output_config("output_config", json!({"effort": "low"}))]
#[case::cache_control("cache_control", json!({"type": "ephemeral"}))]
#[case::reasoning_effort("reasoning_effort", json!("low"))]
#[case::safeguards(
    "safeguards",
    json!([{"type": "dangerous_tool_use", "classifier_context": {"v": 1}}]),
)]
#[case::service_tier("service_tier", json!("auto"))]
#[case::thread("thread", json!({"type": "create"}))]
#[tokio::test]
async fn a_deployment_default_reaches_the_provider_as_the_same_client_value(
    #[case] name: &str,
    #[case] value: Value,
) {
    let required = required_params_besides(name);
    let from_deployment = upstream_body(json!({name: value.clone()}), required.clone()).await;
    let from_client = upstream_body(json!({}), with_param(required, name, value)).await;
    let baseline = upstream_body(json!({}), json!({"max_tokens": 16})).await;

    assert_eq!(from_deployment, from_client);
    assert_ne!(from_deployment, baseline);
}

#[rstest]
#[case::a_client_thinking_wins(
    json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
    json!({"thinking": {"type": "disabled"}}),
    json!({"thinking": {"type": "disabled"}}),
)]
#[case::a_client_null_clears_the_thinking_default(
    json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
    json!({"thinking": null}),
    json!({}),
)]
#[case::a_client_system_wins(
    json!({"system": "From the deployment."}),
    json!({"system": "From the client."}),
    json!({"system": "From the client."}),
)]
#[case::a_client_null_clears_the_system_default(
    json!({"system": "From the deployment."}),
    json!({"system": null}),
    json!({}),
)]
#[case::deployment_tools_come_before_client_tools(
    json!({"tools": [tool("deployment_lookup")]}),
    json!({"tools": [tool("client_lookup")]}),
    json!({"tools": [tool("deployment_lookup"), tool("client_lookup")]}),
)]
#[case::deployment_tools_fill_omitted_tools(
    json!({"tools": [tool("deployment_lookup")]}),
    json!({}),
    json!({"tools": [tool("deployment_lookup")]}),
)]
#[case::deployment_tools_replace_null_tools(
    json!({"tools": [tool("deployment_lookup")]}),
    json!({"tools": null}),
    json!({"tools": [tool("deployment_lookup")]}),
)]
#[case::a_client_tool_choice_wins(
    json!({"tools": [tool("deployment_lookup")], "tool_choice": {"type": "auto"}}),
    json!({"tool_choice": {"type": "any"}}),
    json!({"tools": [tool("deployment_lookup")], "tool_choice": {"type": "any"}}),
)]
#[case::extra_body_stays_out(
    json!({"extra_body": {"deployment_only": true}}),
    json!({}),
    json!({}),
)]
#[case::an_unknown_key_stays_out(
    json!({"a_litellm_only_setting": "stays-out-of-the-provider-body"}),
    json!({}),
    json!({}),
)]
#[case::deployment_tools_that_are_not_a_list_stay_out(
    json!({"tools": tool("deployment_lookup")}),
    json!({}),
    json!({}),
)]
#[tokio::test]
async fn a_deployment_param_reaches_the_provider_as_its_client_equivalent(
    #[case] deployment_params: Value,
    #[case] client_params: Value,
    #[case] client_equivalent: Value,
) {
    assert_eq!(
        upstream_body(
            deployment_params,
            with_param(client_params, "max_tokens", json!(16))
        )
        .await,
        upstream_body(
            json!({}),
            with_param(client_equivalent, "max_tokens", json!(16))
        )
        .await,
    );
}

#[rstest]
#[tokio::test]
async fn deployment_tools_leave_client_tools_that_are_not_an_array_as_sent() {
    let upstream = MockServer::start().await;
    let app = support::app_with_litellm_params(
        "anthropic/test-model",
        &upstream.uri(),
        deployment_params(json!({"tools": [tool("deployment_lookup")]})),
    );

    let response = support::post(
        app,
        "/v1/messages",
        messages_request(
            "public/model",
            json!({"max_tokens": 16, "tools": tool("client_lookup")}),
        ),
    )
    .await;

    assert_eq!(response.status(), 400);
    assert!(upstream.received_requests().await.unwrap().is_empty());
}

#[rstest]
#[tokio::test]
async fn a_deployment_stream_default_streams_a_request_that_omits_stream() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(messages_request(
            "test-model",
            json!({"max_tokens": 16, "stream": true}),
        )))
        .respond_with(ResponseTemplate::new(200).set_body_raw(MESSAGE_SSE, "text/event-stream"))
        .expect(1)
        .mount(&upstream)
        .await;
    let app = support::app_with_litellm_params(
        "anthropic/test-model",
        &upstream.uri(),
        deployment_params(json!({"stream": true})),
    );

    let response = support::post(
        app,
        "/v1/messages",
        messages_request("public/model", json!({"max_tokens": 16})),
    )
    .await;

    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    assert_eq!(
        to_bytes(response.into_body(), 4096).await.unwrap(),
        MESSAGE_SSE
    );
}

async fn upstream_body(deployment: Value, client: Value) -> Value {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(message_response())
        .mount(&upstream)
        .await;
    let (app, gateway) = support::app_and_gateway(
        "anthropic/test-model",
        &upstream.uri(),
        deployment_params(deployment),
    );
    gateway.install(support::cost_map(json!({"test-model": {
        "litellm_provider": "anthropic",
        "supports_reasoning": true,
        "supports_adaptive_thinking": true,
        "supports_output_config": true,
        "supports_speed": true,
        "supports_low_reasoning_effort": true,
        "supports_medium_reasoning_effort": true,
        "supports_high_reasoning_effort": true,
    }})));
    let response = support::post(
        app,
        "/v1/messages",
        messages_request("public/model", client),
    )
    .await;
    assert_eq!(response.status(), 200, "{}", support::json(response).await);
    upstream.received_requests().await.unwrap()[0]
        .body_json()
        .unwrap()
}

#[tokio::test]
async fn a_cost_map_installed_after_boot_shapes_the_next_call() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(message_response())
        .mount(&upstream)
        .await;
    let (app, gateway) = support::app_and_gateway(
        "anthropic/test-model",
        &upstream.uri(),
        deployment_params(json!({"drop_params": true})),
    );
    let request = || messages_request("public/model", json!({"max_tokens": 16, "speed": "fast"}));

    let before = support::post(app.clone(), "/v1/messages", request()).await;
    gateway.install(support::cost_map(json!({"test-model": {
        "litellm_provider": "anthropic",
        "supports_speed": true,
    }})));
    let after = support::post(app, "/v1/messages", request()).await;

    assert_eq!(
        (before.status().as_u16(), after.status().as_u16()),
        (200, 200)
    );
    let sent: Vec<Value> = upstream
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|request| request.body_json::<Value>().unwrap()["speed"].clone())
        .collect();
    assert_eq!(sent, [Value::Null, json!("fast")]);
}

#[rstest]
#[case::an_alias(json!({"claude-9": {"litellm_provider": "anthropic"}, "claude-latest": {"alias_of": "claude-9"}}), "claude-9")]
#[case::another_providers_alias(
    json!({"claude-9": {"litellm_provider": "openrouter"}, "claude-latest": {"alias_of": "claude-9"}}),
    "claude-latest"
)]
#[tokio::test]
async fn a_deployment_named_by_an_alias_is_sent_the_model_it_stands_for(
    #[case] cost_map: Value,
    #[case] sent: &str,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(message_response())
        .mount(&upstream)
        .await;
    let (app, gateway) =
        support::app_and_gateway("anthropic/claude-latest", &upstream.uri(), json!({}));
    gateway.install(support::cost_map(cost_map));

    let response = support::post(
        app,
        "/v1/messages",
        messages_request("public/model", json!({"max_tokens": 16})),
    )
    .await;

    assert_eq!(response.status().as_u16(), 200);
    let received = upstream.received_requests().await.unwrap();
    assert_eq!(received[0].body_json::<Value>().unwrap()["model"], sent);
}

fn message_response() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "msg_test", "type": "message", "role": "assistant", "model": "test-model",
        "content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }))
}

fn tool(name: &str) -> Value {
    json!({"name": name, "description": "Looks something up.", "input_schema": {"type": "object"}})
}

fn required_params_besides(name: &str) -> Value {
    match name {
        "max_tokens" => json!({}),
        _ => json!({"max_tokens": 16}),
    }
}

fn with_param(params: Value, name: &str, value: Value) -> Value {
    let mut with_param = params;
    with_param[name] = value;
    with_param
}

fn deployment_params(params: Value) -> Value {
    let mut litellm_params = params;
    litellm_params["model"] = json!("anthropic/test-model");
    litellm_params
}

fn messages_request(model: &str, params: Value) -> Value {
    let mut request = params;
    request["model"] = json!(model);
    request["messages"] = json!([{"role": "user", "content": "hi"}]);
    request
}

#[tokio::test]
async fn invalid_messages_stays_an_anthropic_error() {
    let response = support::post(
        support::app("anthropic/test-model", "http://127.0.0.1:1"),
        "/v1/messages",
        json!({"model": "public/model", "messages": "invalid", "max_tokens": 16}),
    )
    .await;
    assert_eq!(response.status(), 400);
    let body = support::json(response).await;
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

fn requesting_api_version_2026_10_21(temperature: Value) -> Request<Body> {
    Request::post("/v1/messages")
        .header("content-type", "application/json")
        .header("anthropic-version", "2026-10-21")
        .body(Body::from(
            messages_request(
                "public/model",
                json!({"max_tokens": 16, "temperature": temperature}),
            )
            .to_string(),
        ))
        .unwrap()
}

#[tokio::test]
async fn sampling_params_under_an_api_version_anthropic_removed_them_from_are_refused_before_calling_anthropic()
 {
    let response = support::app("anthropic/test-model", "https://api.anthropic.com")
        .oneshot(requesting_api_version_2026_10_21(json!(1)))
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let body = support::json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(
        body["error"]["message"],
        "invalid request: test-model does not support temperature=1. anthropic-version \
         2026-10-21 removed temperature, top_p and top_k. To drop unsupported params, set \
         `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` in the \
         proxy config."
    );
}

#[rstest]
#[tokio::test]
async fn sampling_params_reach_a_third_party_anthropic_api_under_an_api_version_anthropic_removed_them_from(
    #[values(false, true)] drop_params: bool,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/anthropic/v1/messages"))
        .and(header("anthropic-version", "2026-10-21"))
        .and(body_json(messages_request(
            "test-model",
            json!({"max_tokens": 16, "temperature": 0.2}),
        )))
        .respond_with(message_response())
        .expect(1)
        .mount(&upstream)
        .await;
    let app = support::app_with_litellm_params(
        "anthropic/test-model",
        &format!("{}/anthropic", upstream.uri()),
        deployment_params(json!({"drop_params": drop_params})),
    );

    let response = app
        .oneshot(requesting_api_version_2026_10_21(json!(0.2)))
        .await
        .unwrap();

    assert_eq!(response.status(), 200, "{}", support::json(response).await);
}

/// What the provider is sent for `client` params to a deployment called with `litellm_params`,
/// under the `litellm_settings` read as `settings` and the cost map `rows` when given, or the
/// status the gateway answers with when it sends nothing.
async fn sent_under(
    litellm_params: Value,
    settings: Value,
    rows: Option<Value>,
    client: Value,
) -> Result<Value, u16> {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(message_response())
        .mount(&upstream)
        .await;
    let (app, gateway) = support::app_with_settings(
        "anthropic/test-model",
        &upstream.uri(),
        deployment_params(litellm_params),
        settings,
    );
    if let Some(rows) = rows {
        gateway.install(support::cost_map(rows));
    }

    let response = support::post(
        app,
        "/v1/messages",
        messages_request("public/model", client),
    )
    .await;

    let sent = upstream.received_requests().await.unwrap();
    match sent.first() {
        Some(sent) if response.status() == 200 => Ok(sent.body_json().unwrap()),
        _ => Err(response.status().as_u16()),
    }
}

/// A request's `drop_params` decides for its call over the deployment's, and
/// `litellm_settings.drop_params` keeps dropping on whatever the request says. The key never
/// reaches the provider.
#[rstest]
#[case::the_request_turning_it_on(json!({}), json!({}), json!(true), Ok(()))]
#[case::a_flag_word(json!({}), json!({}), json!("yes"), Ok(()))]
#[case::the_request_turning_the_deployments_off(
    json!({"drop_params": true}),
    json!({}),
    json!(false),
    Err(400)
)]
#[case::the_config_over_the_request(
    json!({}),
    json!({"global_drop_params": true}),
    json!(false),
    Ok(())
)]
#[tokio::test]
async fn a_requests_drop_params_decides_whether_its_unsupported_params_are_dropped(
    #[case] litellm_params: Value,
    #[case] settings: Value,
    #[case] requested: Value,
    #[case] expected: Result<(), u16>,
) {
    let sent = sent_under(
        litellm_params,
        settings,
        None,
        json!({"max_tokens": 16, "speed": "fast", "drop_params": requested}),
    )
    .await;

    assert_eq!(
        sent,
        expected.map(|()| messages_request("test-model", json!({"max_tokens": 16})))
    );
}

#[rstest]
#[case::the_deployments_when_the_request_names_none(
    json!({}),
    json!({"max_tokens": 16, "top_k": 5})
)]
#[case::the_requests_in_their_place(
    json!({"additional_drop_params": ["top_k"]}),
    json!({"max_tokens": 16, "temperature": 0.5})
)]
#[tokio::test]
async fn a_requests_additional_drop_params_replace_the_deployments(
    #[case] requested: Value,
    #[case] expected: Value,
) {
    let client = json!({"max_tokens": 16, "temperature": 0.5, "top_k": 5})
        .as_object()
        .unwrap()
        .clone()
        .into_iter()
        .chain(requested.as_object().unwrap().clone())
        .collect();

    let sent = sent_under(
        json!({"additional_drop_params": ["temperature"]}),
        json!({}),
        None,
        Value::Object(client),
    )
    .await;

    assert_eq!(sent, Ok(messages_request("test-model", expected)));
}

#[rstest]
#[tokio::test]
async fn the_keys_that_name_the_end_user_never_reach_the_provider(
    #[values(
        json!({"user": "eu-1"}),
        json!({"litellm_metadata": {"user": "eu-1"}}),
        json!({"safety_identifier": "eu-1"})
    )]
    named: Value,
) {
    let client = json!({"max_tokens": 16, "metadata": {"user_id": "eu-2"}})
        .as_object()
        .unwrap()
        .clone()
        .into_iter()
        .chain(named.as_object().unwrap().clone())
        .collect();

    let sent = sent_under(json!({}), json!({}), None, Value::Object(client)).await;

    assert_eq!(
        sent,
        Ok(messages_request(
            "test-model",
            json!({"max_tokens": 16, "metadata": {"user_id": "eu-2"}})
        ))
    );
}

#[rstest]
#[tokio::test]
async fn reasoning_auto_summary_asks_for_summarized_thinking(#[values(false, true)] on: bool) {
    let thinking = json!({"type": "enabled", "budget_tokens": 1024});

    let sent = sent_under(
        json!({}),
        json!({"reasoning_auto_summary": on}),
        Some(json!({"test-model": {"litellm_provider": "anthropic", "supports_reasoning": true}})),
        json!({"max_tokens": 2048, "thinking": thinking}),
    )
    .await
    .unwrap();

    assert_eq!(
        sent["thinking"].get("display"),
        on.then(|| json!("summarized")).as_ref()
    );
}

/// A call waits for the deployment's `timeout`, else its `request_timeout`, else
/// `litellm_settings.request_timeout`, the order of Python's `resolve_llm_passthrough_timeout`,
/// and one that runs out is answered 408 `api_error`, as Python answers its `litellm.Timeout`.
#[rstest]
#[case::the_deployments_timeout_first(
    json!({"timeout": 5, "request_timeout": 0.1, "num_retries": 0}),
    json!({"request_timeout": 0.1}),
    true
)]
#[case::the_deployments_request_timeout(
    json!({"timeout": null, "request_timeout": 0.1, "num_retries": 0}),
    json!({"request_timeout": 5}),
    false
)]
#[case::the_deployments_request_timeout_before_the_configs(
    json!({"timeout": null, "request_timeout": 5, "num_retries": 0}),
    json!({"request_timeout": 0.1}),
    true
)]
#[case::the_configs_request_timeout_last(
    json!({"timeout": null, "num_retries": 0}),
    json!({"request_timeout": 0.1}),
    false
)]
#[tokio::test]
async fn a_call_waits_for_the_first_timeout_python_reads(
    #[case] litellm_params: Value,
    #[case] settings: Value,
    #[case] served: bool,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(message_response().set_delay(Duration::from_secs(1)))
        .mount(&upstream)
        .await;
    let (app, _) = support::app_with_settings(
        "anthropic/test-model",
        &upstream.uri(),
        deployment_params(litellm_params),
        settings,
    );

    let response = support::post(
        app,
        "/v1/messages",
        messages_request("public/model", json!({"max_tokens": 16})),
    )
    .await;

    let status = response.status().as_u16();
    let error_type = support::json(response).await["error"]["type"].clone();
    assert_eq!(
        (status, error_type),
        if served {
            (200, Value::Null)
        } else {
            (408, json!("api_error"))
        }
    );
}

/// The caller's own timeout and retries, by header and in the body, against a provider that never
/// answers in time: how many requests it was sent, and the timeout the answer names.
#[rstest]
#[case::by_header(&[("x-litellm-timeout", "0.1"), ("x-litellm-num-retries", "1")], json!({}), 2)]
#[case::in_the_body(&[], json!({"timeout": 0.1, "num_retries": 2}), 3)]
#[case::a_header_over_the_body(
    &[("x-litellm-timeout", "0.1"), ("x-litellm-num-retries", "0")],
    json!({"timeout": 5, "num_retries": 2}),
    1
)]
#[tokio::test]
async fn a_request_sets_its_own_timeout_and_retries(
    #[case] headers: &[(&str, &str)],
    #[case] params: Value,
    #[case] sent: usize,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(message_response().set_delay(Duration::from_secs(1)))
        .mount(&upstream)
        .await;
    let app = support::app_with_litellm_params(
        "anthropic/test-model",
        &upstream.uri(),
        json!({"timeout": 5, "num_retries": 0}),
    );
    let request = headers
        .iter()
        .fold(
            Request::post("/v1/messages").header("content-type", "application/json"),
            |request, (name, value)| request.header(*name, *value),
        )
        .body(Body::from(
            messages_request("public/model", with_param(params, "max_tokens", json!(16)))
                .to_string(),
        ))
        .unwrap();

    let response = app.oneshot(request).await.unwrap();

    let answered = (
        response.status().as_u16(),
        response.headers()["x-litellm-timeout"].to_str().unwrap(),
    );
    assert_eq!(answered, (408, "0.1"));
    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), sent);
    assert!(requests.iter().all(|request| {
        let body: Value = request.body_json().unwrap();
        body.get("timeout").is_none() && body.get("num_retries").is_none()
    }));
}

/// A deployment cools down for a provider that times out, but not when the time that ran out is one
/// its caller named, so one of two or both answer the calls after it.
#[rstest]
#[case::the_deployments_time(json!({}), 1)]
#[case::the_callers_time(json!({"timeout": 0.1}), 2)]
#[case::the_callers_stream_time(json!({"stream": true, "stream_timeout": 0.1, "timeout": 60}), 2)]
#[case::the_deployments_stream_time_before_the_callers_time(json!({"stream": true, "timeout": 60}), 1)]
#[case::the_deployments_time_beside_a_stream_time_no_stream_reads(json!({"stream_timeout": 60}), 1)]
#[tokio::test]
async fn a_time_the_caller_named_does_not_cool_the_deployment_down(
    #[case] params: Value,
    #[case] answering: usize,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(message_response().set_delay(Duration::from_secs(1)))
        .up_to_n_times(1)
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .respond_with(message_response())
        .mount(&upstream)
        .await;
    let deployment = |id: &str| {
        json!({"model_name": "public/model", "model_info": {"id": id}, "litellm_params": {
            "model": "anthropic/test-model", "api_key": "test-key", "api_base": upstream.uri(),
            "timeout": 0.3, "stream_timeout": 0.3}})
    };
    let app = support::app_with_models(
        json!([deployment("a"), deployment("b")]),
        json!({"num_retries": 0, "allowed_fails": 0}),
    );
    let ask = |params: Value| {
        support::post(
            app.clone(),
            "/v1/messages",
            messages_request("public/model", with_param(params, "max_tokens", json!(16))),
        )
    };

    assert_eq!(ask(params).await.status(), 408);
    let answers = futures_util::future::join_all((0..24).map(|_| ask(json!({})))).await;
    let answered: std::collections::HashSet<_> = answers
        .iter()
        .map(|answer| answer.headers()["x-litellm-model-id"].clone())
        .collect();
    assert_eq!(answered.len(), answering);
}

#[rstest]
#[case::left_on(json!({}), 200, 1)]
#[case::left_on_streamed(json!({"stream": true}), 200, 1)]
#[case::turned_off(json!({"disable_fallbacks": true}), 500, 0)]
#[case::turned_off_streamed(json!({"disable_fallbacks": true, "stream": true}), 500, 0)]
#[tokio::test]
async fn a_request_that_turns_fallbacks_off_ends_at_its_own_group(
    #[case] params: Value,
    #[case] status: u16,
    #[case] fallback_calls: usize,
) {
    let (failing, fallback) = (MockServer::start().await, MockServer::start().await);
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500))
        .expect(1)
        .mount(&failing)
        .await;
    Mock::given(method("POST"))
        .respond_with(message_response())
        .mount(&fallback)
        .await;
    let deployment = |group: &str, upstream: &MockServer| {
        json!({"model_name": group, "litellm_params": {
            "model": "anthropic/test-model", "api_key": "test-key", "api_base": upstream.uri()}})
    };
    let app = support::app_with_models(
        json!([
            deployment("public/model", &failing),
            deployment("backup", &fallback)
        ]),
        json!({"num_retries": 0, "fallbacks": [{"public/model": ["backup"]}]}),
    );

    let response = support::post(
        app,
        "/v1/messages",
        messages_request("public/model", with_param(params, "max_tokens", json!(16))),
    )
    .await;

    assert_eq!(response.status().as_u16(), status);
    assert_eq!(
        fallback.received_requests().await.unwrap().len(),
        fallback_calls
    );
}

const FIRST_EVENT: &str = "event: message_start\ndata: {}\n\n";

/// A stream of `public/model`, whose deployment retries `num_retries` times and whose provider
/// sends one event and then drops the connection, never to answer again.
async fn broken_stream(num_retries: u32) -> axum::response::Response {
    let base = support::truncating_upstream(FIRST_EVENT).await;
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "public/model", "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16, "stream": true})
            .to_string(),
        ))
        .unwrap();
    support::app_with_litellm_params(
        "anthropic/test-model",
        &base,
        json!({"num_retries": num_retries}),
    )
    .oneshot(request)
    .await
    .unwrap()
}

#[tokio::test]
async fn a_stream_that_breaks_with_no_attempt_left_to_answer_ends_with_an_sse_error_frame() {
    let response = broken_stream(0).await;

    assert_eq!(response.status(), 200);
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let text = std::str::from_utf8(&body).unwrap();
    let frame = text
        .strip_prefix(FIRST_EVENT)
        .and_then(|rest| rest.strip_prefix("event: error\ndata: "))
        .unwrap_or_else(|| panic!("the delivered event then one error frame, got {text:?}"));
    let error: serde_json::Value = serde_json::from_str(frame.trim_end()).unwrap();
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["type"], "api_error");
}

#[tokio::test]
async fn a_stream_that_breaks_before_content_and_is_not_answered_for_ends_on_an_error_answer() {
    let response = broken_stream(1).await;

    let routed: Vec<(&str, &str)> = [
        "x-litellm-model-group",
        "x-litellm-attempted-retries",
        "x-litellm-attempted-fallbacks",
    ]
    .into_iter()
    .filter_map(|name| Some((name, response.headers().get(name)?.to_str().ok()?)))
    .collect();
    assert_eq!(
        (response.status().as_u16(), routed),
        (
            500,
            vec![
                ("x-litellm-model-group", "public/model"),
                ("x-litellm-attempted-retries", "0"),
                ("x-litellm-attempted-fallbacks", "0"),
            ]
        )
    );
    let error = support::json(response).await;
    assert_eq!(
        (&error["type"], &error["error"]["type"]),
        (&json!("error"), &json!("api_error"))
    );
}

/// The Python proxy answers a provider's 413 as a 400 `invalid_request_error`, and a 408 with
/// the type `api_error`. The gateway answers what the provider said.
#[rstest]
#[case::too_large(413, "request_too_large")]
#[case::timed_out(408, "timeout_error")]
#[tokio::test]
async fn a_providers_refusal_is_answered_with_its_own_status_and_error_type(
    #[case] status: u16,
    #[case] error_type: &str,
) {
    let upstream = MockServer::start().await;
    let error = json!({"type": "error", "error": {"type": error_type, "message": "refused"}});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(status).set_body_json(error.clone()))
        .mount(&upstream)
        .await;
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(json!({
            "model": "public/model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
        }).to_string()))
        .unwrap();

    let response = support::app_with_litellm_params(
        "anthropic/test-model",
        &upstream.uri(),
        json!({"num_retries": 0}),
    )
    .oneshot(request)
    .await
    .unwrap();

    assert_eq!(
        (response.status().as_u16(), support::json(response).await),
        (status, error)
    );
}

#[rstest]
#[tokio::test]
async fn hosted_provider_failure_preserves_status_body_and_request_id() {
    let upstream = MockServer::start().await;
    let error =
        json!({"type": "error", "error": {"type": "rate_limit_error", "message": "retry later"}});
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(429).set_body_json(error.clone()))
        .expect(3)
        .mount(&upstream)
        .await;
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .header("x-request-id", "host-http-request")
        .body(Body::from(json!({
            "model": "public/model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
        }).to_string()))
        .unwrap();
    let response = support::app("anthropic/test-model", &upstream.uri())
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), 429);
    let body = support::json(response).await;
    assert_eq!(body["type"], error["type"]);
    assert_eq!(body["error"], error["error"]);
    assert_eq!(body["request_id"], "host-http-request");
}

#[rstest]
#[case::completion(false)]
#[case::streaming(true)]
#[tokio::test]
async fn openrouter_receives_native_messages_headers_and_its_deployment_bearer(
    #[case] streaming: bool,
) {
    let upstream = MockServer::start().await;
    let message = json!({"id": "msg_test", "type": "message", "role": "assistant", "model": "anthropic/test-model", "content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn", "stop_sequence": null, "usage": {"input_tokens": 1, "output_tokens": 1, "cost": 0.001, "cost_details": "unexpected"}, "openrouter_metadata": {"provider": "test-provider"}});
    let sse = "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"cost\":0.001}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    let template = if streaming {
        ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
    } else {
        ResponseTemplate::new(200).set_body_json(message.clone())
    };
    Mock::given(method("POST"))
        .and(path("/api/v1/messages"))
        .and(header("authorization", "Bearer test-key"))
        .and(header("anthropic-beta", "test-feature"))
        .and(header("anthropic-version", "test-version"))
        .and(header("x-openrouter-metadata", "enabled"))
        .and(body_json(json!({"model": "anthropic/test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "stream": streaming, "provider": {"order": ["test-provider"]}})))
        .respond_with(template).expect(1).mount(&upstream).await;
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .header("anthropic-beta", "test-feature")
        .header("anthropic-version", "test-version")
        .header("x-openrouter-metadata", "enabled")
        .header("x-api-key", "proxy-key")
        .header("authorization", "Bearer proxy-key")
        .body(Body::from(json!({"model": "public/model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "stream": streaming, "provider": {"order": ["test-provider"]}}).to_string())).unwrap();
    let response = support::app(
        "openrouter/anthropic/test-model",
        &format!("{}/api/v1", upstream.uri()),
    )
    .oneshot(request)
    .await
    .unwrap();
    assert_eq!(response.status(), 200);
    if streaming {
        assert_eq!(to_bytes(response.into_body(), 4096).await.unwrap(), sse);
    } else {
        let served = message
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, value)| match name.as_str() {
                "model" => (name.clone(), json!("public/model")),
                _ => (name.clone(), value.clone()),
            })
            .collect();
        assert_eq!(support::json(response).await, Value::Object(served));
    }
    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    assert!(!requests[0].headers.contains_key("x-api-key"));
}

#[rstest]
#[tokio::test]
async fn the_body_is_read_as_json_whatever_the_content_type(
    #[values(None, Some("application/json"), Some("text/plain"))] content_type: Option<&str>,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(message_response())
        .expect(1)
        .mount(&upstream)
        .await;
    let request = Request::post("/v1/messages");
    let request = match content_type {
        Some(content_type) => request.header("content-type", content_type),
        None => request,
    };
    let response = support::app("anthropic/test-model", &upstream.uri())
        .oneshot(
            request
                .body(Body::from(
                    messages_request("public/model", json!({"max_tokens": 16})).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
}

/// The custom headers a served `/v1/messages` response carries: the deployment's model, the
/// provider's headers, and for a stream, whose response Python builds from the stream's hidden
/// params, the api base.
#[rstest]
#[case::complete(false)]
#[case::stream(true)]
#[tokio::test]
async fn a_served_response_carries_the_custom_headers_python_sends_for_it(#[case] streaming: bool) {
    let upstream = MockServer::start().await;
    let template = if streaming {
        ResponseTemplate::new(200).set_body_raw(MESSAGE_SSE, "text/event-stream")
    } else {
        ResponseTemplate::new(200).set_body_json(json!({"id": "msg_test", "type": "message",
            "role": "assistant", "model": "test-model", "content": [], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}}))
    };
    Mock::given(method("POST"))
        .respond_with(template.insert_header("x-request-id", "req_up"))
        .mount(&upstream)
        .await;
    let response = support::post(
        support::app("anthropic/test-model", &upstream.uri()),
        "/v1/messages",
        json!({"model": "public/model", "max_tokens": 16, "stream": streaming,
            "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    let sent = |name: &str| {
        response
            .headers()
            .get(name)
            .map(|value| value.to_str().unwrap().to_owned())
    };
    let api_base = streaming.then(|| upstream.uri());
    let provider = Some("req_up".to_owned());
    assert_eq!(
        (
            sent("x-litellm-model-name"),
            sent("x-litellm-model-api-base"),
            sent("llm_provider-x-request-id"),
            sent("request-id"),
            sent("x-litellm-response-duration-ms").map(|ms| ms.parse::<f64>().is_ok()),
        ),
        (
            Some("anthropic/test-model".to_owned()),
            api_base,
            provider.clone(),
            provider,
            Some(true),
        )
    );
}

#[rstest]
#[case::complete(
    false,
    &[
        ("x-litellm-response-cost", "0.75"),
        ("x-litellm-response-cost-original", "0.75"),
        ("x-litellm-response-cost-discount-amount", "0.0"),
        ("x-litellm-response-cost-margin-amount", "0.0"),
        ("x-litellm-response-cost-margin-percent", "0.0"),
        ("x-litellm-response-cost-input", "0.5"),
        ("x-litellm-response-cost-output", "0.25"),
        ("x-litellm-response-cost-tool-usage", "0.0"),
    ]
)]
#[case::stream(true, &[])]
#[tokio::test]
async fn a_priced_answer_carries_its_cost(
    #[case] streaming: bool,
    #[case] expected: &[(&str, &str)],
) {
    let upstream = MockServer::start().await;
    let template = if streaming {
        ResponseTemplate::new(200).set_body_raw(MESSAGE_SSE, "text/event-stream")
    } else {
        message_response()
    };
    Mock::given(method("POST"))
        .respond_with(template)
        .mount(&upstream)
        .await;
    let (app, gateway) =
        support::app_and_gateway("anthropic/test-model", &upstream.uri(), json!({}));
    gateway.install(support::cost_map(json!({"test-model": {
        "litellm_provider": "anthropic",
        "input_cost_per_token": 0.5,
        "output_cost_per_token": 0.25,
    }})));
    let response = support::post(
        app,
        "/v1/messages",
        json!({"model": "public/model", "max_tokens": 16, "stream": streaming,
            "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    let sent: Vec<(String, String)> = response
        .headers()
        .iter()
        .filter(|(name, _)| name.as_str().starts_with("x-litellm-response-cost"))
        .map(|(name, value)| (name.to_string(), value.to_str().unwrap().to_owned()))
        .collect();
    let expected: Vec<(String, String)> = expected
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect();
    assert_eq!(sent, expected);
}

/// A `/v1/messages` call the provider fails carries the zero cost and the attempt's timeout the
/// proxy's handler adds, and none of the provider's headers.
#[tokio::test]
async fn a_provider_error_carries_the_proxys_error_headers() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(400)
                .set_body_json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": "no"}}))
                .insert_header("x-request-id", "req_up"),
        )
        .mount(&upstream)
        .await;
    let response = support::post(
        support::app("anthropic/test-model", &upstream.uri()),
        "/v1/messages",
        json!({"model": "public/model", "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    let sent = |name: &str| {
        response
            .headers()
            .get(name)
            .map(|value| value.to_str().unwrap().to_owned())
    };
    assert_eq!(
        (
            response.status().as_u16(),
            sent("x-litellm-response-cost"),
            sent("x-litellm-timeout"),
            sent("llm_provider-x-request-id"),
        ),
        (400, Some("0".to_owned()), Some("5.0".to_owned()), None)
    );
}

/// A stream that fails before content and is taken over by the group's next `order`, whose own
/// error ends the call, answers with the timeout of that deployment, which raised the error, as
/// Python's handler reads the `timeout` `utils.client` stamped on it, and keeps the routing of the
/// stream that failed.
#[tokio::test]
async fn a_take_over_that_ends_on_its_own_error_names_the_timeout_of_the_deployment_that_raised_it()
{
    let streamed = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"boom\"}}\n\n",
            "text/event-stream",
        ))
        .mount(&streamed)
        .await;
    let next = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500).set_body_json(
            json!({"type": "error", "error": {"type": "api_error", "message": "down"}}),
        ))
        .mount(&next)
        .await;
    let deployment = |id: &str, api_base: String, order: u32, timeout: u32| {
        json!({"model_name": "public/model", "model_info": {"id": id},
            "litellm_params": {"model": "anthropic/test-model", "api_base": api_base,
                "api_key": "test-key", "order": order, "timeout": timeout}})
    };
    let app = support::app_with_models(
        json!([
            deployment("streamed", streamed.uri(), 1, 5),
            deployment("next", next.uri(), 2, 7),
        ]),
        json!({"num_retries": 0}),
    );

    let response = support::post(
        app,
        "/v1/messages",
        json!({"model": "public/model", "max_tokens": 16, "stream": true,
            "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;

    let sent = |name: &str| {
        response
            .headers()
            .get(name)
            .map(|value| value.to_str().unwrap().to_owned())
    };
    assert_eq!(
        (
            response.status().as_u16(),
            sent("x-litellm-timeout"),
            sent("x-litellm-model-id"),
            next.received_requests().await.unwrap().len(),
        ),
        (500, Some("7.0".to_owned()), Some("streamed".to_owned()), 1)
    );
}

#[rstest]
#[tokio::test]
async fn azure_ai_keeps_the_inline_tools_beta_and_the_tool_it_adds_under_drop_params() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/anthropic/v1/messages"))
        .respond_with(message_response())
        .expect(1)
        .mount(&upstream)
        .await;
    let (app, gateway) = support::app_and_gateway(
        "azure_ai/claude-test-model",
        &upstream.uri(),
        json!({"model": "azure_ai/claude-test-model", "drop_params": true}),
    );
    gateway.install(support::cost_map(json!({"claude-test-model": {
        "litellm_provider": "azure_ai",
        "supports_mid_conversation_system": true,
    }})));
    let tool_addition = json!({"role": "system", "content": [{"type": "tool_addition", "tool": {
        "type": "tool_definition",
        "definition": {"name": "lookup", "description": "Looks something up.", "input_schema": {"type": "object"}},
    }}]});
    let messages = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        tool_addition,
        {"role": "user", "content": "use lookup"},
    ]);
    let request = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .header(
            "anthropic-beta",
            "unknown-beta-2020-01-01,inline-tools-2026-09-15",
        )
        .header("authorization", "Bearer proxy-key")
        .body(Body::from(
            json!({"model": "public/model", "messages": messages, "max_tokens": 16}).to_string(),
        ))
        .unwrap();

    let response = app.oneshot(request).await.unwrap();

    assert_eq!(response.status(), 200, "{}", support::json(response).await);
    let sent = &upstream.received_requests().await.unwrap()[0];
    assert_eq!(
        sent.body_json::<Value>().unwrap()["messages"][2],
        tool_addition
    );
    assert_eq!(sent.headers["anthropic-beta"], "inline-tools-2026-09-15");
}
