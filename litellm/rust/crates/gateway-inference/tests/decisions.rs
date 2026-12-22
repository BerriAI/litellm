mod support;

use std::collections::BTreeSet;

use axum::{body::Body, http::Request};
use rstest::rstest;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, body_partial_json, header, method, path},
};

fn systemone_body() -> Value {
    json!({
        "model": "public/model",
        "state": "the ticket",
        "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    })
}

#[rstest]
#[case::versioned("/v1/systemone")]
#[case::bare("/systemone")]
#[tokio::test]
async fn a_system_one_call_reaches_the_deployment_and_answers_in_system_one(#[case] route: &str) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .and(header("authorization", "Bearer test-key"))
        .and(body_json(json!({
            "model": "judge-1",
            "state": "the ticket",
            "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "judge-1",
            "answers": {"urgent": {"type": "noul", "noul": 0.8}},
            "usage": {"input_tokens": 9, "output_tokens": 2},
        })))
        .expect(1)
        .mount(&upstream)
        .await;

    let response = support::post(
        support::app("hosted_vllm/judge-1", &upstream.uri()),
        route,
        systemone_body(),
    )
    .await;

    assert_eq!(response.status(), 200);
    let answered = support::json(response).await;
    assert_eq!(
        (&answered["model"], &answered["answers"]),
        (
            &json!("public/model"),
            &json!({"urgent": {"type": "noul", "noul": 0.8}})
        )
    );
}

#[rstest]
#[case::versioned("/v1/decisions")]
#[case::bare("/decisions")]
#[tokio::test]
async fn an_openai_call_answers_in_the_openai_format(#[case] route: &str) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/decisions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "gpt-decide",
            "answers": [{"type": "predicate", "name": null, "probability": 0.75}],
            "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        })))
        .expect(1)
        .mount(&upstream)
        .await;

    let response = support::post(
        support::app("openai/gpt-decide", &upstream.uri()),
        route,
        json!({
            "model": "public/model",
            "input": "the ticket",
            "questions": [{"type": "predicate", "instructions": "Is it urgent?"}],
        }),
    )
    .await;

    assert_eq!(response.status(), 200);
    let answered = support::json(response).await;
    assert_eq!(
        (&answered["model"], &answered["answers"][0]["probability"]),
        (&json!("public/model"), &json!(0.75))
    );
}

#[rstest]
#[tokio::test]
async fn a_limit_only_the_catalog_sets_is_counted_and_told() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "gpt-decide",
            "answers": [{"type": "predicate", "name": null, "probability": 0.75}],
            "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        })))
        .mount(&upstream)
        .await;
    let (app, gateway) = support::app_and_gateway("openai/gpt-decide", &upstream.uri(), json!({}));
    gateway.install(support::cost_map(json!({"gpt-decide": {
        "litellm_provider": "openai", "mode": "decisions", "tpm": 1000, "rpm": 10,
    }})));

    let response = support::post(app, "/v1/decisions", openai_body()).await;

    assert_eq!(response.status(), 200);
    let told = |name: &str| response.headers()[name].to_str().unwrap().to_owned();
    assert_eq!(
        [
            told("x-ratelimit-remaining-tokens"),
            told("x-ratelimit-limit-tokens"),
            told("x-ratelimit-remaining-requests"),
            told("x-ratelimit-limit-requests"),
        ],
        ["995", "1000", "9", "10"]
    );
}

#[rstest]
#[case::read_by_the_providers_config("openrouter/acme/judge", Some("0.0042"), None)]
#[case::told_by_fireworks("fireworks_ai/judge", None, None)]
#[case::shown_to_the_caller("hosted_vllm/judge", None, Some("0.0"))]
#[tokio::test]
async fn a_cost_the_provider_reports_is_told_as_python_tells_it(
    #[case] model: &str,
    #[case] stated: Option<&str>,
    #[case] adjustment: Option<&str>,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "judge-1",
            "answers": {"urgent": {"type": "noul", "noul": 0.75}},
            "usage": {"input_tokens": 1000, "output_tokens": 10, "cost": 0.0042},
        })))
        .mount(&upstream)
        .await;

    let response = support::post(
        support::app(model, &upstream.uri()),
        "/v1/systemone",
        systemone_body(),
    )
    .await;

    assert_eq!(response.status(), 200);
    let told = |name: &str| Some(response.headers().get(name)?.to_str().unwrap());
    assert_eq!(
        [
            "x-litellm-response-cost",
            "x-litellm-response-cost-original",
            "x-litellm-response-cost-discount-amount",
            "x-litellm-response-cost-margin-amount",
            "x-litellm-response-cost-margin-percent",
            "x-litellm-response-cost-input",
            "x-litellm-response-cost-output",
            "x-litellm-response-cost-tool-usage",
            "llm_provider-x-litellm-response-cost",
        ]
        .map(told),
        [
            Some("0.0042"),
            Some("0.0042"),
            adjustment,
            adjustment,
            adjustment,
            Some("0.0"),
            Some("0.0042"),
            Some("0.0"),
            stated,
        ]
    );
}

fn openai_body() -> Value {
    json!({
        "model": "public/model",
        "input": "the ticket",
        "questions": [{"type": "predicate", "instructions": "Is it urgent?"}],
    })
}

fn with_call_settings(body: Value) -> Value {
    let Value::Object(body) = body else {
        unreachable!()
    };
    Value::Object(
        body.into_iter()
            .chain(
                json!({
                    "drop_params": false,
                    "metadata": {"trace": "t1"},
                    "litellm_metadata": {"trace": "t1"},
                    "user": "end-user",
                    "timeout": 30,
                    "stream": true,
                    "tags": [],
                    "fallbacks": [],
                    "num_retries": 0,
                    "model_info": {"id": "caller-chosen"},
                    "use_litellm_proxy": true,
                })
                .as_object()
                .cloned()
                .unwrap(),
            )
            .collect(),
    )
}

#[rstest]
#[case::systemone_no_questions(
    "/v1/systemone",
    json!({"model": "public/model", "state": "s", "questions": {}}),
    "litellm.BadRequestError: Invalid Decisions request: questions must name at least 1 question"
)]
#[case::systemone_unreadable(
    "/v1/systemone",
    json!({"model": "public/model", "questions": "none"}),
    "litellm.BadRequestError: Invalid Decisions request: the body is not a request of its format: "
)]
#[case::openai_no_questions(
    "/v1/decisions",
    json!({"model": "public/model", "input": "s", "questions": []}),
    "litellm.BadRequestError: Invalid Decisions request: questions must name at least 1 question"
)]
#[case::openai_unreadable(
    "/v1/decisions",
    json!({"model": "public/model", "questions": [{"type": "predicate", "instructions": "?"}]}),
    "litellm.BadRequestError: Invalid Decisions request: the body is not a request of its format: missing field `input`"
)]
#[case::unsupported_params(
    "/v1/decisions",
    json!({"model": "public/model", "input": "s", "safety_identifier": "u1", "questions": [{"type": "predicate", "instructions": "?"}]}),
    "litellm.UnsupportedParamsError: hosted_vllm does not support parameters: ['safety_identifier']"
)]
#[tokio::test]
async fn an_invalid_decisions_request_is_a_400_without_a_provider_call(
    #[case] route: &str,
    #[case] body: Value,
    #[case] message_start: &str,
) {
    let upstream = MockServer::start().await;

    let response = support::post(
        support::app("hosted_vllm/judge-1", &upstream.uri()),
        route,
        body,
    )
    .await;

    assert_eq!(response.status(), 400);
    let error = support::json(response).await["error"].take();
    let message = error["message"].as_str().unwrap_or_default();
    assert!(message.starts_with(message_start), "{message}");
    assert_eq!(
        (&error["type"], &error["code"]),
        (&json!("invalid_request_error"), &json!("400"))
    );
    assert!(upstream.received_requests().await.unwrap().is_empty());
}

#[rstest]
#[case::systemone("hosted_vllm/judge-1", "/v1/systemone", systemone_body(), json!({"model": "judge-1", "answers": {"urgent": {"type": "noul", "noul": 0.8}}}), &["model", "questions", "state"])]
#[case::openai("openai/gpt-decide", "/v1/decisions", openai_body(), json!({"model": "gpt-decide", "answers": [{"type": "predicate", "name": null, "probability": 0.75}], "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5}}), &["input", "model", "questions"])]
#[tokio::test]
async fn the_proxys_call_settings_are_read_by_the_proxy_and_never_sent_upstream(
    #[case] model: &str,
    #[case] route: &str,
    #[case] body: Value,
    #[case] answer: Value,
    #[case] sent_fields: &[&str],
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(answer))
        .expect(1)
        .mount(&upstream)
        .await;

    let response = support::post(
        support::app(model, &upstream.uri()),
        route,
        with_call_settings(body),
    )
    .await;

    assert_eq!(response.status(), 200);
    assert_eq!(
        response.headers()["content-type"].to_str().unwrap(),
        "application/json"
    );
    let sent: Value = upstream.received_requests().await.unwrap()[0]
        .body_json()
        .unwrap();
    assert_eq!(
        sent.as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        sent_fields.iter().copied().collect::<BTreeSet<_>>()
    );
}

#[rstest]
#[case::the_deployments_alone(json!({}), Some("deployment"), None)]
#[case::the_requests_in_place_of_the_deployments(json!({"extra_headers": {"x-request": "request"}}), None, Some("request"))]
#[case::none_when_the_request_sends_null(json!({"extra_headers": null}), None, None)]
#[tokio::test]
async fn a_requests_extra_headers_replace_the_deployments_and_client_headers_stay_behind(
    #[case] request_settings: Value,
    #[case] deployment_header: Option<&str>,
    #[case] request_header: Option<&str>,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "judge-1",
            "answers": {"urgent": {"type": "noul", "noul": 0.8}},
        })))
        .expect(1)
        .mount(&upstream)
        .await;
    let Value::Object(body) = systemone_body() else {
        unreachable!()
    };
    let body: serde_json::Map<String, Value> = body
        .into_iter()
        .chain(request_settings.as_object().cloned().unwrap())
        .collect();
    let request = Request::post("/v1/systemone")
        .header("content-type", "application/json")
        .header("x-client", "client")
        .body(Body::from(Value::Object(body).to_string()))
        .unwrap();

    let response = support::app_forwarding_client_headers(
        "hosted_vllm/judge-1",
        &upstream.uri(),
        json!({"extra_headers": {"x-deployment": "deployment"}}),
        true,
    )
    .oneshot(request)
    .await
    .unwrap();

    assert_eq!(response.status(), 200);
    let sent = &upstream.received_requests().await.unwrap()[0];
    let received = |name: &str| sent.headers.get(name).map(|value| value.to_str().unwrap());
    assert_eq!(
        (
            received("x-deployment"),
            received("x-request"),
            received("x-client")
        ),
        (deployment_header, request_header, None)
    );
}

#[rstest]
#[tokio::test]
async fn an_upstream_failure_keeps_its_status_in_an_openai_envelope() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(503).set_body_string("down"))
        .mount(&upstream)
        .await;

    let response = support::post(
        support::app("hosted_vllm/judge-1", &upstream.uri()),
        "/v1/systemone",
        systemone_body(),
    )
    .await;

    assert_eq!(response.status(), 503);
    assert_eq!(
        support::json(response).await,
        json!({"error": {
            "message": "litellm.ServiceUnavailableError: ServiceUnavailableError: Hosted_vllmException - down",
            "type": "internal_server_error",
            "param": null,
            "code": "503",
        }})
    );
}

#[rstest]
#[tokio::test]
async fn a_fallback_target_sends_its_own_body_params() {
    let failing = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&failing)
        .await;
    let backup = MockServer::start().await;
    Mock::given(method("POST"))
        .and(body_json(json!({
            "model": "judge-2",
            "state": "the shorter ticket",
            "questions": {"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "judge-2",
            "answers": {"urgent": {"type": "noul", "noul": 0.4}},
        })))
        .expect(1)
        .mount(&backup)
        .await;
    let app = support::app_with_models(
        json!([
            {"model_name": "public/model", "litellm_params": {"model": "hosted_vllm/judge-1", "api_base": format!("{}/v1", failing.uri()), "api_key": "test-key"}},
            {"model_name": "backup", "litellm_params": {"model": "hosted_vllm/judge-2", "api_base": format!("{}/v1", backup.uri()), "api_key": "test-key"}},
        ]),
        json!({
            "num_retries": 0,
            "fallbacks": [{"public/model": [{"model": "backup", "state": "the shorter ticket"}]}],
        }),
    );

    let response = support::post(app, "/v1/systemone", systemone_body()).await;

    assert_eq!(response.status(), 200);
    assert_eq!(
        support::json(response).await["answers"]["urgent"]["noul"],
        json!(0.4)
    );
}

#[rstest]
#[case::a_full_context_window(
    r#"{"error":{"message":"This model's maximum context length is 10","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#,
    0.4
)]
#[case::another_bad_request(r#"{"error":{"message":"bad"}}"#, 0.6)]
#[tokio::test]
async fn a_full_context_window_takes_its_own_fallback(#[case] refused: &str, #[case] noul: f64) {
    let failing = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_string(refused))
        .mount(&failing)
        .await;
    let answering = MockServer::start().await;
    for (model, noul) in [("long", 0.4), ("backup", 0.6)] {
        Mock::given(body_partial_json(json!({"model": model})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": model,
                "answers": {"urgent": {"type": "noul", "noul": noul}},
            })))
            .mount(&answering)
            .await;
    }
    let deployment = |name: &str, model: &str, upstream: &MockServer| {
        json!({"model_name": name, "litellm_params": {
            "model": format!("hosted_vllm/{model}"), "api_base": format!("{}/v1", upstream.uri()), "api_key": "test-key",
        }})
    };
    let app = support::app_with_models(
        json!([
            deployment("public/model", "judge-1", &failing),
            deployment("long", "long", &answering),
            deployment("backup", "backup", &answering),
        ]),
        json!({
            "num_retries": 0,
            "context_window_fallbacks": [{"public/model": ["long"]}],
            "fallbacks": [{"public/model": ["backup"]}],
        }),
    );

    let response = support::post(app, "/v1/systemone", systemone_body()).await;

    assert_eq!(response.status(), 200);
    assert_eq!(
        support::json(response).await["answers"]["urgent"]["noul"],
        json!(noul)
    );
}

#[rstest]
#[case::the_deployments_when_the_request_sends_none(json!({}), "deployment-key")]
#[case::the_requests_over_the_deployments(json!({"prompt_cache_key": "request-key"}), "request-key")]
#[tokio::test]
async fn a_deployments_decisions_params_sit_beneath_the_requests(
    #[case] request: Value,
    #[case] sent_key: &str,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "gpt-decide",
            "answers": [{"type": "predicate", "name": null, "probability": 0.75}],
            "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        })))
        .expect(1)
        .mount(&upstream)
        .await;
    let mut body = openai_body();
    body.as_object_mut()
        .unwrap()
        .extend(request.as_object().unwrap().clone());

    let response = support::post(
        support::app_with_litellm_params(
            "openai/gpt-decide",
            &upstream.uri(),
            json!({"prompt_cache_key": "deployment-key", "safety_identifier": "deployment-user"}),
        ),
        "/v1/decisions",
        body,
    )
    .await;

    assert_eq!(response.status(), 200);
    let sent: Value = upstream.received_requests().await.unwrap()[0]
        .body_json()
        .unwrap();
    assert_eq!(sent["prompt_cache_key"], json!(sent_key));
    assert_eq!(sent["safety_identifier"], json!("deployment-user"));
}
