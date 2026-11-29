mod support;

use std::time::Duration;

use axum::Router;
use litellm_http::Client;
use rstest::rstest;
use serde_json::{Value, json};
use tokio::{net::TcpListener, sync::oneshot, time::timeout};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, header, method, path},
};

async fn post(app: Router, path: &str, body: &str) -> (u16, String) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (shutdown, stopped) = oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stopped.await;
            })
            .await
    });

    let response = Client::for_test()
        .post(format!("http://{address}{path}"))
        .timeout(Duration::from_secs(5))
        .header("content-type", "application/json")
        .body(body.to_owned())
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = response.text().await.unwrap();
    println!("POST {path} returned {status} {body}");

    shutdown.send(()).unwrap();
    timeout(Duration::from_secs(5), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    (status, body)
}

struct DecisionCase {
    route: &'static str,
    deployment_model: &'static str,
    body: &'static str,
    upstream_path: &'static str,
    auth_header: &'static str,
    auth_value: &'static str,
    upstream_body: Value,
    upstream_response: Value,
    expected_answers: Value,
}

#[rstest]
#[case::decisions_openai(
    DecisionCase {
        route: "/decisions",
        deployment_model: "openai/test-model",
        body: r#"{"model":"public/model","input":"Input","questions":[{"type":"predicate","name":"urgent","instructions":"Urgent?"},{"type":"predicate","name":"positive","instructions":"Positive?"}]}"#,
        upstream_path: "/v1/decisions",
        auth_header: "authorization",
        auth_value: "Bearer test-key",
        upstream_body: json!({"model":"test-model","input":"Input","questions":[{"type":"predicate","name":"urgent","instructions":"Urgent?"},{"type":"predicate","name":"positive","instructions":"Positive?"}]}),
        upstream_response: json!({"model":"provider-model","answers":[{"type":"predicate","name":"positive","probability":0.8},{"type":"predicate","name":"urgent","probability":0.3}],"usage":{"input_tokens":10,"output_tokens":3,"input_tokens_details":{"cached_tokens":1},"output_tokens_details":{"reasoning_tokens":0}}}),
        expected_answers: json!([{"type":"predicate","name":"urgent","probability":0.3},{"type":"predicate","name":"positive","probability":0.8}]),
    }
)]
#[case::versioned_decisions_gemini(
    DecisionCase {
        route: "/v1/decisions",
        deployment_model: "gemini/test-model",
        body: r#"{"model":"public/model","input":"Input","questions":[{"type":"predicate","name":"urgent","instructions":"Urgent?"},{"type":"predicate","name":"positive","instructions":"Positive?"}]}"#,
        upstream_path: "/v1beta/decisions",
        auth_header: "x-goog-api-key",
        auth_value: "test-key",
        upstream_body: json!({"model":"test-model","input":[{"type":"text","text":"Input"}],"questions":{"positive":{"type":"noul","instructions":"Positive?"},"urgent":{"type":"noul","instructions":"Urgent?"}}}),
        upstream_response: json!({"answers":{"urgent":{"type":"noul","noul":0.3},"positive":{"type":"noul","noul":0.8}},"usage":{"total_input_tokens":10,"total_output_tokens":3}}),
        expected_answers: json!([{"type":"predicate","name":"urgent","probability":0.3},{"type":"predicate","name":"positive","probability":0.8}]),
    }
)]
#[case::systemone_openai(
    DecisionCase {
        route: "/systemone",
        deployment_model: "openai/test-model",
        body: r#"{"model":"public/model","state":"Input","questions":{"urgent":{"type":"noul","instructions":"Urgent?"},"positive":{"type":"noul","instructions":"Positive?"}}}"#,
        upstream_path: "/v1/decisions",
        auth_header: "authorization",
        auth_value: "Bearer test-key",
        upstream_body: json!({"model":"test-model","input":"Input","questions":[{"type":"predicate","name":"positive","instructions":"Positive?"},{"type":"predicate","name":"urgent","instructions":"Urgent?"}]}),
        upstream_response: json!({"model":"provider-model","answers":[{"type":"predicate","name":"urgent","probability":0.3},{"type":"predicate","name":"positive","probability":0.8}],"usage":{"input_tokens":10,"output_tokens":3}}),
        expected_answers: json!({"positive":{"type":"noul","noul":0.8},"urgent":{"type":"noul","noul":0.3}}),
    }
)]
#[case::versioned_systemone_gemini(
    DecisionCase {
        route: "/v1/systemone",
        deployment_model: "gemini/test-model",
        body: r#"{"model":"public/model","state":"Input","questions":{"urgent":{"type":"noul","instructions":"Urgent?"},"positive":{"type":"noul","instructions":"Positive?"}}}"#,
        upstream_path: "/v1beta/decisions",
        auth_header: "x-goog-api-key",
        auth_value: "test-key",
        upstream_body: json!({"model":"test-model","input":[{"type":"text","text":"Input"}],"questions":{"positive":{"type":"noul","instructions":"Positive?"},"urgent":{"type":"noul","instructions":"Urgent?"}}}),
        upstream_response: json!({"answers":{"urgent":{"type":"noul","noul":0.3},"positive":{"type":"noul","noul":0.8}},"usage":{"total_input_tokens":10,"total_output_tokens":3}}),
        expected_answers: json!({"positive":{"type":"noul","noul":0.8},"urgent":{"type":"noul","noul":0.3}}),
    }
)]
#[tokio::test]
async fn decision_aliases_transform_both_public_shapes_for_openai_and_gemini(
    #[case] case: DecisionCase,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(case.upstream_path))
        .and(header(case.auth_header, case.auth_value))
        .and(body_json(case.upstream_body))
        .respond_with(ResponseTemplate::new(200).set_body_json(case.upstream_response))
        .expect(1)
        .mount(&upstream)
        .await;

    let app = support::app(case.deployment_model, &upstream.uri());
    let (status, response) = post(app, case.route, case.body).await;
    assert_eq!(status, 200);
    let response: Value = serde_json::from_str(&response).unwrap();
    assert_eq!(response["model"], "public/model");
    assert_eq!(response["answers"], case.expected_answers);
    assert_eq!(response["usage"]["input_tokens"], 10);
    assert_eq!(response["usage"]["output_tokens"], 3);
    assert_eq!(upstream.received_requests().await.unwrap().len(), 1);
}

#[rstest]
#[case::decisions("/decisions", r#"{"model":"public/model","input":"Input"}"#)]
#[case::systemone("/v1/systemone", r#"{"model":"public/model","state":"State"}"#)]
#[tokio::test]
async fn decision_routes_reject_missing_questions(#[case] path: &str, #[case] body: &str) {
    let app = support::app("public/model", "http://127.0.0.1:9");
    let (status, _) = post(app, path, body).await;
    assert_eq!(status, 400);
}

#[rstest]
#[case::object_questions_for_decisions(
    "/decisions",
    r#"{"model":"public/model","input":"Input","questions":{"urgent":{"type":"predicate"}}}"#
)]
#[case::array_questions_for_systemone(
    "/systemone",
    r#"{"model":"public/model","state":"State","questions":[{"type":"noul"}]}"#
)]
#[case::missing_decisions_input(
    "/v1/decisions",
    r#"{"model":"public/model","questions":[{"type":"predicate"}]}"#
)]
#[case::missing_systemone_state(
    "/v1/systemone",
    r#"{"model":"public/model","questions":{"urgent":{"type":"noul"}}}"#
)]
#[tokio::test]
async fn decision_routes_reject_wrong_question_shapes_and_missing_values(
    #[case] path: &str,
    #[case] body: &str,
) {
    let app = support::app("public/model", "http://127.0.0.1:9");
    let (status, _) = post(app, path, body).await;
    assert_eq!(status, 400);
}
