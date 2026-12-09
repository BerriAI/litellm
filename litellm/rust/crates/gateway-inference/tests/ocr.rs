mod support;

use axum::{body::Body, http::Request};
use litellm_gateway_inference::Error;
use litellm_llms::base_llm::ocr::{error::Error as OcrError, transformation::decode_request_value};
use litellm_llms_types::formats::ocr::OcrDocument;
use rstest::rstest;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, header, method, path},
};

const DOCUMENT: &str = "data:application/pdf;base64,YWJj";

#[rstest]
#[case("/ocr", false)]
#[case("/v1/ocr", true)]
#[tokio::test]
async fn json_and_multipart_reach_ocr_with_the_deployment(
    #[case] route: &str,
    #[case] multipart: bool,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/ocr"))
        .and(header("authorization", "Bearer test-key"))
        .and(body_json(json!({"model": "test-ocr", "document": {"type": "document_url", "document_url": DOCUMENT}, "pages": [0]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"pages": [{"index": 0, "markdown": "recognized text"}]})))
        .expect(1).mount(&upstream).await;
    let app = support::app("mistral/test-ocr", &upstream.uri());
    let response = if multipart {
        let body = "--boundary\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\npublic/model\r\n--boundary\r\nContent-Disposition: form-data; name=\"pages\"\r\n\r\n[0]\r\n--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.pdf\"\r\nContent-Type: application/pdf\r\n\r\nabc\r\n--boundary--\r\n";
        app.oneshot(
            Request::post(route)
                .header("content-type", "multipart/form-data; boundary=boundary")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap()
    } else {
        support::post(app, route, json!({"model": "public/model", "document": {"type": "document_url", "document_url": DOCUMENT}, "pages": [0]})).await
    };
    assert_eq!(response.status(), 200);
    let body = support::json(response).await;
    assert_eq!(body["pages"][0]["markdown"], "recognized text");
    assert_eq!(body["model"], "test-ocr");
}

#[rstest]
#[case(None, true)]
#[case(Some("litellm"), false)]
#[tokio::test]
async fn native_format_header_is_used_unless_the_body_overrides_it(
    #[case] format: Option<&str>,
    #[case] native: bool,
) {
    let upstream = MockServer::start().await;
    let payload = json!({"pages": [{"index": 0, "markdown": "text"}], "provider_only": true});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(payload.clone()))
        .expect(1)
        .mount(&upstream)
        .await;
    let body = json!({"model": "public/model", "document": {"type": "document_url", "document_url": DOCUMENT}, "req_format": format});
    let response = support::app("mistral/test-ocr", &upstream.uri())
        .oneshot(
            Request::post("/ocr")
                .header("x-req-format", " Native ")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body = support::json(response).await;
    if native {
        assert_eq!(body, payload);
    } else {
        assert_eq!(body["object"], "ocr");
        assert_eq!(
            body["pages"][0]["markdown"],
            payload["pages"][0]["markdown"]
        );
    }
}

#[tokio::test]
async fn ocr_keeps_upstream_status_in_an_openai_error_envelope() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).set_body_json(json!({"message": "busy"})))
        .expect(3)
        .mount(&upstream)
        .await;
    let response = support::post(support::app("mistral/test-ocr", &upstream.uri()), "/ocr",
        json!({"model": "public/model", "document": {"type": "document_url", "document_url": DOCUMENT}})).await;
    assert_eq!(response.status(), 429);
    let body = support::json(response).await;
    assert_eq!(body["error"]["code"], 429);
    assert!(body["error"]["message"].as_str().unwrap().contains("busy"));
}

#[rstest]
#[case(json!({"model": "public/model"}))]
#[case(json!({"model": "public/model", "document": "/etc/passwd"}))]
#[case(json!({"model": "missing", "document": {"type": "document_url", "document_url": DOCUMENT}}))]
#[tokio::test]
async fn invalid_ocr_requests_do_not_call_the_provider(#[case] body: Value) {
    let upstream = MockServer::start().await;
    let response = support::post(
        support::app("mistral/test-ocr", &upstream.uri()),
        "/ocr",
        body,
    )
    .await;
    assert_eq!(response.status(), 400);
    assert!(support::json(response).await["error"]["message"].is_string());
    assert!(upstream.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn malformed_multipart_uses_an_openai_error_envelope() {
    let route = "/v1/ocr";
    let upstream = MockServer::start().await;
    let response = support::app("mistral/test-ocr", &upstream.uri())
        .oneshot(
            Request::post(route)
                .header("content-type", "multipart/form-data")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let body = support::json(response).await;
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], 400);
    let error_message = body["error"]["message"].as_str().unwrap();
    assert!(!error_message.is_empty());
    assert!(upstream.received_requests().await.unwrap().is_empty());
}

#[rstest]
#[case::missing_document(
    "/v1/ocr", "mistral/test-ocr", "",
    Error::Ocr(decode_request_value::<OcrDocument>(Value::Null, "document").unwrap_err()),
)]
#[case::empty_document(
    "/v1/ocr",
    "mistral/test-ocr",
    "--test\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.pdf\"\r\n\r\n\r\n",
    Error::Ocr(OcrError::EmptyFile)
)]
#[tokio::test]
async fn upload_validation_errors_come_from_core(
    #[case] route: &str,
    #[case] model: &str,
    #[case] file: &str,
    #[case] error: Error,
) {
    let upstream = MockServer::start().await;
    let payload = format!(
        "--test\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\npublic/model\r\n{file}--test--\r\n"
    );
    let response = support::app(model, &upstream.uri())
        .oneshot(
            Request::post(route)
                .header("content-type", "multipart/form-data; boundary=test")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert_eq!(
        support::json(response).await,
        support::json(error.openai_response()).await
    );
    assert!(upstream.received_requests().await.unwrap().is_empty());
}

const GATEWAY_IDENTITY: [(&str, &str); 4] = [
    ("AZURE_TENANT_ID", "gateway-tenant"),
    ("AZURE_CLIENT_ID", "gateway-client"),
    ("AZURE_CLIENT_SECRET", "gateway-secret"),
    ("AZURE_AUTHORITY_HOST", "https://127.0.0.1:9"),
];

const GATEWAY_PROJECT: [(&str, &str); 1] = [("VERTEXAI_PROJECT", "gateway-project")];

const OTHER_TOKEN_ENDPOINT: &str = r#"{"client_email": "c@example.invalid", "private_key": "k", "token_uri": "https://127.0.0.1:7/token"}"#;
const MIXED: &str = "cannot be combined with host credentials";
const TOKEN_URI: &str = "token_uri must be the canonical Google OAuth token endpoint";
const KEY_PARSE: &str = "failed to parse PKCS#8 RSA key pair";

#[rstest]
#[case::caller_authority_with_gateway_identity(
    "azure_ai/test-ocr", json!({"azure_authority_host": "https://127.0.0.1:7"}), &GATEWAY_IDENTITY, true, 400, MIXED, 0
)]
#[case::caller_tenant_with_gateway_secret(
    "azure_ai/test-ocr", json!({"tenant_id": "t", "client_id": "c"}), &GATEWAY_IDENTITY, true, 400, MIXED, 0
)]
#[case::caller_vertex_credentials_with_other_token_endpoint(
    "vertex_ai/test-ocr", json!({"vertex_credentials": OTHER_TOKEN_ENDPOINT}), &GATEWAY_PROJECT, true, 400, TOKEN_URI, 0
)]
#[case::caller_vertex_credentials_with_opt_out(
    "vertex_ai/test-ocr", json!({"vertex_credentials": OTHER_TOKEN_ENDPOINT}), &GATEWAY_PROJECT, false, 500, KEY_PARSE, 0
)]
#[case::caller_vertex_credentials_with_google_token_endpoint(
    "vertex_ai/test-ocr",
    json!({"vertex_credentials": r#"{"client_email": "c@example.invalid", "private_key": "k", "token_uri": "https://oauth2.googleapis.com/token"}"#}),
    &GATEWAY_PROJECT, true, 500, KEY_PARSE, 0
)]
#[case::api_base_body_field_is_ignored(
    "azure_ai/test-ocr", json!({"api_base": "https://ignored.example"}), &[("AZURE_AI_API_KEY", "test-key")], true, 200, "", 1
)]
#[case::mistral_extra_field_unchanged("mistral/test-ocr", json!({"pages": [0]}), &[], true, 200, "", 1)]
#[tokio::test]
async fn request_sourced_fields_on_ocr(
    #[case] model: &str,
    #[case] fields: Value,
    #[case] secrets: &[(&str, &str)],
    #[case] body_fields_as_request: bool,
    #[case] status: u16,
    #[case] message: &str,
    #[case] upstream_hits: usize,
) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"pages": [{"index": 0, "markdown": "text"}]})),
        )
        .mount(&upstream)
        .await;
    let app = if secrets.is_empty() {
        support::app(model, &upstream.uri())
    } else {
        support::app_with_secrets(model, &upstream.uri(), secrets, body_fields_as_request)
    };
    let base = json!({"model": "public/model", "document": {"type": "document_url", "document_url": DOCUMENT}});
    let body = Value::Object(
        base.as_object()
            .unwrap()
            .iter()
            .chain(fields.as_object().unwrap())
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect(),
    );

    let response = support::post(app, "/ocr", body).await;

    let got_status = response.status();
    let got_body = support::json(response).await;
    assert_eq!(got_status, status, "body: {got_body}");
    assert!(got_body.to_string().contains(message), "body: {got_body}");
    assert_eq!(
        upstream.received_requests().await.unwrap().len(),
        upstream_hits
    );
}
