//! Azure AI Document Intelligence as the OCR endpoint of `azure_ai` (ruling of 2026-11-16,
//! reference gateway `azure_ai/ocr/document_intelligence`). The upstream is `RecordingServer`, a
//! local server whose replies these tests write, so what is checked is what the adapter sends, to
//! whom, and how it polls, reads and bounds an answer, not the vendor's bytes.

use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_providers_azure_ai::{AzureAiAdapter, family_protocols};
use litellm_infra_providers_core::adapter::CompatDeps;
use litellm_ports::media::{MediaBody, OcrCall};
use litellm_ports::provider::{
    CostBoundProvider, FrozenBody, FrozenRequest, OcrProvider, Protocol, ResolvedCredentials,
    UpstreamError,
};
use litellm_protocol::ocr;
use litellm_test_suite::recording_server::{Recorded, RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::azure_ai::{base_of, call, deployment_row, deployment_view, with_provider_params};
use super::wire::{FixedClock, RealCatalog, header, loopback, price};

const KEY: &str = "di-test-key";
const MODEL: &str = "doc-intelligence/prebuilt-layout";
const PDF: &[u8] = b"%PDF-1.7 test document";
const ANALYZE: &str = "/documentintelligence/documentModels/prebuilt-layout:analyze";
const OPERATION: &str = "/documentintelligence/documentModels/prebuilt-layout/analyzeResults/op1";

fn adapter() -> AzureAiAdapter {
    AzureAiAdapter::new(&CompatDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        quirks: litellm_infra_providers_compat::quirks::builtin_registry(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    })
    .unwrap()
}

fn document(media: &str, bytes: &[u8]) -> Value {
    json!({
        "type": "document_url",
        "document_url": format!("data:{media};base64,{}", STANDARD.encode(bytes)),
    })
}

fn request(extra: Value) -> ocr::Request {
    let mut body = json!({"model": MODEL, "document": document("application/pdf", PDF)});
    if let (Value::Object(body), Value::Object(extra)) = (&mut body, extra) {
        body.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

fn key() -> ResolvedCredentials {
    header("api-key", KEY)
}

async fn run_with(
    server: &RecordingServer,
    credentials: ResolvedCredentials,
    window: Option<Duration>,
    request: ocr::Request,
) -> Result<(ocr::Response, Usage), UpstreamError> {
    let adapter = adapter();
    let row = deployment_row(
        "azure_ai",
        &server.base_url(),
        MODEL,
        with_provider_params(&[]),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let mut call = call(request, &view, &credentials, &span);
    if let Some(window) = window {
        call.timeouts.total_non_stream = window;
    }
    adapter.ocr(call).await
}

async fn run(
    server: &RecordingServer,
    request: ocr::Request,
) -> Result<(ocr::Response, Usage), UpstreamError> {
    run_with(server, key(), None, request).await
}

fn accepted(location: &str) -> Reply {
    Reply::json(202, &json!({})).with_header("operation-location", location)
}

fn operation(status: &str, pages: Value) -> Reply {
    Reply::json(
        200,
        &json!({"status": status, "analyzeResult": {"pages": pages}}),
    )
}

fn page(number: u64, lines: &[&str]) -> Value {
    json!({
        "pageNumber": number,
        "lines": lines.iter().map(|line| json!({"content": line})).collect::<Vec<_>>(),
    })
}

fn subscription_key(recorded: &Recorded) -> Option<&str> {
    recorded.header("ocp-apim-subscription-key")
}

#[tokio::test]
async fn the_document_is_submitted_inline_and_polled_at_the_operation_location_with_the_key() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(accepted(&format!("{}{OPERATION}", server.base_url())));
    server.queue(operation("running", json!([])).with_header("retry-after", "1"));
    server.queue(operation(
        "succeeded",
        json!([page(1, &["Title", "first"]), page(2, &["second"])]),
    ));
    let (response, usage) = run(&server, request(json!({}))).await.unwrap();

    let sent = server.requests();
    assert_eq!(sent.len(), 3);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", ANALYZE)
    );
    assert_eq!(sent[0].query.as_deref(), Some("api-version=2024-11-30"));
    assert_eq!(
        sent[0].json(),
        json!({"base64Source": STANDARD.encode(PDF)})
    );
    for polled in &sent[1..] {
        assert_eq!(
            (polled.method.as_str(), polled.path.as_str()),
            ("GET", OPERATION)
        );
    }
    for recorded in &sent {
        assert_eq!(subscription_key(recorded), Some(KEY));
        assert!(recorded.header("authorization").is_none());
        assert!(recorded.header("api-key").is_none());
    }

    assert_eq!(response.pages.len(), 2);
    assert_eq!(response.pages[0].index, 0);
    assert_eq!(response.pages[0].markdown, "Title\nfirst");
    assert_eq!(response.pages[1].index, 1);
    assert_eq!(response.usage_info.unwrap().pages_processed, 2);
    assert_eq!(
        usage.service[&ServiceUnit::OcrPages].value().to_string(),
        "2"
    );
}

#[tokio::test]
async fn requested_pages_become_the_one_based_pages_query() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(accepted(&format!("{}{OPERATION}", server.base_url())));
    server.queue(operation("succeeded", json!([page(1, &["a"])])));
    run(&server, request(json!({"pages": [0, "2-3"]})))
        .await
        .unwrap();
    assert_eq!(
        server.requests()[0].query.as_deref(),
        Some("api-version=2024-11-30&pages=1%2C3-4")
    );
}

#[tokio::test]
async fn pages_the_service_cannot_read_and_unlisted_parameters_send_nothing() {
    for extra in [
        json!({"pages": []}),
        json!({"pages": [-1]}),
        json!({"pages": ["3-1"]}),
        json!({"pages": ["a"]}),
        json!({"pages": "1,2"}),
        json!({"include_image_base64": true}),
        json!({"features": "keyValuePairs"}),
        json!({"base64Source": "x"}),
    ] {
        let server = RecordingServer::start().await.unwrap();
        let error = run(&server, request(extra.clone())).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{extra}");
        assert!(!error.sent);
        assert!(server.requests().is_empty(), "{extra}");
    }
}

#[tokio::test]
async fn only_an_inline_document_of_a_supported_type_is_sent() {
    for document in [
        json!({"type": "document_url", "document_url": "https://example.test/a.pdf"}),
        json!({"type": "file", "file": "file-abc"}),
        document("text/html", b"<html>"),
        document("application/pdf", b""),
    ] {
        let server = RecordingServer::start().await.unwrap();
        let mut ocr_request = request(json!({}));
        ocr_request.document = document.clone();
        let error = run(&server, ocr_request).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{document}");
        assert!(server.requests().is_empty(), "{document}");
    }
}

#[tokio::test]
async fn an_operation_location_outside_the_deployments_origin_is_never_polled_with_the_key() {
    let elsewhere = RecordingServer::start().await.unwrap();
    let credentials_in_url = {
        let server = RecordingServer::start().await.unwrap();
        server.base_url().replacen("http://", "http://user:pw@", 1)
    };
    for location in [
        format!("{}{OPERATION}", elsewhere.base_url()),
        format!("{credentials_in_url}{OPERATION}"),
        "https://attacker.example/poll".to_owned(),
        "not a url".to_owned(),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(accepted(&location));
        let error = run(&server, request(json!({}))).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{location}");
        assert!(error.sent, "the document was submitted: {location}");
        assert_eq!(server.requests().len(), 1, "{location}");
    }
    assert!(elsewhere.requests().is_empty());
}

#[tokio::test]
async fn an_answer_that_cannot_be_read_or_did_not_succeed_fails_closed() {
    let cases: Vec<(Reply, Vec<Reply>)> = vec![
        (Reply::json(200, &json!({})), vec![]),
        (Reply::json(202, &json!({})), vec![]),
    ];
    for (submit, rest) in cases {
        let server = RecordingServer::start().await.unwrap();
        server.queue(submit);
        for reply in rest {
            server.queue(reply);
        }
        let error = run(&server, request(json!({}))).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server);
        assert!(error.sent);
    }
    for polled in [
        operation("failed", json!([])),
        operation("canceled", json!([])),
        operation("succeeded", json!([])),
        operation("succeeded", json!([page(0, &["x"])])),
        Reply::json(200, &json!({"analyzeResult": {"pages": [page(1, &["x"])]}})),
        Reply::json(200, &json!({"status": "succeeded"})),
        Reply::bytes("application/json", b"not json"),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(accepted(&format!("{}{OPERATION}", server.base_url())));
        server.queue(polled);
        let error = run(&server, request(json!({}))).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server);
        assert!(error.sent);
    }
}

#[tokio::test]
async fn a_refused_submission_is_classified_and_nothing_else_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(401, &json!({"error": {"code": "401"}})));
    let error = run(&server, request(json!({}))).await.unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Auth);
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn polling_ends_with_a_timeout_when_the_attempt_window_does() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(accepted(&format!("{}{OPERATION}", server.base_url())));
    server.queue(operation("running", json!([])).with_header("retry-after", "1"));
    let error = run_with(
        &server,
        key(),
        Some(Duration::from_millis(2500)),
        request(json!({})),
    )
    .await
    .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Timeout);
    assert!(error.sent);
}

#[tokio::test]
async fn only_a_subscription_key_or_an_azure_ad_token_on_an_azure_host_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    let ad = ResolvedCredentials::AzureAd(SecretValue::new("token"));
    let error = run_with(&server, ad, None, request(json!({})))
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
    let none = run_with(&server, ResolvedCredentials::None, None, request(json!({})))
        .await
        .unwrap_err();
    assert_eq!(none.class, UpstreamErrorClass::Auth);
    assert!(server.requests().is_empty());
}

fn frozen(pages: Option<u64>) -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Ocr(OcrCall {
            request: request(json!({})),
            pages,
        })),
        raw: Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

fn bound_of(
    model: &str,
    pages: Option<u64>,
) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable> {
    let row = deployment_row(
        "azure_ai",
        "http://127.0.0.1:1",
        model,
        with_provider_params(&[]),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    adapter().bound(&view, &frozen(pages), &price())
}

#[test]
fn the_bound_is_the_pages_the_pipeline_counted_priced_per_page() {
    let three = bound_of(MODEL, Some(3)).unwrap();
    let one = bound_of(MODEL, Some(1)).unwrap();
    assert_eq!(three.units.len(), 1);
    assert_eq!(
        three.units.values().next().unwrap().value().to_string(),
        "3"
    );
    assert!(three.amount > one.amount);
    assert!(
        bound_of(MODEL, None).is_err(),
        "a document of unknown pages is unbounded"
    );
    assert_eq!(
        bound_of("doc-intelligence/prebuilt-unlisted", Some(1))
            .unwrap_err()
            .reason,
        "price_missing"
    );
}

#[test]
fn doc_intelligence_models_serve_ocr_and_nothing_else() {
    assert!(family_protocols(MODEL).contains(Protocol::Ocr));
    assert!(family_protocols("doc-intelligence/prebuilt-read").contains(Protocol::Ocr));
    assert!(!family_protocols(MODEL).contains(Protocol::Responses));
}
