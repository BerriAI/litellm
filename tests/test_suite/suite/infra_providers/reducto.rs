//! Reducto document parsing (P5 Task 38 ruling of 2026-11-16, vendor reference
//! `docs.reducto.ai/api-reference/parse` read 2026-12-02, not recorded). The upstream is
//! `RecordingServer`, a local server whose replies these tests write, so what is checked is what
//! the adapter sends, to whom, and how it reads and bills an answer, not the vendor's bytes.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_providers_native::reducto::{self, ReductoAdapter};
use litellm_infra_providers_native::rest::RestDeps;
use litellm_ports::media::{MediaBody, OcrCall};
use litellm_ports::provider::{
    CostBoundProvider, FrozenBody, FrozenRequest, OcrProvider, Provider, ResolvedCredentials,
    UpstreamError,
};
use litellm_protocol::ocr;
use litellm_test_suite::recording_server::{Recorded, RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::azure_ai::{base_of, call, deployment_row, deployment_view, with_provider_params};
use super::wire::{FixedClock, RealCatalog, loopback, price};

const KEY: &str = "rd-test-key";
const PDF: &[u8] = b"%PDF-1.7 test document";

fn deps() -> RestDeps {
    RestDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(litellm_app::UlidGen),
    }
}

fn adapter() -> ReductoAdapter {
    reducto::adapter(deps())
}

fn credentials() -> ResolvedCredentials {
    adapter()
        .credentials_for(&SecretValue::new(KEY))
        .expect("reducto sends a bearer credential")
}

fn document(media: &str, bytes: &[u8]) -> Value {
    json!({
        "type": "document_url",
        "document_url": format!("data:{media};base64,{}", STANDARD.encode(bytes)),
    })
}

fn request(extra: Value) -> ocr::Request {
    let mut body = json!({"model": "parse-v3", "document": document("application/pdf", PDF)});
    if let (Value::Object(body), Value::Object(extra)) = (&mut body, extra) {
        body.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

async fn run(
    server: &RecordingServer,
    pairs: &[(&str, &str)],
    request: ocr::Request,
) -> Result<(ocr::Response, Usage), UpstreamError> {
    let adapter = adapter();
    let row = deployment_row(
        reducto::PROVIDER_ID,
        &server.base_url(),
        "parse-v3",
        with_provider_params(pairs),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let creds = credentials();
    let span = tracing::Span::none();
    adapter.ocr(call(request, &view, &creds, &span)).await
}

const PINNED: [(&str, &str); 1] = [(reducto::PARAM_SETTINGS_MODEL, "r-1")];

fn upload_reply(presigned: &str) -> Reply {
    Reply::json(
        200,
        &json!({"file_id": "file-1", "presigned_url": presigned}),
    )
}

fn parse_reply(result: Value, usage: Value) -> Reply {
    Reply::json(
        200,
        &json!({"job_id": "job-1", "duration": 1.5, "usage": usage, "result": result}),
    )
}

fn full(chunks: &[&str]) -> Value {
    json!({
        "type": "full",
        "chunks": chunks.iter().map(|content| json!({"content": content, "blocks": []})).collect::<Vec<_>>(),
    })
}

fn bearer(recorded: &Recorded) -> Option<&str> {
    recorded.header("authorization")
}

/// The upstream and the vendor-named storage it points to, each a server of its own origin.
async fn two_origins(parse: Reply) -> (RecordingServer, RecordingServer) {
    let api = RecordingServer::start().await.unwrap();
    let storage = RecordingServer::start().await.unwrap();
    api.queue(upload_reply(&format!("{}/put/file-1", storage.base_url())));
    api.queue(parse);
    (api, storage)
}

#[tokio::test]
async fn the_inline_document_is_uploaded_without_the_credential_then_parsed_under_the_pinned_model()
{
    let (api, storage) = two_origins(parse_reply(
        full(&["# Title", "body text"]),
        json!({"num_pages": 2, "credits": 2.5}),
    ))
    .await;
    let (response, usage) = run(&api, &PINNED, request(json!({}))).await.unwrap();

    let sent = api.requests();
    assert_eq!(sent.len(), 2);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/upload")
    );
    assert_eq!(sent[0].query.as_deref(), Some("extension=pdf"));
    assert_eq!(bearer(&sent[0]), Some(format!("Bearer {KEY}").as_str()));
    assert_eq!(
        (sent[1].method.as_str(), sent[1].path.as_str()),
        ("POST", "/parse")
    );
    assert_eq!(bearer(&sent[1]), Some(format!("Bearer {KEY}").as_str()));
    assert_eq!(
        sent[1].json(),
        json!({"input": "reducto://file-1", "settings": {"model": "r-1"}})
    );

    let put = storage.requests();
    assert_eq!(put.len(), 1);
    assert_eq!(
        (put[0].method.as_str(), put[0].path.as_str()),
        ("PUT", "/put/file-1")
    );
    assert_eq!(put[0].body, Bytes::from_static(PDF));
    assert!(
        put[0]
            .headers
            .iter()
            .all(|(name, _)| !name.eq_ignore_ascii_case("authorization")
                && !name.eq_ignore_ascii_case("x-api-key")),
        "the vendor's storage address never carries the gateway credential: {:?}",
        put[0].headers
    );

    assert_eq!(response.pages.len(), 1);
    assert_eq!(response.pages[0].markdown, "# Title\n\nbody text");
    assert_eq!(response.model.as_deref(), Some("parse-v3"));
    assert_eq!(response.usage_info.unwrap().pages_processed, 2);
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert_eq!(
        usage.service[&ServiceUnit::OcrCredits].value().to_string(),
        "2.5"
    );
    assert!(!usage.service.contains_key(&ServiceUnit::OcrPages));
}

#[tokio::test]
async fn without_reported_credits_the_pages_processed_are_the_usage() {
    let (api, _storage) = two_origins(parse_reply(full(&["x"]), json!({"num_pages": 3}))).await;
    let (_, usage) = run(&api, &PINNED, request(json!({}))).await.unwrap();
    assert_eq!(
        usage.service[&ServiceUnit::OcrPages].value().to_string(),
        "3"
    );
    assert!(!usage.service.contains_key(&ServiceUnit::OcrCredits));
}

#[tokio::test]
async fn a_url_result_is_fetched_from_the_vendors_address_without_the_credential() {
    let storage = RecordingServer::start().await.unwrap();
    storage.queue(Reply::json(
        200,
        &json!({"chunks": [{"content": "from url"}]}),
    ));
    let api = RecordingServer::start().await.unwrap();
    api.queue(upload_reply(&format!("{}/put/file-1", storage.base_url())));
    api.queue(parse_reply(
        json!({"type": "url", "url": format!("{}/result/job-1", storage.base_url()), "result_id": "r1"}),
        json!({"num_pages": 1, "credits": 1}),
    ));
    let (response, _) = run(&api, &PINNED, request(json!({}))).await.unwrap();
    assert_eq!(response.pages[0].markdown, "from url");

    let fetched = storage.requests();
    let get = fetched.last().unwrap();
    assert_eq!(
        (get.method.as_str(), get.path.as_str()),
        ("GET", "/result/job-1")
    );
    assert!(bearer(get).is_none());
}

#[tokio::test]
async fn a_client_cannot_set_the_model_or_any_other_field_of_the_parse() {
    for extra in [
        json!({"settings": {"model": "legacy"}}),
        json!({"input": "https://attacker.example/doc.pdf"}),
        json!({"pages": [0]}),
        json!({"include_image_base64": true}),
    ] {
        let api = RecordingServer::start().await.unwrap();
        let error = run(&api, &PINNED, request(extra.clone()))
            .await
            .unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{extra}");
        assert!(!error.sent);
        assert!(api.requests().is_empty(), "{extra}");
    }
}

#[tokio::test]
async fn a_deployment_that_does_not_pin_a_listed_model_sends_nothing() {
    for pairs in [
        Vec::new(),
        vec![(reducto::PARAM_SETTINGS_MODEL, "r-2")],
        vec![(reducto::PARAM_SETTINGS_MODEL, "")],
    ] {
        let api = RecordingServer::start().await.unwrap();
        let error = run(&api, &pairs, request(json!({}))).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{pairs:?}");
        assert!(api.requests().is_empty());
    }
    for model in ["r-1", "r-1-mini", "legacy"] {
        let (api, _storage) = two_origins(parse_reply(
            full(&["x"]),
            json!({"num_pages": 1, "credits": 1}),
        ))
        .await;
        run(
            &api,
            &[(reducto::PARAM_SETTINGS_MODEL, model)],
            request(json!({})),
        )
        .await
        .unwrap();
        assert_eq!(api.requests()[1].json()["settings"]["model"], model);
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
        let api = RecordingServer::start().await.unwrap();
        let mut ocr_request = request(json!({}));
        ocr_request.document = document.clone();
        let error = run(&api, &PINNED, ocr_request).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{document}");
        assert!(api.requests().is_empty(), "{document}");
    }
}

#[tokio::test]
async fn an_address_with_userinfo_is_never_sent_the_document() {
    let storage = RecordingServer::start().await.unwrap();
    let api = RecordingServer::start().await.unwrap();
    let base = storage.base_url().replacen("http://", "http://user:pw@", 1);
    api.queue(upload_reply(&format!("{base}/put/file-1")));
    let error = run(&api, &PINNED, request(json!({}))).await.unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
    assert!(storage.requests().is_empty());
    assert_eq!(api.requests().len(), 1);
}

#[tokio::test]
async fn an_answer_that_cannot_be_read_fails_closed() {
    let cases = [
        parse_reply(full(&["x"]), json!({"num_pages": 0, "credits": 0})),
        parse_reply(json!({"type": "mystery"}), json!({"num_pages": 1})),
        parse_reply(full(&["x"]), json!({"credits": 1})),
        parse_reply(full(&["x"]), json!({"num_pages": 1, "credits": -1})),
        Reply::bytes("application/json", b"not json"),
    ];
    for parse in cases {
        let (api, _storage) = two_origins(parse).await;
        let error = run(&api, &PINNED, request(json!({}))).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server);
        assert!(error.sent);
    }
}

#[tokio::test]
async fn a_refused_upload_is_classified_and_nothing_else_is_sent() {
    let api = RecordingServer::start().await.unwrap();
    api.queue(Reply::json(401, &json!({"detail": "bad key"})));
    let error = run(&api, &PINNED, request(json!({}))).await.unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Auth);
    assert_eq!(api.requests().len(), 1);
}

fn frozen(model_request: ocr::Request) -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Ocr(OcrCall {
            request: model_request,
            pages: None,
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

#[test]
fn a_priced_model_is_still_unbounded_and_an_unpriced_one_is_refused_for_its_price() {
    let adapter = adapter();
    for (model, reason) in [
        ("parse-v3", "document_pages_unknown"),
        ("parse-legacy", "document_pages_unknown"),
        ("parse-unlisted", "price_missing"),
    ] {
        let row = deployment_row(
            reducto::PROVIDER_ID,
            "http://127.0.0.1:1",
            model,
            with_provider_params(&PINNED),
        );
        let base = base_of(&row);
        let view = deployment_view(&row, &base);
        let error = adapter
            .bound(&view, &frozen(request(json!({}))), &price())
            .unwrap_err();
        assert_eq!(error.reason, reason, "{model}");
        // Ruling 118: an unpriced model is refused for its price before a body it does not serve.
        let chat = FrozenRequest {
            body: FrozenBody::Chat(
                serde_json::from_value(json!({"model": "m", "messages": []})).unwrap(),
            ),
            ..frozen(request(json!({})))
        };
        let refused = adapter.bound(&view, &chat, &price()).unwrap_err();
        let expected = if model == "parse-unlisted" {
            "price_missing"
        } else {
            "protocol_not_served"
        };
        assert_eq!(refused.reason, expected, "{model}");
    }
}

#[test]
fn the_adapter_is_the_reducto_provider_and_serves_ocr_only() {
    let adapter = adapter();
    assert_eq!(adapter.id().0, reducto::PROVIDER_ID);
    let ports = adapter.ports();
    assert!(ports.families.ocr.is_some());
    assert!(ports.chat.is_none() && ports.embeddings.is_none());
}

#[test]
fn an_https_deployment_never_fetches_an_http_address_the_vendor_names() {
    use litellm_infra_providers_native::rest::vendor_url_allowed;
    let url = |text: &str| url::Url::parse(text).unwrap();
    let https = url("https://api.reducto.example");
    let http = url("http://127.0.0.1:8080");
    for (address, base, allowed) in [
        ("https://storage.example/put/1", &https, true),
        ("http://storage.example/put/1", &https, false),
        ("http://storage.example/put/1", &http, true),
        ("https://storage.example/put/1", &http, true),
        ("ftp://storage.example/put/1", &http, false),
        ("https://user:pw@storage.example/put/1", &https, false),
        ("https://user@storage.example/put/1", &https, false),
    ] {
        assert_eq!(
            vendor_url_allowed(&url(address), base,),
            allowed,
            "{address} on {base}"
        );
    }
}
