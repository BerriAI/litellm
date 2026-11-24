//! Rerank and OCR through `CallPipeline` (plan Task 21; design §8.18.3 A table, §8.18.2): the
//! search units of a rerank, the pages an OCR request is billed, and the one way a document
//! given by address reaches the upstream, through the outbound URL policy and inline.
//!
//! The PDFs are built from the page-tree syntax of ISO 32000 (a catalog, a `/Pages` node with a
//! `/Count`, `/Page` leaves). The documents the fetch cases serve come from a local HTTP server
//! the test starts. The upstream is the typed [`StubMedia`] (plan E-T21-1).

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::http::{StatusCode, header};
use axum::routing::get;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_app::error::AppError;
use litellm_app::inference::ocr::{MAX_DOCUMENT_BYTES, billed_pages, listed_pages, pdf_pages};
use litellm_app::inference::{OcrDocuments, OcrEndpoint, RerankEndpoint};
use litellm_domain::cost::bound::{BoundUnit, unit_upper_bound};
use litellm_domain::money::Quantity;
use litellm_domain::usage::{ServiceUnit, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig, HttpDocumentFetcher, UrlPolicy};
use litellm_ports::media::{
    DocumentFetcher, FetchError, FetchScope, FetchedDocument, MediaBody, bound_inputs,
};
use litellm_protocol::ocr;
use serde_json::{Value, json};
use url::Url;

use super::images::{OCR_MODEL, RERANK_MODEL, complete, locked, media_group, png, run};
use super::rig::Rig;
use super::stream::{usage_of, written};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

fn pdf(pages: usize, declared: usize) -> Vec<u8> {
    let kids: String = (0..pages).map(|i| format!("{} 0 R ", i + 3)).collect();
    let leaves: String = (0..pages)
        .map(|i| format!("{} 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n", i + 3))
        .collect();
    format!(
        "%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
         2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {declared} >>\nendobj\n{leaves}%%EOF\n"
    )
    .into_bytes()
}

fn data_url(media: &str, bytes: &[u8]) -> String {
    format!("data:{media};base64,{}", STANDARD.encode(bytes))
}

pub(crate) fn inline_png() -> Value {
    json!({ "type": "document_url", "document_url": data_url("image/png", &png(8, 8)) })
}

fn inline_pdf(pages: usize, declared: usize) -> Value {
    json!({ "type": "document_url", "document_url": data_url("application/pdf", &pdf(pages, declared)) })
}

fn ocr_request(document: Value, pages: Option<Value>) -> ocr::Request {
    let mut body = json!({ "model": "ocr", "document": document });
    if let Some(pages) = pages {
        body["pages"] = pages;
    }
    serde_json::from_value(body).unwrap()
}

#[test]
fn ocr_pages_exact_when_given_else_parsed_else_max_pages() {
    assert_eq!(listed_pages(&json!([0, 1, 2])), Some(3));
    assert_eq!(
        listed_pages(&json!(["0-4", 7])),
        Some(6),
        "a range counts both ends"
    );
    assert_eq!(listed_pages(&json!(["3-3"])), Some(1));
    assert_eq!(
        listed_pages(&json!(["4-1"])),
        None,
        "a backwards range names no pages"
    );
    assert_eq!(listed_pages(&json!([-1])), None);
    assert_eq!(listed_pages(&json!("all")), None);
    assert_eq!(listed_pages(&json!([1.5])), None);

    let listed = ocr_request(inline_pdf(10, 10), Some(json!([0, "2-4"])));
    assert_eq!(
        billed_pages(&listed),
        Some(4),
        "the listed pages win over the document's"
    );
    let parsed = ocr_request(inline_pdf(7, 7), None);
    assert_eq!(
        billed_pages(&parsed),
        Some(7),
        "the page tree of an inline PDF"
    );
    let image = ocr_request(inline_png(), None);
    assert_eq!(billed_pages(&image), Some(1), "an image is one page");
    let unreadable = ocr_request(
        json!({ "type": "document_url", "document_url": data_url("application/pdf", b"%PDF-1.4\nnothing") }),
        None,
    );
    assert_eq!(
        billed_pages(&unreadable),
        None,
        "a PDF without a page tree leaves the deployment's maximum to the adapter"
    );

    let mut inputs = bound_inputs(&MediaBody::Ocr(litellm_ports::media::OcrCall {
        request: unreadable,
        pages: None,
    }));
    assert!(
        unit_upper_bound(BoundUnit::OcrPages, &inputs).is_err(),
        "nothing to bound without the adapter's maximum"
    );
    inputs.ocr_pages = Some(25);
    assert_eq!(
        unit_upper_bound(BoundUnit::OcrPages, &inputs).unwrap(),
        Quantity::from_u64(25)
    );
}

#[test]
fn a_pdf_page_count_is_never_lower_than_what_the_file_shows() {
    assert_eq!(pdf_pages(&pdf(3, 3)), Some(3));
    assert_eq!(
        pdf_pages(&pdf(5, 1)),
        Some(5),
        "a /Count that understates is outvoted by the leaves"
    );
    assert_eq!(
        pdf_pages(&pdf(1, 40)),
        Some(40),
        "a /Count that overstates is the bound"
    );
    assert_eq!(pdf_pages(&pdf(0, 0)), None);
    let mut encrypted = pdf(3, 3);
    encrypted.extend_from_slice(b"1 0 obj\n<< /Encrypt 9 0 R >>\nendobj\n");
    assert_eq!(
        pdf_pages(&encrypted),
        None,
        "an encrypted tree cannot be read"
    );
    let mut streams = pdf(3, 3);
    streams.extend_from_slice(b"7 0 obj\n<< /Type /ObjStm >>\nendobj\n");
    assert_eq!(
        pdf_pages(&streams),
        None,
        "pages inside object streams are not visible"
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rerank_search_units_ceil_per_100_documents() {
    bounded(async {
        let mut rig = Rig::open("rerank_units", Setup::default()).await;
        media_group(&mut rig, "rr", RERANK_MODEL, 1).await;
        let units = |index: usize| {
            usage_of(&written(&rig)[index])
                .service
                .get(&ServiceUnit::RerankSearchUnits)
                .cloned()
        };
        for (index, (documents, expected)) in [(1usize, 1u64), (100, 1), (101, 2), (250, 3)]
            .into_iter()
            .enumerate()
        {
            let body = json!({ "model": "rr", "query": "q", "documents": vec!["d"; documents] });
            let response = complete(run::<RerankEndpoint>(&rig, body).await.unwrap());
            assert_eq!(response.results.len(), 1);
            assert_eq!(
                units(index),
                Some(Quantity::from_u64(expected)),
                "{documents} documents"
            );
            let inputs = bound_inputs(&rig.stub_media.last_media());
            assert_eq!(
                inputs.rerank_documents,
                Some(u64::try_from(documents).unwrap())
            );
            assert_eq!(
                unit_upper_bound(BoundUnit::RerankSearchUnits, &inputs).unwrap(),
                Quantity::from_u64(expected),
                "the bound and the settlement count the same units"
            );
        }
        assert_eq!(
            usage_of(&written(&rig)[3]).usage_source,
            UsageSource::Estimated
        );

        *locked(&rig.stub_media.rerank_response) = Some(json!({
            "results": [{ "index": 0, "relevance_score": 0.9 }],
            "meta": { "billed_units": { "search_units": 7 } },
        }));
        run::<RerankEndpoint>(
            &rig,
            json!({ "model": "rr", "query": "q", "documents": ["a"] }),
        )
        .await
        .unwrap();
        assert_eq!(
            units(4),
            Some(Quantity::from_u64(7)),
            "the figure the upstream billed wins"
        );
        assert_eq!(
            usage_of(&written(&rig)[4]).usage_source,
            UsageSource::Upstream
        );

        let empty = run::<RerankEndpoint>(
            &rig,
            json!({ "model": "rr", "query": "q", "documents": [] }),
        )
        .await;
        assert!(matches!(empty, Err(AppError::InvalidRequest { .. })));
        let top = run::<RerankEndpoint>(
            &rig,
            json!({ "model": "rr", "query": "q", "documents": ["a"], "top_n": 0 }),
        )
        .await;
        assert!(matches!(top, Err(AppError::InvalidRequest { .. })));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ocr_settles_on_the_pages_the_request_is_billed() {
    bounded(async {
        let mut rig = Rig::open("ocr_pages", Setup::default()).await;
        media_group(&mut rig, "ocr", OCR_MODEL, 1).await;
        let pages = |index: usize| {
            let usage = usage_of(&written(&rig)[index]);
            (usage.service.get(&ServiceUnit::OcrPages).cloned(), usage.usage_source)
        };
        let body = json!({ "model": "ocr", "document": inline_pdf(6, 6), "pages": [0, 1] });
        let response = complete(run::<OcrEndpoint>(&rig, body).await.unwrap());
        assert_eq!(response.pages.len(), 1, "the stub answers one page");
        assert_eq!(pages(0), (Some(Quantity::from_u64(2)), UsageSource::Estimated), "the pages the request listed, not the pages in the answer");
        let MediaBody::Ocr(sent) = rig.stub_media.last_media() else { panic!("an ocr body") };
        assert_eq!(sent.pages, Some(2));

        run::<OcrEndpoint>(&rig, json!({ "model": "ocr", "document": inline_pdf(6, 6) })).await.unwrap();
        assert_eq!(pages(1), (Some(Quantity::from_u64(6)), UsageSource::Estimated), "else the page tree");

        *locked(&rig.stub_media.ocr_response) = Some(json!({
            "pages": [{ "index": 0, "markdown": "a" }],
            "usage_info": { "pages_processed": 4 },
        }));
        run::<OcrEndpoint>(&rig, json!({ "model": "ocr", "document": inline_pdf(6, 6) })).await.unwrap();
        assert_eq!(pages(2), (Some(Quantity::from_u64(4)), UsageSource::Upstream), "else what the upstream billed");

        let garbage = json!({ "type": "document_url", "document_url": data_url("application/pdf", b"not a pdf") });
        let refused = run::<OcrEndpoint>(&rig, json!({ "model": "ocr", "document": garbage })).await;
        assert!(matches!(refused, Err(AppError::InvalidRequest { .. })), "the first bytes must be what the type says");
        let remote = run::<OcrEndpoint>(&rig, json!({ "model": "ocr", "document": { "type": "document_url", "document_url": "https://example.com/a.pdf" } })).await;
        assert!(matches!(remote, Err(AppError::InvalidRequest { .. })), "the pipeline takes only an inline document");
        rig.close().await;
    })
    .await;
}

struct Served {
    addr: SocketAddr,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Served {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Served {
    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.addr)
    }
}

async fn serve() -> Served {
    let document = pdf(3, 3);
    let image = png(4, 4);
    let app = Router::new()
        .route(
            "/doc.pdf",
            get({
                let document = document.clone();
                move || async move { ([(header::CONTENT_TYPE, "application/pdf")], document) }
            }),
        )
        .route(
            "/untyped.pdf",
            get({
                let document = document.clone();
                move || async move {
                    (
                        [(header::CONTENT_TYPE, "application/octet-stream")],
                        document,
                    )
                }
            }),
        )
        .route(
            "/liar.pdf",
            get(move || {
                let image = image.clone();
                async move { ([(header::CONTENT_TYPE, "application/pdf")], image) }
            }),
        )
        .route(
            "/page.html",
            get(|| async { ([(header::CONTENT_TYPE, "text/html")], "<html></html>") }),
        )
        .route("/missing", get(|| async { StatusCode::NOT_FOUND }))
        .route(
            "/hop",
            get(|| async {
                (
                    StatusCode::FOUND,
                    [(header::LOCATION, "http://169.254.169.254/latest")],
                )
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            eprintln!("document server stopped: {error}");
        }
    });
    Served { addr, task }
}

fn documents(policy: UrlPolicy) -> OcrDocuments {
    let clients = Arc::new(HttpClients::new(HttpConfig::default()).unwrap());
    OcrDocuments::new(Arc::new(HttpDocumentFetcher::new(clients, policy)))
}

fn loopback() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()])
}

fn by_url(url: &str) -> Vec<u8> {
    json!({ "model": "ocr", "document": { "type": "document_url", "document_url": url } })
        .to_string()
        .into_bytes()
}

fn reason(error: AppError) -> String {
    match error {
        AppError::InvalidRequest { reason } => reason,
        other => panic!("not a refusal of the request: {other:?}"),
    }
}

#[tokio::test]
async fn ocr_url_document_goes_through_url_policy() {
    let server = serve().await;

    let public = documents(UrlPolicy::public_only());
    for url in [
        server.url("/doc.pdf"),
        "http://169.254.169.254/latest/meta-data".to_owned(),
        "http://10.0.0.5/doc.pdf".to_owned(),
        "http://[::1]/doc.pdf".to_owned(),
        "http://localhost/doc.pdf".to_owned(),
    ] {
        let error = public
            .resolve(FetchScope::Platform, &by_url(&url))
            .await
            .unwrap_err();
        assert!(reason(error).contains("may not be fetched"), "{url}");
    }

    let allowed = documents(loopback());
    let resolved = allowed
        .resolve(FetchScope::Platform, &by_url(&server.url("/doc.pdf")))
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&resolved).unwrap();
    let inline = body["document"]["document_url"].as_str().unwrap();
    let encoded = inline
        .strip_prefix("data:application/pdf;base64,")
        .expect("the document goes upstream inline");
    assert_eq!(
        STANDARD.decode(encoded).unwrap(),
        pdf(3, 3),
        "the bytes the server sent"
    );
    assert_eq!(body["document"]["type"], "document_url");
    assert_eq!(body["model"], "ocr", "the rest of the request is kept");

    let untyped = allowed
        .resolve(FetchScope::Platform, &by_url(&server.url("/untyped.pdf")))
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&untyped).unwrap();
    assert!(
        body["document"]["document_url"]
            .as_str()
            .unwrap()
            .starts_with("data:application/pdf;base64,"),
        "an undeclared type is the one the first bytes show"
    );

    for path in ["/liar.pdf", "/page.html"] {
        let error = allowed
            .resolve(FetchScope::Platform, &by_url(&server.url(path)))
            .await
            .unwrap_err();
        assert!(
            reason(error).contains("type"),
            "{path}: a document is what its first bytes show, and agrees with its server"
        );
    }
    let error = allowed
        .resolve(FetchScope::Platform, &by_url(&server.url("/missing")))
        .await
        .unwrap_err();
    assert!(reason(error).contains("could not be fetched"));
    let error = allowed
        .resolve(FetchScope::Platform, &by_url(&server.url("/hop")))
        .await
        .unwrap_err();
    assert!(
        reason(error).contains("could not be fetched"),
        "a redirect is an answer, never followed to the metadata address"
    );
}

struct StubFetcher {
    outcome: Result<FetchedDocument, FetchError>,
    calls: AtomicUsize,
    limit: std::sync::Mutex<Option<u64>>,
}

impl StubFetcher {
    fn new(outcome: Result<FetchedDocument, FetchError>) -> Arc<StubFetcher> {
        Arc::new(StubFetcher {
            outcome,
            calls: AtomicUsize::new(0),
            limit: std::sync::Mutex::new(None),
        })
    }
}

impl DocumentFetcher for StubFetcher {
    fn fetch<'a>(
        &'a self,
        _: FetchScope,
        _: &'a Url,
        max_bytes: u64,
    ) -> BoxFuture<'a, Result<FetchedDocument, FetchError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        *self.limit.lock().unwrap() = Some(max_bytes);
        Box::pin(std::future::ready(self.outcome.clone()))
    }
}

#[tokio::test]
async fn ocr_document_resolution_refuses_what_it_must_not_fetch() {
    let fetcher = StubFetcher::new(Err(FetchError::TooLarge));
    let documents = OcrDocuments::new(Arc::clone(&fetcher) as Arc<dyn DocumentFetcher>);

    let error = documents
        .resolve(FetchScope::Platform, &by_url("https://example.com/big.pdf"))
        .await
        .unwrap_err();
    assert!(
        matches!(error, AppError::PayloadTooLarge { limit_bytes } if u64::try_from(limit_bytes).unwrap() == MAX_DOCUMENT_BYTES),
        "{error:?}"
    );
    assert_eq!(
        *fetcher.limit.lock().unwrap(),
        Some(50 * 1024 * 1024),
        "the fetch stops at 50 MiB"
    );

    let inline = by_url(&data_url("application/pdf", &pdf(1, 1)));
    let calls = fetcher.calls.load(Ordering::SeqCst);
    assert_eq!(
        &documents
            .resolve(FetchScope::Platform, &inline)
            .await
            .unwrap()[..],
        &inline[..],
        "an inline document is not fetched"
    );
    assert_eq!(fetcher.calls.load(Ordering::SeqCst), calls);

    for body in [
        json!({ "model": "ocr", "document": { "type": "file", "file_id": "file-other-tenant" } }).to_string(),
        json!({ "model": "ocr" }).to_string(),
        json!({ "model": "ocr", "document": "https://example.com/a.pdf" }).to_string(),
        json!({ "model": "ocr", "document": { "type": "document_url", "document_url": "not a url" } }).to_string(),
        r#"{"model":"ocr","document":{"type":"document_url","document_url":"https://example.com/a.pdf"},"model":"other"}"#.to_owned(),
        "[]".to_owned(),
    ] {
        assert!(matches!(documents.resolve(FetchScope::Platform, body.as_bytes()).await, Err(AppError::InvalidRequest { .. })), "{body}");
    }
    assert_eq!(
        fetcher.calls.load(Ordering::SeqCst),
        calls,
        "none of them was fetched"
    );

    let served = StubFetcher::new(Ok(FetchedDocument {
        content_type: None,
        data: Bytes::from(pdf(2, 2)),
    }));
    let documents = OcrDocuments::new(Arc::clone(&served) as Arc<dyn DocumentFetcher>);
    let resolved = documents
        .resolve(FetchScope::Platform, &by_url("https://example.com/a.pdf"))
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&resolved).unwrap();
    assert_eq!(body["document"]["type"], "document_url");
    assert!(
        body["document"]["document_url"]
            .as_str()
            .unwrap()
            .starts_with("data:application/pdf;base64,")
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_fetched_document_reaches_the_upstream_inline_and_not_by_the_clients_address() {
    bounded(async {
        let server = serve().await;
        let mut rig = Rig::open("ocr_fetched", Setup::default()).await;
        media_group(&mut rig, "ocr", OCR_MODEL, 1).await;
        let url = server.url("/doc.pdf");
        let resolved = documents(loopback())
            .resolve(FetchScope::Platform, &by_url(&url))
            .await
            .unwrap();
        let mut inbound = rig.inbound(json!({}), &[]);
        inbound.body = resolved;
        complete(rig.pipeline::<OcrEndpoint>().run(inbound).await.unwrap());
        let sent = locked(&rig.stub_media.seen).ocrs[0].document.to_string();
        assert!(!sent.contains(&url), "{sent}");
        assert!(sent.contains("data:application/pdf;base64,"));
        let MediaBody::Ocr(call) = rig.stub_media.last_media() else {
            panic!("an ocr body")
        };
        assert_eq!(
            call.pages,
            Some(3),
            "the fetched document is billed by its page tree"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn token_metered_rerank_without_a_billed_figure_settles_at_the_admission_bound() {
    use litellm_domain::cost::meter::{InputUnit, Meter, TokenKind};
    bounded(async {
        let mut rig = Rig::open("rerank_tokens_at_bound", Setup::default()).await;
        media_group(&mut rig, "rr", RERANK_MODEL, 1).await;
        let meter = Meter::Input(InputUnit::Token(TokenKind::Text));
        locked(&rig.stub_media.bound_units).insert(meter, Quantity::from_u64(4096));
        let body = json!({ "model": "rr", "query": "q", "documents": vec!["x".repeat(100); 2] });
        complete(run::<RerankEndpoint>(&rig, body).await.unwrap());

        let usage = usage_of(&written(&rig)[0]);
        assert_eq!(usage.input_uncached, 4096);
        assert_eq!(usage.usage_source, UsageSource::Estimated);
        assert!(usage.service.is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_organizations_ocr_document_never_reaches_an_address_the_platform_allows() {
    let server = serve().await;
    let allowed = documents(loopback());
    let org = FetchScope::Org(litellm_domain::ids::OrgId::new(ulid::Ulid::new()));
    for url in [
        server.url("/doc.pdf"),
        "http://169.254.169.254/latest/meta-data".to_owned(),
    ] {
        let error = allowed.resolve(org, &by_url(&url)).await.unwrap_err();
        assert!(reason(error).contains("may not be fetched"), "{url}");
    }
    assert!(
        allowed
            .resolve(FetchScope::Platform, &by_url(&server.url("/doc.pdf")))
            .await
            .is_ok(),
        "the platform scope uses its allowlist"
    );
}
