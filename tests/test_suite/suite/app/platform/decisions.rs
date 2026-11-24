//! Decisions, SystemOne and extraction through `CallPipeline` (plan P9 Task 15; design §8.23.3):
//! the two decisions formats over one call, the answers in the caller's keys and order, billing,
//! the budget, and every way a request is refused before an upstream carrying the gateway's
//! credentials sees it: a stream, an address instead of an image, a field that names a resource,
//! a key the extraction does not define, what a deployment cannot take.
//!
//! D2 exception (plan E-T21-1): the upstream is the typed `StubMedia` of the pipeline rig. Its
//! usage and answers are chosen by the tests and serve only to check this repository's
//! arithmetic and control flow; it imitates no provider's bytes.

use std::collections::BTreeSet;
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
use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_app::inference::models::Models;
use litellm_app::platform::decisions::{
    DecisionBodies, DecisionsEndpoint, DecisionsForm, ExtractionEndpoint, ImageFetchLimits,
    SystemOneEndpoint,
};
use litellm_app::platform::error::PlatformError;
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit, TokenKind};
use litellm_domain::decisions::openai;
use litellm_domain::money::Quantity;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig, HttpDocumentFetcher, UrlPolicy};
use litellm_infra_postgres::models::PgDiscoveryRepo;
use litellm_ports::decisions::{DecisionsCaps, ImageLimits};
use litellm_ports::media::{
    DocumentFetcher, FetchError, FetchScope, FetchedDocument, MediaBody, bound_inputs,
};
use serde_json::{Value, json};
use url::Url;

use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::images::{complete, locked, media_group, png, run};
use crate::app::inference::rig::{Rig, STUB, closed_base};
use crate::app::inference::stream::{usage_of, written};
use crate::infra_postgres::billing::monthly;
use crate::support::{bounded, capture_traces};

const DECISIONS_MODEL: &str = "perplexity/pplx-decider-v1.2";
const EXTRACTION_MODEL: &str = "cloudflare/clairic";

fn image_url(width: u32) -> String {
    format!("data:image/png;base64,{}", STANDARD.encode(png(width, 8)))
}

fn systemone() -> Value {
    json!({
        "model": "dec",
        "state": "the ticket",
        "questions": {
            "urgent": { "type": "noul", "instructions": "Is it urgent?" },
            "kind": { "type": "choice", "instructions": "Which?",
                      "criteria": { "bug": "a defect", "feature": null } },
            "quality": { "type": "score", "criteria": ["poor", "good"] },
        },
    })
}

fn decisions() -> Value {
    json!({
        "model": "dec",
        "input": "the ticket",
        "questions": [
            { "type": "predicate", "name": "z", "instructions": "Urgent?" },
            { "type": "choice", "name": "a", "instructions": "Which?",
              "choices": [{ "value": "bug" }, { "value": "feature" }] },
            { "type": "score", "name": "m", "instructions": "How good?",
              "levels": [{ "label": "poor" }, { "label": "good" }] },
        ],
    })
}

fn extraction() -> Value {
    json!({
        "model": "ex",
        "state": "invoice total 12.5",
        "fields": { "total": { "type": "number" } },
    })
}

fn with(mut body: Value, extra: Value) -> Value {
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

async fn world(case: &str) -> Rig {
    let mut rig = Rig::open(case, Setup::default()).await;
    media_group(&mut rig, "dec", DECISIONS_MODEL, 1).await;
    media_group(&mut rig, "ex", EXTRACTION_MODEL, 1).await;
    rig
}

fn refusal(result: Result<impl std::fmt::Debug, AppError>) -> String {
    match result {
        Err(AppError::InvalidRequest { reason }) => reason,
        other => panic!("not a refusal of the request: {other:?}"),
    }
}

fn streaming_refused<T: std::fmt::Debug>(result: Result<T, AppError>) {
    assert!(
        matches!(
            result,
            Err(AppError::Platform(PlatformError::StreamingNotSupported))
        ),
        "{result:?}"
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn extraction_is_open_to_any_key_with_a_valid_key() {
    bounded(async {
        let rig = world("dec_extraction_open").await;
        let response = complete(run::<ExtractionEndpoint>(&rig, extraction()).await.unwrap());
        assert_eq!(response.0["answers"]["total"]["value"], 12.5);
        assert_eq!(
            response.0["model"], "ex",
            "the model the caller asked for, not the upstream's"
        );
        {
            let seen = locked(&rig.stub_media.seen);
            assert_eq!(seen.extractions.len(), 1);
            assert_eq!(seen.extractions[0].state, "invoice total 12.5");
            assert_eq!(seen.extractions[0].fields[0].0, "total");
        }

        let mut anonymous = rig.inbound(extraction(), &[]);
        anonymous.creds = None;
        let refused = rig.pipeline::<ExtractionEndpoint>().run(anonymous).await;
        assert!(matches!(refused, Err(AppError::Auth(_))), "{refused:?}");
        assert_eq!(rig.stub_media.calls(), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_true_is_400_streaming_not_supported() {
    bounded(async {
        let rig = world("dec_stream").await;
        let streaming = json!({ "stream": true });
        streaming_refused(
            run::<DecisionsEndpoint>(&rig, with(decisions(), streaming.clone())).await,
        );
        streaming_refused(
            run::<SystemOneEndpoint>(&rig, with(systemone(), streaming.clone())).await,
        );
        streaming_refused(
            run::<ExtractionEndpoint>(&rig, with(extraction(), streaming.clone())).await,
        );
        let malformed =
            run::<DecisionsEndpoint>(&rig, with(decisions(), json!({ "stream": "yes" }))).await;
        assert!(matches!(malformed, Err(AppError::InvalidRequest { .. })));
        assert_eq!(rig.stub_media.calls(), 0);

        let fetcher = StubFetcher::new(Vec::new());
        let bodies = bodies(&fetcher, ImageFetchLimits::default());
        let raw = with(decisions(), streaming.clone())
            .to_string()
            .into_bytes();
        streaming_refused(
            bodies
                .resolve_decisions(FetchScope::Platform, DecisionsForm::OpenAi, &raw)
                .await,
        );
        let raw = with(systemone(), streaming.clone())
            .to_string()
            .into_bytes();
        streaming_refused(
            bodies
                .resolve_decisions(FetchScope::Platform, DecisionsForm::SystemOne, &raw)
                .await,
        );
        let raw = with(extraction(), streaming).to_string().into_bytes();
        streaming_refused(bodies.resolve_extraction(&[], &raw));

        complete(
            run::<DecisionsEndpoint>(&rig, with(decisions(), json!({ "stream": false })))
                .await
                .unwrap(),
        );
        assert_eq!(rig.stub_media.calls(), 1, "stream=false is a plain call");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn systemone_request_is_bridged_when_the_target_speaks_decisions() {
    bounded(async {
        let rig = world("dec_bridge").await;
        complete(run::<SystemOneEndpoint>(&rig, systemone()).await.unwrap());
        let ir = locked(&rig.stub_media.seen).decisions[0].clone();
        assert_eq!(
            openai::from_ir("gpt-x", &ir).unwrap(),
            json!({
                "model": "gpt-x",
                "input": "the ticket",
                "questions": [
                    { "type": "choice", "name": "kind", "instructions": "Which?",
                      "choices": [{ "value": "bug", "description": "a defect" },
                                  { "value": "feature" }] },
                    { "type": "score", "name": "quality",
                      "instructions": "Which level best fits the input?",
                      "levels": [{ "label": "poor" }, { "label": "good" }] },
                    { "type": "predicate", "name": "urgent", "instructions": "Is it urgent?" },
                ],
            })
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn answers_keep_caller_key_names_and_order_through_the_pipeline() {
    bounded(async {
        let rig = world("dec_answers").await;
        let answered = complete(run::<DecisionsEndpoint>(&rig, decisions()).await.unwrap()).0;
        let order: Vec<(&str, &str)> = answered["answers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|answer| {
                (
                    answer["name"].as_str().unwrap(),
                    answer["type"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            order,
            [("z", "predicate"), ("a", "choice"), ("m", "score")],
            "the order the caller asked in, not alphabetical"
        );
        assert_eq!(answered["model"], "provider-model");

        let answered = complete(run::<SystemOneEndpoint>(&rig, systemone()).await.unwrap()).0;
        let answers = answered["answers"].as_object().unwrap();
        assert_eq!(
            answers.keys().cloned().collect::<BTreeSet<_>>(),
            ["kind", "quality", "urgent"].map(str::to_owned).into()
        );
        assert_eq!(answers["urgent"]["type"], "noul");
        assert_eq!(answers["kind"]["choice"], "bug");
        assert_eq!(answers["quality"]["type"], "score");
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
    let image = png(8, 8);
    let mut big = png(8, 8);
    big.extend_from_slice(&[0u8; 4096]);
    let app = Router::new()
        .route(
            "/a.png",
            get({
                let image = image.clone();
                move || {
                    let image = image.clone();
                    async move { ([(header::CONTENT_TYPE, "image/png")], image) }
                }
            }),
        )
        .route(
            "/liar.png",
            get({
                let image = image.clone();
                move || {
                    let image = image.clone();
                    async move { ([(header::CONTENT_TYPE, "image/jpeg")], image) }
                }
            }),
        )
        .route(
            "/big.png",
            get(move || {
                let big = big.clone();
                async move { ([(header::CONTENT_TYPE, "image/png")], big) }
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
            eprintln!("image server stopped: {error}");
        }
    });
    Served { addr, task }
}

fn fetching(policy: UrlPolicy, limits: ImageFetchLimits) -> DecisionBodies {
    let clients = Arc::new(HttpClients::new(HttpConfig::default()).unwrap());
    DecisionBodies::new(Arc::new(HttpDocumentFetcher::new(clients, policy)), limits)
}

fn loopback() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()])
}

fn systemone_with(urls: &[&str]) -> Vec<u8> {
    with(systemone(), json!({ "images": urls }))
        .to_string()
        .into_bytes()
}

fn openai_with(urls: &[&str]) -> Vec<u8> {
    let parts: Vec<Value> = urls
        .iter()
        .map(|url| json!({ "type": "input_image", "image_url": url }))
        .chain([json!({ "type": "input_text", "text": "the ticket" })])
        .collect();
    let mut body = decisions();
    body["input"] = json!([{ "role": "user", "type": "message", "content": parts }]);
    body.to_string().into_bytes()
}

fn remote_refusal(reason: String, wanted: &str, what: &str) {
    assert!(reason.contains(wanted), "{what}: {reason}");
}

#[tokio::test]
async fn remote_image_fetch_goes_through_url_policy_and_size_limit() {
    let server = serve().await;
    let public = fetching(UrlPolicy::public_only(), ImageFetchLimits::default());
    for url in [
        server.url("/a.png"),
        "http://169.254.169.254/latest/meta-data".to_owned(),
        "http://10.0.0.5/a.png".to_owned(),
        "http://[::1]/a.png".to_owned(),
        "http://localhost/a.png".to_owned(),
    ] {
        remote_refusal(
            refusal(
                public
                    .resolve_decisions(
                        FetchScope::Platform,
                        DecisionsForm::SystemOne,
                        &systemone_with(&[&url]),
                    )
                    .await,
            ),
            "may not be fetched",
            &url,
        );
        remote_refusal(
            refusal(
                public
                    .resolve_decisions(
                        FetchScope::Platform,
                        DecisionsForm::OpenAi,
                        &openai_with(&[&url]),
                    )
                    .await,
            ),
            "may not be fetched",
            &url,
        );
    }

    let allowed = fetching(loopback(), ImageFetchLimits::default());
    let expected = image_url(8);
    let resolved = allowed
        .resolve_decisions(
            FetchScope::Platform,
            DecisionsForm::SystemOne,
            &systemone_with(&[&server.url("/a.png")]),
        )
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&resolved).unwrap();
    assert_eq!(
        body["images"],
        json!([expected]),
        "the bytes the server sent, inline"
    );
    assert_eq!(
        body["state"], "the ticket",
        "the rest of the request is kept"
    );
    let resolved = allowed
        .resolve_decisions(
            FetchScope::Platform,
            DecisionsForm::OpenAi,
            &openai_with(&[&server.url("/a.png"), &expected]),
        )
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&resolved).unwrap();
    assert_eq!(body["input"][0]["content"][0]["image_url"], expected);
    assert_eq!(
        body["input"][0]["content"][1]["image_url"], expected,
        "an image that was inline stays as it was"
    );
    assert_eq!(body["input"][0]["content"][2]["text"], "the ticket");

    for (path, wanted) in [
        ("/liar.png", "declared"),
        ("/page.html", "not a PNG"),
        ("/missing", "could not be fetched"),
        ("/hop", "could not be fetched"),
    ] {
        remote_refusal(
            refusal(
                allowed
                    .resolve_decisions(
                        FetchScope::Platform,
                        DecisionsForm::SystemOne,
                        &systemone_with(&[&server.url(path)]),
                    )
                    .await,
            ),
            wanted,
            path,
        );
    }

    let small = fetching(
        loopback(),
        ImageFetchLimits {
            max_image_bytes: 1024,
            ..ImageFetchLimits::default()
        },
    );
    let too_big = small
        .resolve_decisions(
            FetchScope::Platform,
            DecisionsForm::SystemOne,
            &systemone_with(&[&server.url("/big.png")]),
        )
        .await;
    assert!(
        matches!(
            too_big,
            Err(AppError::PayloadTooLarge { limit_bytes: 1024 })
        ),
        "{too_big:?}"
    );
}

struct StubFetcher {
    documents: std::collections::BTreeMap<String, Result<FetchedDocument, FetchError>>,
    calls: AtomicUsize,
    asked: std::sync::Mutex<Vec<(String, u64)>>,
}

impl StubFetcher {
    fn new(documents: Vec<(String, Result<FetchedDocument, FetchError>)>) -> Arc<StubFetcher> {
        Arc::new(StubFetcher {
            documents: documents.into_iter().collect(),
            calls: AtomicUsize::new(0),
            asked: std::sync::Mutex::new(Vec::new()),
        })
    }

    fn asked(&self) -> Vec<(String, u64)> {
        self.asked.lock().unwrap().clone()
    }
}

impl DocumentFetcher for StubFetcher {
    fn fetch<'a>(
        &'a self,
        _: FetchScope,
        url: &'a Url,
        max_bytes: u64,
    ) -> BoxFuture<'a, Result<FetchedDocument, FetchError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.asked
            .lock()
            .unwrap()
            .push((url.to_string(), max_bytes));
        let answer = match self.documents.get(url.as_str()) {
            Some(Ok(document)) if u64::try_from(document.data.len()).unwrap() > max_bytes => {
                Err(FetchError::TooLarge)
            }
            Some(answer) => answer.clone(),
            None => Err(FetchError::Failed),
        };
        Box::pin(std::future::ready(answer))
    }
}

fn bodies(fetcher: &Arc<StubFetcher>, limits: ImageFetchLimits) -> DecisionBodies {
    DecisionBodies::new(Arc::clone(fetcher) as Arc<dyn DocumentFetcher>, limits)
}

fn image_of(len: usize) -> Result<FetchedDocument, FetchError> {
    let mut data = png(8, 8);
    data.resize(len, 0);
    Ok(FetchedDocument {
        content_type: Some("image/png".to_owned()),
        data: Bytes::from(data),
    })
}

#[tokio::test]
async fn remote_image_limits_are_enforced_before_the_next_fetch() {
    let urls: Vec<String> = (0..9)
        .map(|n| format!("https://example.com/{n}.png"))
        .collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let fetcher = StubFetcher::new(Vec::new());
    let limits = ImageFetchLimits {
        max_images: 8,
        max_image_bytes: 100,
        max_total_bytes: 150,
    };
    let bodies = bodies(&fetcher, limits);
    remote_refusal(
        refusal(
            bodies
                .resolve_decisions(
                    FetchScope::Platform,
                    DecisionsForm::SystemOne,
                    &systemone_with(&refs),
                )
                .await,
        ),
        "at most 8 remote images",
        "nine addresses",
    );
    assert_eq!(fetcher.calls.load(Ordering::SeqCst), 0, "none was fetched");

    let fetcher = StubFetcher::new(
        (0..3)
            .map(|n| (format!("https://example.com/{n}.png"), image_of(90)))
            .collect(),
    );
    let bodies = self::bodies(&fetcher, limits);
    let error = bodies
        .resolve_decisions(
            FetchScope::Platform,
            DecisionsForm::SystemOne,
            &systemone_with(&refs[..3]),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(error, AppError::PayloadTooLarge { limit_bytes: 60 }),
        "{error:?}"
    );
    assert_eq!(
        fetcher.asked(),
        [
            ("https://example.com/0.png".to_owned(), 100),
            ("https://example.com/1.png".to_owned(), 60),
        ],
        "the second fetch gets what the budget has left and the third never starts"
    );

    let fetcher = StubFetcher::new(vec![(
        "https://example.com/0.png".to_owned(),
        Err(FetchError::Refused),
    )]);
    let bodies = self::bodies(&fetcher, limits);
    remote_refusal(
        refusal(
            bodies
                .resolve_decisions(
                    FetchScope::Platform,
                    DecisionsForm::SystemOne,
                    &systemone_with(&refs[..3]),
                )
                .await,
        ),
        "may not be fetched",
        "the first refusal",
    );
    assert_eq!(
        fetcher.calls.load(Ordering::SeqCst),
        1,
        "the addresses after a refusal are not fetched"
    );

    let fetcher = StubFetcher::new(vec![("https://example.com/0.png".to_owned(), image_of(40))]);
    let bodies = self::bodies(&fetcher, limits);
    let twice = [refs[0], refs[0]];
    let resolved = bodies
        .resolve_decisions(
            FetchScope::Platform,
            DecisionsForm::SystemOne,
            &systemone_with(&twice),
        )
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&resolved).unwrap();
    assert_eq!(body["images"][0], body["images"][1]);
    assert_eq!(
        fetcher.calls.load(Ordering::SeqCst),
        1,
        "one address, one fetch"
    );

    let inline = systemone_with(&[&image_url(8)]);
    let calls = fetcher.calls.load(Ordering::SeqCst);
    assert_eq!(
        &bodies
            .resolve_decisions(FetchScope::Platform, DecisionsForm::SystemOne, &inline)
            .await
            .unwrap()[..],
        &inline[..],
        "an inline image is not fetched and the body is not rewritten"
    );
    assert_eq!(fetcher.calls.load(Ordering::SeqCst), calls);

    for raw in [
        br#"{"model":"dec","state":"s","state":"t","questions":{}}"#.to_vec(),
        b"[]".to_vec(),
        b"not json".to_vec(),
    ] {
        assert!(matches!(
            bodies
                .resolve_decisions(FetchScope::Platform, DecisionsForm::SystemOne, &raw)
                .await,
            Err(AppError::InvalidRequest { .. })
        ));
    }
    assert_eq!(fetcher.calls.load(Ordering::SeqCst), calls);
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_address_that_reaches_the_pipeline_is_never_forwarded() {
    bounded(async {
        let rig = world("dec_remote_direct").await;
        for (what, reason) in [
            (
                "a remote image of a SystemOne request",
                refusal(
                    run::<SystemOneEndpoint>(
                        &rig,
                        with(systemone(), json!({ "images": ["https://example.com/a.png"] })),
                    )
                    .await,
                ),
            ),
            (
                "a remote image of a message",
                refusal(
                    run::<DecisionsEndpoint>(
                        &rig,
                        with(
                            decisions(),
                            json!({ "input": [{ "role": "user", "type": "message", "content": [
                                { "type": "input_image", "image_url": "http://169.254.169.254/x.png" }
                            ] }] }),
                        ),
                    )
                    .await,
                ),
            ),
            (
                "an image that is neither inline nor an address",
                refusal(
                    run::<DecisionsEndpoint>(
                        &rig,
                        with(
                            decisions(),
                            json!({ "input": [{ "role": "user", "type": "message", "content": [
                                { "type": "input_image", "image_url": "ftp://example.com/x.png" }
                            ] }] }),
                        ),
                    )
                    .await,
                ),
            ),
        ] {
            assert!(reason.contains("inline"), "{what}: {reason}");
        }
        assert_eq!(rig.stub_media.calls(), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn fields_that_name_a_resource_do_not_go_upstream() {
    bounded(async {
        let rig = world("dec_pointers").await;
        let extras = [
            json!({ "type": "noul", "instructions": "x", "callback": "https://example.com/hook" }),
            json!({ "type": "choice", "criteria": { "a": null, "b": null }, "file_id": "file-1" }),
            json!({ "type": "box", "instructions": "x", "nested": { "image_url": "gs://bucket/a.png" } }),
        ];
        for question in extras {
            let body = with(systemone(), json!({ "questions": { "q": question } }));
            let reason = refusal(run::<SystemOneEndpoint>(&rig, body).await);
            assert!(
                reason.contains("not accepted") || reason.contains("reference"),
                "{reason}"
            );
        }
        let prose = with(
            systemone(),
            json!({ "state": "see https://example.com/ticket/7",
                    "questions": { "q": { "type": "noul",
                        "instructions": "Is https://example.com/policy followed?" } } }),
        );
        complete(run::<SystemOneEndpoint>(&rig, prose).await.unwrap());
        assert_eq!(rig.stub_media.calls(), 1, "prose is prose, not a reference");

        let cases = [
            with(extraction(), json!({ "fields": { "f": { "type": "text", "url": "https://example.com" } } })),
            with(extraction(), json!({ "options": { "callback": "https://example.com/hook" } })),
            with(extraction(), json!({ "images": ["https://example.com/a.png"] })),
            with(extraction(), json!({ "images": [{ "content_type": "image/png", "base64": "AAAA", "url": "https://example.com" }] })),
            with(extraction(), json!({ "images": [{ "content_type": "text/plain", "base64": "AAAA" }] })),
            with(extraction(), json!({ "images": ["data:text/plain;base64,AAAA"] })),
        ];
        for body in cases {
            refusal(run::<ExtractionEndpoint>(&rig, body.clone()).await);
        }
        assert_eq!(rig.stub_media.calls(), 1, "no extraction reached the upstream");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn gateway_keys_are_stripped_before_extraction_is_judged() {
    bounded(async {
        let rig = world("dec_extraction_keys").await;
        let fetcher = StubFetcher::new(Vec::new());
        let bodies = bodies(&fetcher, ImageFetchLimits::default());
        let resolve = |body: Value| bodies.resolve_extraction(&[], body.to_string().as_bytes());

        let controlled = resolve(with(
            extraction(),
            json!({ "litellm": { "num_retries": 0 }, "user": "u-1", "metadata": { "a": 1 } }),
        ))
        .unwrap();
        let body: Value = serde_json::from_slice(&controlled).unwrap();
        assert!(
            body.get("litellm").is_some(),
            "the pipeline still needs its controls"
        );
        let mut inbound = rig.inbound(json!({}), &[]);
        inbound.body = controlled;
        complete(
            rig.pipeline::<ExtractionEndpoint>()
                .run(inbound)
                .await
                .unwrap(),
        );

        for body in [
            with(extraction(), json!({ "bogus": 1 })),
            with(extraction(), json!({ "api_key": "sk-client" })),
            with(extraction(), json!({ "api_base": "https://example.com" })),
            with(
                extraction(),
                json!({ "bogus": 1, "additional_drop_params": ["other"] }),
            ),
            with(extraction(), json!({ "bogus": 1, "drop_params": false })),
            with(
                extraction(),
                json!({ "bogus": 1, "litellm": { "drop": ["other"] } }),
            ),
        ] {
            let reason = refusal(resolve(body.clone()));
            assert!(reason.contains("unknown top-level key"), "{body}: {reason}");
        }
        assert!(matches!(
            resolve(with(extraction(), json!({ "drop_params": "yes" }))),
            Err(AppError::InvalidRequest { .. })
        ));
        assert!(matches!(
            resolve(with(
                extraction(),
                json!({ "additional_drop_params": "bogus" })
            )),
            Err(AppError::InvalidRequest { .. })
        ));

        for dropping in [
            json!({ "bogus": 1, "drop_params": true }),
            json!({ "bogus": 1, "additional_drop_params": ["bogus"] }),
            json!({ "bogus": 1, "litellm": { "drop_params": true } }),
            json!({ "bogus": 1, "litellm": { "drop": ["bogus"] } }),
        ] {
            let kept = resolve(with(extraction(), dropping.clone())).unwrap();
            let body: Value = serde_json::from_slice(&kept).unwrap();
            assert!(
                body.get("bogus").is_none(),
                "{dropping}: dropped, never forwarded"
            );
            assert!(
                body.get("drop_params").is_none() && body.get("additional_drop_params").is_none()
            );
            if dropping.get("litellm").is_none() {
                let mut inbound = rig.inbound(json!({}), &[]);
                inbound.body = kept;
                complete(
                    rig.pipeline::<ExtractionEndpoint>()
                        .run(inbound)
                        .await
                        .unwrap(),
                );
            }
        }
        assert_eq!(fetcher.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn billing_counts_llm_tokens_and_images() {
    bounded(async {
        let rig = world("dec_billing").await;
        *locked(&rig.stub_media.usage) = Usage {
            input_uncached: 120,
            output_text: 7,
            image_in: 300,
            ..Usage::default()
        };
        let body = with(
            systemone(),
            json!({ "images": [image_url(8), image_url(16)] }),
        );
        complete(run::<SystemOneEndpoint>(&rig, body).await.unwrap());
        let usage = usage_of(&written(&rig)[0]);
        assert_eq!(
            (usage.input_uncached, usage.output_text, usage.image_in),
            (120, 7, 300),
            "what the upstream reported is what is billed"
        );
        assert_eq!(usage.usage_source, UsageSource::Upstream);
        assert_eq!(usage.requests, 1);
        let MediaBody::Decisions(call) = rig.stub_media.last_media() else {
            panic!("a decisions body")
        };
        assert_eq!(call.request.input.images().len(), 2);
        assert_eq!(
            bound_inputs(&MediaBody::Decisions(call)).image_in_n,
            Some(2),
            "the bound is told how many images come in"
        );

        let message = json!([{ "role": "user", "type": "message", "content": [
            { "type": "input_image", "image_url": image_url(8) },
            { "type": "input_text", "text": "the ticket" }] }]);
        complete(
            run::<DecisionsEndpoint>(&rig, with(decisions(), json!({ "input": message })))
                .await
                .unwrap(),
        );
        let MediaBody::Decisions(call) = rig.stub_media.last_media() else {
            panic!("a decisions body")
        };
        assert_eq!(
            bound_inputs(&MediaBody::Decisions(call)).image_in_n,
            Some(1)
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unreported_usage_settles_at_the_admission_bound() {
    bounded(async {
        let rig = world("dec_unreported").await;
        {
            let mut units = locked(&rig.stub_media.bound_units);
            units.insert(
                Meter::Input(InputUnit::Token(TokenKind::Text)),
                Quantity::from_u64(40),
            );
            units.insert(
                Meter::Output(OutputUnit::Token(TokenKind::Text)),
                Quantity::from_u64(10),
            );
        }
        complete(run::<DecisionsEndpoint>(&rig, decisions()).await.unwrap());
        let usage = usage_of(&written(&rig)[0]);
        assert_eq!((usage.input_uncached, usage.output_text), (40, 10));
        assert_eq!(usage.usage_source, UsageSource::Estimated);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn hard_budget_denies_before_any_upstream_call() {
    bounded(async {
        let mut rig = Rig::open(
            "dec_budget",
            Setup {
                team_policy: Some(policy(Some(monthly("0.0000001")), None)),
                ..Setup::default()
            },
        )
        .await;
        media_group(&mut rig, "dec", DECISIONS_MODEL, 1).await;
        media_group(&mut rig, "ex", EXTRACTION_MODEL, 1).await;
        let denied = run::<DecisionsEndpoint>(&rig, decisions()).await;
        assert!(
            matches!(
                denied,
                Err(AppError::Admission(AdmissionFailure::BudgetExceeded { .. }))
            ),
            "{denied:?}"
        );
        let denied = run::<ExtractionEndpoint>(&rig, extraction()).await;
        assert!(
            matches!(
                denied,
                Err(AppError::Admission(AdmissionFailure::BudgetExceeded { .. }))
            ),
            "{denied:?}"
        );
        assert_eq!(rig.stub_media.calls(), 0, "nothing was sent upstream");
        rig.close().await;
    })
    .await;
}

fn caps(edit: impl FnOnce(&mut DecisionsCaps)) -> DecisionsCaps {
    let mut caps = DecisionsCaps {
        images: Some(ImageLimits::default()),
        assets: true,
        box_questions: true,
        audio: false,
        video: false,
        safety_identifier: true,
    };
    edit(&mut caps);
    caps
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_deployment_that_cannot_take_the_request_refuses_it_with_the_reason() {
    bounded(async {
        let rig = world("dec_caps").await;
        let one = with(systemone(), json!({ "images": [image_url(8)] }));
        let two = with(
            systemone(),
            json!({ "images": [image_url(8), image_url(16)] }),
        );
        let boxed = with(
            systemone(),
            json!({ "questions": { "q": { "type": "box", "instructions": "the mug" } } }),
        );
        let assets = with(
            systemone(),
            json!({ "assets": { "logo": { "format": "png", "data_base64": "AAAA" } } }),
        );
        let audio = with(
            systemone(),
            json!({ "audio": ["data:audio/wav;base64,AAAA"] }),
        );
        let videos = with(
            systemone(),
            json!({ "videos": ["data:video/mp4;base64,AAAA"] }),
        );
        let identified = with(decisions(), json!({ "safety_identifier": "user-1" }));
        let cases: Vec<(&str, Value, DecisionsCaps, &str)> = vec![
            ("images", one.clone(), caps(|c| c.images = None), "images"),
            (
                "image count",
                two.clone(),
                caps(|c| {
                    c.images = Some(ImageLimits {
                        max_images: Some(1),
                        ..ImageLimits::default()
                    })
                }),
                "images",
            ),
            (
                "image size",
                one.clone(),
                caps(|c| {
                    c.images = Some(ImageLimits {
                        max_image_bytes: Some(8),
                        ..ImageLimits::default()
                    })
                }),
                "images",
            ),
            (
                "total image size",
                two,
                caps(|c| {
                    c.images = Some(ImageLimits {
                        max_total_bytes: Some(40),
                        ..ImageLimits::default()
                    })
                }),
                "images",
            ),
            (
                "image type",
                one.clone(),
                caps(|c| {
                    c.images = Some(ImageLimits {
                        media_types: Some(BTreeSet::from(["image/jpeg".to_owned()])),
                        ..ImageLimits::default()
                    });
                }),
                "images",
            ),
            (
                "box",
                boxed,
                caps(|c| c.box_questions = false),
                "box questions",
            ),
            ("assets", assets, caps(|c| c.assets = false), "assets"),
            ("audio", audio.clone(), caps(|_| {}), "audio"),
            ("video", videos.clone(), caps(|_| {}), "videos"),
            (
                "safety identifier",
                identified.clone(),
                caps(|c| c.safety_identifier = false),
                "safety_identifier",
            ),
            (
                "two at once",
                with(
                    one.clone(),
                    json!({ "audio": ["data:audio/wav;base64,AAAA"] }),
                ),
                caps(|c| c.images = None),
                "images, audio",
            ),
        ];
        for (what, body, wanted, name) in cases {
            *locked(&rig.stub_media.decisions_caps) = wanted;
            let endpoint_is_openai = body.get("input").is_some();
            let reason = if endpoint_is_openai {
                refusal(run::<DecisionsEndpoint>(&rig, body).await)
            } else {
                refusal(run::<SystemOneEndpoint>(&rig, body).await)
            };
            assert_eq!(
                reason,
                format!("the model does not support: {name}"),
                "{what}"
            );
        }
        assert_eq!(rig.stub_media.calls(), 0, "no refused request was sent");

        *locked(&rig.stub_media.decisions_caps) = caps(|c| {
            c.audio = true;
            c.video = true;
        });
        complete(run::<SystemOneEndpoint>(&rig, audio).await.unwrap());
        complete(run::<SystemOneEndpoint>(&rig, videos).await.unwrap());
        complete(run::<DecisionsEndpoint>(&rig, identified).await.unwrap());
        assert_eq!(
            rig.stub_media.calls(),
            3,
            "what the deployment takes is sent"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_group_without_a_decisions_deployment_does_not_serve_the_endpoint() {
    bounded(async {
        let mut rig = Rig::open("dec_not_served", Setup::default()).await;
        let chat = rig
            .group(
                "chat-only",
                litellm_domain::admission::models::ModelGroupKind::Exact,
                litellm_test_suite::tenant::GroupPolicy::default(),
            )
            .await;
        rig.deployment(chat, STUB, closed_base(), "gpt-4o").await;
        rig.publish().await;
        let body = with(decisions(), json!({ "model": "chat-only" }));
        assert_eq!(
            refusal(run::<DecisionsEndpoint>(&rig, body).await),
            "the model does not serve this endpoint"
        );
        media_group(&mut rig, "chat-catalog", "gpt-4o", 1).await;
        let body = with(decisions(), json!({ "model": "chat-catalog" }));
        let contradicted = run::<DecisionsEndpoint>(&rig, body).await;
        assert!(
            matches!(contradicted, Err(AppError::Routing(_))),
            "a catalog entry that says chat excludes the deployment: {contradicted:?}"
        );
        assert_eq!(rig.stub_media.calls(), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn decision_body_content_is_not_logged_when_content_policy_is_none() {
    bounded(async {
        let (logs, _guard) = capture_traces();
        let rig = world("dec_content").await;
        let secret = "ZZ-SENTINEL-the-patient-has-a-rash";
        let body = with(
            systemone(),
            json!({ "state": secret, "images": [image_url(8)],
                    "questions": { "q": { "type": "noul", "instructions": secret } } }),
        );
        complete(run::<SystemOneEndpoint>(&rig, body).await.unwrap());
        let refused = run::<SystemOneEndpoint>(
            &rig,
            with(
                systemone(),
                json!({ "state": secret, "images": ["https://example.com/a.png"] }),
            ),
        )
        .await;
        assert!(refused.is_err());
        let items = written(&rig);
        assert!(
            items.iter().all(|item| item.meta.payload.is_none()),
            "no content was sealed under the default policy"
        );
        let text = logs.text();
        assert!(
            !text.contains(secret),
            "a log line or span carries the request"
        );
        assert!(!text.contains(&image_url(8)), "a log line carries an image");
        rig.close().await;
    })
    .await;
}

async fn principal(rig: &Rig) -> Arc<litellm_app::auth::Principal> {
    use litellm_app::auth::{Credentials, RequestContext};
    use litellm_app::identity::api_auth::ApiAuthentication;
    let services = rig.services();
    services
        .auth
        .authenticate_inference(
            Some(&Credentials::Bearer(rig.key_secret().clone())),
            &RequestContext {
                peer: [127, 0, 0, 1].into(),
                client_ip: [127, 0, 0, 1].into(),
                method: "GET".to_owned(),
                route: "/v1/models".to_owned(),
                trusted_peer: false,
                identity_headers: std::collections::BTreeMap::new(),
                webhook_headers: std::collections::BTreeMap::new(),
            },
        )
        .await
        .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn model_listing_exposes_mode_decisions_and_alias_evaluation_with_supported_endpoints() {
    bounded(async {
        let mut rig = Rig::open("dec_listing", Setup::default()).await;
        for (group, model) in [
            (
                "listed-decisions",
                "fireworks_ai/accounts/fireworks/models/rune",
            ),
            ("listed-evaluation", DECISIONS_MODEL),
            ("listed-extraction", EXTRACTION_MODEL),
            ("listed-systemone", "laya/english"),
            ("listed-endpoint", "gpt-6-luna"),
        ] {
            media_group(&mut rig, group, model, 1).await;
        }
        let p = principal(&rig).await;
        let models = Models::new(
            rig.services().snapshot.clone(),
            Arc::new(PgDiscoveryRepo::new(rig.pools())),
            Arc::new(litellm_app::SystemClock),
        );
        let facts = |group: &'static str| {
            let models = &models;
            let p = &p;
            async move { models.get(p, group, false).await.unwrap().x_litellm }
        };
        assert_eq!(
            facts("listed-decisions").await.mode.as_deref(),
            Some("decisions")
        );
        assert_eq!(
            facts("listed-evaluation").await.mode.as_deref(),
            Some("evaluation"),
            "the alias is listed as the catalog states it"
        );
        assert_eq!(
            facts("listed-extraction").await.mode.as_deref(),
            Some("extraction")
        );
        assert!(
            facts("listed-systemone")
                .await
                .supported_endpoints
                .contains(&"/v1/systemone".to_owned())
        );
        assert!(
            facts("listed-endpoint")
                .await
                .supported_endpoints
                .contains(&"/v1/decisions".to_owned())
        );
        let listed = models.list(&p, false).await.unwrap();
        assert!(
            listed
                .data
                .iter()
                .any(|model| model.id == "listed-systemone"
                    && model
                        .x_litellm
                        .supported_endpoints
                        .contains(&"/v1/systemone".to_owned())),
            "the listing carries them too"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_organizations_images_never_reach_an_address_the_platform_allows() {
    let server = serve().await;
    let allowed = fetching(loopback(), ImageFetchLimits::default());
    let org = FetchScope::Org(litellm_domain::ids::OrgId::new(ulid::Ulid::new()));
    let local = server.url("/a.png");
    for (form, raw) in [
        (DecisionsForm::SystemOne, systemone_with(&[&local])),
        (DecisionsForm::OpenAi, openai_with(&[&local])),
        (
            DecisionsForm::SystemOne,
            systemone_with(&["http://169.254.169.254/latest/meta-data"]),
        ),
    ] {
        remote_refusal(
            refusal(allowed.resolve_decisions(org, form, &raw).await),
            "may not be fetched",
            "organization scope",
        );
    }
    let resolved = allowed
        .resolve_decisions(
            FetchScope::Platform,
            DecisionsForm::SystemOne,
            &systemone_with(&[&local]),
        )
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&resolved).unwrap();
    assert_eq!(
        body["images"],
        json!([image_url(8)]),
        "the platform scope uses its allowlist"
    );
}
