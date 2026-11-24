//! The decisions routes over HTTP (plan P9 Task 15): the three endpoints under every path, the
//! streaming refusal with its code, extraction open to every key, and the images a request names:
//! fetched by the gateway through the URL policy only after the caller is authenticated, and never
//! sent upstream as an address.
//!
//! D2 exception: the upstream is the typed `StubMedia` of the pipeline rig.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::Body;
use axum::http::{StatusCode, header};
use axum::routing::get;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_api_http::decisions::attach;
use litellm_app::platform::decisions::{DecisionBodies, ImageFetchLimits};
use litellm_domain::decisions::ir::Media;
use litellm_infra_http::{HttpClients, HttpConfig, HttpDocumentFetcher, UrlPolicy};
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope, FetchedDocument};
use serde_json::{Value, json};
use url::Url;

use super::inference::{Site, json_of, request, with_headers};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::inference::images::{locked, media_group, png};
use crate::support::bounded;

const DECISIONS_MODEL: &str = "perplexity/pplx-decider-v1.2";
const EXTRACTION_MODEL: &str = "cloudflare/clairic";

/// Answers every fetch with a PNG and keeps the scope it was asked for.
#[derive(Default)]
pub(super) struct ScopeFetcher {
    pub(super) scopes: std::sync::Mutex<Vec<FetchScope>>,
}

impl DocumentFetcher for ScopeFetcher {
    fn fetch<'a>(
        &'a self,
        scope: FetchScope,
        _: &'a Url,
        _: u64,
    ) -> BoxFuture<'a, Result<FetchedDocument, FetchError>> {
        self.scopes.lock().unwrap().push(scope);
        Box::pin(std::future::ready(Ok(FetchedDocument {
            content_type: Some("image/png".to_owned()),
            data: Bytes::from(png(8, 8)),
        })))
    }
}

struct CountingFetcher {
    calls: AtomicUsize,
}

impl DocumentFetcher for CountingFetcher {
    fn fetch<'a>(
        &'a self,
        _: FetchScope,
        _: &'a Url,
        _: u64,
    ) -> BoxFuture<'a, Result<FetchedDocument, FetchError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(Err(FetchError::Failed)))
    }
}

async fn decisions_site(case: &str, fetcher: Arc<dyn DocumentFetcher>) -> (Site, Router) {
    let mut site = Site::open(case, Setup::default(), 100).await;
    media_group(&mut site.rig, "dec", DECISIONS_MODEL, 1).await;
    media_group(&mut site.rig, "ex", EXTRACTION_MODEL, 1).await;
    let bodies = Arc::new(DecisionBodies::new(fetcher, ImageFetchLimits::default()));
    let app = attach(site.app.clone(), bodies);
    (site, app)
}

fn public_fetcher() -> Arc<dyn DocumentFetcher> {
    let clients = Arc::new(HttpClients::new(HttpConfig::default()).unwrap());
    Arc::new(HttpDocumentFetcher::new(clients, UrlPolicy::public_only()))
}

fn json_post(path: &str, key: Option<&str>, body: &Value) -> axum::http::Request<Body> {
    with_headers(
        request("POST", path, key, Body::from(body.to_string())),
        &[("content-type", "application/json")],
    )
}

fn systemone(extra: Value) -> Value {
    let mut body = json!({
        "model": "dec",
        "state": "the ticket",
        "questions": { "urgent": { "type": "noul", "instructions": "Is it urgent?" } },
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

fn decisions() -> Value {
    json!({
        "model": "dec",
        "input": "the ticket",
        "questions": [{ "type": "predicate", "name": "urgent", "instructions": "Is it urgent?" }],
    })
}

fn extraction(extra: Value) -> Value {
    let mut body = json!({
        "model": "ex",
        "state": "invoice total 12.5",
        "fields": { "total": { "type": "number" } },
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

fn message(error: &Bytes) -> String {
    json_of(error)["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_path_serves_its_endpoint_and_answers_in_the_callers_format() {
    bounded(async {
        let fetcher = Arc::new(CountingFetcher {
            calls: AtomicUsize::new(0),
        });
        let (site, app) = decisions_site("dec_http_paths", fetcher).await;
        let key = site.key().to_owned();
        for path in ["/v1/decisions", "/decisions"] {
            let (status, headers, bytes) =
                send(&app, json_post(path, Some(&key), &decisions())).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&bytes)
            );
            assert_eq!(headers[header::CONTENT_TYPE], "application/json", "{path}");
            let answered = json_of(&bytes);
            assert_eq!(answered["answers"][0]["type"], "predicate", "{path}");
            assert_eq!(answered["answers"][0]["name"], "urgent", "{path}");
        }
        for path in ["/v1/systemone", "/systemone"] {
            let (status, _, bytes) =
                send(&app, json_post(path, Some(&key), &systemone(json!({})))).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&bytes)
            );
            assert_eq!(
                json_of(&bytes)["answers"]["urgent"]["type"],
                "noul",
                "{path}"
            );
        }
        for path in ["/v1/extraction", "/extraction"] {
            let (status, _, bytes) =
                send(&app, json_post(path, Some(&key), &extraction(json!({})))).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&bytes)
            );
            assert_eq!(json_of(&bytes)["answers"]["total"]["value"], 12.5, "{path}");
        }
        assert_eq!(site.rig.stub_media.calls(), 6);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_true_is_400_with_the_streaming_not_supported_code() {
    bounded(async {
        let fetcher = Arc::new(CountingFetcher {
            calls: AtomicUsize::new(0),
        });
        let (site, app) = decisions_site("dec_http_stream", fetcher).await;
        let key = site.key().to_owned();
        let cases = [
            ("/v1/decisions", {
                let mut b = decisions();
                b["stream"] = json!(true);
                b
            }),
            ("/v1/systemone", systemone(json!({ "stream": true }))),
            ("/v1/extraction", extraction(json!({ "stream": true }))),
        ];
        for (path, body) in cases {
            let (status, _, bytes) = send(&app, json_post(path, Some(&key), &body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
            assert_eq!(
                json_of(&bytes)["error"]["code"],
                "streaming_not_supported",
                "{path}"
            );
        }
        assert_eq!(site.rig.stub_media.calls(), 0);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn extraction_is_open_to_any_key_but_needs_one() {
    bounded(async {
        let fetcher = Arc::new(CountingFetcher {
            calls: AtomicUsize::new(0),
        });
        let (site, app) = decisions_site("dec_http_open", fetcher).await;
        let key = site.key().to_owned();
        for path in [
            "/v1/extraction",
            "/extraction",
            "/v1/decisions",
            "/v1/systemone",
        ] {
            let (status, _, _) = send(&app, json_post(path, None, &extraction(json!({})))).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        }
        let (status, _, _) = send(
            &app,
            json_post(
                "/v1/extraction",
                Some("sk-not-a-key"),
                &extraction(json!({})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, bytes) = send(
            &app,
            json_post("/v1/extraction", Some(&key), &extraction(json!({}))),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(site.rig.stub_media.calls(), 1);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn extraction_refuses_unknown_keys_unless_told_to_drop_them() {
    bounded(async {
        let fetcher = Arc::new(CountingFetcher {
            calls: AtomicUsize::new(0),
        });
        let (site, app) = decisions_site("dec_http_unknown", fetcher).await;
        let key = site.key().to_owned();
        for extra in [json!({ "bogus": 1 }), json!({ "api_key": "sk-client" })] {
            let (status, _, bytes) = send(
                &app,
                json_post("/v1/extraction", Some(&key), &extraction(extra.clone())),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{extra}");
            assert!(
                message(&bytes).contains("unknown top-level key"),
                "{}",
                message(&bytes)
            );
        }
        let (status, _, bytes) = send(
            &app,
            json_post(
                "/v1/extraction",
                Some(&key),
                &extraction(json!({ "bogus": 1, "drop_params": true })),
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let (status, _, _) = send(
            &app,
            json_post(
                "/v1/extraction",
                Some(&key),
                &extraction(json!({ "images": ["https://example.com/a.png"] })),
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "an extraction takes data URLs only"
        );
        assert_eq!(site.rig.stub_media.calls(), 1);
        site.close().await;
    })
    .await;
}

async fn serve_image() -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let image = png(8, 8);
    let app = Router::new().route(
        "/a.png",
        get(move || {
            let image = image.clone();
            async move { ([(header::CONTENT_TYPE, "image/png")], image) }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            eprintln!("image server stopped: {error}");
        }
    });
    (addr, task)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_remote_image_is_fetched_by_the_gateway_for_the_callers_org_and_sent_inline() {
    bounded(async {
        let fetcher = Arc::new(ScopeFetcher::default());
        let (site, app) = decisions_site(
            "dec_http_fetch",
            Arc::clone(&fetcher) as Arc<dyn DocumentFetcher>,
        )
        .await;
        let key = site.key().to_owned();
        let (status, _, bytes) = send(
            &app,
            json_post(
                "/v1/systemone",
                Some(&key),
                &systemone(json!({ "images": ["https://example.com/a.png"] })),
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let seen = locked(&site.rig.stub_media.seen).decisions[0]
            .input
            .images();
        let expected = format!("data:image/png;base64,{}", STANDARD.encode(png(8, 8)));
        assert_eq!(
            seen,
            [Media::Url(expected)],
            "the upstream got the image, not the client's address"
        );
        assert_eq!(
            *fetcher.scopes.lock().unwrap(),
            [FetchScope::Org(site.rig.org())],
            "the fetch is made for the organization of the authenticated caller"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_platform_allowlist_does_not_open_internal_addresses_to_a_callers_images() {
    bounded(async {
        let (addr, server) = serve_image().await;
        let clients = Arc::new(HttpClients::new(HttpConfig::default()).unwrap());
        let loopback = UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()]);
        let (site, app) = decisions_site(
            "dec_http_allowlist",
            Arc::new(HttpDocumentFetcher::new(clients, loopback)),
        )
        .await;
        let key = site.key().to_owned();
        let url = format!("http://{addr}/a.png");
        let (status, _, bytes) = send(
            &app,
            json_post(
                "/v1/systemone",
                Some(&key),
                &systemone(json!({ "images": [url] })),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(message(&bytes).contains("may not be fetched"));
        assert_eq!(site.rig.stub_media.calls(), 0);
        site.close().await;
        server.abort();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_address_the_policy_refuses_never_reaches_the_upstream() {
    bounded(async {
        let (addr, server) = serve_image().await;
        let (site, app) = decisions_site("dec_http_policy", public_fetcher()).await;
        let key = site.key().to_owned();
        for url in [
            format!("http://{addr}/a.png"),
            "http://169.254.169.254/latest/meta-data".to_owned(),
            "http://10.0.0.5/a.png".to_owned(),
        ] {
            let (status, _, bytes) = send(
                &app,
                json_post(
                    "/v1/systemone",
                    Some(&key),
                    &systemone(json!({ "images": [url] })),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{url}");
            assert!(message(&bytes).contains("may not be fetched"), "{url}");
        }
        assert_eq!(site.rig.stub_media.calls(), 0);
        site.close().await;
        server.abort();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn nothing_is_fetched_for_a_caller_who_is_not_authenticated() {
    bounded(async {
        let fetcher = Arc::new(CountingFetcher {
            calls: AtomicUsize::new(0),
        });
        let (site, app) = decisions_site(
            "dec_http_unauth_fetch",
            Arc::clone(&fetcher) as Arc<dyn DocumentFetcher>,
        )
        .await;
        let body = systemone(json!({ "images": ["https://example.com/a.png"] }));
        let (status, _, _) = send(&app, json_post("/v1/systemone", None, &body)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, _) = send(
            &app,
            json_post("/v1/systemone", Some("sk-not-a-key"), &body),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            fetcher.calls.load(Ordering::SeqCst),
            0,
            "an anonymous caller cannot make the gateway fetch an address"
        );
        let key = site.key().to_owned();
        let (status, _, _) = send(&app, json_post("/v1/systemone", Some(&key), &body)).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "the fetch fails for a caller who may ask"
        );
        assert_eq!(fetcher.calls.load(Ordering::SeqCst), 1);
        site.close().await;
    })
    .await;
}
