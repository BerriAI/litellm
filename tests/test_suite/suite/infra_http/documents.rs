//! The scope of a document fetch (plan P9 Task 15 ruling): an organization's request reaches only
//! public addresses whatever the platform allows itself, and the pooled client of one scope is
//! never reused for the other.

use std::sync::Arc;

use axum::Router;
use axum::http::header;
use axum::routing::get;
use litellm_domain::ids::OrgId;
use litellm_infra_http::{HttpClients, HttpConfig, HttpDocumentFetcher, UrlPolicy};
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope};
use ulid::Ulid;
use url::Url;

const BODY: &[u8] = b"\x89PNG\r\n\x1a\nbody";

async fn serve() -> (Url, tokio::task::JoinHandle<()>) {
    let app = Router::new().route(
        "/a.png",
        get(|| async { ([(header::CONTENT_TYPE, "image/png")], BODY) }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = Url::parse(&format!("http://{}/a.png", listener.local_addr().unwrap())).unwrap();
    let task = tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            eprintln!("document server stopped: {error}");
        }
    });
    (url, task)
}

fn fetcher(platform: UrlPolicy) -> HttpDocumentFetcher {
    HttpDocumentFetcher::new(
        Arc::new(HttpClients::new(HttpConfig::default()).unwrap()),
        platform,
    )
}

fn loopback() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()])
}

fn org() -> FetchScope {
    FetchScope::Org(OrgId::new(Ulid::new()))
}

async fn outcome(
    fetcher: &HttpDocumentFetcher,
    scope: FetchScope,
    url: &Url,
) -> Result<Vec<u8>, FetchError> {
    fetcher
        .fetch(scope, url, 1024)
        .await
        .map(|document| document.data.to_vec())
}

#[tokio::test]
async fn an_org_scope_refuses_internal_addresses_the_platform_allowlist_would_allow() {
    let (url, server) = serve().await;
    let fetcher = fetcher(loopback());
    assert_eq!(
        outcome(&fetcher, org(), &url).await,
        Err(FetchError::Refused),
        "loopback is on the platform's allowlist and still not an organization's"
    );
    for internal in [
        "http://127.0.0.1:9/a.png",
        "http://localhost:9/a.png",
        "http://[::1]:9/a.png",
        "http://10.0.0.5/a.png",
        "http://169.254.169.254/latest/meta-data",
    ] {
        assert_eq!(
            outcome(&fetcher, org(), &Url::parse(internal).unwrap()).await,
            Err(FetchError::Refused),
            "{internal}"
        );
    }
    server.abort();
}

#[tokio::test]
async fn the_platform_scope_uses_the_configured_allowlist() {
    let (url, server) = serve().await;
    assert_eq!(
        outcome(&fetcher(loopback()), FetchScope::Platform, &url)
            .await
            .unwrap(),
        BODY
    );
    assert_eq!(
        outcome(
            &fetcher(UrlPolicy::public_only()),
            FetchScope::Platform,
            &url
        )
        .await,
        Err(FetchError::Refused),
        "no allowlist, no internal address"
    );
    assert_eq!(
        outcome(
            &fetcher(loopback()),
            FetchScope::Platform,
            &Url::parse("http://169.254.169.254/latest/meta-data").unwrap()
        )
        .await,
        Err(FetchError::Refused),
        "the metadata address is refused whatever the list says"
    );
    server.abort();
}

#[tokio::test]
async fn a_client_pooled_for_the_platform_is_not_reused_for_an_organization() {
    let (url, server) = serve().await;
    let fetcher = fetcher(loopback());
    assert!(outcome(&fetcher, FetchScope::Platform, &url).await.is_ok());
    assert_eq!(
        outcome(&fetcher, org(), &url).await,
        Err(FetchError::Refused),
        "same origin, other scope"
    );
    assert!(outcome(&fetcher, FetchScope::Platform, &url).await.is_ok());
    server.abort();
}

#[tokio::test]
async fn an_anonymous_scope_is_public_only_whatever_the_platform_allows() {
    let (url, server) = serve().await;
    let fetcher = fetcher(loopback());
    assert_eq!(
        outcome(&fetcher, FetchScope::Anonymous, &url).await,
        Err(FetchError::Refused),
        "a client metadata document never reaches the loopback the platform allows itself"
    );
    assert_eq!(
        outcome(
            &fetcher,
            FetchScope::Anonymous,
            &Url::parse("http://169.254.169.254/latest/meta-data").unwrap()
        )
        .await,
        Err(FetchError::Refused)
    );
    server.abort();
}

#[tokio::test]
async fn a_document_over_the_byte_limit_is_too_large_and_a_redirect_is_not_followed() {
    let big = vec![b'a'; 2048];
    let app = Router::new()
        .route(
            "/big.json",
            get(move || {
                let body = big.clone();
                async move { body }
            }),
        )
        .route(
            "/moved.json",
            get(|| async {
                (
                    axum::http::StatusCode::FOUND,
                    [(header::LOCATION, "/a.png")],
                )
            }),
        )
        .route("/a.png", get(|| async { BODY }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            eprintln!("document server stopped: {error}");
        }
    });
    let fetcher = fetcher(loopback());
    assert_eq!(
        outcome(
            &fetcher,
            FetchScope::Platform,
            &Url::parse(&format!("{base}/big.json")).unwrap()
        )
        .await,
        Err(FetchError::TooLarge),
        "the limit in `outcome` is 1024 bytes"
    );
    assert_eq!(
        outcome(
            &fetcher,
            FetchScope::Platform,
            &Url::parse(&format!("{base}/moved.json")).unwrap()
        )
        .await,
        Err(FetchError::Failed),
        "a redirect is an answer, not a document"
    );
    server.abort();
}
