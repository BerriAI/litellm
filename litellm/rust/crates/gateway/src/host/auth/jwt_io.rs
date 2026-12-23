//! The JWKS, OIDC discovery and UserInfo documents JWT verification fetches, and the cache that keeps each
//! one for its own TTL. It is kept apart from `AuthStore`'s key cache, so a JWT document
//! never shares keyspace or eviction with a virtual key, and concurrent fetches of one URL share a
//! single request. UserInfo, kept per token, has a cache of its own, so many callers never evict a provider's keys
//! or the refresh and refusal state kept beside them.

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use litellm_gateway_auth_core::{JsonFetch, USERINFO_DOCUMENT_PREFIX};
use litellm_http::{HttpClientConfig, Verify};
use moka::{Expiry, future::Cache};
use serde_json::Value;
use tokio::sync::{Mutex, OnceCell};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_CACHED_DOCUMENTS: u64 = 1024;

#[derive(Clone)]
struct CachedDocument {
    value: Value,
    ttl: Duration,
}

struct DocumentTtl;

impl Expiry<String, CachedDocument> for DocumentTtl {
    fn expire_after_create(
        &self,
        _: &String,
        document: &CachedDocument,
        _: Instant,
    ) -> Option<Duration> {
        Some(document.ttl)
    }

    fn expire_after_update(
        &self,
        _: &String,
        document: &CachedDocument,
        _: Instant,
        _: Option<Duration>,
    ) -> Option<Duration> {
        Some(document.ttl)
    }
}

/// An answer the identity provider gave that cannot be used: a status that is neither a success, a
/// 5xx nor a 429, or a body that is not JSON. Python raises on both, so the request goes to Python
/// rather than falling back to signing keys cached before, which only an outage may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unusable;

pub type Fetched = Result<JsonFetch, Unusable>;

/// The client config JWT documents are fetched over. Python fetches them with a plain `httpx`
/// client, which verifies certificates whatever `ssl_verify` says, so a provider opt-out never
/// reaches the signing keys.
pub fn client_config(config: &HttpClientConfig) -> HttpClientConfig {
    let verify = match &config.verify {
        Verify::Disabled => Verify::BuiltInRoots,
        verify => verify.clone(),
    };
    HttpClientConfig {
        verify,
        ..config.clone()
    }
}

pub struct JwtIo {
    client: litellm_http::Client,
    documents: Cache<String, CachedDocument>,
    userinfo: Cache<String, CachedDocument>,
    in_flight: Mutex<HashMap<String, Arc<OnceCell<Fetched>>>>,
}

fn document_cache() -> Cache<String, CachedDocument> {
    Cache::builder()
        .max_capacity(MAX_CACHED_DOCUMENTS)
        .expire_after(DocumentTtl)
        .build()
}

impl JwtIo {
    pub fn new(client: litellm_http::Client) -> Self {
        Self {
            client,
            documents: document_cache(),
            userinfo: document_cache(),
            in_flight: Mutex::new(HashMap::new()),
        }
    }

    fn cache_of(&self, key: &str) -> &Cache<String, CachedDocument> {
        if key.starts_with(USERINFO_DOCUMENT_PREFIX) {
            &self.userinfo
        } else {
            &self.documents
        }
    }

    pub async fn fetch_json(&self, url: &str) -> Fetched {
        let cell = {
            let mut in_flight = self.in_flight.lock().await;
            Arc::clone(
                in_flight
                    .entry(url.to_owned())
                    .or_insert_with(|| Arc::new(OnceCell::new())),
            )
        };

        let result = cell.get_or_init(|| self.get(url, None)).await.clone();

        let mut in_flight = self.in_flight.lock().await;
        if in_flight
            .get(url)
            .is_some_and(|existing| Arc::ptr_eq(existing, &cell))
        {
            in_flight.remove(url);
        }

        result
    }

    /// The claims the provider's UserInfo endpoint reports for the token it is shown. An endpoint
    /// that was not reached is unusable too, so the core does not cache the outage as an answer.
    pub async fn fetch_userinfo(
        &self,
        endpoint: &str,
        token: &str,
    ) -> Result<Option<Value>, Unusable> {
        match self.get(endpoint, Some(token)).await? {
            JsonFetch::Document(claims) => Ok(Some(claims)),
            JsonFetch::TransportFailed | JsonFetch::Unavailable(_) => Err(Unusable),
        }
    }

    async fn get(&self, url: &str, bearer: Option<&str>) -> Fetched {
        let request = self.client.get(url).timeout(REQUEST_TIMEOUT);
        let request = match bearer {
            Some(token) => request
                .bearer_auth(token)
                .header("accept", "application/json"),
            None => request,
        };
        let response = match request.send().await {
            Ok(response) => response,
            Err(error) => {
                tracing::debug!(
                    url,
                    error = %litellm_error::Report::new(&error),
                    "a JWT document was not fetched"
                );
                return Ok(JsonFetch::TransportFailed);
            }
        };
        let status = response.status();
        if status.is_server_error() || status.as_u16() == 429 {
            tracing::debug!(url, %status, "a JWT document endpoint is unavailable");
            return Ok(JsonFetch::Unavailable(status.as_u16()));
        }
        if !status.is_success() {
            tracing::debug!(url, %status, "a JWT document fetch was answered with a failure");
            return Err(Unusable);
        }
        response
            .json::<Value>()
            .await
            .map(JsonFetch::Document)
            .map_err(|error| {
                tracing::debug!(
                    url,
                    error = %litellm_error::Report::new(&error),
                    "a JWT document was not JSON"
                );
                Unusable
            })
    }

    pub async fn cached_document(&self, key: &str) -> Option<Value> {
        self.cache_of(key)
            .get(key)
            .await
            .map(|document| document.value)
    }

    pub async fn cache_document(&self, key: &str, value: &Value, ttl: Duration) {
        let cache = self.cache_of(key);
        if ttl.is_zero() {
            cache.invalidate(key).await;
            return;
        }
        let document = CachedDocument {
            value: value.clone(),
            ttl,
        };
        cache.insert(key.to_owned(), document).await;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::{
        Json, Router,
        extract::State,
        http::{HeaderMap, StatusCode, header::AUTHORIZATION},
        routing::get,
    };
    use rstest::rstest;
    use serde_json::json;
    use tokio::net::TcpListener;

    use super::*;

    async fn serve(app: Router) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        litellm_call_scope::spawn_detached(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn fetch_json_coalesces_concurrent_requests() {
        let hits = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/jwks.json",
                get(|State(hits): State<Arc<AtomicUsize>>| async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    Json(json!({"keys": []}))
                }),
            )
            .with_state(hits.clone());
        let base = serve(app).await;
        let url = format!("{base}/jwks.json");
        let io = Arc::new(JwtIo::new(litellm_http::Client::for_test()));

        let (a, b, c) = tokio::join!(
            io.fetch_json(&url),
            io.fetch_json(&url),
            io.fetch_json(&url),
        );

        assert_eq!(a, Ok(JsonFetch::Document(json!({"keys": []}))));
        assert_eq!(b, Ok(JsonFetch::Document(json!({"keys": []}))));
        assert_eq!(c, Ok(JsonFetch::Document(json!({"keys": []}))));
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_later_fetch_asks_the_provider_again() {
        let hits = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/jwks.json",
                get(|State(hits): State<Arc<AtomicUsize>>| async move {
                    match hits.fetch_add(1, Ordering::SeqCst) {
                        0 => (StatusCode::NOT_FOUND, Json(json!({}))),
                        _ => (StatusCode::OK, Json(json!({"keys": []}))),
                    }
                }),
            )
            .with_state(hits.clone());
        let url = format!("{}/jwks.json", serve(app).await);
        let io = JwtIo::new(litellm_http::Client::for_test());

        let fetched = (io.fetch_json(&url).await, io.fetch_json(&url).await);

        assert_eq!(
            (fetched, hits.load(Ordering::SeqCst)),
            (
                (Err(Unusable), Ok(JsonFetch::Document(json!({"keys": []})))),
                2
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn userinfo_is_asked_with_the_token_as_its_bearer() {
        let app = Router::new().route(
            "/userinfo",
            get(|headers: HeaderMap| async move {
                let authorization = headers
                    .get(AUTHORIZATION)
                    .and_then(|value| value.to_str().ok())
                    .map(str::to_owned);
                Json(json!({"asked_with": authorization}))
            }),
        );
        let url = format!("{}/userinfo", serve(app).await);
        let io = JwtIo::new(litellm_http::Client::for_test());

        assert_eq!(
            io.fetch_userinfo(&url, "presented").await,
            Ok(Some(json!({"asked_with": "Bearer presented"})))
        );
    }

    #[rstest]
    #[tokio::test]
    async fn userinfo_that_is_not_reached_is_unusable() {
        let io = JwtIo::new(litellm_http::Client::for_test());

        assert_eq!(
            io.fetch_userinfo("http://127.0.0.1:1/userinfo", "presented")
                .await,
            Err(Unusable)
        );
    }

    #[rstest]
    #[case::unauthorized(StatusCode::UNAUTHORIZED)]
    #[case::server_error(StatusCode::INTERNAL_SERVER_ERROR)]
    #[case::rate_limited(StatusCode::TOO_MANY_REQUESTS)]
    #[tokio::test]
    async fn userinfo_the_provider_refuses_is_unusable(#[case] status: StatusCode) {
        let app = Router::new().route("/userinfo", get(move || async move { status }));
        let url = format!("{}/userinfo", serve(app).await);
        let io = JwtIo::new(litellm_http::Client::for_test());

        assert_eq!(io.fetch_userinfo(&url, "presented").await, Err(Unusable));
    }

    #[rstest]
    #[case::not_found(StatusCode::NOT_FOUND, "{}")]
    #[case::not_json(StatusCode::OK, "<html></html>")]
    #[tokio::test]
    async fn an_answer_the_provider_gave_that_is_not_a_document_is_unusable(
        #[case] status: StatusCode,
        #[case] body: &'static str,
    ) {
        let app = Router::new().route("/jwks.json", get(move || async move { (status, body) }));
        let base = serve(app).await;
        let io = JwtIo::new(litellm_http::Client::for_test());

        assert_eq!(
            io.fetch_json(&format!("{base}/jwks.json")).await,
            Err(Unusable)
        );
    }

    #[rstest]
    #[case::server_error(StatusCode::INTERNAL_SERVER_ERROR)]
    #[case::bad_gateway(StatusCode::BAD_GATEWAY)]
    #[case::rate_limited(StatusCode::TOO_MANY_REQUESTS)]
    #[tokio::test]
    async fn a_provider_answering_5xx_or_429_is_unavailable_with_its_status(
        #[case] status: StatusCode,
    ) {
        let app = Router::new().route("/jwks.json", get(move || async move { (status, "down") }));
        let base = serve(app).await;
        let io = JwtIo::new(litellm_http::Client::for_test());

        assert_eq!(
            io.fetch_json(&format!("{base}/jwks.json")).await,
            Ok(JsonFetch::Unavailable(status.as_u16()))
        );
    }

    #[tokio::test]
    async fn a_provider_that_cannot_be_reached_is_an_outage() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/jwks.json", listener.local_addr().unwrap());
        drop(listener);
        let io = JwtIo::new(litellm_http::Client::for_test());

        assert_eq!(io.fetch_json(&url).await, Ok(JsonFetch::TransportFailed));
    }

    #[rstest]
    #[case::verification_off(Verify::Disabled, Verify::BuiltInRoots)]
    #[case::built_in_roots(Verify::BuiltInRoots, Verify::BuiltInRoots)]
    #[case::own_bundle(Verify::CaBundle("ca.pem".into()), Verify::CaBundle("ca.pem".into()))]
    fn jwt_documents_are_always_fetched_over_verified_tls(
        #[case] provider: Verify,
        #[case] expected: Verify,
    ) {
        let config = HttpClientConfig {
            verify: provider,
            ..litellm_http::Resolution::from(&litellm_http::HttpSettings::default()).config
        };

        assert_eq!(client_config(&config).verify, expected);
    }

    #[tokio::test]
    async fn a_document_lives_for_its_own_ttl_and_a_zero_ttl_forgets_it() {
        let io = JwtIo::new(litellm_http::Client::for_test());
        let doc = json!({"keys": [{"kid": "k1"}]});

        io.cache_document("jwks:1", &doc, Duration::from_secs(60))
            .await;
        io.cache_document("jwks:2", &doc, Duration::from_millis(20))
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(
            (
                io.cached_document("jwks:1").await,
                io.cached_document("jwks:2").await
            ),
            (Some(doc.clone()), None)
        );

        io.cache_document("jwks:1", &doc, Duration::from_secs(60))
            .await;
        assert_eq!(io.cached_document("jwks:1").await, Some(doc.clone()));

        io.cache_document("jwks:1", &doc, Duration::from_millis(20))
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(io.cached_document("jwks:1").await, None);

        io.cache_document("jwks:3", &doc, Duration::from_secs(60))
            .await;
        io.cache_document("jwks:3", &doc, Duration::ZERO).await;
        assert_eq!(io.cached_document("jwks:3").await, None);
    }

    async fn userinfo_for_new_callers(io: &JwtIo, round: u64) {
        for caller in 0..2 * MAX_CACHED_DOCUMENTS {
            let key = format!("oidc_userinfo_{round}_{caller}");
            for _ in 0..2 {
                if io.cached_document(&key).await.is_none() {
                    io.cache_document(&key, &json!({"sub": caller}), Duration::from_secs(300))
                        .await;
                }
            }
        }
    }

    #[rstest]
    #[tokio::test]
    async fn userinfo_cached_for_many_callers_never_pushes_out_a_provider_document() {
        let io = JwtIo::new(litellm_http::Client::for_test());
        let refusal = "litellm_jwks_refused_litellm_jwt_auth_keys_https://idp.example/jwks";

        userinfo_for_new_callers(&io, 0).await;
        io.cache_document(refusal, &json!(1_700_000_000.0), Duration::from_secs(600))
            .await;
        userinfo_for_new_callers(&io, 1).await;

        assert_eq!(
            io.cached_document(refusal).await,
            Some(json!(1_700_000_000.0))
        );
    }
}
