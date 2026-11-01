//! Loopback server for price-catalog refresh tests plus catalog documents derived from the real
//! embedded catalog. The server serves caller-supplied bytes; it never imitates a remote service
//! beyond status codes and chunking.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use bytes::Bytes;
use futures_util::stream;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use serde_json::{Map, Value};
use url::Url;

use crate::SupportError;

/// What the loopback server answers to `/catalog.json`.
struct Served {
    body: Bytes,
    /// The first `fail_first` requests get a 503.
    fail_first: usize,
    /// Status of the requests that are not failed.
    status: StatusCode,
    /// Serve the body as a chunked stream without a Content-Length.
    chunked: bool,
    requests: AtomicUsize,
}

async fn serve_catalog(State(served): State<Arc<Served>>) -> Response {
    let n = served.requests.fetch_add(1, Ordering::SeqCst);
    if n < served.fail_first {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    if served.status != StatusCode::OK {
        return served.status.into_response();
    }
    if served.chunked {
        let chunks: Vec<Result<Bytes, Infallible>> = served
            .body
            .chunks(512)
            .map(|c| Ok(Bytes::copy_from_slice(c)))
            .collect();
        return Body::from_stream(stream::iter(chunks)).into_response();
    }
    served.body.clone().into_response()
}

/// A loopback HTTP server serving one catalog body at `/catalog.json` until dropped.
#[derive(Debug)]
pub struct Server {
    url: Url,
    served: Arc<Served>,
    task: tokio::task::JoinHandle<()>,
}

impl std::fmt::Debug for Served {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Served")
            .field("body_len", &self.body.len())
            .field("requests", &self.requests.load(Ordering::SeqCst))
            .finish_non_exhaustive()
    }
}

impl Server {
    /// Serves `body` with 200, failing the first `fail_first` requests with 503.
    pub async fn start(body: &[u8], fail_first: usize) -> Result<Server, SupportError> {
        Server::start_with(body, fail_first, StatusCode::OK, false).await
    }

    /// Like [`Server::start`] with an explicit status for the non-failed requests and optional
    /// chunked streaming.
    pub async fn start_with(
        body: &[u8],
        fail_first: usize,
        status: StatusCode,
        chunked: bool,
    ) -> Result<Server, SupportError> {
        let served = Arc::new(Served {
            body: Bytes::copy_from_slice(body),
            fail_first,
            status,
            chunked,
            requests: AtomicUsize::new(0),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr: SocketAddr = listener.local_addr()?;
        let url = Url::parse(&format!("http://{addr}/catalog.json"))?;
        let app = Router::new()
            .route("/catalog.json", get(serve_catalog))
            .with_state(Arc::clone(&served));
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                tracing::error!(%error, "catalog fixture server stopped");
            }
        });
        Ok(Server { url, served, task })
    }

    /// URL of the served catalog.
    pub fn url(&self) -> Url {
        self.url.clone()
    }

    /// Requests received so far.
    pub fn requests(&self) -> usize {
        self.served.requests.load(Ordering::SeqCst)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// The embedded catalog as a JSON object.
pub fn embedded_entries() -> Result<Map<String, Value>, SupportError> {
    Ok(serde_json::from_slice(EMBEDDED_PRICE_CATALOG)?)
}

/// The embedded catalog with one price changed.
pub fn catalog_with_changed_price() -> Result<Vec<u8>, SupportError> {
    let mut entries = embedded_entries()?;
    let entry = entries
        .get_mut("gpt-4o")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| SupportError::Fixture("embedded catalog has no gpt-4o object".to_owned()))?;
    entry.insert(
        "input_cost_per_token".to_owned(),
        serde_json::json!(0.000123),
    );
    Ok(serde_json::to_vec(&entries)?)
}

/// The first 40 entries of the embedded catalog.
pub fn catalog_truncated_to_40() -> Result<Vec<u8>, SupportError> {
    let entries: Map<String, Value> = embedded_entries()?.into_iter().take(40).collect();
    Ok(serde_json::to_vec(&entries)?)
}
