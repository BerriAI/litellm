//! A local peer that answers every request with an event stream that writes its first event and
//! then never writes again, so a test holds an operation open for as long as it needs and sees
//! when the other side ends it. The peer claims nothing about a product's bytes: the first event
//! is whatever the test passes in.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::Response;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream;

use crate::SupportError;

struct Shared {
    first_event: String,
    requests: AtomicUsize,
    ended: AtomicUsize,
}

/// Counts a stream as ended when the server side drops it (the reader left, or the connection
/// broke).
struct EndedOnDrop(Arc<Shared>);

impl Drop for EndedOnDrop {
    fn drop(&mut self) {
        self.0.ended.fetch_add(1, Ordering::SeqCst);
    }
}

async fn handle(State(shared): State<Arc<Shared>>, _request: Request) -> Response {
    shared.requests.fetch_add(1, Ordering::SeqCst);
    let first = Bytes::from(format!("data: {}\n\n", shared.first_event));
    let guard = EndedOnDrop(Arc::clone(&shared));
    let frames = stream::once(std::future::ready(first))
        .chain(stream::pending())
        .map(move |frame| {
            let _held = &guard;
            Ok::<Bytes, Infallible>(frame)
        });
    let mut response = Response::new(Body::from_stream(frames));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    response
}

/// Serves `127.0.0.1:0` until dropped.
pub struct StalledSsePeer {
    addr: SocketAddr,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

impl StalledSsePeer {
    /// A peer whose streams carry `first_event` (the text of one `data:` line) and then stall.
    pub async fn start(first_event: &str) -> Result<StalledSsePeer, SupportError> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            first_event: first_event.to_owned(),
            requests: AtomicUsize::new(0),
            ended: AtomicUsize::new(0),
        });
        let app = Router::new()
            .fallback(handle)
            .with_state(Arc::clone(&shared));
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("stalled sse peer stopped: {error}");
            }
        });
        Ok(StalledSsePeer { addr, shared, task })
    }

    /// `http://127.0.0.1:<port>/`.
    pub fn base_url(&self) -> String {
        format!("http://{}/", self.addr)
    }

    /// How many requests the peer received.
    pub fn requests(&self) -> usize {
        self.shared.requests.load(Ordering::SeqCst)
    }

    /// How many of its streams the peer saw end from the other side.
    pub fn ended_streams(&self) -> usize {
        self.shared.ended.load(Ordering::SeqCst)
    }
}

impl Drop for StalledSsePeer {
    fn drop(&mut self) {
        self.task.abort();
    }
}
