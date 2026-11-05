//! A local HTTP server that stands in for an Ollama server where no real one is installed (plan
//! Task 32, narrow D2 exception, E-LIVE-1). It exists to drive this repository's control flow
//! against a real socket: what the adapter sends, how it ends a stream that is slow, cut, endless,
//! oversized or out of order, how the pipeline settles it, how the process drains it. Its replies
//! are written by the tests that use it and claim nothing about the bytes a real Ollama sends;
//! the cases that do (`LITELLM_TEST_OLLAMA_*`) run against a real one and skip without it.
//!
//! Routes `/api/chat`, `/api/generate`, `/api/embed` and `/api/tags`; each request is recorded
//! and answered from a queue of [`Behavior`]s (the last one stays once the queue is empty).

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri, header};
use axum::response::Response;
use bytes::Bytes;
use futures_util::stream;
use serde_json::Value;

use crate::SupportError;

const FILLER_CHUNK: usize = 64 * 1024;

/// One step of a streamed answer.
#[derive(Debug, Clone)]
pub enum Step {
    /// A line (the newline is added).
    Line(String),
    /// Bytes as they are.
    Raw(Vec<u8>),
    /// This many bytes of filler without a newline.
    Filler(usize),
    Pause(Duration),
    /// Sends nothing more and keeps the connection open.
    Hang,
}

/// How one request is answered.
#[derive(Debug, Clone)]
pub enum Behavior {
    /// 200 with this body.
    Json(Value),
    /// This status and body, with the headers given.
    Status(u16, String, Vec<(&'static str, String)>),
    /// 200 and an NDJSON stream of these steps (chunked, no content length).
    Stream(Vec<Step>),
    /// 200 and `usize` bytes of filler in a chunked body.
    Filler(usize),
    /// 200 declaring a body of this length (and not sending it).
    DeclaresLength(u64),
    /// A redirect to this location.
    Redirect(String),
    /// The inner behavior after this wait.
    After(Duration, Box<Behavior>),
}

/// What a request carried.
#[derive(Debug, Clone)]
pub struct Recorded {
    pub path: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

impl Recorded {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

#[derive(Default)]
struct Shared {
    requests: Mutex<Vec<Recorded>>,
    queue: Mutex<VecDeque<Behavior>>,
    last: Mutex<Option<Behavior>>,
    tags: Mutex<Vec<String>>,
    streams_dropped: AtomicUsize,
    streams_open: AtomicUsize,
}

/// A running server; stops when dropped.
pub struct FakeOllama {
    addr: SocketAddr,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

/// Counts a stream body in while it lives; dropped before its last step it was cut by the client.
struct OpenStream {
    shared: Arc<Shared>,
    finished: bool,
}

impl OpenStream {
    fn new(shared: &Arc<Shared>) -> OpenStream {
        shared.streams_open.fetch_add(1, Ordering::SeqCst);
        OpenStream {
            shared: Arc::clone(shared),
            finished: false,
        }
    }
}

impl OpenStream {
    fn finish(&mut self) {
        self.finished = true;
    }
}

impl Drop for OpenStream {
    fn drop(&mut self) {
        self.shared.streams_open.fetch_sub(1, Ordering::SeqCst);
        if !self.finished {
            self.shared.streams_dropped.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl FakeOllama {
    /// Binds `127.0.0.1:0`; `answer` is what every request gets until [`FakeOllama::queue`] says
    /// otherwise.
    pub async fn start(answer: Behavior) -> Result<FakeOllama, SupportError> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared::default());
        *shared.last.lock().unwrap_or_else(PoisonError::into_inner) = Some(answer);
        let app = Router::new()
            .fallback(handle)
            .with_state(Arc::clone(&shared));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("fake ollama stopped: {err}");
            }
        });
        Ok(FakeOllama { addr, shared, task })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// `http://127.0.0.1:<port>`: the base URL of a deployment.
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// The model names `/api/tags` lists.
    pub fn set_tags(&self, names: &[&str]) {
        *self
            .shared
            .tags
            .lock()
            .unwrap_or_else(PoisonError::into_inner) =
            names.iter().map(|name| (*name).to_owned()).collect();
    }

    /// The answer of the next request; later ones take the queue in order, then the last.
    pub fn queue(&self, next: Behavior) {
        self.shared
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(next);
    }

    pub fn requests(&self) -> Vec<Recorded> {
        self.shared
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The requests that went to `path`.
    pub fn requests_to(&self, path: &str) -> Vec<Recorded> {
        self.requests()
            .into_iter()
            .filter(|request| request.path == path)
            .collect()
    }

    /// Streams the client has dropped so far (what cancelling the upstream amounts to).
    pub fn streams_dropped(&self) -> usize {
        self.shared.streams_dropped.load(Ordering::SeqCst)
    }

    pub fn streams_open(&self) -> usize {
        self.shared.streams_open.load(Ordering::SeqCst)
    }
}

impl Drop for FakeOllama {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

async fn handle(
    State(shared): State<Arc<Shared>>,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let path = uri.path().to_owned();
    lock(&shared.requests).push(Recorded {
        path: path.clone(),
        headers: headers
            .iter()
            .filter_map(|(name, value)| {
                Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
            })
            .collect(),
        body: body.to_vec(),
    });
    if path == "/api/tags" {
        let models: Vec<Value> = lock(&shared.tags)
            .iter()
            .map(|name| serde_json::json!({ "name": name, "model": name }))
            .collect();
        let queued = lock(&shared.queue).pop_front();
        return match queued {
            Some(behavior) => answer(behavior, &shared).await,
            None => json_response(200, &serde_json::json!({ "models": models })),
        };
    }
    let next = lock(&shared.queue).pop_front();
    let behavior = match next {
        Some(next) => {
            *lock(&shared.last) = Some(next.clone());
            next
        }
        None => lock(&shared.last).clone().unwrap_or(Behavior::Status(
            500,
            "no behavior".to_owned(),
            Vec::new(),
        )),
    };
    answer(behavior, &shared).await
}

fn json_response(status: u16, body: &Value) -> Response {
    let mut response = Response::new(Body::from(body.to_string()));
    *response.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

async fn answer(behavior: Behavior, shared: &Arc<Shared>) -> Response {
    match behavior {
        Behavior::Json(body) => json_response(200, &body),
        Behavior::Status(status, body, headers) => {
            let mut response = Response::new(Body::from(body));
            *response.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
            for (name, value) in headers {
                if let Ok(value) = HeaderValue::from_str(&value) {
                    response.headers_mut().insert(name, value);
                }
            }
            response
        }
        Behavior::Stream(steps) => streamed(steps, shared),
        Behavior::Filler(bytes) => streamed(vec![Step::Filler(bytes)], shared),
        Behavior::DeclaresLength(len) => {
            let mut response = Response::new(Body::from_stream(stream::pending::<
                Result<Bytes, Infallible>,
            >()));
            response
                .headers_mut()
                .insert(header::CONTENT_LENGTH, HeaderValue::from(len));
            response
        }
        Behavior::Redirect(location) => {
            let mut response = Response::new(Body::empty());
            *response.status_mut() = StatusCode::FOUND;
            if let Ok(value) = HeaderValue::from_str(&location) {
                response.headers_mut().insert(header::LOCATION, value);
            }
            response
        }
        Behavior::After(wait, inner) => {
            tokio::time::sleep(wait).await;
            Box::pin(answer(*inner, shared)).await
        }
    }
}

fn streamed(steps: Vec<Step>, shared: &Arc<Shared>) -> Response {
    let guard = OpenStream::new(shared);
    let body = stream::unfold(
        (VecDeque::from(steps), guard, 0usize),
        |(mut steps, mut guard, mut filler)| async move {
            loop {
                if filler > 0 {
                    let chunk = filler.min(FILLER_CHUNK);
                    filler -= chunk;
                    return Some((
                        Ok::<_, Infallible>(Bytes::from(vec![b'a'; chunk])),
                        (steps, guard, filler),
                    ));
                }
                let Some(step) = steps.pop_front() else {
                    guard.finish();
                    return None;
                };
                match step {
                    Step::Line(line) => {
                        return Some((
                            Ok(Bytes::from(format!("{line}\n"))),
                            (steps, guard, filler),
                        ));
                    }
                    Step::Raw(bytes) => {
                        return Some((Ok(Bytes::from(bytes)), (steps, guard, filler)));
                    }
                    Step::Filler(bytes) => filler = bytes,
                    Step::Pause(wait) => tokio::time::sleep(wait).await,
                    Step::Hang => std::future::pending::<()>().await,
                }
            }
        },
    );
    let mut response = Response::new(Body::from_stream(body));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson"),
    );
    response
}
