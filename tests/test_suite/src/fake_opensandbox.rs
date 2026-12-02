//! A local server with the shape of the opensandbox lifecycle API and its execd endpoint, for the
//! hosted backend tests (plan P9 Task 24, narrow D2 exception). It records what the runner sends;
//! it claims nothing about the bytes real opensandbox sends, which the live case
//! (`live::sandbox::opensandbox`) covers.
//!
//! Code the sandbox runs: `print:<text>`, `stderr:<text>`, `error`, `big` (more than 10 MiB of
//! stdout), `hang` and `http500`.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::stream;
use serde_json::{Value, json};

use crate::SupportError;

pub const EXECD_TOKEN: &str = "execd-secret-token";
const BIG_LINES: usize = 11;
const BIG_LINE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone)]
pub struct Recorded {
    pub headers: BTreeMap<String, String>,
    pub body: Value,
}

struct Shared {
    api_key: String,
    port: Mutex<u16>,
    creates: Mutex<Vec<Recorded>>,
    runs: Mutex<Vec<Recorded>>,
    deleted: Mutex<Vec<String>>,
    polls: AtomicUsize,
    endpoint_polls: AtomicUsize,
}

pub struct FakeOpenSandbox {
    pub addr: SocketAddr,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

fn headers_of(headers: &HeaderMap) -> BTreeMap<String, String> {
    headers
        .iter()
        .map(|(k, v)| {
            (
                k.as_str().to_owned(),
                v.to_str().unwrap_or_default().to_owned(),
            )
        })
        .collect()
}

fn status(code: u16) -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() =
        StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    response
}

fn json_response(value: &Value) -> Response {
    let mut response = Response::new(Body::from(value.to_string()));
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    response
}

fn key_ok(shared: &Shared, headers: &HeaderMap) -> bool {
    headers
        .get("open-sandbox-api-key")
        .and_then(|v| v.to_str().ok())
        == Some(shared.api_key.as_str())
}

fn sse(events: &[Value]) -> Response {
    let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    Response::new(Body::from(body))
}

async fn create(State(shared): State<Arc<Shared>>, headers: HeaderMap, body: Bytes) -> Response {
    if !key_ok(&shared, &headers) {
        return status(401);
    }
    shared
        .creates
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Recorded {
            headers: headers_of(&headers),
            body: serde_json::from_slice(&body).unwrap_or(Value::Null),
        });
    json_response(&json!({"id": "os1", "status": {"state": "Pending"}}))
}

async fn describe(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !key_ok(&shared, &headers) {
        return status(401);
    }
    let seen = shared.polls.fetch_add(1, Ordering::SeqCst);
    let state = if seen == 0 { "Pending" } else { "Running" };
    json_response(&json!({"id": id, "status": {"state": state}}))
}

async fn endpoint(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    Path((id, _port)): Path<(String, u16)>,
) -> Response {
    if !key_ok(&shared, &headers) {
        return status(401);
    }
    if shared.endpoint_polls.fetch_add(1, Ordering::SeqCst) == 0 {
        return status(404);
    }
    let port = *shared.port.lock().unwrap_or_else(PoisonError::into_inner);
    json_response(&json!({
        "endpoint": format!("127.0.0.1:{port}/execd/{id}"),
        "headers": {"X-Execd-Token": EXECD_TOKEN},
    }))
}

async fn code(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    Path(_id): Path<String>,
    body: Bytes,
) -> Response {
    if headers.get("x-execd-token").and_then(|v| v.to_str().ok()) != Some(EXECD_TOKEN) {
        return status(403);
    }
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    shared
        .runs
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Recorded {
            headers: headers_of(&headers),
            body: parsed.clone(),
        });
    let source = parsed
        .get("code")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if let Some(text) = source.strip_prefix("print:") {
        return sse(&[
            json!({"type": "stdout", "text": text}),
            json!({"type": "execution_count", "execution_count": 1}),
        ]);
    }
    if let Some(text) = source.strip_prefix("stderr:") {
        return sse(&[json!({"type": "stderr", "text": text})]);
    }
    match source.as_str() {
        "error" => sse(&[json!({
            "type": "error",
            "error": {"ename": "ValueError", "evalue": "boom", "traceback": []},
        })]),
        "big" => {
            let line = format!(
                "data: {}\n\n",
                json!({"type": "stdout", "text": "x".repeat(BIG_LINE_BYTES)})
            );
            let chunks = stream::iter(
                (0..BIG_LINES).map(move |_| Ok::<Bytes, Infallible>(Bytes::from(line.clone()))),
            );
            Response::new(Body::from_stream(chunks))
        }
        "hang" => {
            tokio::time::sleep(Duration::from_secs(600)).await;
            status(200)
        }
        "http500" => status(500),
        _ => sse(&[]),
    }
}

async fn remove(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !key_ok(&shared, &headers) {
        return status(401);
    }
    let mut deleted = shared
        .deleted
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if deleted.contains(&id) {
        return status(404);
    }
    deleted.push(id);
    status(204)
}

impl FakeOpenSandbox {
    pub async fn start(api_key: &str) -> Result<FakeOpenSandbox, SupportError> {
        let shared = Arc::new(Shared {
            api_key: api_key.to_owned(),
            port: Mutex::new(0),
            creates: Mutex::new(Vec::new()),
            runs: Mutex::new(Vec::new()),
            deleted: Mutex::new(Vec::new()),
            polls: AtomicUsize::new(0),
            endpoint_polls: AtomicUsize::new(0),
        });
        let app = Router::new()
            .route("/sandboxes", post(create))
            .route("/sandboxes/{id}", get(describe).delete(remove))
            .route("/sandboxes/{id}/endpoints/{port}", get(endpoint))
            .route("/execd/{id}/code", post(code))
            .with_state(Arc::clone(&shared));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        *shared.port.lock().unwrap_or_else(PoisonError::into_inner) = addr.port();
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("fake opensandbox stopped: {error}");
            }
        });
        Ok(FakeOpenSandbox { addr, shared, task })
    }

    pub fn api_base(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn creates(&self) -> Vec<Recorded> {
        self.shared
            .creates
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn runs(&self) -> Vec<Recorded> {
        self.shared
            .runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn deleted(&self) -> Vec<String> {
        self.shared
            .deleted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for FakeOpenSandbox {
    fn drop(&mut self) {
        self.task.abort();
    }
}
