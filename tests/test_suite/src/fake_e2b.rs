//! A local server with the shape of e2b's REST API and its code interpreter, for the hosted
//! backend tests (plan P9 Task 24, narrow D2 exception). It records what the runner sends and
//! answers from the code it is given; it claims nothing about the bytes real e2b sends, which the
//! live case (`live::sandbox::e2b`) covers.
//!
//! Code the sandbox runs: `print:<text>`, `stderr:<text>`, `error`, `big` (more than 10 MiB of
//! stdout), `hang` and `http500`.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::{delete, post};
use bytes::Bytes;
use futures_util::stream;
use serde_json::{Value, json};

use crate::SupportError;

pub const ENVD_TOKEN: &str = "envd-secret-token";
const BIG_LINES: usize = 11;
const BIG_LINE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone)]
pub struct Recorded {
    pub headers: BTreeMap<String, String>,
    pub body: Value,
}

#[derive(Default)]
struct Shared {
    api_key: String,
    creates: Mutex<Vec<Recorded>>,
    executes: Mutex<Vec<Recorded>>,
    deleted: Mutex<Vec<String>>,
    create_status: Mutex<Option<u16>>,
}

pub struct FakeE2b {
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

async fn create(State(shared): State<Arc<Shared>>, headers: HeaderMap, body: Bytes) -> Response {
    if headers.get("x-api-key").and_then(|v| v.to_str().ok()) != Some(shared.api_key.as_str()) {
        return status(401);
    }
    let forced = *shared
        .create_status
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(code) = forced {
        return status(code);
    }
    shared
        .creates
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Recorded {
            headers: headers_of(&headers),
            body: serde_json::from_slice(&body).unwrap_or(Value::Null),
        });
    json_response(&json!({
        "sandboxID": "sbx1",
        "envdAccessToken": ENVD_TOKEN,
        "domain": "e2b.app",
    }))
}

async fn execute(
    State(shared): State<Arc<Shared>>,
    Path(_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if headers.get("x-access-token").and_then(|v| v.to_str().ok()) != Some(ENVD_TOKEN) {
        return status(403);
    }
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    shared
        .executes
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Recorded {
            headers: headers_of(&headers),
            body: parsed.clone(),
        });
    let code = parsed
        .get("code")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if let Some(text) = code.strip_prefix("print:") {
        let lines = [
            json!({"type": "stdout", "text": text}),
            json!({"type": "number_of_executions", "execution_count": 1}),
        ];
        return ndjson(
            lines
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        );
    }
    if let Some(text) = code.strip_prefix("stderr:") {
        return ndjson(json!({"type": "stderr", "text": text}).to_string() + "\n");
    }
    match code.as_str() {
        "error" => ndjson(
            json!({"type": "error", "name": "ValueError", "value": "boom", "traceback": "tb"})
                .to_string()
                + "\n",
        ),
        "big" => {
            let line =
                json!({"type": "stdout", "text": "x".repeat(BIG_LINE_BYTES)}).to_string() + "\n";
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
        _ => ndjson(String::new()),
    }
}

fn ndjson(body: String) -> Response {
    Response::new(Body::from(body))
}

async fn remove(
    State(shared): State<Arc<Shared>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if headers.get("x-api-key").and_then(|v| v.to_str().ok()) != Some(shared.api_key.as_str()) {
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

impl FakeE2b {
    pub async fn start(api_key: &str) -> Result<FakeE2b, SupportError> {
        let shared = Arc::new(Shared {
            api_key: api_key.to_owned(),
            ..Shared::default()
        });
        let app = Router::new()
            .route("/sandboxes", post(create))
            .route("/sandboxes/{id}", delete(remove))
            .route("/sbx/{id}/execute", post(execute))
            .with_state(Arc::clone(&shared));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("fake e2b stopped: {error}");
            }
        });
        Ok(FakeE2b { addr, shared, task })
    }

    pub fn api_base(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn sandbox_url_template(&self) -> String {
        format!("http://{}/sbx/{{id}}", self.addr)
    }

    pub fn creates(&self) -> Vec<Recorded> {
        self.shared
            .creates
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn executes(&self) -> Vec<Recorded> {
        self.shared
            .executes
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

    pub fn fail_creates_with(&self, code: u16) {
        *self
            .shared
            .create_status
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(code);
    }
}

impl Drop for FakeE2b {
    fn drop(&mut self) {
        self.task.abort();
    }
}
