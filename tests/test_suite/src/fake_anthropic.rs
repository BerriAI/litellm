//! A local HTTP server that answers `POST /v1/messages` with a server-sent event stream written
//! by the test (plan Task 43, narrow D2 exception, E-LIVE-1). It exists to drive the gateway's
//! stream handling through the official Anthropic SDK where no recording is available. The
//! default script has the event shapes of Anthropic's streaming documentation example; it claims
//! nothing about the bytes a real Anthropic sends, and the cases that do run on recordings.
//! Every event is one chunk of the chunked body, so a `FaultProxy` cut counts events.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::Response;
use axum::routing::post;
use bytes::Bytes;
use futures_util::stream;
use serde_json::{Value, json};
use tokio::net::TcpListener;

use crate::SupportError;

/// One server-sent event: its `event:` name and its JSON `data:`.
#[derive(Debug, Clone)]
pub struct SseEvent {
    pub name: &'static str,
    pub data: Value,
}

impl SseEvent {
    fn frame(&self) -> Bytes {
        Bytes::from(format!("event: {}\ndata: {}\n\n", self.name, self.data))
    }
}

/// The streaming example of the Anthropic documentation: one text block "Hello" then " world",
/// with the input tokens on `message_start` and the output tokens on `message_delta`.
pub fn documented_stream(input: u64, output: u64) -> Vec<SseEvent> {
    let text = |text: &str| SseEvent {
        name: "content_block_delta",
        data: json!({"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": text}}),
    };
    vec![
        SseEvent {
            name: "message_start",
            data: json!({"type": "message_start", "message": {
                "id": "msg_01XFDUDYJgAACzvnptvVoYEL", "type": "message", "role": "assistant",
                "content": [], "model": "claude-sonnet-4-20250514", "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": input, "output_tokens": 1}}}),
        },
        SseEvent {
            name: "content_block_start",
            data: json!({"type": "content_block_start", "index": 0,
                         "content_block": {"type": "text", "text": ""}}),
        },
        SseEvent {
            name: "ping",
            data: json!({"type": "ping"}),
        },
        text("Hello"),
        text(" world"),
        SseEvent {
            name: "content_block_stop",
            data: json!({"type": "content_block_stop", "index": 0}),
        },
        SseEvent {
            name: "message_delta",
            data: json!({"type": "message_delta",
                         "delta": {"stop_reason": "end_turn", "stop_sequence": null},
                         "usage": {"output_tokens": output}}),
        },
        SseEvent {
            name: "message_stop",
            data: json!({"type": "message_stop"}),
        },
    ]
}

struct Shared {
    script: Vec<SseEvent>,
    requests: Mutex<Vec<Value>>,
}

/// A running fake; stops when dropped.
pub struct FakeAnthropic {
    addr: SocketAddr,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

async fn messages(State(shared): State<Arc<Shared>>, body: Bytes) -> Response {
    shared
        .requests
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(serde_json::from_slice(&body).unwrap_or(Value::Null));
    let frames: Vec<Result<Bytes, Infallible>> = shared
        .script
        .iter()
        .map(|event| Ok(event.frame()))
        .collect();
    let mut response = Response::new(Body::from_stream(stream::iter(frames)));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    response
}

impl FakeAnthropic {
    /// Serves `script` to every `POST /v1/messages` on `127.0.0.1:0`.
    pub async fn start(script: Vec<SseEvent>) -> Result<FakeAnthropic, SupportError> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            script,
            requests: Mutex::new(Vec::new()),
        });
        let app = Router::new()
            .route("/v1/messages", post(messages))
            .with_state(Arc::clone(&shared));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("fake anthropic stopped: {err}");
            }
        });
        Ok(FakeAnthropic { addr, shared, task })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The base URL a deployment is pointed at (the adapter adds `/v1/messages`).
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// The JSON bodies received, in order.
    pub fn requests(&self) -> Vec<Value> {
        self.shared
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for FakeAnthropic {
    fn drop(&mut self) {
        self.task.abort();
    }
}
