//! Fixed-latency benchmark upstream (adr_007 §4). It exists only to separate gateway overhead
//! from provider latency in the G3/G1/G2 measurements and is never a provider in functional
//! tests.

use std::convert::Infallible;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt, stream};
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::header::{
    CONNECTION, CONTENT_TYPE, HeaderName, HeaderValue, SEC_WEBSOCKET_ACCEPT, SEC_WEBSOCKET_KEY,
    UPGRADE,
};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::upgrade::Upgraded;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::time::{Instant, sleep, sleep_until};
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
use tokio_tungstenite::tungstenite::protocol::Role;

use crate::XtaskError;

const CHAT_PATH_SUFFIX: &str = "/chat/completions";
const NON_STREAM_DELAY: Duration = Duration::from_millis(50);
const FIRST_EVENT_DELAY: Duration = Duration::from_millis(30);
const EVENT_INTERVAL: Duration = Duration::from_millis(5);
const CONTENT_EVENTS: u32 = 32;
const PROMPT_TOKENS: u32 = 256;
const OUTPUT_TOKENS: u32 = 128;
const UPSTREAM_US_HEADER: &str = "x-bench-upstream-us";
const RESPONSES_PATH_SUFFIX: &str = "/responses";
const FILES_PATH_SUFFIX: &str = "/files";
const BATCHES_PATH_SUFFIX: &str = "/batches";
const BATCH_POLL_PATH_PART: &str = "/batches/";
const WEBHOOK_PATH_SUFFIX: &str = "/webhook";
const REALTIME_PATH_SUFFIX: &str = "/realtime";
/// adr_007 §4: background Responses stream 32 events at 10 ms intervals.
const RESPONSES_EVENTS: u32 = 32;
const RESPONSES_EVENT_INTERVAL: Duration = Duration::from_millis(10);
/// adr_007 §4: file upload answers after 20 ms, batch submit after 50 ms, a batch poll after
/// 100 ms (and the batch stays `in_progress`), the webhook destination after 5 ms.
const FILE_UPLOAD_DELAY: Duration = Duration::from_millis(20);
const BATCH_SUBMIT_DELAY: Duration = Duration::from_millis(50);
const BATCH_POLL_DELAY: Duration = Duration::from_millis(100);
const WEBHOOK_DELAY: Duration = Duration::from_millis(5);
/// adr_007 §4: a realtime turn produces `response.done` with usage 2 s after `response.create`.
const REALTIME_TURN_DELAY: Duration = Duration::from_secs(2);
const RESPONSE_CREATE_EVENT: &str = "response.create";

type Body = UnsyncBoxBody<Bytes, Infallible>;

/// Accepts connections on `listener` and serves the adr_007 §4 chat behaviour until the future
/// is dropped: non-stream answers after 50 ms with 128 output tokens and complete usage plus
/// `x-bench-upstream-us`; a stream sends its first content event at 30 ms, 31 more at 5 ms
/// intervals, then the usage chunk and `[DONE]`.
pub async fn serve(listener: TcpListener) -> Result<(), XtaskError> {
    loop {
        let (stream, peer) = listener.accept().await?;
        if let Err(err) = stream.set_nodelay(true) {
            eprintln!("bench-upstream: set_nodelay for {peer} failed: {err}");
        }
        tokio::spawn(async move {
            let connection = http1::Builder::new()
                .serve_connection(
                    TokioIo::new(stream),
                    service_fn(|req| async move { Ok::<_, Infallible>(route(req).await) }),
                )
                .with_upgrades();
            if let Err(err) = connection.await {
                eprintln!("bench-upstream: connection from {peer} ended: {err}");
            }
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Chat,
    Responses,
    FileUpload,
    BatchSubmit,
    BatchPoll,
    Webhook,
    Realtime,
}

impl Endpoint {
    /// The endpoint a path belongs to; the upstream base path before the suffix is free.
    fn of(path: &str) -> Option<Endpoint> {
        let poll = path
            .rsplit_once(BATCH_POLL_PATH_PART)
            .is_some_and(|(_, id)| !id.is_empty() && !id.contains('/'));
        [
            (CHAT_PATH_SUFFIX, Endpoint::Chat),
            (RESPONSES_PATH_SUFFIX, Endpoint::Responses),
            (FILES_PATH_SUFFIX, Endpoint::FileUpload),
            (BATCHES_PATH_SUFFIX, Endpoint::BatchSubmit),
            (WEBHOOK_PATH_SUFFIX, Endpoint::Webhook),
            (REALTIME_PATH_SUFFIX, Endpoint::Realtime),
        ]
        .into_iter()
        .find_map(|(suffix, endpoint)| path.ends_with(suffix).then_some(endpoint))
        .or(poll.then_some(Endpoint::BatchPoll))
    }

    fn method(self) -> Method {
        match self {
            Endpoint::BatchPoll | Endpoint::Realtime => Method::GET,
            _ => Method::POST,
        }
    }
}

async fn route(req: Request<Incoming>) -> Response<Body> {
    let received = Instant::now();
    let Some(endpoint) = Endpoint::of(req.uri().path()) else {
        return status_only(StatusCode::NOT_FOUND);
    };
    if *req.method() != endpoint.method() {
        return status_only(StatusCode::METHOD_NOT_ALLOWED);
    }
    if endpoint == Endpoint::Realtime {
        return realtime_upgrade(req);
    }
    let Ok(collected) = req.into_body().collect().await else {
        return status_only(StatusCode::BAD_REQUEST);
    };
    let body = collected.to_bytes();
    match endpoint {
        Endpoint::Chat => chat(received, &body).await,
        Endpoint::Responses => responses(received, &body),
        Endpoint::FileUpload => {
            sleep_until(received + FILE_UPLOAD_DELAY).await;
            json_response(
                &json!({"id": "file-bench", "object": "file", "bytes": body.len(),
                        "purpose": "batch", "status": "processed"}),
                Some(received),
            )
        }
        Endpoint::BatchSubmit => {
            sleep_until(received + BATCH_SUBMIT_DELAY).await;
            json_response(&batch_object("validating"), None)
        }
        Endpoint::BatchPoll => {
            sleep_until(received + BATCH_POLL_DELAY).await;
            json_response(&batch_object("in_progress"), None)
        }
        Endpoint::Webhook => {
            sleep_until(received + WEBHOOK_DELAY).await;
            status_only(StatusCode::OK)
        }
        Endpoint::Realtime => status_only(StatusCode::NOT_FOUND),
    }
}

async fn chat(received: Instant, body: &[u8]) -> Response<Body> {
    let Ok(request) = serde_json::from_slice::<Value>(body) else {
        return status_only(StatusCode::BAD_REQUEST);
    };
    if request.get("stream").and_then(Value::as_bool) == Some(true) {
        return sse_response(received, event_offset, event_payload);
    }
    sleep_until(received + NON_STREAM_DELAY).await;
    non_stream_response(received)
}

/// Background Responses are streamed; a request that does not ask for a stream has no
/// adr_007 §4 behavior and is refused rather than invented.
fn responses(received: Instant, body: &[u8]) -> Response<Body> {
    let Ok(request) = serde_json::from_slice::<Value>(body) else {
        return status_only(StatusCode::BAD_REQUEST);
    };
    if request.get("stream").and_then(Value::as_bool) == Some(true) {
        return sse_response(received, responses_offset, responses_payload);
    }
    status_only(StatusCode::NOT_IMPLEMENTED)
}

fn batch_object(status: &str) -> Value {
    json!({"id": "batch_bench", "object": "batch", "status": status,
           "endpoint": "/v1/chat/completions", "input_file_id": "file-bench"})
}

fn json_response(value: &Value, upstream_clock: Option<Instant>) -> Response<Body> {
    let mut response = Response::new(Full::new(Bytes::from(value.to_string())).boxed_unsync());
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if let Some(received) = upstream_clock {
        response.headers_mut().insert(
            HeaderName::from_static(UPSTREAM_US_HEADER),
            HeaderValue::from(u64::try_from(received.elapsed().as_micros()).unwrap_or(u64::MAX)),
        );
    }
    response
}

fn responses_offset(index: u32) -> Duration {
    RESPONSES_EVENT_INTERVAL * (index + 1)
}

/// `response.created`, then `response.output_text.delta` events, the last event is
/// `response.completed` with usage; 32 events in all.
fn responses_payload(index: u32) -> Option<Bytes> {
    let last = RESPONSES_EVENTS - 1;
    let (name, data) = match index {
        0 => (
            "response.created",
            json!({"type": "response.created", "response": {"id": "resp_bench", "status": "in_progress"}}),
        ),
        i if i < last => (
            "response.output_text.delta",
            json!({"type": "response.output_text.delta", "delta": "bench "}),
        ),
        i if i == last => (
            "response.completed",
            json!({"type": "response.completed", "response": {
                "id": "resp_bench", "status": "completed",
                "usage": {"input_tokens": PROMPT_TOKENS, "output_tokens": OUTPUT_TOKENS,
                          "total_tokens": PROMPT_TOKENS + OUTPUT_TOKENS}}}),
        ),
        _ => return None,
    };
    Some(Bytes::from(format!("event: {name}\ndata: {data}\n\n")))
}

/// Answers the WebSocket upgrade of a realtime session and serves its turns.
fn realtime_upgrade(mut req: Request<Incoming>) -> Response<Body> {
    let Some(key) = req.headers().get(SEC_WEBSOCKET_KEY) else {
        return status_only(StatusCode::BAD_REQUEST);
    };
    let accept = derive_accept_key(key.as_bytes());
    let Ok(accept) = HeaderValue::from_str(&accept) else {
        return status_only(StatusCode::BAD_REQUEST);
    };
    let upgrade = hyper::upgrade::on(&mut req);
    tokio::spawn(async move {
        match upgrade.await {
            Ok(upgraded) => realtime_session(upgraded).await,
            Err(err) => eprintln!("bench-upstream: realtime upgrade failed: {err}"),
        }
    });
    let mut response = status_only(StatusCode::SWITCHING_PROTOCOLS);
    let headers = response.headers_mut();
    headers.insert(CONNECTION, HeaderValue::from_static("upgrade"));
    headers.insert(UPGRADE, HeaderValue::from_static("websocket"));
    headers.insert(SEC_WEBSOCKET_ACCEPT, accept);
    response
}

/// Every `response.create` is answered with `response.done` and usage after 2 s. Other client
/// events get no reply.
async fn realtime_session(upgraded: Upgraded) {
    let mut socket =
        WebSocketStream::from_raw_socket(TokioIo::new(upgraded), Role::Server, None).await;
    while let Some(message) = socket.next().await {
        let Ok(message) = message else { return };
        let Message::Text(text) = message else {
            if matches!(message, Message::Close(_)) {
                return;
            }
            continue;
        };
        let is_turn = serde_json::from_str::<Value>(text.as_str()).is_ok_and(|event| {
            event.get("type").and_then(Value::as_str) == Some(RESPONSE_CREATE_EVENT)
        });
        if !is_turn {
            continue;
        }
        sleep(REALTIME_TURN_DELAY).await;
        let done = json!({"type": "response.done", "response": {
            "id": "resp_bench", "status": "completed",
            "usage": {"input_tokens": PROMPT_TOKENS, "output_tokens": OUTPUT_TOKENS,
                      "total_tokens": PROMPT_TOKENS + OUTPUT_TOKENS}}});
        if socket.send(Message::text(done.to_string())).await.is_err() {
            return;
        }
    }
}

fn status_only(status: StatusCode) -> Response<Body> {
    let mut response = Response::new(Full::new(Bytes::new()).boxed_unsync());
    *response.status_mut() = status;
    response
}

fn usage() -> Value {
    json!({
        "prompt_tokens": PROMPT_TOKENS,
        "completion_tokens": OUTPUT_TOKENS,
        "total_tokens": PROMPT_TOKENS + OUTPUT_TOKENS,
    })
}

fn non_stream_response(received: Instant) -> Response<Body> {
    let completion = json!({
        "id": "chatcmpl-bench",
        "object": "chat.completion",
        "created": 0,
        "model": "bench",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "bench ".repeat(OUTPUT_TOKENS as usize)},
            "finish_reason": "stop",
        }],
        "usage": usage(),
    });
    json_response(&completion, Some(received))
}

/// An SSE response whose event `index` is written at `received + offset(index)`; the stream
/// ends when `payload` returns `None`.
fn sse_response(
    received: Instant,
    offset: fn(u32) -> Duration,
    payload: fn(u32) -> Option<Bytes>,
) -> Response<Body> {
    let events = stream::unfold(0u32, move |index| async move {
        let payload = payload(index)?;
        sleep_until(received + offset(index)).await;
        Some((Ok(Frame::data(payload)), index + 1))
    });
    let mut response = Response::new(StreamBody::new(events).boxed_unsync());
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    response
}

fn event_offset(index: u32) -> Duration {
    FIRST_EVENT_DELAY + EVENT_INTERVAL * index.min(CONTENT_EVENTS - 1)
}

fn event_payload(index: u32) -> Option<Bytes> {
    let data = match index {
        i if i < CONTENT_EVENTS => content_chunk(i).to_string(),
        i if i == CONTENT_EVENTS => json!({
            "id": "chatcmpl-bench",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "bench",
            "choices": [],
            "usage": usage(),
        })
        .to_string(),
        i if i == CONTENT_EVENTS + 1 => "[DONE]".to_owned(),
        _ => return None,
    };
    Some(Bytes::from(format!("data: {data}\n\n")))
}

fn content_chunk(index: u32) -> Value {
    let last = index + 1 == CONTENT_EVENTS;
    json!({
        "id": "chatcmpl-bench",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "bench",
        "choices": [{
            "index": 0,
            "delta": {"content": "bench "},
            "finish_reason": if last { Value::from("stop") } else { Value::Null },
        }],
    })
}
