//! Fixed-latency benchmark upstream (adr_007 §4). It exists only to separate gateway overhead
//! from provider latency in the G3/G1/G2 measurements and is never a provider in functional
//! tests.

use std::convert::Infallible;
use std::time::Duration;

use bytes::Bytes;
use futures_util::stream;
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderName, HeaderValue};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::time::{Instant, sleep_until};

use crate::XtaskError;

const CHAT_PATH_SUFFIX: &str = "/chat/completions";
const NON_STREAM_DELAY: Duration = Duration::from_millis(50);
const FIRST_EVENT_DELAY: Duration = Duration::from_millis(30);
const EVENT_INTERVAL: Duration = Duration::from_millis(5);
const CONTENT_EVENTS: u32 = 32;
const PROMPT_TOKENS: u32 = 256;
const OUTPUT_TOKENS: u32 = 128;
const UPSTREAM_US_HEADER: &str = "x-bench-upstream-us";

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
            let connection = http1::Builder::new().serve_connection(
                TokioIo::new(stream),
                service_fn(|req| async move { Ok::<_, Infallible>(route(req).await) }),
            );
            if let Err(err) = connection.await {
                eprintln!("bench-upstream: connection from {peer} ended: {err}");
            }
        });
    }
}

async fn route(req: Request<Incoming>) -> Response<Body> {
    let received = Instant::now();
    if !req.uri().path().ends_with(CHAT_PATH_SUFFIX) {
        return status_only(StatusCode::NOT_FOUND);
    }
    if req.method() != Method::POST {
        return status_only(StatusCode::METHOD_NOT_ALLOWED);
    }
    let Ok(collected) = req.into_body().collect().await else {
        return status_only(StatusCode::BAD_REQUEST);
    };
    let Ok(request) = serde_json::from_slice::<Value>(&collected.to_bytes()) else {
        return status_only(StatusCode::BAD_REQUEST);
    };
    if request.get("stream").and_then(Value::as_bool) == Some(true) {
        return stream_response(received);
    }
    sleep_until(received + NON_STREAM_DELAY).await;
    non_stream_response(received)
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
    let mut response = Response::new(Full::new(Bytes::from(completion.to_string())).boxed_unsync());
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response.headers_mut().insert(
        HeaderName::from_static(UPSTREAM_US_HEADER),
        HeaderValue::from(u64::try_from(received.elapsed().as_micros()).unwrap_or(u64::MAX)),
    );
    response
}

fn stream_response(received: Instant) -> Response<Body> {
    let events = stream::unfold(0u32, move |index| async move {
        let payload = event_payload(index)?;
        sleep_until(received + event_offset(index)).await;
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
