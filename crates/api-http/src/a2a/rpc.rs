//! What an agent call answers with: a JSON-RPC body under its status, or an event stream.

use std::io;
use std::time::Duration;

use axum::body::Body;
use axum::response::Response;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use http::{HeaderValue, StatusCode, header};
use litellm_app::agents::{AgentBody, AgentChatBody, AgentChatResponse, AgentResponse};
use serde_json::Value;

use crate::error::ratelimit_headers;
use crate::ops::json_response;

const PING: &[u8] = b": ping\n\n";

fn with_keepalive(
    events: BoxStream<'static, Result<Bytes, io::Error>>,
    every: Duration,
) -> BoxStream<'static, Result<Bytes, io::Error>> {
    let ticks = tokio::time::interval_at(tokio::time::Instant::now() + every, every);
    stream::unfold((events, ticks), |(mut events, mut ticks)| async move {
        tokio::select! {
            item = events.next() => item.map(|item| (item, (events, ticks))),
            _ = ticks.tick() => Some((Ok(Bytes::from_static(PING)), (events, ticks))),
        }
    })
    .boxed()
}

fn json(status: u16, value: &Value) -> Response {
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    json_response(status, value)
}

fn event_stream(
    events: BoxStream<'static, Result<Bytes, io::Error>>,
    keepalive: Option<Duration>,
) -> Response {
    let events = match keepalive {
        Some(every) => with_keepalive(events, every),
        None => events,
    };
    let mut response = Response::new(Body::from_stream(events));
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    if keepalive.is_some() {
        headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    }
    response
}

pub(super) fn render(response: AgentResponse, keepalive: Option<Duration>) -> Response {
    let mut out = match response.body {
        AgentBody::Json { status, value } => json(status, &value),
        AgentBody::Sse(events) => event_stream(events, keepalive),
    };
    if let Some(limits) = &response.ratelimit {
        out.headers_mut().extend(ratelimit_headers(limits));
    }
    out
}

/// A chat answer: the completion object, or its frames as one event stream.
pub(super) fn render_chat(response: AgentChatResponse) -> Response {
    let mut out = match response.body {
        AgentChatBody::Complete(value) => json(200, &value),
        AgentChatBody::Frames(frames) => event_stream(
            stream::iter(frames.into_iter().map(Ok::<Bytes, io::Error>)).boxed(),
            None,
        ),
    };
    if let Some(limits) = &response.ratelimit {
        out.headers_mut().extend(ratelimit_headers(limits));
    }
    out
}
