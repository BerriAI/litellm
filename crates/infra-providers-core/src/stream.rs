//! Streaming response bodies: upstream bytes cut into frames with the util framers, and the
//! idle limit between two stream items (§8.3).

use std::io;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{Stream, StreamExt, TryStreamExt, future, stream};
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_http::HttpError;
use litellm_ports::provider::UpstreamError;
use litellm_util::framer::aws_event_stream::{AwsEventStreamCodec, Message};
use litellm_util::framer::sse::{SseCodec, SseEvent};
use litellm_util::framer::{EventStreamError, SseError, frames};
use tokio_util::codec::{LinesCodec, LinesCodecError};

const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// One framed unit of an upstream stream.
#[derive(Debug, Clone)]
pub enum Frame {
    Sse(SseEvent),
    /// A non-blank NDJSON line.
    Line(String),
    Event(Message),
}

pub fn sse_frames<S>(body: S) -> impl Stream<Item = Result<Frame, UpstreamError>> + Send
where
    S: Stream<Item = Result<Bytes, HttpError>> + Send,
{
    frames(body, SseCodec::default()).map(|item| {
        item.map(Frame::Sse).map_err(|err| match err {
            SseError::Body(io) => body_error(&io),
            _ => malformed(),
        })
    })
}

pub fn ndjson_frames<S>(body: S) -> impl Stream<Item = Result<Frame, UpstreamError>> + Send
where
    S: Stream<Item = Result<Bytes, HttpError>> + Send,
{
    frames(body, LinesCodec::new_with_max_length(MAX_LINE_BYTES))
        .try_filter(|line| future::ready(!line.trim().is_empty()))
        .map(|item| {
            item.map(Frame::Line).map_err(|err| match err {
                LinesCodecError::Io(io) => body_error(&io),
                LinesCodecError::MaxLineLengthExceeded => malformed(),
            })
        })
}

pub fn aws_event_frames<S>(body: S) -> impl Stream<Item = Result<Frame, UpstreamError>> + Send
where
    S: Stream<Item = Result<Bytes, HttpError>> + Send,
{
    frames(body, AwsEventStreamCodec).map(|item| {
        item.map(Frame::Event).map_err(|err| match err {
            EventStreamError::Body(io) => body_error(&io),
            _ => malformed(),
        })
    })
}

/// Ends `inner` with a `Timeout` error when no item arrives within `idle`.
pub fn idle_timeout<S, T>(
    inner: S,
    idle: Duration,
) -> impl Stream<Item = Result<T, UpstreamError>> + Send
where
    S: Stream<Item = Result<T, UpstreamError>> + Send,
    T: Send,
{
    stream::unfold(Some(Box::pin(inner)), move |state| async move {
        let mut inner = state?;
        match tokio::time::timeout(idle, inner.next()).await {
            Ok(Some(item)) => Some((item, Some(inner))),
            Ok(None) => None,
            Err(_) => Some((Err(sent_error(UpstreamErrorClass::Timeout)), None)),
        }
    })
}

/// A body read failure: the request was sent, the class follows the transport failure.
fn body_error(err: &io::Error) -> UpstreamError {
    match err.get_ref().and_then(|e| e.downcast_ref::<HttpError>()) {
        Some(http) => UpstreamError {
            sent: true,
            ..crate::error::transport_error(http)
        },
        None => sent_error(UpstreamErrorClass::Connection),
    }
}

/// The upstream sent bytes that are not a valid frame.
fn malformed() -> UpstreamError {
    sent_error(UpstreamErrorClass::Server)
}

fn sent_error(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}
