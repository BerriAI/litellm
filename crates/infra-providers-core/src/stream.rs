//! Streaming response bodies: upstream bytes cut into frames with the util framers.

use std::io;

use bytes::Bytes;
use futures_util::{Stream, StreamExt, TryStreamExt, future};
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_http::HttpError;
use litellm_ports::provider::UpstreamError;
use litellm_util::framer::aws_event_stream::{AwsEventStreamCodec, Message};
use litellm_util::framer::sse::{SseCodec, SseEvent};
use litellm_util::framer::{EventStreamError, SseError, frames};
use tokio_util::codec::{LinesCodec, LinesCodecError};

use crate::error::{sent_error, transport_error};

/// Longest NDJSON line accepted; a longer one is a malformed frame.
pub const MAX_NDJSON_LINE_BYTES: usize = 16 * 1024 * 1024;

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
    frames(body, LinesCodec::new_with_max_length(MAX_NDJSON_LINE_BYTES))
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

/// A body read failure: the request was sent. A transport failure keeps its class; any other
/// read error comes from decoding (invalid UTF-8) and is a malformed frame.
fn body_error(err: &io::Error) -> UpstreamError {
    match err.get_ref().and_then(|e| e.downcast_ref::<HttpError>()) {
        Some(http) => UpstreamError {
            sent: true,
            ..transport_error(http)
        },
        None => malformed(),
    }
}

/// The upstream sent bytes that are not a valid frame.
fn malformed() -> UpstreamError {
    sent_error(UpstreamErrorClass::Server)
}
