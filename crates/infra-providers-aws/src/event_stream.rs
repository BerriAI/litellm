//! Bedrock event-stream responses: frames from the shared framer (length bounded, prelude and
//! message CRC checked there) become typed events here. A stream cut, an event over
//! [`MAX_EVENT_PAYLOAD_BYTES`], a frame without the headers Bedrock always sends and an exception
//! or error message each end the stream with an error. Nothing is buffered across frames: one
//! frame becomes at most a few items.

use std::collections::VecDeque;

use bytes::Bytes;
use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::stream::Frame;
use litellm_ports::provider::{StreamItem, UpstreamError};
use litellm_util::framer::aws_event_stream::Message;
use serde::de::DeserializeOwned;

use crate::{malformed, sent_failure, truncated};

/// Largest payload of one event. A content event is a few hundred bytes; the framer's own bound
/// (16 MiB per frame) would let one frame hold the whole response.
pub const MAX_EVENT_PAYLOAD_BYTES: usize = 1024 * 1024;
const MAX_NAME_BYTES: usize = 128;
const MESSAGE_TYPE: &str = ":message-type";
const EVENT_TYPE: &str = ":event-type";
const EXCEPTION_TYPE: &str = ":exception-type";

/// One `event` message of a stream.
pub(crate) struct Event {
    pub(crate) name: String,
    pub(crate) payload: Bytes,
}

/// What one event adds to a stream.
pub(crate) struct Accepted<C> {
    pub(crate) items: Vec<C>,
    /// The stream's usage; nothing after the event that carries it is read.
    pub(crate) done: Option<Usage>,
}

impl<C> Accepted<C> {
    pub(crate) fn nothing() -> Accepted<C> {
        Accepted {
            items: Vec::new(),
            done: None,
        }
    }

    pub(crate) fn one(item: C) -> Accepted<C> {
        Accepted {
            items: vec![item],
            done: None,
        }
    }
}

/// How a stream turns events into the chunks of its protocol.
pub(crate) trait Dialect: Send + 'static {
    type Chunk: Send + 'static;

    fn accept(&mut self, event: &Event) -> Result<Accepted<Self::Chunk>, UpstreamError>;
    fn carries_content(chunk: &Self::Chunk) -> bool;
}

fn header<'a>(message: &'a Message, name: &str) -> Option<&'a str> {
    message
        .headers()
        .iter()
        .find(|field| field.name().as_str() == name)
        .and_then(|field| field.value().as_string().ok())
        .map(|value| value.as_str())
        .filter(|value| value.len() <= MAX_NAME_BYTES)
}

/// The failure a stream's `exception` message stands for, by its documented exception types.
fn exception_error(kind: Option<&str>) -> UpstreamError {
    let (class, status) = match kind {
        Some("throttlingException") => (UpstreamErrorClass::RateLimited, 429),
        Some("serviceUnavailableException") => (UpstreamErrorClass::Overloaded, 503),
        Some("modelTimeoutException") => (UpstreamErrorClass::Timeout, 408),
        Some("validationException") => (UpstreamErrorClass::BadRequest, 400),
        Some("modelStreamErrorException") => (UpstreamErrorClass::Server, 424),
        _ => (UpstreamErrorClass::Server, 500),
    };
    UpstreamError {
        status: Some(status),
        provider_code: kind.map(str::to_owned),
        ..sent_failure(class)
    }
}

/// The event of a message, or the failure it reports.
pub(crate) fn decode(message: &Message) -> Result<Event, UpstreamError> {
    match header(message, MESSAGE_TYPE) {
        Some("event") => {
            if message.payload().len() > MAX_EVENT_PAYLOAD_BYTES {
                return Err(malformed());
            }
            let name = header(message, EVENT_TYPE).ok_or_else(malformed)?;
            Ok(Event {
                name: name.to_owned(),
                payload: message.payload().clone(),
            })
        }
        Some("exception") => {
            tracing::debug!(
                exception = header(message, EXCEPTION_TYPE),
                "bedrock_stream_exception"
            );
            Err(exception_error(header(message, EXCEPTION_TYPE)))
        }
        _ => Err(malformed()),
    }
}

/// The JSON document of an event payload.
pub(crate) fn parse<T: DeserializeOwned>(payload: &[u8]) -> Result<T, UpstreamError> {
    serde_json::from_slice(payload).map_err(|_| malformed())
}

struct State<D: Dialect> {
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
    dialect: D,
    queue: VecDeque<StreamItem<D::Chunk>>,
    finished: bool,
}

/// The chunks of `frames` and, once the event that reports usage was read, that usage. A stream
/// that ends before it is a `Connection` failure with the request sent.
pub(crate) fn events<D: Dialect>(
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
    dialect: D,
) -> impl Stream<Item = Result<StreamItem<D::Chunk>, UpstreamError>> + Send + 'static {
    let state = State {
        frames,
        dialect,
        queue: VecDeque::new(),
        finished: false,
    };
    stream::unfold(Some(state), |state| async move {
        let mut state = state?;
        loop {
            if let Some(item) = state.queue.pop_front() {
                return Some((Ok(item), Some(state)));
            }
            if state.finished {
                return None;
            }
            if let Err(error) = advance(&mut state).await {
                return Some((Err(error), None));
            }
        }
    })
}

async fn advance<D: Dialect>(state: &mut State<D>) -> Result<(), UpstreamError> {
    let message = match state.frames.next().await {
        None => return Err(truncated()),
        Some(Err(error)) => return Err(error),
        Some(Ok(Frame::Event(message))) => message,
        Some(Ok(_)) => return Err(malformed()),
    };
    let accepted = state.dialect.accept(&decode(&message)?)?;
    state
        .queue
        .extend(accepted.items.into_iter().map(StreamItem::Event));
    if let Some(usage) = accepted.done {
        state.queue.push_back(StreamItem::Usage(usage));
        state.finished = true;
    }
    Ok(())
}
