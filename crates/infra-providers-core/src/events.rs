//! A server-sent stream read as typed events that ends with the usage of its terminal event.

use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_domain::usage::Usage;
use litellm_infra_http::OutboundResponse;
use litellm_ports::provider::{StreamItem, UpstreamError};

use crate::exchange::{malformed, truncated};
use crate::stream::{Frame, sse_frames};

const DONE_MARKER: &str = "[DONE]";

/// What a stream's parser makes of one event.
pub enum Parsed<C> {
    Skip,
    /// An event for the client. `terminal` carries the usage when it ends the stream's work; the
    /// last one wins.
    Event {
        chunk: C,
        terminal: Option<Usage>,
    },
}

type Parse<C> = fn(&str) -> Result<Parsed<C>, UpstreamError>;

struct State<C> {
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
    terminal: Option<Usage>,
    parse: Parse<C>,
    finished: bool,
}

/// The events of `response`, then its usage. A stream that ends without a terminal event was
/// cut, and ends with `Connection`.
pub fn sse_items<C: Send + 'static>(
    response: OutboundResponse,
    parse: Parse<C>,
) -> BoxStream<'static, Result<StreamItem<C>, UpstreamError>> {
    let state = State {
        frames: sse_frames(response.into_stream()).boxed(),
        terminal: None,
        parse,
        finished: false,
    };
    stream::unfold(state, |mut state| async move {
        if state.finished {
            return None;
        }
        loop {
            match state.frames.next().await {
                None => {
                    state.finished = true;
                    let end = state
                        .terminal
                        .take()
                        .map_or_else(|| Err(truncated()), |usage| Ok(StreamItem::Usage(usage)));
                    return Some((end, state));
                }
                Some(Err(err)) => {
                    state.finished = true;
                    return Some((Err(err), state));
                }
                Some(Ok(Frame::Sse(event))) => {
                    if event.data == DONE_MARKER {
                        continue;
                    }
                    match (state.parse)(&event.data) {
                        Ok(Parsed::Skip) => continue,
                        Ok(Parsed::Event { chunk, terminal }) => {
                            if terminal.is_some() {
                                state.terminal = terminal;
                            }
                            return Some((Ok(StreamItem::Event(chunk)), state));
                        }
                        Err(err) => {
                            state.finished = true;
                            return Some((Err(err), state));
                        }
                    }
                }
                Some(Ok(_)) => {
                    state.finished = true;
                    return Some((Err(malformed()), state));
                }
            }
        }
    })
    .boxed()
}
