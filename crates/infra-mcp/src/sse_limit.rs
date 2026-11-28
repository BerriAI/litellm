use std::future::ready;

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use sse_stream::{Sse, SseStream};

#[derive(Debug, thiserror::Error)]
pub(crate) enum SseBodyError {
    #[error("sse event exceeds {max} bytes")]
    EventTooLarge { max: usize },
    #[error("sse body failed: {0}")]
    Source(String),
}

struct EventSizeLimiter {
    max: usize,
    retained: usize,
    line: usize,
    line_is_comment: bool,
    previous_was_cr: bool,
}

impl EventSizeLimiter {
    fn new(max: usize) -> Self {
        Self {
            max,
            retained: 0,
            line: 0,
            line_is_comment: false,
            previous_was_cr: false,
        }
    }

    fn observe(&mut self, chunk: &[u8]) -> bool {
        for &byte in chunk {
            if std::mem::take(&mut self.previous_was_cr) && byte == b'\n' {
                continue;
            }
            match byte {
                b'\r' => {
                    if !self.finish_line() {
                        return false;
                    }
                    self.previous_was_cr = true;
                }
                b'\n' => {
                    if !self.finish_line() {
                        return false;
                    }
                }
                _ => {
                    if self.line == 0 {
                        self.line_is_comment = byte == b':';
                    }
                    self.line = self.line.saturating_add(1);
                    if self.over() {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn finish_line(&mut self) -> bool {
        if self.line == 0 {
            self.retained = 0;
        } else if !self.line_is_comment {
            self.retained = self.retained.saturating_add(self.line).saturating_add(1);
        }
        self.line = 0;
        self.line_is_comment = false;
        !self.over()
    }

    fn over(&self) -> bool {
        self.retained.saturating_add(self.line) > self.max
    }
}

/// SSE events of `bytes`, failing once one event grows past `max_event` bytes. The limit is
/// applied to raw bytes before parsing, across chunk boundaries and CRLF splits.
pub(crate) fn bounded_events<S, E>(
    bytes: S,
    max_event: usize,
) -> impl Stream<Item = Result<Sse, sse_stream::Error>> + Send
where
    S: Stream<Item = Result<Bytes, E>> + Send,
    E: std::fmt::Display,
{
    let limited = bytes.scan(
        (EventSizeLimiter::new(max_event), false),
        move |(limiter, failed), item| {
            if *failed {
                return ready(None);
            }
            let out = match item {
                Ok(chunk) if limiter.observe(&chunk) => Ok(chunk),
                Ok(_) => {
                    *failed = true;
                    Err(SseBodyError::EventTooLarge { max: max_event })
                }
                Err(err) => {
                    *failed = true;
                    Err(SseBodyError::Source(err.to_string()))
                }
            };
            ready(Some(out))
        },
    );
    SseStream::from_bytes_stream(limited)
}

pub(crate) fn is_event_too_large(err: &sse_stream::Error) -> bool {
    matches!(err, sse_stream::Error::Body(inner)
        if matches!(inner.downcast_ref::<SseBodyError>(), Some(SseBodyError::EventTooLarge { .. })))
}
