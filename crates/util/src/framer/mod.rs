//! Wire framers: turn a byte stream into SSE events or AWS event-stream messages.

pub mod aws_event_stream;
pub mod error;
mod framed;
pub mod sse;

pub use error::{EventStreamError, SseError};
pub use framed::frames;
