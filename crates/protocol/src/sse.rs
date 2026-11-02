use bytes::{Bytes, BytesMut};
use litellm_util::framer::{
    SseError,
    sse::{SseEvent, encode_event as write_event},
};

/// The OpenAI stream terminator.
pub const DONE: &[u8] = b"data: [DONE]\n\n";

/// Frames one server-sent event with util's single SSE writer. A line break in `name` is an
/// error (it would start a new field); line breaks in `data` become one `data:` line each.
pub fn encode_event(name: Option<&str>, data: &str) -> Result<Bytes, SseError> {
    let mut out = BytesMut::with_capacity(data.len() + 32);
    write_event(
        SseEvent {
            event: name.map(str::to_owned),
            data: data.to_owned(),
            id: None,
            retry: None,
        },
        &mut out,
    )?;
    Ok(out.freeze())
}
