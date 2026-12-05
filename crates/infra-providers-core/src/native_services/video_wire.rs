//! The parts of an async video task wire that DashScope, MiniMax, Volcengine and hosted vLLM read
//! the same way.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::video;

use crate::exchange::{malformed, refused};

const MAX_CODE_BYTES: usize = 64;

pub(super) fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// A whole, positive number of seconds from the canonical string.
pub(super) fn whole_seconds(seconds: &str) -> Result<i64, UpstreamError> {
    seconds
        .parse::<i64>()
        .ok()
        .filter(|seconds| *seconds >= 1)
        .ok_or_else(unsupported)
}

pub(super) fn digits(text: &str) -> Option<u32> {
    text.parse::<u32>()
        .ok()
        .filter(|_| text.bytes().all(|byte| byte.is_ascii_digit()))
}

/// The `WIDTHxHEIGHT` of a clip whose shortest side is `resolution` pixels at the `W:H` `ratio`:
/// the size the engine prices the tier under.
pub(super) fn size_of(resolution: u64, ratio: &str) -> Option<String> {
    let (width, height) = ratio.split_once(':')?;
    let (width, height) = (u64::from(digits(width)?), u64::from(digits(height)?));
    let shortest = width.min(height);
    (resolution > 0 && shortest > 0).then(|| {
        format!(
            "{}x{}",
            resolution * width / shortest,
            resolution * height / shortest
        )
    })
}

/// An error code the vendor names, as far as it is safe to hand to the client.
pub(super) fn safe_code(code: &str) -> bool {
    !code.is_empty()
        && code.len() <= MAX_CODE_BYTES
        && code
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'.')
}

pub(super) fn encode(canonical: &video::Video) -> Result<Bytes, UpstreamError> {
    serde_json::to_vec(canonical)
        .map(Bytes::from)
        .map_err(|_| malformed())
}
