#[derive(Debug, thiserror::Error)]
pub enum SseError {
    #[error("body stream failed")]
    Body(#[from] std::io::Error),
    #[error("SSE field is not UTF-8")]
    InvalidUtf8(#[from] std::str::Utf8Error),
    #[error("SSE block exceeds the maximum size: {0} bytes buffered")]
    BlockTooLarge(usize),
    #[error("SSE {0} contains a forbidden control character")]
    ForbiddenCharacter(&'static str),
}

#[derive(Debug, thiserror::Error)]
pub enum EventStreamError {
    #[error("body stream failed")]
    Body(#[from] std::io::Error),
    #[error("invalid AWS EventStream frame length: {0}")]
    InvalidLength(usize),
    #[error("truncated AWS EventStream frame")]
    Truncated,
    #[error("malformed AWS EventStream frame")]
    Malformed(#[from] aws_smithy_eventstream::error::Error),
}
