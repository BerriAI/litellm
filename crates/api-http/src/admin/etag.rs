//! Entity tags of the management API (design §8.11; plan P10 Task 4, D4): the `ETag` of a resource
//! is its version, quoted; a write names the version it read in `If-Match` (see
//! [`IfMatch`](super::extract::IfMatch)).

use axum::response::Response;
use http::HeaderValue;
use http::header::ETAG;

/// The quoted form of `version`: `"7"`.
pub fn etag_value(version: u64) -> HeaderValue {
    // A quoted decimal number is always a valid header value.
    HeaderValue::from_str(&format!("\"{version}\""))
        .unwrap_or_else(|_| HeaderValue::from_static("\"0\""))
}

/// `response` with `ETag` set to `version`.
pub fn with_etag(mut response: Response, version: u64) -> Response {
    response.headers_mut().insert(ETAG, etag_value(version));
    response
}
