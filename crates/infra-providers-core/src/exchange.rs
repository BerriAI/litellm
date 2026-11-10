//! One exchange with a provider: the request built from its parts, sent within the attempt
//! deadline, and a failed answer turned into an `UpstreamError` (§7.2, §8.3). Every HTTP adapter
//! shares it, so a status, a retry hint and a provider code are read in one place.

use std::time::Instant;

use bytes::Bytes;
use http::{HeaderMap, Method};
use jiff::Timestamp;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::{HttpError, OutboundResponse};
use litellm_ports::provider::UpstreamError;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use url::Url;

use crate::deadline::{attempt_deadline, complete_by};
use crate::error::{ErrorRule, classify, transport_error};
use crate::retry_after::retry_after;
use crate::transport::Transport;

/// Largest successful non-streaming response body read.
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Largest error body read for classification.
pub const MAX_ERROR_BYTES: usize = 64 * 1024;

const RETRY_AFTER: &str = "retry-after";

/// A failure before any byte was sent.
pub fn refused(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

/// A failure after the request may have reached the upstream.
pub fn sent_failure(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..refused(class)
    }
}

/// The upstream answered with bytes that are not the protocol's shape.
pub fn malformed() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Server)
}

/// The upstream closed the connection cleanly in the middle of a stream.
pub fn truncated() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Connection)
}

/// A client failure after the request was sent.
pub fn after_send(err: &HttpError) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..transport_error(err)
    }
}

pub fn build_request(
    method: Method,
    url: &Url,
    headers: HeaderMap,
    body: Bytes,
) -> Result<http::Request<Bytes>, UpstreamError> {
    let mut request = http::Request::builder()
        .method(method)
        .uri(url.as_str())
        .body(body)
        .map_err(|_| refused(UpstreamErrorClass::Server))?;
    *request.headers_mut() = headers;
    Ok(request)
}

pub fn parse_json<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, UpstreamError> {
    serde_json::from_slice(bytes).map_err(|_| malformed())
}

/// `error.code` (a string or a number), else `error.type` or `error.status`, of the error body of
/// an OpenAI-, Anthropic- or Google-shaped provider.
pub fn provider_code(body: &[u8]) -> Option<String> {
    #[derive(Deserialize)]
    struct Body {
        error: Option<Inner>,
    }
    #[derive(Deserialize)]
    struct Inner {
        code: Option<Value>,
        #[serde(rename = "type")]
        kind: Option<String>,
        status: Option<String>,
    }
    let inner = serde_json::from_slice::<Body>(body).ok()?.error?;
    match inner.code {
        Some(Value::String(code)) => Some(code),
        Some(Value::Number(code)) => Some(code.to_string()),
        _ => inner.kind.or(inner.status),
    }
}

/// The response when its status is 2xx, else its classified failure.
pub async fn checked(
    response: OutboundResponse,
    now: Timestamp,
    rules: &[ErrorRule],
) -> Result<OutboundResponse, UpstreamError> {
    if response.status.is_success() {
        return Ok(response);
    }
    let status = response.status.as_u16();
    let headers = response.headers.clone();
    let body = response
        .bytes_limited(MAX_ERROR_BYTES)
        .await
        .unwrap_or_default();
    let class = classify(status, &body, rules);
    tracing::debug!(status, class = class.name(), "provider_upstream_error");
    Err(UpstreamError {
        class,
        status: Some(status),
        provider_code: provider_code(&body),
        retry_after: retry_after(&headers, &[RETRY_AFTER], now),
        sent: true,
    })
}

/// One non-streaming exchange within `total_non_stream`: the headers and body of a 2xx answer.
pub async fn body_of(
    transport: &Transport,
    request: http::Request<Bytes>,
    timeouts: &Timeouts,
    budget: Instant,
    now: Timestamp,
    rules: &[ErrorRule],
) -> Result<(HeaderMap, Bytes), UpstreamError> {
    let deadline = attempt_deadline(Instant::now(), timeouts.total_non_stream, budget);
    let attempt = async {
        let sent = transport.send(request, timeouts).await?;
        let response = checked(sent.response, now, rules).await?;
        let headers = response.headers.clone();
        let body = response
            .bytes_limited(MAX_RESPONSE_BYTES)
            .await
            .map_err(|err| after_send(&err))?;
        Ok((headers, body))
    };
    complete_by(attempt, deadline).await
}

/// The 2xx answer of a request whose body is read as a stream, and the time its first item is
/// due (`ttft`).
pub async fn open_stream(
    transport: &Transport,
    request: http::Request<Bytes>,
    timeouts: &Timeouts,
    budget: Instant,
    now: Timestamp,
    rules: &[ErrorRule],
) -> Result<(OutboundResponse, Instant), UpstreamError> {
    let first_by = attempt_deadline(Instant::now(), timeouts.ttft, budget);
    let opened = async {
        let sent = transport.send(request, timeouts).await?;
        checked(sent.response, now, rules).await
    };
    let response = complete_by(opened, first_by).await?;
    Ok((response, first_by))
}
