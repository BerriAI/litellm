//! Sending one JSON request of a native adapter (§7.2, §8.14): the request through `Transport`,
//! a non-2xx answer classified into an `UpstreamError` with the adapter's error rules, one
//! non-streaming exchange within `total_non_stream` and the opening of a stream within `ttft`.

use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderMap, HeaderValue, Method};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::{HttpClients, OutboundResponse, UrlPolicy};
use litellm_ports::clock::Clock;
use litellm_ports::provider::{DeploymentView, UpstreamError};
use url::Url;

use crate::deadline::{attempt_deadline, complete_by};
use crate::error::{ErrorRule, classify, transport_error};
use crate::retry_after::retry_after;
use crate::transport::{PodRoute, Transport};

/// Largest error body read for classification.
pub const MAX_ERROR_BYTES: usize = 64 * 1024;
const JSON: &str = "application/json";
const EVENT_STREAM: &str = "text/event-stream";
const DEFAULT_RETRY_AFTER: &str = "retry-after";

/// The `provider_code` of an error answer: its status, headers and body.
pub type CodeOf = fn(u16, &HeaderMap, &[u8]) -> Option<String>;

pub struct Outbound {
    transport: Transport,
    request: http::Request<Bytes>,
}

pub struct Sender {
    http: HttpClients,
    global_policy: UrlPolicy,
    clock: Arc<dyn Clock>,
    rules: Vec<ErrorRule>,
    code_of: CodeOf,
}

fn refused(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn after_send(err: &litellm_infra_http::HttpError) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..transport_error(err)
    }
}

impl Sender {
    pub fn new(
        http: HttpClients,
        global_policy: UrlPolicy,
        clock: Arc<dyn Clock>,
        rules: Vec<ErrorRule>,
        code_of: CodeOf,
    ) -> Sender {
        Sender {
            http,
            global_policy,
            clock,
            rules,
            code_of,
        }
    }

    /// A POST of `body` to `url`; `headers` carry the credentials and fixed headers.
    pub fn post(
        &self,
        d: &DeploymentView<'_>,
        route: PodRoute<'_>,
        url: &Url,
        mut headers: HeaderMap,
        body: Bytes,
        streaming: bool,
    ) -> Result<Outbound, UpstreamError> {
        headers.insert(CONTENT_TYPE, HeaderValue::from_static(JSON));
        let accept = if streaming { EVENT_STREAM } else { JSON };
        headers.insert(ACCEPT, HeaderValue::from_static(accept));
        self.request(d, route, Method::POST, url, headers, body)
    }

    /// A request of any method; `headers` carry every header the vendor needs, content type and
    /// accept included.
    pub fn request(
        &self,
        d: &DeploymentView<'_>,
        route: PodRoute<'_>,
        method: Method,
        url: &Url,
        headers: HeaderMap,
        body: Bytes,
    ) -> Result<Outbound, UpstreamError> {
        let mut request = http::Request::builder()
            .method(method)
            .uri(url.as_str())
            .body(body)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        *request.headers_mut() = headers;
        self.wrap(d, route, request)
    }

    /// A request the adapter built and signed itself, bound to its `Transport`.
    pub fn wrap(
        &self,
        d: &DeploymentView<'_>,
        route: PodRoute<'_>,
        request: http::Request<Bytes>,
    ) -> Result<Outbound, UpstreamError> {
        let transport = Transport::new(self.http.clone(), self.global_policy.clone(), d, route)?;
        Ok(Outbound { transport, request })
    }

    /// The response when its status is 2xx, else its classified failure.
    async fn success(&self, response: OutboundResponse) -> Result<OutboundResponse, UpstreamError> {
        if response.status.is_success() {
            return Ok(response);
        }
        let status = response.status.as_u16();
        let headers = response.headers.clone();
        let body = response
            .bytes_limited(MAX_ERROR_BYTES)
            .await
            .unwrap_or_default();
        let class = classify(status, &body, &self.rules);
        tracing::debug!(status, class = class.name(), "provider_upstream_error");
        Err(UpstreamError {
            class,
            status: Some(status),
            provider_code: (self.code_of)(status, &headers, &body),
            retry_after: retry_after(&headers, &[DEFAULT_RETRY_AFTER], self.clock.now()),
            sent: true,
        })
    }

    /// One non-streaming exchange within `total_non_stream`: the body of a 2xx response.
    pub async fn exchange(
        &self,
        out: Outbound,
        timeouts: &Timeouts,
        budget: Instant,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        self.exchange_with_headers(out, timeouts, budget, max_bytes)
            .await
            .map(|(_, body)| body)
    }

    /// Like `exchange`, with the response headers.
    pub async fn exchange_with_headers(
        &self,
        out: Outbound,
        timeouts: &Timeouts,
        budget: Instant,
        max_bytes: usize,
    ) -> Result<(HeaderMap, Bytes), UpstreamError> {
        let deadline = attempt_deadline(Instant::now(), timeouts.total_non_stream, budget);
        let attempt = async {
            let sent = out.transport.send(out.request, timeouts).await?;
            let response = self.success(sent.response).await?;
            let headers = response.headers.clone();
            let body = response
                .bytes_limited(max_bytes)
                .await
                .map_err(|err| after_send(&err))?;
            Ok((headers, body))
        };
        complete_by(attempt, deadline).await
    }

    /// The 2xx response of a streaming request, received within `ttft`, and the instant by which
    /// its first content must arrive.
    pub async fn open(
        &self,
        out: Outbound,
        timeouts: &Timeouts,
        budget: Instant,
    ) -> Result<(OutboundResponse, Instant), UpstreamError> {
        let first_by = attempt_deadline(Instant::now(), timeouts.ttft, budget);
        let opened = async {
            let sent = out.transport.send(out.request, timeouts).await?;
            self.success(sent.response).await
        };
        let response = complete_by(opened, first_by).await?;
        Ok((response, first_by))
    }
}
