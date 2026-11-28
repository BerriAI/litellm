use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwapOption;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use litellm_infra_http::{
    ClientTimeouts, Egress, HttpClients, HttpError, OutboundResponse, PoolKey, TlsProfile,
    UrlPolicy,
};
use litellm_ports::mcp::{OutboundHeaders, RequestSigner};
use rmcp::model::{ClientJsonRpcMessage, ServerJsonRpcMessage};
use rmcp::transport::streamable_http_client::{
    AuthRequiredError, HttpStatusError, InsufficientScopeError, StreamableHttpClient,
    StreamableHttpError, StreamableHttpPostResponse,
};
use sse_stream::Sse;
use url::Url;

use crate::failure::{FailureClass, FailureSlot};
use crate::sse_limit::{bounded_events, is_event_too_large};

const PURPOSE: &str = "mcp_upstream";
const SESSION_HEADER: &str = "mcp-session-id";
const EVENT_STREAM: &str = "text/event-stream";
const JSON: &str = "application/json";
const ACCEPT_BOTH: &str = "application/json, text/event-stream";
const RESERVED: [&str; 8] = [
    SESSION_HEADER,
    "accept",
    "content-type",
    "content-length",
    "host",
    "last-event-id",
    "transfer-encoding",
    "connection",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendLimits {
    pub max_response_bytes: usize,
    pub max_sse_event_bytes: usize,
    pub request_timeout: Duration,
    pub connect_timeout: Duration,
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum BackendError {
    #[error("{0}")]
    Http(#[from] HttpError),
    #[error("credential header name or value is not usable")]
    InvalidHeader,
}

/// What a backend sends with every request: the pool key of the credential, its headers and the
/// request signer.
pub struct BackendCredential<'a> {
    pub pool_key: Option<String>,
    pub headers: &'a OutboundHeaders,
    pub signer: Option<Arc<dyn RequestSigner>>,
}

/// The rmcp streamable HTTP client over the single outbound client. Every request passes
/// `UrlPolicy`, goes to the origin it was built for when it carries credentials, and never
/// follows a redirect.
#[derive(Clone)]
pub struct GatewayHttpBackend {
    clients: HttpClients,
    policy: UrlPolicy,
    egress: Egress,
    origin: String,
    credential: Option<String>,
    headers: Arc<Vec<(HeaderName, HeaderValue)>>,
    signer: Option<Arc<dyn RequestSigner>>,
    limits: BackendLimits,
    session_id: Arc<ArcSwapOption<String>>,
    failure: FailureSlot,
}

impl fmt::Debug for GatewayHttpBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GatewayHttpBackend")
            .field("credentialed", &self.credential.is_some())
            .field("headers", &self.headers.len())
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl GatewayHttpBackend {
    pub fn new(
        clients: HttpClients,
        configured: &Url,
        policy: UrlPolicy,
        egress: Egress,
        credential: BackendCredential<'_>,
        limits: BackendLimits,
    ) -> Result<GatewayHttpBackend, BackendError> {
        let BackendCredential {
            pool_key,
            headers,
            signer,
        } = credential;
        let headers = headers
            .iter()
            .map(|(name, value)| {
                let name = HeaderName::from_bytes(name.as_bytes())
                    .map_err(|_| BackendError::InvalidHeader)?;
                if RESERVED.contains(&name.as_str()) {
                    return Err(BackendError::InvalidHeader);
                }
                let mut value = HeaderValue::from_str(value.expose())
                    .map_err(|_| BackendError::InvalidHeader)?;
                value.set_sensitive(true);
                Ok((name, value))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let origin = PoolKey::origin_of(configured).ok_or(BackendError::InvalidHeader)?;
        Ok(GatewayHttpBackend {
            clients,
            origin,
            policy,
            egress,
            credential: pool_key,
            headers: Arc::new(headers),
            signer,
            limits,
            session_id: Arc::new(ArcSwapOption::empty()),
            failure: FailureSlot::default(),
        })
    }

    pub fn session_id(&self) -> Option<String> {
        self.session_id.load_full().map(|id| (*id).clone())
    }

    pub(crate) fn failure_slot(&self) -> FailureSlot {
        self.failure.clone()
    }

    fn fail<T>(
        &self,
        class: FailureClass,
        err: StreamableHttpError<BackendError>,
    ) -> Result<T, StreamableHttpError<BackendError>> {
        self.failure.record(class);
        Err(err)
    }

    fn http_fail<T>(&self, err: HttpError) -> Result<T, StreamableHttpError<BackendError>> {
        self.failure.record(FailureClass::of_http(&err));
        Err(StreamableHttpError::Client(BackendError::Http(err)))
    }

    pub(crate) fn request(
        &self,
        method: Method,
        uri: &str,
        session: Option<&str>,
        custom: &HashMap<HeaderName, HeaderValue>,
        accept: &'static str,
        body: Bytes,
    ) -> Result<http::Request<Bytes>, HttpError> {
        let mut builder = http::Request::builder()
            .method(method)
            .uri(uri)
            .header(header::ACCEPT, accept);
        if !body.is_empty() {
            builder = builder.header(header::CONTENT_TYPE, JSON);
        }
        if let Some(session) = session {
            builder = builder.header(SESSION_HEADER, session);
        }
        for (name, value) in self.headers.iter() {
            builder = builder.header(name, value);
        }
        for (name, value) in custom {
            if RESERVED.contains(&name.as_str()) {
                continue;
            }
            builder = builder.header(name, value);
        }
        builder
            .body(body)
            .map_err(|_| HttpError::Request("invalid upstream request".to_owned()))
    }

    pub(crate) async fn send(
        &self,
        mut req: http::Request<Bytes>,
    ) -> Result<OutboundResponse, HttpError> {
        let url = Url::parse(&req.uri().to_string())
            .map_err(|_| HttpError::Request("upstream url is not absolute".to_owned()))?;
        let origin = PoolKey::origin_of(&url)
            .ok_or_else(|| HttpError::Request("upstream url has no origin".to_owned()))?;
        if origin != self.origin {
            return Err(HttpError::OriginMismatch {
                expected: self.origin.clone(),
                actual: origin,
            });
        }
        let key = PoolKey {
            purpose: PURPOSE.to_owned(),
            origin: origin.clone(),
            tls: TlsProfile::Default,
            credential: self.credential.clone(),
        };
        let client = self.clients.client_with(
            key,
            self.policy.clone(),
            ClientTimeouts {
                connect: self.limits.connect_timeout,
                total: None,
            },
            self.egress,
        )?;
        tokio::time::timeout(self.limits.request_timeout, async {
            if let Some(signer) = &self.signer {
                signer
                    .sign(&mut req)
                    .await
                    .map_err(|_| HttpError::Request("request signing failed".to_owned()))?;
            }
            client.send(req).await
        })
        .await
        .map_err(|_| HttpError::Timeout)?
    }

    async fn read_body(&self, response: OutboundResponse) -> Result<Bytes, HttpError> {
        tokio::time::timeout(
            self.limits.request_timeout,
            response.bytes_limited(self.limits.max_response_bytes),
        )
        .await
        .map_err(|_| HttpError::Timeout)?
    }

    pub(crate) fn challenge(
        &self,
        status: StatusCode,
        headers: &HeaderMap,
    ) -> Option<StreamableHttpError<BackendError>> {
        let value = || {
            headers
                .get(header::WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .to_owned()
        };
        match status {
            StatusCode::UNAUTHORIZED => {
                self.failure.record(FailureClass::AuthRequired);
                Some(StreamableHttpError::AuthRequired(AuthRequiredError::new(
                    value(),
                )))
            }
            StatusCode::FORBIDDEN => {
                let header = value();
                let scope = scope_of(&header);
                self.failure
                    .record(FailureClass::InsufficientScope(scope.clone()));
                Some(StreamableHttpError::InsufficientScope(
                    InsufficientScopeError::new(header, scope),
                ))
            }
            _ => None,
        }
    }

    pub(crate) fn status_error(status: StatusCode, headers: &HeaderMap) -> Option<HttpStatusError> {
        if status != StatusCode::TOO_MANY_REQUESTS && !status.is_server_error() {
            return None;
        }
        let retry_after = headers
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        Some(HttpStatusError::new(status.as_u16(), retry_after))
    }

    fn remember_session(&self, headers: &HeaderMap) -> Option<String> {
        let id = headers
            .get(SESSION_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)?;
        self.session_id.store(Some(Arc::new(id.clone())));
        Some(id)
    }

    pub(crate) fn event_stream(
        &self,
        response: OutboundResponse,
        max_event: usize,
    ) -> BoxStream<'static, Result<Sse, rmcp::transport::streamable_http_client::SseError>> {
        let failure = self.failure.clone();
        bounded_events(response.into_stream(), max_event)
            .inspect(move |item| {
                if let Err(err) = item {
                    failure.record(if is_event_too_large(err) {
                        FailureClass::TooLarge
                    } else {
                        FailureClass::Unavailable
                    });
                }
            })
            .boxed()
    }
}

fn scope_of(header: &str) -> Option<String> {
    let lower = header.to_ascii_lowercase();
    let start = lower.find("scope=")? + "scope=".len();
    let rest = header.get(start..)?;
    let value = match rest.strip_prefix('"') {
        Some(quoted) => quoted.split('"').next()?,
        None => rest
            .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .next()?,
    };
    (!value.is_empty()).then(|| value.to_owned())
}

fn is_notification_like(message: &ClientJsonRpcMessage) -> bool {
    matches!(
        message,
        ClientJsonRpcMessage::Notification(_)
            | ClientJsonRpcMessage::Response(_)
            | ClientJsonRpcMessage::Error(_)
    )
}

impl StreamableHttpClient for GatewayHttpBackend {
    type Error = BackendError;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        self.post_message_with_max_sse_event_size(
            uri,
            message,
            session_id,
            auth_header,
            custom_headers,
            self.limits.max_sse_event_bytes,
        )
        .await
    }

    async fn post_message_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        _auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        let body = Bytes::from(serde_json::to_vec(&message)?);
        let req = match self.request(
            Method::POST,
            &uri,
            session_id.as_deref(),
            &custom_headers,
            ACCEPT_BOTH,
            body,
        ) {
            Ok(req) => req,
            Err(err) => return self.http_fail(err),
        };
        let response = match self.send(req).await {
            Ok(response) => response,
            Err(err) => return self.http_fail(err),
        };
        let status = response.status;
        if let Some(err) = self.challenge(status, &response.headers) {
            return Err(err);
        }
        if matches!(status, StatusCode::ACCEPTED | StatusCode::NO_CONTENT) {
            self.remember_session(&response.headers);
            return Ok(StreamableHttpPostResponse::Accepted);
        }
        if status == StatusCode::NOT_FOUND && session_id.is_some() {
            return self.fail(
                FailureClass::SessionExpired,
                StreamableHttpError::SessionExpired,
            );
        }
        if let Some(err) = Self::status_error(status, &response.headers) {
            self.failure.record(FailureClass::Unavailable);
            return Err(err.into());
        }
        if status.is_redirection() {
            return self.fail(
                FailureClass::Protocol,
                StreamableHttpError::UnexpectedServerResponse(Cow::Borrowed(
                    "upstream answered with a redirect",
                )),
            );
        }
        if !status.is_success() {
            return self.fail(
                FailureClass::Protocol,
                StreamableHttpError::UnexpectedServerResponse(Cow::Owned(format!("HTTP {status}"))),
            );
        }
        let response_session = self.remember_session(&response.headers);
        let content_type = response
            .headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        match content_type.as_deref() {
            Some(ct) if ct.starts_with(EVENT_STREAM) => Ok(StreamableHttpPostResponse::Sse(
                self.event_stream(response, max_sse_event_size),
                response_session,
            )),
            Some(ct) if ct.starts_with(JSON) => {
                let bytes = match self.read_body(response).await {
                    Ok(bytes) => bytes,
                    Err(err) => return self.http_fail(err),
                };
                if bytes.is_empty() && is_notification_like(&message) {
                    return Ok(StreamableHttpPostResponse::Accepted);
                }
                match serde_json::from_slice::<ServerJsonRpcMessage>(&bytes) {
                    Ok(parsed) => Ok(StreamableHttpPostResponse::Json(parsed, response_session)),
                    Err(_) if is_notification_like(&message) => {
                        Ok(StreamableHttpPostResponse::Accepted)
                    }
                    Err(_) => self.fail(
                        FailureClass::Protocol,
                        StreamableHttpError::UnexpectedServerResponse(Cow::Borrowed(
                            "response is not a json-rpc message",
                        )),
                    ),
                }
            }
            other => self.fail(
                FailureClass::Protocol,
                StreamableHttpError::UnexpectedContentType(other.map(str::to_owned)),
            ),
        }
    }

    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        _auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), StreamableHttpError<Self::Error>> {
        let req = match self.request(
            Method::DELETE,
            &uri,
            Some(&session_id),
            &custom_headers,
            JSON,
            Bytes::new(),
        ) {
            Ok(req) => req,
            Err(err) => return self.http_fail(err),
        };
        let response = match self.send(req).await {
            Ok(response) => response,
            Err(err) => return self.http_fail(err),
        };
        if response.status == StatusCode::METHOD_NOT_ALLOWED || response.status.is_success() {
            return Ok(());
        }
        self.fail(
            FailureClass::Unavailable,
            StreamableHttpError::HttpStatus(HttpStatusError::new(response.status.as_u16(), None)),
        )
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<
        BoxStream<'static, Result<Sse, rmcp::transport::streamable_http_client::SseError>>,
        StreamableHttpError<Self::Error>,
    > {
        self.get_stream_with_max_sse_event_size(
            uri,
            session_id,
            last_event_id,
            auth_header,
            custom_headers,
            self.limits.max_sse_event_bytes,
        )
        .await
    }

    async fn get_stream_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        _auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> Result<
        BoxStream<'static, Result<Sse, rmcp::transport::streamable_http_client::SseError>>,
        StreamableHttpError<Self::Error>,
    > {
        let mut req = match self.request(
            Method::GET,
            &uri,
            session_id.as_deref(),
            &custom_headers,
            ACCEPT_BOTH,
            Bytes::new(),
        ) {
            Ok(req) => req,
            Err(err) => return self.http_fail(err),
        };
        if let Some(last) = last_event_id
            && let Ok(value) = HeaderValue::from_str(&last)
        {
            req.headers_mut().insert("last-event-id", value);
        }
        let response = match self.send(req).await {
            Ok(response) => response,
            Err(err) => return self.http_fail(err),
        };
        let status = response.status;
        if status == StatusCode::METHOD_NOT_ALLOWED {
            return Err(StreamableHttpError::ServerDoesNotSupportSse);
        }
        if let Some(err) = self.challenge(status, &response.headers) {
            return Err(err);
        }
        if let Some(err) = Self::status_error(status, &response.headers) {
            self.failure.record(FailureClass::Unavailable);
            return Err(err.into());
        }
        if !status.is_success() {
            return self.fail(
                FailureClass::Protocol,
                StreamableHttpError::UnexpectedServerResponse(Cow::Owned(format!("HTTP {status}"))),
            );
        }
        let content_type = response
            .headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        match content_type.as_deref() {
            Some(ct) if ct.starts_with(EVENT_STREAM) || ct.starts_with(JSON) => {
                Ok(self.event_stream(response, max_sse_event_size))
            }
            other => self.fail(
                FailureClass::Protocol,
                StreamableHttpError::UnexpectedContentType(other.map(str::to_owned)),
            ),
        }
    }
}
