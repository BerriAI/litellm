//! Ownership layer in front of rmcp's `StreamableHttpService` (design §8.10.5, D13): owner and
//! tombstone check, TTL refresh, per-owner cap, client-supplied session id on `initialize`,
//! forwarding of client responses and every `Last-Event-ID` resume, so rmcp never answers a
//! failed replay with an empty 200.

use std::convert::Infallible;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use http::{HeaderValue, Method, Request, Response, StatusCode, header};
use http_body::Body;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use litellm_domain::mcp::session::{OwnerFp, RouteScope, SessionId, SessionMeta};
use litellm_ports::mcp::{CapOutcome, McpEventBus, McpSessionStore};
use serde_json::Value;
use sse_stream::{KeepAlive, Sse, SseBody};
use tower::{Layer, Service, ServiceExt};

use crate::manager::{GatewaySessionManager, ManagerError, ResponseRoute, short};

const HEADER_SESSION_ID: &str = "mcp-session-id";
const HEADER_LAST_EVENT_ID: &str = "last-event-id";
const EVENT_STREAM: &str = "text/event-stream";
const PRIMING_EVENT_ID: &str = "0";

pub type ResponseBody = BoxBody<Bytes, Infallible>;
type Refusal = Box<Response<ResponseBody>>;

/// Who is calling, placed in the request extensions by the authentication middleware.
#[derive(Clone)]
pub struct SessionOrigin {
    pub owner_fp: OwnerFp,
    pub principal_ref: String,
    pub config_generation: u64,
    pub scope: RouteScope,
    pub meta: SessionMeta,
}

impl fmt::Debug for SessionOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionOrigin")
            .field("scope", &self.scope)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
pub struct OwnershipConfig {
    pub max_body_bytes: usize,
    pub sse_keep_alive: Option<Duration>,
}

pub struct OwnershipLayer<S, B> {
    manager: Arc<GatewaySessionManager<S, B>>,
    config: OwnershipConfig,
}

impl<S, B> OwnershipLayer<S, B> {
    pub fn new(
        manager: Arc<GatewaySessionManager<S, B>>,
        config: OwnershipConfig,
    ) -> OwnershipLayer<S, B> {
        OwnershipLayer { manager, config }
    }
}

impl<Inner, S, B> Layer<Inner> for OwnershipLayer<S, B> {
    type Service = OwnershipService<Inner, S, B>;

    fn layer(&self, inner: Inner) -> Self::Service {
        OwnershipService {
            inner,
            manager: self.manager.clone(),
            config: self.config.clone(),
        }
    }
}

pub struct OwnershipService<Inner, S, B> {
    inner: Inner,
    manager: Arc<GatewaySessionManager<S, B>>,
    config: OwnershipConfig,
}

impl<Inner: Clone, S, B> Clone for OwnershipService<Inner, S, B> {
    fn clone(&self) -> Self {
        OwnershipService {
            inner: self.inner.clone(),
            manager: self.manager.clone(),
            config: self.config.clone(),
        }
    }
}

type BoxedResponse =
    Pin<Box<dyn Future<Output = Result<Response<ResponseBody>, Infallible>> + Send>>;

impl<Inner, S, B, ReqBody> Service<Request<ReqBody>> for OwnershipService<Inner, S, B>
where
    Inner: Service<Request<Full<Bytes>>, Response = Response<ResponseBody>, Error = Infallible>
        + Clone
        + Send
        + 'static,
    Inner::Future: Send,
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
    ReqBody: Body<Data = Bytes> + Send + 'static,
    ReqBody::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    type Response = Response<ResponseBody>;
    type Error = Infallible;
    type Future = BoxedResponse;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: Request<ReqBody>) -> Self::Future {
        let inner = self.inner.clone();
        let manager = self.manager.clone();
        let config = self.config.clone();
        Box::pin(async move { Ok(handle(&manager, &config, inner, request).await) })
    }
}

fn reply(status: StatusCode, code: &'static str) -> Response<ResponseBody> {
    let body = format!("{{\"error\":\"{code}\"}}");
    let mut response = Response::new(Full::new(Bytes::from(body)).boxed());
    *response.status_mut() = status;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

fn foreign_session() -> Response<ResponseBody> {
    reply(StatusCode::NOT_FOUND, "foreign_session")
}

fn store_unavailable() -> Response<ResponseBody> {
    let mut response = reply(StatusCode::SERVICE_UNAVAILABLE, "session_store_unavailable");
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    response
}

fn accepted() -> Response<ResponseBody> {
    let mut response = Response::new(http_body_util::Empty::new().boxed());
    *response.status_mut() = StatusCode::ACCEPTED;
    response
}

enum Kind {
    Initialize,
    Session(SessionId),
    Sessionless,
}

enum BodyShape {
    Initialize,
    BatchWithInitialize,
    Other,
}

fn is_initialize_call(value: &Value) -> bool {
    value.get("method").and_then(Value::as_str) == Some("initialize")
}

fn body_shape(body: &[u8]) -> BodyShape {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Array(items)) if items.iter().any(is_initialize_call) => {
            BodyShape::BatchWithInitialize
        }
        Ok(value) if is_initialize_call(&value) => BodyShape::Initialize,
        _ => BodyShape::Other,
    }
}

fn client_response(body: &[u8]) -> Option<(String, Value)> {
    let value: Value = serde_json::from_slice(body).ok()?;
    let object = value.as_object()?;
    if object.contains_key("method")
        || !(object.contains_key("result") || object.contains_key("error"))
    {
        return None;
    }
    let rpc_id = match object.get("id")? {
        Value::String(id) => id.clone(),
        Value::Number(id) => id.to_string(),
        _ => return None,
    };
    Some((rpc_id, value))
}

fn header_text<'a>(parts: &'a http::request::Parts, name: &str) -> Option<&'a str> {
    parts
        .headers
        .get(name)
        .and_then(|value| value.to_str().ok())
}

fn classify(parts: &http::request::Parts, body: &[u8]) -> Result<Kind, Refusal> {
    if parts.method == Method::POST {
        match body_shape(body) {
            BodyShape::Initialize => return Ok(Kind::Initialize),
            BodyShape::BatchWithInitialize => {
                return Err(reply(StatusCode::BAD_REQUEST, "batch_initialize_not_allowed").into());
            }
            BodyShape::Other => {}
        }
    }
    match parts.headers.get(HEADER_SESSION_ID) {
        None => Ok(Kind::Sessionless),
        Some(raw) => raw
            .to_str()
            .ok()
            .and_then(SessionId::new)
            .map(Kind::Session)
            .ok_or_else(|| Refusal::from(foreign_session())),
    }
}

async fn read_body<ReqBody>(body: ReqBody, limit: usize) -> Result<Bytes, Refusal>
where
    ReqBody: Body<Data = Bytes>,
    ReqBody::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    match Limited::new(body, limit).collect().await {
        Ok(collected) => Ok(collected.to_bytes()),
        Err(error) if error.downcast_ref::<LengthLimitError>().is_some() => {
            Err(reply(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large").into())
        }
        Err(_) => Err(reply(StatusCode::BAD_REQUEST, "unreadable_body").into()),
    }
}

async fn authorize<S: McpSessionStore, B>(
    manager: &GatewaySessionManager<S, B>,
    sid: &SessionId,
    origin: &SessionOrigin,
) -> Result<(), Refusal> {
    let sessions = manager.sessions();
    let record = sessions
        .load(sid)
        .await
        .map_err(|_| Refusal::from(store_unavailable()))?
        .ok_or_else(|| Refusal::from(foreign_session()))?;
    if record.owner_fp != origin.owner_fp {
        return Err(foreign_session().into());
    }
    let alive = sessions
        .touch(sid, manager.config().idle_timeout)
        .await
        .map_err(|_| Refusal::from(store_unavailable()))?;
    alive
        .then_some(())
        .ok_or_else(|| Refusal::from(foreign_session()))
}

async fn admit_initialize<S, B>(
    manager: &GatewaySessionManager<S, B>,
    origin: &SessionOrigin,
) -> Result<(), Refusal>
where
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
{
    match manager
        .sessions()
        .enforce_cap(&origin.owner_fp, manager.config().caps)
        .await
    {
        Ok(CapOutcome::WithinCap) => Ok(()),
        Ok(CapOutcome::Evicted(evicted)) => {
            for sid in &evicted {
                manager.close_local(sid).await;
            }
            Ok(())
        }
        Ok(CapOutcome::RejectTooMany) => {
            Err(reply(StatusCode::TOO_MANY_REQUESTS, "too_many_sessions").into())
        }
        Err(error) => {
            tracing::error!(%error, "session cap check failed, initialize refused");
            Err(store_unavailable().into())
        }
    }
}

fn sse_response(
    stream: rmcp::transport::streamable_http_server::session::store::EventStream,
    keep_alive: Option<Duration>,
) -> Response<ResponseBody> {
    let events = stream.map(|message| {
        let mut sse = match message.message.as_deref() {
            Some(rpc) => Sse::default().data(serde_json::to_string(rpc).unwrap_or_default()),
            None => Sse::default().data(""),
        };
        sse.id = message.event_id;
        sse.retry = message
            .retry
            .map(|retry| u64::try_from(retry.as_millis()).unwrap_or(u64::MAX));
        Result::<Sse, Infallible>::Ok(sse)
    });
    let body = SseBody::new(events);
    let body = match keep_alive {
        Some(interval) => body
            .with_keep_alive::<TokioTimer>(KeepAlive::new().interval(interval))
            .boxed(),
        None => body.boxed(),
    };
    let mut response = Response::new(body);
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(EVENT_STREAM));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    response
}

struct TokioTimer(Pin<Box<tokio::time::Sleep>>);

impl Future for TokioTimer {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        self.0.as_mut().poll(cx)
    }
}

impl sse_stream::Timer for TokioTimer {
    fn from_duration(duration: Duration) -> Self {
        TokioTimer(Box::pin(tokio::time::sleep(duration)))
    }

    fn reset(mut self: Pin<&mut Self>, instant: std::time::Instant) {
        self.0
            .as_mut()
            .reset(tokio::time::Instant::from_std(instant));
    }
}

async fn serve_resume<S, B>(
    manager: &GatewaySessionManager<S, B>,
    config: &OwnershipConfig,
    parts: &http::request::Parts,
    sid: &SessionId,
    last_event_id: &str,
) -> Response<ResponseBody>
where
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
{
    let accepts_stream =
        header_text(parts, "accept").is_some_and(|accept| accept.contains(EVENT_STREAM));
    if !accepts_stream {
        return reply(StatusCode::NOT_ACCEPTABLE, "not_acceptable");
    }
    match manager.resume_stream(sid, last_event_id).await {
        Ok(stream) => sse_response(stream, config.sse_keep_alive),
        Err(ManagerError::ForeignEvent | ManagerError::Gone) => foreign_session(),
        Err(error) => {
            tracing::warn!(%error, sid = %short(sid), "resume refused, event store unavailable");
            store_unavailable()
        }
    }
}

async fn route_response<S, B>(
    manager: &GatewaySessionManager<S, B>,
    sid: &SessionId,
    rpc_id: &str,
    body: Value,
) -> Option<Response<ResponseBody>>
where
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
{
    match manager.route_client_response(sid, rpc_id, body).await {
        Ok(ResponseRoute::Local) => None,
        Ok(ResponseRoute::Forwarded) => Some(accepted()),
        Ok(ResponseRoute::Gone) => Some(reply(StatusCode::NOT_FOUND, "pending_request_gone")),
        Err(error) => {
            tracing::warn!(%error, sid = %short(sid), "client response was not routed");
            Some(store_unavailable())
        }
    }
}

async fn handle<Inner, S, B, ReqBody>(
    manager: &GatewaySessionManager<S, B>,
    config: &OwnershipConfig,
    inner: Inner,
    request: Request<ReqBody>,
) -> Response<ResponseBody>
where
    Inner: Service<Request<Full<Bytes>>, Response = Response<ResponseBody>, Error = Infallible>,
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
    ReqBody: Body<Data = Bytes> + Send + 'static,
    ReqBody::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let (mut parts, body) = request.into_parts();
    let Some(origin) = parts.extensions.get::<SessionOrigin>().cloned() else {
        tracing::error!("mcp request reached the ownership layer without a session origin");
        return reply(StatusCode::INTERNAL_SERVER_ERROR, "missing_identity");
    };
    let bytes = if parts.method == Method::POST {
        match read_body(body, config.max_body_bytes).await {
            Ok(bytes) => bytes,
            Err(response) => return *response,
        }
    } else {
        Bytes::new()
    };
    let kind = match classify(&parts, &bytes) {
        Ok(kind) => kind,
        Err(response) => return *response,
    };
    let last_event_id = (parts.method == Method::GET)
        .then(|| header_text(&parts, HEADER_LAST_EVENT_ID).map(str::to_owned))
        .flatten();
    match &kind {
        Kind::Initialize => {
            parts.headers.remove(HEADER_SESSION_ID);
            if let Err(response) = admit_initialize(manager, &origin).await {
                return *response;
            }
        }
        Kind::Session(sid) => {
            if let Err(response) = authorize(manager, sid, &origin).await {
                return *response;
            }
            if let Some(last_event_id) = last_event_id.as_deref()
                && last_event_id != PRIMING_EVENT_ID
            {
                return serve_resume(manager, config, &parts, sid, last_event_id).await;
            }
            if last_event_id.is_some() {
                parts.headers.remove(HEADER_LAST_EVENT_ID);
            }
            if let Some((rpc_id, value)) = client_response(&bytes)
                && let Some(response) = route_response(manager, sid, &rpc_id, value).await
            {
                return response;
            }
        }
        Kind::Sessionless if last_event_id.is_some() => return foreign_session(),
        Kind::Sessionless => {}
    }
    let mut inner = inner;
    match inner.ready().await {
        Ok(ready) => match ready
            .call(Request::from_parts(parts, Full::new(bytes)))
            .await
        {
            Ok(response) => response,
            Err(never) => match never {},
        },
        Err(never) => match never {},
    }
}
