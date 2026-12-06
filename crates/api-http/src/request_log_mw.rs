//! The edge of the request log (design §8.26.3): a context for every request, the facts the edge
//! knows, and one record when the response has ended. The record is built after the last byte was
//! handed to the connection, so the client never waits for it; a client that goes away early ends
//! the record as cancelled.

use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Request, State};
use axum::middleware::Next;
use axum::response::Response;
use http_body::{Frame, SizeHint};
use litellm_app::error::AppError;
use litellm_app::request_log::{RequestLogContext, RequestLogHook, ResponseEnd, ResponseFacts};
use litellm_domain::ids::RequestId;
use litellm_domain::request_log::{RouteFamily, Surface};

use crate::client_ip::{TrustedProxies, request_context};
use crate::error::status_and_code;

const X_REQUEST_ID: &str = "x-request-id";

/// What a refusal says, attached to the response it produced so the log can name it.
#[derive(Debug, Clone)]
pub(crate) struct LoggedError {
    code: &'static str,
    message: String,
}

impl LoggedError {
    pub(crate) fn of(error: &AppError) -> LoggedError {
        LoggedError {
            code: status_and_code(error).1,
            message: error.to_string(),
        }
    }
}

/// The protocol or endpoint family of a path, and the surface it belongs to.
pub(crate) fn classify(path: &str) -> (Surface, &'static str) {
    let p = path.trim_end_matches('/');
    let family = if p.ends_with("/chat/completions") {
        "chat"
    } else if p.ends_with("/messages/count_tokens") || p.ends_with("/input_tokens") {
        "count_tokens"
    } else if p.ends_with("/messages") {
        "messages"
    } else if p.contains("/responses") {
        "responses"
    } else if p.ends_with("/embeddings") {
        "embeddings"
    } else if p.ends_with("/completions") {
        "completions"
    } else if p.starts_with("/v1beta/models") || p.starts_with("/models/") {
        "gemini"
    } else if p.contains("/realtime") {
        "realtime"
    } else if p.contains("/models") {
        "models"
    } else {
        "other"
    };
    let a2a = p.starts_with("/a2a") || p.starts_with("/v1/a2a");
    let mcp = p == "/mcp" || p.starts_with("/mcp/");
    let (surface, family) = if p.contains("/realtime") {
        (Surface::Realtime, family)
    } else if a2a {
        (Surface::A2a, "a2a")
    } else if mcp {
        (Surface::Mcp, "mcp")
    } else {
        (Surface::Inference, family)
    };
    (surface, family)
}

/// What the log layer needs of the edge: the hook and the proxies that vouch for a forwarded address.
#[derive(Clone)]
pub struct LogEdge {
    hook: Arc<RequestLogHook>,
    trusted_proxies: TrustedProxies,
}

impl LogEdge {
    pub fn new(hook: Arc<RequestLogHook>, trusted_proxies: TrustedProxies) -> LogEdge {
        LogEdge {
            hook,
            trusted_proxies,
        }
    }
}

fn client_ip(edge: &LogEdge, req: &Request) -> Option<IpAddr> {
    let peer = req.extensions().get::<ConnectInfo<SocketAddr>>()?.0;
    let (parts, _) = http::Request::new(()).into_parts();
    let mut parts = parts;
    parts.headers = req.headers().clone();
    parts.method = req.method().clone();
    Some(
        request_context(
            &parts,
            peer,
            &edge.trusted_proxies,
            req.uri().path(),
            &[],
            &[],
        )
        .client_ip,
    )
}

/// The middleware: opens the context, runs the request, and wraps the response body so the
/// record is made when the body ends or is dropped.
pub(crate) async fn log(State(edge): State<LogEdge>, mut req: Request, next: Next) -> Response {
    let hook = Arc::clone(&edge.hook);
    let Some(ip) = client_ip(&edge, &req) else {
        return next.run(req).await;
    };
    let (surface, family) = classify(req.uri().path());
    let family = RouteFamily::new(family).or_else(|| RouteFamily::new("other"));
    let Some(family) = family else {
        return next.run(req).await;
    };
    let user_agent = req
        .headers()
        .get(http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let ctx = hook.begin(ip, user_agent.as_deref(), surface, family);
    req.extensions_mut().insert(Arc::clone(&ctx));
    let response = next.run(req).await;
    let (mut parts, body) = response.into_parts();
    facts_of(
        &ctx,
        parts.extensions.remove::<ResponseFacts>(),
        parts.extensions.get::<LoggedError>(),
    );
    let request_id = parts
        .headers
        .get(X_REQUEST_ID)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<RequestId>().ok());
    let status = parts.status.as_u16();
    parts.extensions.remove::<LoggedError>();
    Response::from_parts(
        parts,
        Body::new(LogOnEnd {
            inner: body,
            ctx,
            request_id,
            status,
            started: std::time::Instant::now(),
            ttft_ms: None,
            done: false,
        }),
    )
}

/// What the gateway's own handler attached to the response, and the error a refusal carried.
/// Response headers are never a source: a passthrough upstream sets them.
fn facts_of(ctx: &RequestLogContext, facts: Option<ResponseFacts>, error: Option<&LoggedError>) {
    if let Some(facts) = facts {
        ctx.note_response(facts);
    }
    if let Some(error) = error {
        ctx.set_error(error.code, &error.message);
    }
}

/// The response body, which ends the log record when it ends.
struct LogOnEnd {
    inner: Body,
    ctx: Arc<RequestLogContext>,
    request_id: Option<RequestId>,
    status: u16,
    started: std::time::Instant,
    ttft_ms: Option<u32>,
    done: bool,
}

impl LogOnEnd {
    /// Makes the record once, off the response path.
    fn end(&mut self, cancelled_by_client: bool) {
        if self.done {
            return;
        }
        self.done = true;
        let end = ResponseEnd {
            request_id: self.request_id,
            http_status: self.status,
            ended_at: jiff::Timestamp::now(),
            cancelled_by_client,
            ttft_ms: self.ttft_ms,
        };
        let ctx = Arc::clone(&self.ctx);
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) => {
                runtime.spawn(async move {
                    ctx.end_response(end);
                });
            }
            Err(_) => {
                ctx.end_response(end);
            }
        }
    }
}

impl http_body::Body for LogOnEnd {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let polled = Pin::new(&mut self.inner).poll_frame(cx);
        match &polled {
            Poll::Ready(Some(Ok(frame))) => {
                if frame.is_data() && self.ttft_ms.is_none() {
                    self.ttft_ms = u32::try_from(self.started.elapsed().as_millis()).ok();
                }
                if http_body::Body::is_end_stream(&self.inner) {
                    self.end(false);
                }
            }
            Poll::Ready(None) => self.end(false),
            Poll::Ready(Some(Err(_))) => self.end(true),
            Poll::Pending => {}
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        http_body::Body::is_end_stream(&self.inner)
    }

    fn size_hint(&self) -> SizeHint {
        http_body::Body::size_hint(&self.inner)
    }
}

impl Drop for LogOnEnd {
    /// A body dropped before its end is a client that went away.
    fn drop(&mut self) {
        let complete = http_body::Body::is_end_stream(&self.inner);
        self.end(!complete);
    }
}

/// Puts the log layer around `router`; without an edge the router is left as it is.
pub(crate) fn attach(router: axum::Router, edge: Option<LogEdge>) -> axum::Router {
    match edge {
        Some(edge) => router.layer(axum::middleware::from_fn_with_state(edge, log)),
        None => router,
    }
}

/// Puts the log layer around the public routes of the platform plane that are served beside the
/// inference surface (design §8.26.1: every HTTP request that reaches the data plane is logged);
/// without a hook the router is left as it is.
pub fn log_platform_routes(
    router: axum::Router,
    hook: Option<Arc<RequestLogHook>>,
    trusted_proxies: TrustedProxies,
) -> axum::Router {
    attach(
        router.layer(axum::middleware::from_fn(stamp_request_id)),
        hook.map(|hook| LogEdge::new(hook, trusted_proxies)),
    )
}

/// Every answer names the request that produced it, as the inference routes do; the request log
/// reads the id from there, so an answer without one would leave no record.
pub(crate) async fn stamp_request_id(req: Request, next: Next) -> Response {
    let mut response = next.run(req).await;
    if !response.headers().contains_key(X_REQUEST_ID)
        && let Ok(value) =
            http::HeaderValue::from_str(&RequestId::from_ulid(ulid::Ulid::new()).to_string())
    {
        response.headers_mut().insert(X_REQUEST_ID, value);
    }
    response
}

/// The request's log context, when the request is logged.
pub(crate) fn context_of(extensions: &http::Extensions) -> Option<Arc<RequestLogContext>> {
    extensions.get::<Arc<RequestLogContext>>().cloned()
}

/// Names what served a request the log layer could only classify by path: the surface and family
/// are those of the endpoint that took the request.
pub(crate) fn claim(log: Option<&Arc<RequestLogContext>>, surface: Surface, family: &str) {
    if let (Some(log), Some(family)) = (log, RouteFamily::new(family)) {
        log.set_class(surface, family);
    }
}

/// How a WebSocket ended, as far as its record is concerned.
pub(crate) enum SocketClosing<'a> {
    ClientClosed,
    ClientFailed,
    FrameTooLarge,
    UpstreamEnded,
    LimitReached,
    FrameRejected,
    Shutdown,
    /// The task that ran the session did not report an end.
    SessionLost,
    Failed(&'a AppError),
}

/// Records how a socket ended: a socket is accepted with 101, so its record shows the status the
/// close maps to, and a client that closed first leaves a plain success.
pub(crate) fn note_socket_close(
    hold: &litellm_app::request_log::EndHold,
    closing: &SocketClosing<'_>,
) {
    match closing {
        SocketClosing::ClientClosed => {}
        SocketClosing::ClientFailed => hold.client_gone(),
        SocketClosing::FrameTooLarge => {
            hold.ended_with(413, "frame_too_large", "a frame was too large")
        }
        SocketClosing::UpstreamEnded => {
            hold.ended_with(502, "upstream_closed", "the upstream closed the session")
        }
        SocketClosing::LimitReached => {
            hold.ended_with(429, "session_limit_reached", "the session reached a limit")
        }
        SocketClosing::FrameRejected => {
            hold.ended_with(400, "frame_rejected", "a frame of the client was refused")
        }
        SocketClosing::Shutdown => {
            hold.ended_with(503, "shutting_down", "the gateway is shutting down")
        }
        SocketClosing::SessionLost => {
            hold.ended_with(500, "internal_error", "the session task failed");
        }
        SocketClosing::Failed(error) => {
            let (status, code) = status_and_code(error);
            hold.ended_with(status.as_u16(), code, &error.to_string());
        }
    }
}
