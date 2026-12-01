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
use http::HeaderMap;
use http_body::{Frame, SizeHint};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::request_log::{RequestLogContext, ResponseEnd};
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_domain::money::Money;
use litellm_domain::request_log::{RouteFamily, Surface};
use rust_decimal::Decimal;

use crate::client_ip::request_context;
use crate::error::status_and_code;
use crate::inference::Http;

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
fn classify(path: &str) -> (Surface, &'static str) {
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
    } else if p.starts_with("/v1beta/models") {
        "gemini"
    } else if p.contains("/realtime") {
        "realtime"
    } else if p.contains("/models") {
        "models"
    } else {
        "other"
    };
    let surface = if p.contains("/realtime") {
        Surface::Realtime
    } else if p.starts_with("/a2a") {
        Surface::A2a
    } else {
        Surface::Inference
    };
    (surface, family)
}

fn client_ip<A: ApiAuthentication + 'static>(
    http: &Http<A>,
    req: &Request,
) -> Option<IpAddr> {
    let peer = req.extensions().get::<ConnectInfo<SocketAddr>>()?.0;
    let (parts, _) = http::Request::new(()).into_parts();
    let mut parts = parts;
    parts.headers = req.headers().clone();
    parts.method = req.method().clone();
    Some(
        request_context(
            &parts,
            peer,
            &http.edge.trusted_proxies,
            req.uri().path(),
            &[],
            &[],
        )
        .client_ip,
    )
}

/// The middleware: opens the context, runs the request, and wraps the response body so the
/// record is made when the body ends or is dropped.
pub(crate) async fn log<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    mut req: Request,
    next: Next,
) -> Response {
    let Some(hook) = http.edge.request_log.clone() else {
        return next.run(req).await;
    };
    let Some(ip) = client_ip(&http, &req) else {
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
    facts_of(&ctx, &parts.headers, parts.extensions.get::<LoggedError>());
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

/// What the response itself says: the deployment and fallback and (for a call that was not
/// streamed) the cost from the gateway headers, and the error a refusal carried.
fn facts_of(ctx: &RequestLogContext, headers: &HeaderMap, error: Option<&LoggedError>) {
    let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
    let deployment = text("x-litellm-deployment").and_then(|v| v.parse::<ulid::Ulid>().ok());
    let cost = text("x-litellm-response-cost")
        .and_then(|v| v.parse::<Decimal>().ok())
        .map(Money::new);
    ctx.note_response(
        deployment.map(DeploymentId::new),
        text("x-litellm-fallback") == Some("true"),
        cost,
    );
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
                    ctx.finish(end);
                });
            }
            Err(_) => {
                ctx.finish(end);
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
