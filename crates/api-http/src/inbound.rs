//! Inbound protection (design §4.1): body limit, load shedding and per-plane CORS.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::Router;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use http::request::Parts;
use http::{HeaderValue, Method, StatusCode, header};
use http_body::{Frame, SizeHint};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tower::ServiceExt;
use tower_http::cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer};

use crate::ops::{LIVE_PATH, READY_PATH};

/// Which listener a router is mounted on; selects the CORS origin list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plane {
    DataPlane,
    Admin,
}

/// The requests whose body is bounded by the handler that reads it, so the inbound limit does not
/// apply: uploads (the multipart parser counts the bytes as they arrive and refuses past its
/// route's limit) and passthrough requests (the endpoint carries its own limit).
#[derive(Clone)]
pub struct BodyLimitExemption(Arc<dyn Fn(&Parts) -> bool + Send + Sync>);

impl BodyLimitExemption {
    /// Only multipart uploads are exempt.
    pub fn uploads() -> BodyLimitExemption {
        BodyLimitExemption::uploads_and(|_| false)
    }

    /// Multipart uploads and the requests `also` accepts.
    pub fn uploads_and(
        also: impl Fn(&Parts) -> bool + Send + Sync + 'static,
    ) -> BodyLimitExemption {
        BodyLimitExemption(Arc::new(move |parts| {
            is_multipart_upload(parts) || also(parts)
        }))
    }

    /// No request is exempt.
    pub fn none() -> BodyLimitExemption {
        BodyLimitExemption(Arc::new(|_| false))
    }

    fn applies(&self, parts: &Parts) -> bool {
        (self.0)(parts)
    }
}

impl std::fmt::Debug for BodyLimitExemption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BodyLimitExemption(..)")
    }
}

fn is_multipart_upload(parts: &Parts) -> bool {
    matches!(parts.method, Method::POST | Method::PUT)
        && parts
            .headers
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| {
                value
                    .trim_start()
                    .get(.."multipart/form-data".len())
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("multipart/form-data"))
            })
}

/// Inbound limits and CORS origins.
#[derive(Debug, Clone)]
pub struct InboundConfig {
    /// Largest accepted request body (default 33_554_432).
    pub max_body_bytes: usize,
    /// Requests served at once outside the health routes (default 4096).
    pub max_concurrency: usize,
    /// Allowed origins, already parsed by the caller (configuration loading rejects bad strings).
    pub data_plane_cors_origins: Vec<HeaderValue>,
    pub admin_cors_origins: Vec<HeaderValue>,
    /// The requests the body limit leaves to their handler.
    pub body_limit_exemption: BodyLimitExemption,
}

/// Wraps `router` with the concurrency limit, merges `health` (exempt from it), then applies the
/// body limit and CORS to all routes (except the probe routes' OPTIONS, see [`probe_options`]).
/// An empty origin list adds no CORS layer at all. A request holds its concurrency slot until
/// its response body has ended or been dropped.
pub fn apply(router: Router, health: Router, cfg: &InboundConfig, plane: Plane) -> Router {
    let slots = Arc::new(Semaphore::new(cfg.max_concurrency));
    let limit = Arc::new(BodyLimit {
        max_bytes: cfg.max_body_bytes,
        exemption: cfg.body_limit_exemption.clone(),
    });
    // `health` goes first: merging two routers that both have the default fallback keeps the
    // second one, and the fallback of `router` carries the passthrough interception.
    let app = health
        .clone()
        .merge(router.layer(middleware::from_fn_with_state(slots, shed)))
        // The tower-http layer is the one authoritative body limit, not axum's 2 MiB default.
        .layer(DefaultBodyLimit::disable())
        .layer(middleware::from_fn_with_state(limit, limit_body));
    let origins = match plane {
        Plane::DataPlane => &cfg.data_plane_cors_origins,
        Plane::Admin => &cfg.admin_cors_origins,
    };
    let app = if origins.is_empty() {
        app
    } else {
        app.layer(
            CorsLayer::new()
                .allow_origin(AllowOrigin::list(origins.iter().cloned()))
                .allow_methods(AllowMethods::mirror_request())
                .allow_headers(AllowHeaders::mirror_request()),
        )
    };
    app.layer(middleware::from_fn_with_state(health, probe_options))
}

struct BodyLimit {
    max_bytes: usize,
    exemption: BodyLimitExemption,
}

/// Bounds the body at `max_bytes`, refusing a declared length over it at once and the bytes that
/// arrive past it, unless the request is exempt.
async fn limit_body(State(limit): State<Arc<BodyLimit>>, req: Request, next: Next) -> Response {
    let (parts, body) = req.into_parts();
    if limit.exemption.applies(&parts) {
        return next.run(Request::from_parts(parts, body)).await;
    }
    let declared = parts
        .headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok()?.parse::<usize>().ok());
    let bound = match declared {
        Some(length) if length > limit.max_bytes => return payload_too_large(),
        Some(length) => limit.max_bytes.min(length),
        None => limit.max_bytes,
    };
    let bounded = Body::new(http_body_util::Limited::new(body, bound));
    next.run(Request::from_parts(parts, bounded)).await
}

fn payload_too_large() -> Response {
    (
        StatusCode::PAYLOAD_TOO_LARGE,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        "length limit exceeded",
    )
        .into_response()
}

/// The CORS layer answers every OPTIONS itself; the probe routes' OPTIONS must keep their own
/// fixed response, so they are served by `health` before any other layer sees them.
async fn probe_options(State(health): State<Router>, req: Request, next: Next) -> Response {
    if req.method() == Method::OPTIONS && [LIVE_PATH, READY_PATH].contains(&req.uri().path()) {
        match health.oneshot(req).await {
            Ok(resp) => resp,
            Err(never) => match never {},
        }
    } else {
        next.run(req).await
    }
}

/// Admits a request only while a slot is free; otherwise answers 503 at once.
async fn shed(State(slots): State<Arc<Semaphore>>, req: Request, next: Next) -> Response {
    let Ok(permit) = slots.try_acquire_owned() else {
        return overloaded();
    };
    let (parts, body) = next.run(req).await.into_parts();
    Response::from_parts(
        parts,
        Body::new(SlotBody {
            inner: body,
            permit: Some(permit),
        }),
    )
}

fn overloaded() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [
            (header::RETRY_AFTER, "1"),
            (header::CONTENT_TYPE, "application/json"),
        ],
        r#"{"error":"overloaded"}"#,
    )
        .into_response()
}

/// A response body that keeps its concurrency slot until it ends, fails or is dropped.
struct SlotBody {
    inner: Body,
    permit: Option<OwnedSemaphorePermit>,
}

impl http_body::Body for SlotBody {
    type Data = <Body as http_body::Body>::Data;
    type Error = <Body as http_body::Body>::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let polled = Pin::new(&mut self.inner).poll_frame(cx);
        if matches!(polled, Poll::Ready(None | Some(Err(_)))) {
            self.permit = None;
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}
