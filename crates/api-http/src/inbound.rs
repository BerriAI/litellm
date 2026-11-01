//! Inbound protection (design §4.1): body limit, load shedding and per-plane CORS.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::Router;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use http::{HeaderValue, Method, StatusCode, header};
use http_body::{Frame, SizeHint};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tower::ServiceExt;
use tower_http::cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer};
use tower_http::limit::RequestBodyLimitLayer;

use crate::ops::{LIVE_PATH, READY_PATH};

/// Which listener a router is mounted on; selects the CORS origin list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plane {
    DataPlane,
    Admin,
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
}

/// Wraps `router` with the concurrency limit, merges `health` (exempt from it), then applies the
/// body limit and CORS to all routes (except the probe routes' OPTIONS, see [`probe_options`]).
/// An empty origin list adds no CORS layer at all. A request holds its concurrency slot until
/// its response body has ended or been dropped.
pub fn apply(router: Router, health: Router, cfg: &InboundConfig, plane: Plane) -> Router {
    let slots = Arc::new(Semaphore::new(cfg.max_concurrency));
    let app = router
        .layer(middleware::from_fn_with_state(slots, shed))
        .merge(health.clone())
        // The tower-http layer is the one authoritative body limit, not axum's 2 MiB default.
        .layer(DefaultBodyLimit::disable())
        .layer(RequestBodyLimitLayer::new(cfg.max_body_bytes));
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
