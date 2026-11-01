//! Inbound protection (design §4.1): body limit, load shedding and per-plane CORS.

use axum::Router;
use axum::error_handling::HandleErrorLayer;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use http::{HeaderValue, Method, StatusCode, header};
use tower::limit::GlobalConcurrencyLimitLayer;
use tower::load_shed::LoadShedLayer;
use tower::{BoxError, ServiceBuilder, ServiceExt};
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
    pub data_plane_cors_origins: Vec<String>,
    pub admin_cors_origins: Vec<String>,
}

/// Wraps `router` with the concurrency limit, merges `health` (exempt from it), then applies the
/// body limit and CORS to all routes (except the probe routes' OPTIONS, see [`probe_options`]). An empty origin list adds no CORS layer at all; entries
/// that are not valid header values (rejected at configuration load) are skipped, so they
/// never allow anything.
pub fn apply(router: Router, health: Router, cfg: &InboundConfig, plane: Plane) -> Router {
    let shed = ServiceBuilder::new()
        .layer(HandleErrorLayer::new(overloaded))
        .layer(LoadShedLayer::new())
        .layer(GlobalConcurrencyLimitLayer::new(cfg.max_concurrency));
    let app = router
        .layer(shed)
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
                .allow_origin(AllowOrigin::list(
                    origins.iter().filter_map(|o| HeaderValue::from_str(o).ok()),
                ))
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

/// The only error the shedding stack produces is `Overloaded`.
async fn overloaded(_: BoxError) -> Response {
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
