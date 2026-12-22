//! [`global`] wraps the whole app in the proxy's FastAPI middleware (`litellm/proxy/proxy_server.py`),
//! [`inference`] adds what only inference and MCP routes get, and [`root_path`] goes outside the
//! router.

pub mod admission_control;
mod authenticate;
pub mod body_limit;
mod call_id;
pub mod cors;
pub mod decompression;
pub(crate) mod gzip;
mod in_flight;
mod panic;
mod rate_limit;
pub(crate) mod redirect_slashes;
pub mod request_allowlist;
mod request_log;
mod request_volume;
pub mod root_path;
pub mod security_headers;

use std::sync::Arc;

use axum::{
    Extension, Router,
    extract::DefaultBodyLimit,
    middleware::{from_fn, from_fn_with_state},
};
use litellm_license::Entitlements;

pub(crate) use authenticate::{ModelRefused, authenticate};

use crate::{
    GatewayTelemetry, callbacks::parallel_request_limiter::KeyLimiter,
    gateway_requests::GatewayRequests,
};
use tower::ServiceBuilder;

pub(crate) use call_id::CallId;
pub use in_flight::InFlight;

#[derive(Debug, Default)]
pub struct Settings {
    pub admission_control: Option<admission_control::Settings>,
    pub security_headers: security_headers::Settings,
    pub cors: cors::Settings,
    pub body_limit: body_limit::Settings,
    pub decompression: decompression::Settings,
}

/// Outermost first, in the order of the proxy's FastAPI middleware, with the panic handler where
/// Starlette answers an unhandled exception, outside every middleware. Python caps a body only through its size limit middleware,
/// so axum's own 2 MB extractor default is lifted and a router that sets its own keeps it. Every
/// middleware and route inside reads the license as `Extension<Arc<Entitlements>>`. The request
/// volume middleware counts into `requests`, and is left out when there is none, as without a
/// database.
pub fn global(
    router: Router,
    settings: &Settings,
    entitlements: Arc<Entitlements>,
    in_flight: &InFlight,
    requests: Option<Arc<GatewayRequests>>,
) -> Router {
    let size_limits = Arc::new(body_limit::SizeLimits::new(&settings.body_limit));
    let admission = settings.admission_control.map(|settings| {
        from_fn_with_state(
            Arc::new(admission_control::Admission::new(settings)),
            admission_control::admit,
        )
    });
    router.layer(
        ServiceBuilder::new()
            .layer(panic::layer())
            .layer(Extension(entitlements))
            .option_layer(admission)
            .layer(from_fn_with_state(
                size_limits.clone(),
                body_limit::limit_body,
            ))
            .layer(DefaultBodyLimit::disable())
            .layer(security_headers::layer(&settings.security_headers))
            .layer(in_flight::layer(in_flight))
            .option_layer(
                requests.map(|requests| from_fn_with_state(requests, request_volume::count)),
            )
            .layer(cors::layer(&settings.cors))
            .layer(from_fn_with_state(
                Arc::new(decompression::Decompression::new(
                    settings.decompression,
                    size_limits,
                )),
                decompression::decompress,
            )),
    )
}

/// The limit check the proxy's authentication runs before the body, as a route layer the
/// caller's authentication wraps, so it runs only for a matched route and after the caller is
/// known.
pub(crate) fn rate_limited(
    router: Router,
    limiter: Arc<KeyLimiter>,
    gateway: Arc<crate::Gateway>,
) -> Router {
    router.route_layer(from_fn_with_state(
        Arc::new(rate_limit::Limits { limiter, gateway }),
        rate_limit::before_body,
    ))
}

/// The proxy's allowlists, as a route layer the caller's authentication sits inside, so they run
/// only on the routes Python authenticates and before the credential is read.
pub(crate) fn add_allowlist_layer(router: Router, settings: request_allowlist::Settings) -> Router {
    router.route_layer(from_fn_with_state(
        Arc::new(settings.allowlists),
        request_allowlist::refuse_unlisted,
    ))
}

/// Request logging skips UI routes because their bodies carry credentials, and Python resolves the
/// call id per inference handler. The call id wraps the log and telemetry so both see it.
pub(crate) fn inference(router: Router, telemetry: Option<Arc<GatewayTelemetry>>) -> Router {
    let router = router.layer(from_fn(request_log::log_request));
    let router = match telemetry {
        Some(telemetry) => router.layer(from_fn_with_state(telemetry, crate::telemetry::record)),
        None => router,
    };
    router.layer(call_id::layer())
}

#[cfg(test)]
mod tests {
    use axum::{
        body::{Body, Bytes},
        extract::Request,
        http::{HeaderMap, StatusCode, header},
        routing::post,
    };
    use rstest::rstest;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::*;

    fn premium() -> Arc<Entitlements> {
        Arc::new(Entitlements::ServerVerified)
    }

    fn app(max_request_size_mb: f64) -> Router {
        global(
            Router::new().route("/v1/messages", post(|_: Bytes| async { "ok" })),
            &Settings {
                body_limit: body_limit::Settings {
                    max_request_size_mb: Some(max_request_size_mb),
                },
                ..Settings::default()
            },
            premium(),
            &InFlight::new(),
            None,
        )
    }

    fn assert_shell_headers(headers: &HeaderMap) {
        assert_eq!(headers[header::X_FRAME_OPTIONS], "DENY");
    }

    #[rstest]
    #[case::unknown_path(Request::get("/unknown").body(Body::empty()).unwrap(), StatusCode::NOT_FOUND)]
    #[case::cors_preflight(
        Request::options("/v1/messages")
            .header(header::ORIGIN, "https://site.example")
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
            .body(Body::empty())
            .unwrap(),
        StatusCode::OK
    )]
    #[tokio::test]
    async fn every_response_passes_through_the_shell(
        #[case] request: Request,
        #[case] status: StatusCode,
    ) {
        let response = app(1.0).oneshot(request).await.unwrap();
        assert_eq!(response.status(), status);
        assert_shell_headers(response.headers());
    }

    async fn status_and_body(response: axum::response::Response) -> (StatusCode, Value) {
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    #[rstest]
    #[tokio::test]
    async fn a_body_over_the_limit_is_rejected() {
        let request = Request::post("/v1/messages")
            .header(header::CONTENT_LENGTH, 2 * 1024 * 1024)
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            status_and_body(app(1.0).oneshot(request).await.unwrap()).await,
            (
                StatusCode::PAYLOAD_TOO_LARGE,
                json!({"error": "Request size is too large. Max size is 1 MB"})
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_handler_panic_is_an_internal_server_error() {
        async fn panics() -> &'static str {
            panic!("handler bug")
        }
        let app = global(
            Router::new().route("/v1/messages", post(panics)),
            &Settings::default(),
            premium(),
            &InFlight::new(),
            None,
        );
        let request = Request::post("/v1/messages").body(Body::empty()).unwrap();
        assert_eq!(
            status_and_body(app.oneshot(request).await.unwrap()).await,
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": {"message": "Internal server error", "type": "internal_server_error"}})
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_request_over_capacity_is_shed() {
        let app = global(
            Router::new().route("/v1/messages", post(|| async { "ok" })),
            &Settings {
                admission_control: admission_control::Settings::from_general(
                    &litellm_config::GeneralSettings {
                        max_in_flight_requests_per_worker: Some(1),
                        max_queued_requests_per_worker: Some(0),
                        ..Default::default()
                    },
                ),
                ..Settings::default()
            },
            premium(),
            &InFlight::new(),
            None,
        );
        let request = || Request::post("/v1/messages").body(Body::empty()).unwrap();
        let _unfinished = app.clone().oneshot(request()).await.unwrap();
        assert_eq!(
            status_and_body(app.oneshot(request()).await.unwrap()).await,
            (
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": {
                    "message": "Worker at capacity: 1 in-flight, 0 queued requests. Retry later.",
                    "type": "overloaded_error",
                    "code": "503",
                }})
            )
        );
    }

    #[rstest]
    #[case::served(0, "llm /v1/messages 200: 1 ok 0 failed")]
    #[case::refused_by_the_size_limit_outside_it(2 * 1024 * 1024, "")]
    #[tokio::test]
    async fn the_request_volume_counts_what_the_size_limit_lets_through(
        #[case] content_length: usize,
        #[case] expected: &str,
    ) {
        let requests = Arc::new(GatewayRequests::new());
        let app = global(
            Router::new().route("/v1/messages", post(|_: Bytes| async { "ok" })),
            &Settings {
                body_limit: body_limit::Settings {
                    max_request_size_mb: Some(1.0),
                },
                ..Settings::default()
            },
            premium(),
            &InFlight::new(),
            Some(requests.clone()),
        );
        let request = Request::post("/v1/messages")
            .header(header::CONTENT_LENGTH, content_length)
            .body(Body::empty())
            .unwrap();

        app.oneshot(request).await.unwrap();

        assert_eq!(requests.summary(), expected);
    }

    #[rstest]
    #[tokio::test]
    async fn a_limit_above_axums_default_is_the_one_enforced() {
        let request = Request::post("/v1/messages")
            .body(Body::from(vec![b'a'; 3 * 1024 * 1024]))
            .unwrap();
        let response = app(4.0).oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }
}
