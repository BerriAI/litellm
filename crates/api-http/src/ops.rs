//! Operational endpoints: `/health/live` and `/health/ready` (design appendix A.2).

use axum::Router;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use http::{StatusCode, header};
use litellm_app::ops::{ReadinessHandle, ReadyStatus};
use serde_json::{Map, Value, json};

pub(crate) const LIVE_PATH: &str = "/health/live";
pub(crate) const READY_PATH: &str = "/health/ready";
const ALLOWED_METHODS: &str = "GET, OPTIONS";

/// Unauthenticated probe routes; OPTIONS answers with fixed headers of their own, independent
/// of any CORS layer.
pub fn router(readiness: ReadinessHandle) -> Router {
    Router::new()
        .route(LIVE_PATH, get(live).options(options))
        .route(READY_PATH, get(ready).options(options))
        .with_state(readiness)
}

fn json_response(status: StatusCode, body: &Value) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

async fn live(State(readiness): State<ReadinessHandle>) -> Response {
    if readiness.report().status == ReadyStatus::ShuttingDown {
        json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({"status": "shutting_down"}),
        )
    } else {
        json_response(StatusCode::OK, &json!({"status": "alive"}))
    }
}

async fn ready(State(readiness): State<ReadinessHandle>) -> Response {
    let report = readiness.report();
    let checks: Map<String, Value> = report
        .checks
        .iter()
        .map(|(name, state)| ((*name).to_owned(), Value::String((*state).to_owned())))
        .collect();
    let status = if report.status == ReadyStatus::Ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    json_response(
        status,
        &json!({"status": report.status.as_str(), "checks": checks}),
    )
}

async fn options() -> Response {
    (
        StatusCode::OK,
        [
            (header::ALLOW, ALLOWED_METHODS),
            (header::ACCESS_CONTROL_ALLOW_METHODS, ALLOWED_METHODS),
        ],
    )
        .into_response()
}
