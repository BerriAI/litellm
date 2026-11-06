//! The routes of the dedicated metrics port (design §8.9, plan D2, OD-7): `GET /metrics` behind an
//! optional bearer token, and the same unauthenticated `/health/live` and `/health/ready` probes
//! the main port serves, over the same readiness state. This router is never mounted on the data
//! or admin port.

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use futures_util::future::BoxFuture;
use http::{HeaderMap, StatusCode, header};
use litellm_app::ops::ReadinessHandle;
use litellm_util::secret::SecretValue;

use crate::ops;

const METRICS_PATH: &str = "/metrics";
const EXPOSITION_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Produces the body of one scrape.
pub type Scrape = Arc<dyn Fn() -> BoxFuture<'static, String> + Send + Sync>;

struct MetricsState {
    scrape: Scrape,
    bearer: Option<SecretValue>,
}

/// With `bearer` set, `/metrics` answers 401 with an empty body to every request that does not
/// present exactly that token.
pub fn router(readiness: ReadinessHandle, scrape: Scrape, bearer: Option<SecretValue>) -> Router {
    let metrics = Router::new()
        .route(METRICS_PATH, get(metrics))
        .with_state(Arc::new(MetricsState { scrape, bearer }));
    ops::router(readiness).merge(metrics)
}

/// Whether `headers` carry exactly one `Authorization: Bearer <token>` with the expected token.
/// The comparison is the constant-time one of `SecretValue`: it does not stop at the first
/// differing byte.
pub fn bearer_matches(headers: &HeaderMap, expected: &SecretValue) -> bool {
    let mut presented = headers.get_all(header::AUTHORIZATION).iter();
    let (Some(value), None) = (presented.next(), presented.next()) else {
        return false;
    };
    let Some((scheme, token)) = value.to_str().ok().and_then(|v| v.trim().split_once(' ')) else {
        return false;
    };
    scheme.eq_ignore_ascii_case("bearer") && SecretValue::new(token.trim()) == *expected
}

async fn metrics(State(state): State<Arc<MetricsState>>, headers: HeaderMap) -> Response {
    if let Some(expected) = &state.bearer
        && !bearer_matches(&headers, expected)
    {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer")],
        )
            .into_response();
    }
    let body = (state.scrape)().await;
    ([(header::CONTENT_TYPE, EXPOSITION_CONTENT_TYPE)], body).into_response()
}
