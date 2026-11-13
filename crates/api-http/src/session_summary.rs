//! `GET /v1/sessions/{session_id}/summary` (design §8.26.3): the tally of one session,
//! readable only by the principal that owns it. A session that is unknown, expired, owned by
//! someone else or named by an over-long id all answer with the same 404.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::{HeaderValue, StatusCode, header};
use litellm_app::admission::AdmissionShape;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::session_summary::SessionSummary;
use serde_json::{Value, json};

use crate::error::ErrorProtocol;
use crate::inference::{Http, fail, traced};
use crate::ops::json_response;

const SESSION_SUMMARY_PATH: &str = "/v1/sessions/{session_id}/summary";

pub(crate) fn routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    Router::new().route(SESSION_SUMMARY_PATH, get(summary::<A>))
}

async fn summary<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    Path(session_id): Path<String>,
    req: Request,
) -> Response {
    let (parts, _) = req.into_parts();
    traced(&http, &parts.headers, SESSION_SUMMARY_PATH, |_| async {
        let Some(_in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let principal = match http.authenticate(&parts, SESSION_SUMMARY_PATH).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        if let Err(failure) = http
            .svc
            .admission
            .count_request(&principal, AdmissionShape::COUNT_TOKENS)
            .await
        {
            return fail(&AppError::from(failure), ErrorProtocol::OpenAi);
        }
        match http.svc.sessions.read(&principal, &session_id).await {
            Ok(Some(summary)) => found(&summary),
            Ok(None) => refusal(
                StatusCode::NOT_FOUND,
                "not_found_error",
                "session_not_found",
                "session not found",
            ),
            Err(_) => refusal(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "session_summary_unavailable",
                "session summary unavailable",
            ),
        }
    })
    .await
}

fn found(summary: &SessionSummary) -> Response {
    match serde_json::to_value(summary) {
        Ok(body) => private(json_response(StatusCode::OK, &body)),
        Err(_) => fail(
            &AppError::Internal("response encoding"),
            ErrorProtocol::OpenAi,
        ),
    }
}

fn refusal(status: StatusCode, kind: &str, code: &str, message: &str) -> Response {
    let body: Value = json!({"error": {"message": message, "type": kind, "code": code}});
    private(json_response(status, &body))
}

fn private(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}
