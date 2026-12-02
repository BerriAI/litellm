//! `/admin/v1/catalogs/anthropic-beta-headers/*` (design §8.23.19): reloading the beta header
//! catalog on demand and its refresh schedule. Platform only; the status is also readable by a
//! platform viewer.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{get, post, put};
use litellm_app::platform::beta_headers::{BetaHeaderFlows, ReloadOutcome, ScheduleStatus};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::{ok, shape};
use crate::session::PublicEdge;

pub fn router<Au, F>(auth: Au, service: Arc<F>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    F: BetaHeaderFlows,
{
    Router::new()
        .route(
            "/admin/v1/catalogs/anthropic-beta-headers/reload",
            post(reload::<Au, F>),
        )
        .route(
            "/admin/v1/catalogs/anthropic-beta-headers/schedule",
            put(set_schedule::<Au, F>).delete(clear_schedule::<Au, F>),
        )
        .route(
            "/admin/v1/catalogs/anthropic-beta-headers/schedule/status",
            get(status::<Au, F>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// `reload`: whether the fetched document replaced the active one.
#[derive(Serialize, utoipa::ToSchema)]
struct ReloadReply {
    /// `unchanged` or `activated`.
    outcome: &'static str,
    /// The new catalog version, `null` when unchanged.
    id: Option<String>,
}

/// The refresh schedule and how its last run went.
#[derive(Serialize, utoipa::ToSchema)]
struct ScheduleStatusReply {
    scheduled: bool,
    interval_hours: Option<u32>,
    last_run: Option<String>,
    last_error: Option<String>,
    next_run: Option<String>,
}

fn status_json(status: &ScheduleStatus) -> Value {
    shape(&ScheduleStatusReply {
        scheduled: status.scheduled,
        interval_hours: status.interval_hours,
        last_run: status.last_run.map(|at| at.to_string()),
        last_error: status.last_error.clone(),
        next_run: status.next_run.map(|at| at.to_string()),
    })
}

#[utoipa::path(post, path = "/admin/v1/catalogs/anthropic-beta-headers/reload", tag = "catalog", operation_id = "beta_headers_reload", responses((status = 200, body = ReloadReply), (status = 400, description = "no source is configured", body = crate::admin::openapi::ErrorEnvelope), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 502, description = "the fetch or the document failed; the active version is kept", body = crate::admin::openapi::ErrorEnvelope)))]
async fn reload<Au: AdminAuthority, F: BetaHeaderFlows>(
    State(st): State<Group<Au, F>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(match st.service.reload(&caller.actor).await? {
        ReloadOutcome::Unchanged => ok(&shape(&ReloadReply {
            outcome: "unchanged",
            id: None,
        })),
        ReloadOutcome::Activated(id) => ok(&shape(&ReloadReply {
            outcome: "activated",
            id: Some(id.to_string()),
        })),
    })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct ScheduleBody {
    /// Hours between two fetches, 1 to 8760.
    interval_hours: u32,
}

#[utoipa::path(put, path = "/admin/v1/catalogs/anthropic-beta-headers/schedule", tag = "catalog", operation_id = "beta_headers_schedule_set", request_body = ScheduleBody, responses((status = 200, body = ScheduleStatusReply), (status = 400, description = "no source is configured", body = crate::admin::openapi::ErrorEnvelope), (status = 422, description = "the interval is out of range", body = crate::admin::openapi::ErrorEnvelope)))]
async fn set_schedule<Au: AdminAuthority, F: BetaHeaderFlows>(
    State(st): State<Group<Au, F>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: ScheduleBody = json_body(&parts.headers, body).await?;
    let status = st
        .service
        .set_schedule(&caller.actor, body.interval_hours)
        .await?;
    Ok(ok(&status_json(&status)))
}

#[utoipa::path(delete, path = "/admin/v1/catalogs/anthropic-beta-headers/schedule", tag = "catalog", operation_id = "beta_headers_schedule_clear", responses((status = 200, body = ScheduleStatusReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn clear_schedule<Au: AdminAuthority, F: BetaHeaderFlows>(
    State(st): State<Group<Au, F>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let status = st.service.clear_schedule(&caller.actor).await?;
    Ok(ok(&status_json(&status)))
}

#[utoipa::path(get, path = "/admin/v1/catalogs/anthropic-beta-headers/schedule/status", tag = "catalog", operation_id = "beta_headers_schedule_status", responses((status = 200, body = ScheduleStatusReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn status<Au: AdminAuthority, F: BetaHeaderFlows>(
    State(st): State<Group<Au, F>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let status = st.service.status(&caller.actor).await?;
    Ok(ok(&status_json(&status)))
}
