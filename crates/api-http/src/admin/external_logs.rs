//! `POST /admin/v1/external-logs` (design §8.19.5, ruling 53; legacy `/v1/rust_control_plane/logs`):
//! an outside producer replays finished log records, each accepted one becomes an
//! `external_log` integration event. platform_admin only; nothing is billed.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::post;
use litellm_app::admin::external_logs::ExternalLogFlows;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::{ok, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ExternalLogFlows,
{
    Router::new()
        .route("/admin/v1/external-logs", post(ingest::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

async fn ingest<Au: AdminAuthority, S: ExternalLogFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: Value = json_body(&parts.headers, body).await?;
    let reply = st.service.ingest(&caller.actor, &body).await?;
    Ok(ok(&shape(&reply)))
}

#[derive(serde::Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ExternalLogsBody {
    /// 1 to 1000 records.
    pub records: Vec<ExternalLogRecordBody>,
}

#[derive(serde::Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ExternalLogRecordBody {
    /// `success` or `failure`.
    pub status: String,
    /// A `StandardLoggingPayload`; only its allowlisted fields reach the event.
    #[schema(value_type = Object)]
    pub standard_logging_payload: Value,
    pub error: Option<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ExternalLogsReply {
    pub processed: u64,
    pub failed: u64,
    pub failures: Vec<ExternalLogFailureView>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ExternalLogFailureView {
    pub index: u64,
    /// `org_required`, `org_unknown`, `team_unknown` or `payload_too_large`.
    pub error: String,
}
