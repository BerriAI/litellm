//! `GET /admin/v1/compliance/{regulation}?request_id=` (design §8.11.6, §8.23.22): the check of a
//! request the caller may read the spend of, over its stored guardrail records. The rules are the
//! ones of `POST /compliance/*`; what the caller may check is decided by the use case.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::platform::compliance::ComplianceFlows;
use litellm_domain::platform::compliance::Regulation;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{ok, query_param, shape};
use crate::inference::compliance::ComplianceReportView;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ComplianceFlows,
{
    Router::new()
        .route("/admin/v1/compliance/{regulation}", get(check::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

async fn check<Au: AdminAuthority, S: ComplianceFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(regulation): Path<String>,
    RawQuery(raw): RawQuery,
) -> Result<Response, AdminError> {
    let regulation = Regulation::parse(&regulation).ok_or_else(AdminError::not_found)?;
    let request_id: String = query_param(&raw, "request_id")?
        .ok_or_else(|| AdminError::bad_request("`request_id` is required"))?;
    let report = st
        .service
        .check_request(&caller.actor, regulation, &request_id)
        .await?;
    Ok(ok(&shape(&ComplianceReportView::of(&report))))
}
