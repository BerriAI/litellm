//! `GET /admin/v1/spend` and `GET /admin/v1/spend/events` (design §8.11; plan P10 Task 24).
//! Rows come from the rollups, money is a decimal string, pages are keyset-paged by an opaque
//! cursor, and what a caller sees is decided in the use case, never here.

use std::sync::Arc;

use axum::Router;
use axum::extract::{RawQuery, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::admin::spend::{SpendEventRow, SpendFlows, SpendItem, SpendRequest};

use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{ok, page_reply, query_param, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SpendFlows,
{
    Router::new()
        .route("/admin/v1/spend", get(query::<Au, S>))
        .route("/admin/v1/spend/events", get(events::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn item_json(item: &SpendItem) -> Value {
    let row = &item.row;
    shape(&SpendItemView {
        scope_id: row.scope_id.clone(),
        user_id: item.user.map(|u| u.to_string()),
        period_start: row.period_start.clone(),
        resource_kind: row.resource_kind.clone(),
        resource_id: row.resource_id.clone(),
        provider: row.provider.clone(),
        cost: row.cost.amount().to_string(),
        metered_only_cost: row.metered_only_cost.amount().to_string(),
        input_tokens: row.input_tokens,
        output_tokens: row.output_tokens,
        cache_read_tokens: row.cache_read_tokens,
        cache_write_tokens: row.cache_write_tokens,
        requests: row.requests,
    })
}

async fn query<Au: AdminAuthority, S: SpendFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(raw): RawQuery,
) -> Result<Response, AdminError> {
    let limit: Option<usize> = query_param(&raw, "limit")?;
    let request = SpendRequest {
        scope_type: query_param(&raw, "scope_type")?,
        scope_id: query_param(&raw, "scope_id")?,
        from: query_param(&raw, "from")?,
        to: query_param(&raw, "to")?,
        granularity: query_param(&raw, "granularity")?,
        group_by: query_param(&raw, "group_by")?,
        cursor: query_param(&raw, "cursor")?,
        limit,
    };
    let page = st.service.query(&caller.actor, request).await?;
    Ok(ok(&page_reply(
        page.items.iter().map(item_json).collect(),
        page.next_cursor,
    )))
}

fn event_view(event: &SpendEventRow) -> SpendEventView {
    SpendEventView {
        event_id: event.event_id.clone(),
        event_at: event.event_at.clone(),
        operation_id: event.operation_id.clone(),
        request_id: event.request_id.clone(),
        attempt_index: event.attempt_index,
        role: event.role.clone(),
        origin: event.origin.clone(),
        kind: event.kind.clone(),
        status: event.status.clone(),
        org_id: event.org.to_string(),
        team_id: event.team.to_string(),
        project_id: event.project.map(|p| p.to_string()),
        key_id: event.key.map(|k| k.to_string()),
        user_id: event.user.map(|u| u.to_string()),
        resource_kind: event.resource_kind.clone(),
        resource_id: event.resource_id.clone(),
        provider: event.provider.clone(),
        cost: event.cost.amount().to_string(),
        price_missing: event.price_missing,
        tags: event.tags.clone(),
    }
}

async fn events<Au: AdminAuthority, S: SpendFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(raw): RawQuery,
) -> Result<Response, AdminError> {
    let request_id: String = query_param(&raw, "request_id")?
        .ok_or_else(|| AdminError::bad_request("`request_id` is required"))?;
    let events = st.service.events(&caller.actor, &request_id).await?;
    Ok(ok(&shape(&SpendEventsReply {
        items: events.iter().map(event_view).collect(),
    })))
}

/// One row of the spend rollup; money is a decimal string.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SpendItemView {
    pub scope_id: String,
    pub user_id: Option<String>,
    pub period_start: String,
    pub resource_kind: Option<String>,
    pub resource_id: Option<String>,
    pub provider: Option<String>,
    pub cost: String,
    pub metered_only_cost: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub requests: i64,
}

/// One spend event of a request; money is a decimal string.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SpendEventView {
    pub event_id: String,
    pub event_at: String,
    pub operation_id: String,
    pub request_id: String,
    pub attempt_index: i32,
    pub role: String,
    pub origin: String,
    pub kind: String,
    pub status: String,
    pub org_id: String,
    pub team_id: String,
    pub project_id: Option<String>,
    pub key_id: Option<String>,
    pub user_id: Option<String>,
    pub resource_kind: String,
    pub resource_id: String,
    pub provider: Option<String>,
    pub cost: String,
    pub price_missing: bool,
    pub tags: Vec<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SpendEventsReply {
    pub items: Vec<SpendEventView>,
}
