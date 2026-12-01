//! `/admin/v1/audit-logs` (design §8.9, §8.11.8; plan P10 Task 5b): the audit trail, read-only.
//! No route here writes: the table refuses UPDATE and DELETE too, and a write method answers 405.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, State};
use axum::response::Response;
use axum::routing::get;
use jiff::Timestamp;
use litellm_app::admin::audit::{AuditFlows, AuditListQuery, AuditRow};
use litellm_domain::ids::{EventId, OrgId};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page};
use super::paging::{decode_cursor, encode_cursor, paged};
use super::{ok, parsed, path_id, query_param};
use crate::session::PublicEdge;

pub fn router<Au, A>(auth: Au, service: Arc<A>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    A: AuditFlows,
{
    Router::new()
        .route("/admin/v1/audit-logs", get(list::<Au, A>))
        .route("/admin/v1/audit-logs/{id}", get(read::<Au, A>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn row_json(row: &AuditRow) -> Value {
    json!({
        "id": row.id,
        "at": row.at.to_string(),
        "actor_kind": row.actor_kind,
        "actor_id": row.actor_id,
        "action": row.action,
        "target_kind": row.target_kind,
        "target_id": row.target_id,
        "org_id": row.org,
        "details": row.details,
    })
}

async fn list<Au: AdminAuthority, A: AuditFlows>(
    State(st): State<Group<Au, A>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let required = |name: &str| -> Result<Timestamp, AdminError> {
        query_param::<Timestamp>(&query, name)?
            .ok_or_else(|| AdminError::bad_request(&format!("`{name}` is required")))
    };
    let filter = AuditListQuery {
        org: query_param::<OrgId>(&query, "org_id")?,
        actor_id: query_param::<String>(&query, "actor_id")?,
        target_kind: query_param::<String>(&query, "target_kind")?,
        target_id: query_param::<String>(&query, "target_id")?,
        action: query_param::<String>(&query, "action")?,
        from: required("from")?,
        to: required("to")?,
    };
    let after = match page.cursor.as_deref() {
        None => None,
        Some(cursor) => {
            let (micros, id): (i64, String) = decode_cursor(cursor)?;
            let at = Timestamp::from_microsecond(micros)
                .map_err(|_| AdminError::bad_request("`cursor` is not valid"))?;
            Some((at, parsed::<EventId>(&id, "cursor")?))
        }
    };
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let rows = st.service.list(&caller.actor, filter, after, limit).await?;
    let (rows, next_cursor) = paged(rows, page.limit, |row| {
        encode_cursor(&row.at.as_microsecond(), &row.id.to_string())
    });
    Ok(ok(&json!({
        "items": rows.iter().map(row_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

async fn read<Au: AdminAuthority, A: AuditFlows>(
    State(st): State<Group<Au, A>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st.service.get(&caller.actor, path_id(&id)?).await?;
    Ok(ok(&row_json(&row)))
}
