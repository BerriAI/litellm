//! `/admin/v1/teams` (design §8.11.2; plan P10 Task 8): the visible teams, the teams a user may
//! join (`?joinable=true`), and `POST /teams/{id}/join`.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::admin::scope::failure as to_failure;
use litellm_app::admin::tenancy::{ListedTeam as TeamRow, TeamFlows};
use litellm_domain::ids::TeamId;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page};
use super::{created, ok, parsed, path_id, query_param};
use crate::session::PublicEdge;

pub fn router<Au, T>(auth: Au, service: Arc<T>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    T: TeamFlows,
{
    Router::new()
        .route("/admin/v1/teams", get(list::<Au, T>))
        .route("/admin/v1/teams/{id}/join", post(join::<Au, T>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn team_json(row: &TeamRow) -> Value {
    json!({
        "id": row.id,
        "org_id": row.org,
        "name": row.name,
        "version": row.version,
        "blocked": row.blocked,
        "deleted": row.deleted,
    })
}

#[utoipa::path(get, path = "/admin/v1/teams", tag = "teams", operation_id = "teams_list", params(("joinable" = Option<String>, Query, description = "true: the teams the caller may join"), ("state" = Option<String>, Query, description = "deleted"), ("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, body = crate::admin::openapi::TeamPage), (status = 400, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, T: TeamFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let joinable: Option<String> = query_param(&query, "joinable")?;
    let state: Option<String> = query_param(&query, "state")?;
    let deleted = match state.as_deref() {
        None | Some("active") => false,
        Some("deleted") => true,
        Some(_) => return Err(AdminError::bad_request("`state` is `deleted` or absent")),
    };
    // A cursor names the last team of the previous page as `<name>|<id>`.
    let after = match page.cursor.as_deref() {
        None => None,
        Some(cursor) => {
            let (name, id) = cursor
                .rsplit_once('|')
                .ok_or_else(|| AdminError::bad_request("`cursor` is not valid"))?;
            Some((name.to_owned(), parsed::<TeamId>(id, "cursor")?))
        }
    };
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = match joinable.as_deref() {
        None => {
            st.service
                .list_teams(&caller.actor, deleted, after, limit)
                .await
        }
        Some("true") if !deleted => {
            st.service
                .list_joinable_teams(&caller.actor, after, limit)
                .await
        }
        Some(_) => {
            return Err(AdminError::bad_request(
                "`joinable` is `true` and cannot be combined with `state=deleted`",
            ));
        }
    }
    .map_err(|e| AdminError::from(to_failure(e)))?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(|t| format!("{}|{}", t.name, t.id))
    } else {
        None
    };
    Ok(ok(&json!({
        "items": rows.iter().map(team_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(post, path = "/admin/v1/teams/{id}/join", tag = "teams", params(("id" = String, Path)), responses((status = 201, body = crate::admin::openapi::JoinReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn join<Au: AdminAuthority, T: TeamFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let team: TeamId = path_id(&id)?;
    let membership = st
        .service
        .join_team(&caller.actor, team)
        .await
        .map_err(|e| AdminError::from(to_failure(e)))?;
    Ok(created(
        &json!({"membership_id": membership, "team_id": team}),
    ))
}
