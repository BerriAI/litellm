//! Memberships of organizations and teams (design §8.11.2; plan P10 Task 11): list, add, change
//! the role, remove. The role of the new or changed membership must fit its scope and stay within
//! the caller's ceiling, and the caller must outrank the member (the use cases check both).

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, patch, post};
use litellm_app::admin::tenancy::MEMBER_BULK_MAX;
use litellm_app::admin::tenancy::TenancyFlows;
use litellm_app::admin::types::{MemberRow, NewMembership};
use litellm_domain::authz::Role;
use litellm_domain::ids::{MembershipId, OrgId, TeamId, UserId};
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::etag::with_etag;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::paging::{decode_cursor, encode_cursor, paged};
use super::{
    count, created, id_reply, ok, page_reply, parsed, path_id, query_param, shape, tenancy_error,
    version_reply,
};
use crate::session::PublicEdge;

pub fn router<Au, T>(auth: Au, service: Arc<T>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    T: TenancyFlows,
{
    Router::new()
        .route("/admin/v1/memberships", get(list_all::<Au, T>))
        .route(
            "/admin/v1/organizations/{id}/members",
            get(list_org::<Au, T>).post(add_org::<Au, T>),
        )
        .route(
            "/admin/v1/organizations/{id}/members/{membership_id}",
            patch(update::<Au, T>).delete(remove::<Au, T>),
        )
        .route(
            "/admin/v1/teams/{id}/members",
            get(list_team::<Au, T>).post(add_team::<Au, T>),
        )
        .route(
            "/admin/v1/teams/{id}/members/bulk",
            post(bulk_add_team::<Au, T>),
        )
        .route(
            "/admin/v1/teams/{id}/members/{membership_id}",
            patch(update::<Au, T>).delete(remove::<Au, T>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn member_json(row: &MemberRow) -> Value {
    shape(&MemberView {
        id: row.id.to_string(),
        user_id: row.user.to_string(),
        org_id: row.org.to_string(),
        team_id: row.team.map(|team| team.to_string()),
        project_id: row.project.map(|project| project.to_string()),
        role: row.role.name().to_owned(),
        version: row.version,
    })
}

async fn list_scoped<Au: AdminAuthority, T: TenancyFlows>(
    st: &Group<Au, T>,
    caller: &AdminCaller,
    page: &Page,
    org: Option<OrgId>,
    team: Option<TeamId>,
) -> Result<Response, AdminError> {
    let after = match page.cursor.as_deref() {
        None => None,
        Some(cursor) => {
            let ((), id): ((), String) = decode_cursor(cursor)?;
            Some(parsed::<MembershipId>(&id, "cursor")?)
        }
    };
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let rows = st
        .service
        .list_members(&caller.actor, org, team, after, limit)
        .await
        .map_err(tenancy_error)?;
    let (rows, next_cursor) = paged(rows, page.limit, |m| encode_cursor(&(), &m.id.to_string()));
    Ok(ok(&page_reply(
        rows.iter().map(member_json).collect(),
        next_cursor,
    )))
}

async fn list_all<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let team: Option<TeamId> = query_param(&query, "team_id")?;
    list_scoped(&st, &caller, &page, org, team).await
}

async fn list_org<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    page: Page,
    Path(org): Path<String>,
) -> Result<Response, AdminError> {
    list_scoped(&st, &caller, &page, Some(path_id(&org)?), None).await
}

async fn list_team<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    page: Page,
    Path(team): Path<String>,
) -> Result<Response, AdminError> {
    list_scoped(&st, &caller, &page, None, Some(path_id(&team)?)).await
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = MemberAddBody)]
pub(crate) struct AddBody {
    user_id: String,
    role: String,
}

async fn add_org<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(org): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let org: OrgId = path_id(&org)?;
    let (parts, body) = req.into_parts();
    let body: AddBody = json_body(&parts.headers, body).await?;
    let membership = NewMembership {
        user: parsed::<UserId>(&body.user_id, "user_id")?,
        org,
        team: None,
        project: None,
        role: parsed::<Role>(&body.role, "role")?,
    };
    let id = st
        .service
        .add_membership(&caller.actor, membership)
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

async fn add_team<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(team): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let team: TeamId = path_id(&team)?;
    let (parts, body) = req.into_parts();
    let body: AddBody = json_body(&parts.headers, body).await?;
    // The organization of the team comes from its row, never from the request.
    let org = st
        .service
        .get_team(&caller.actor, team)
        .await
        .map_err(tenancy_error)?
        .row
        .org;
    let membership = NewMembership {
        user: parsed::<UserId>(&body.user_id, "user_id")?,
        org,
        team: Some(team),
        project: None,
        role: parsed::<Role>(&body.role, "role")?,
    };
    let id = st
        .service
        .add_membership(&caller.actor, membership)
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = MemberBulkBody)]
pub(crate) struct BulkBody {
    members: Vec<AddBody>,
}

/// Adds up to 100 users to the team in one transaction (`Idempotency-Key` required): one member
/// the caller may not add refuses the whole request and nothing is written.
async fn bulk_add_team<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    Path(team): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let team: TeamId = path_id(&team)?;
    let (parts, body) = req.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let body: BulkBody = serde_json::from_value(raw.clone())
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    if body.members.is_empty() || body.members.len() > MEMBER_BULK_MAX {
        return Err(AdminError::bad_request(&format!(
            "`members` holds 1 to {MEMBER_BULK_MAX} entries"
        )));
    }
    let mut members = Vec::with_capacity(body.members.len());
    for member in &body.members {
        members.push((
            parsed::<UserId>(&member.user_id, "user_id")?,
            parsed::<Role>(&member.role, "role")?,
        ));
    }
    let reply = st
        .service
        .add_team_members_bulk(&caller.actor, team, members, &idem, &raw)
        .await?;
    Ok(created(&reply))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = MemberRoleBody)]
pub(crate) struct RoleBody {
    role: String,
}

async fn update<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(path): Path<std::collections::HashMap<String, String>>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let membership: MembershipId = path_id(path.get("membership_id").map_or("", String::as_str))?;
    let (parts, body) = req.into_parts();
    let body: RoleBody = json_body(&parts.headers, body).await?;
    let new_version = st
        .service
        .update_member_role(
            &caller.actor,
            membership,
            version,
            parsed::<Role>(&body.role, "role")?,
        )
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

async fn remove<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(path): Path<std::collections::HashMap<String, String>>,
) -> Result<Response, AdminError> {
    let membership: MembershipId = path_id(path.get("membership_id").map_or("", String::as_str))?;
    let effects = st
        .service
        .remove_member(&caller.actor, membership)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&shape(&MemberRemoveEffects {
        revoked_keys: count(effects.revoked_keys),
        revoked_pending: count(effects.revoked_pending),
    })))
}

/// A membership of an organization (and of a team or project, when it has one).
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct MemberView {
    pub id: String,
    pub user_id: String,
    pub org_id: String,
    pub team_id: Option<String>,
    pub project_id: Option<String>,
    pub role: String,
    pub version: u64,
}

/// What removing a member revoked.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct MemberRemoveEffects {
    pub revoked_keys: u64,
    pub revoked_pending: u64,
}

/// The ids of the memberships a bulk add created (built by the use case, which stores it as the
/// replay of the idempotency record).
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct MemberBulkReply {
    pub ids: Vec<String>,
}
