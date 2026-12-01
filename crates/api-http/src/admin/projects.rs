//! `/admin/v1/projects` (design §8.11.2; plan P10 Task 11): list, create, read, update and the
//! project's limit policy. A project lives in one team; the organization comes from the team's row.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, put};
use http::StatusCode;
use litellm_app::admin::tenancy::TenancyFlows;
use litellm_app::admin::types::{LimitTarget, ProjectPatch, ProjectRow};
use litellm_domain::ids::{ProjectId, TeamId};
use serde::Deserialize;

use super::error::AdminError;
use super::etag::with_etag;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::identity::present;
use super::paging::{decode_cursor, encode_cursor, paged};
use super::{
    LimitPolicyBody, created, id_reply, ok, page_reply, parsed, path_id, shape, tenancy_error,
    version_reply,
};
use crate::session::PublicEdge;

pub fn router<Au, T>(auth: Au, service: Arc<T>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    T: TenancyFlows,
{
    Router::new()
        .route(
            "/admin/v1/projects",
            get(list::<Au, T>).post(create::<Au, T>),
        )
        .route(
            "/admin/v1/projects/{id}",
            get(read::<Au, T>)
                .patch(update::<Au, T>)
                .delete(remove::<Au, T>),
        )
        .route(
            "/admin/v1/projects/{id}/limit-policy",
            put(put_policy::<Au, T>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn project_json(row: &ProjectRow) -> serde_json::Value {
    shape(&ProjectView {
        id: row.id.to_string(),
        org_id: row.org.to_string(),
        team_id: row.team.to_string(),
        name: row.name.clone(),
        version: row.version,
        allowed_models: row.allowed_models.clone(),
        priority_class: row.priority_class.clone(),
        policies: row.policies.clone(),
        allowed_prompts: row.allowed_prompts.clone(),
        allowed_plugins: row.allowed_plugins.clone(),
        allowed_search_tools: row.allowed_search_tools.clone(),
        allowed_harnesses: row.allowed_harnesses.clone(),
    })
}

async fn list<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after = match page.cursor.as_deref() {
        None => None,
        Some(cursor) => {
            let ((), id): ((), String) = decode_cursor(cursor)?;
            Some(parsed::<ProjectId>(&id, "cursor")?)
        }
    };
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let rows = st
        .service
        .list_projects(&caller.actor, after, limit)
        .await
        .map_err(tenancy_error)?;
    let (rows, next_cursor) = paged(rows, page.limit, |p| encode_cursor(&(), &p.id.to_string()));
    Ok(ok(&page_reply(
        rows.iter().map(project_json).collect(),
        next_cursor,
    )))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ProjectCreateBody)]
pub(crate) struct CreateBody {
    team_id: String,
    name: String,
}

async fn create<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateBody = json_body(&parts.headers, body).await?;
    let id = st
        .service
        .create_project(
            &caller.actor,
            parsed::<TeamId>(&body.team_id, "team_id")?,
            body.name,
        )
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

/// Soft-deletes the project; live keys refuse it (409 `cascade_conflict`).
async fn remove<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .delete_project(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn read<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .get_project(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&project_json(&row)), row.version))
}

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ProjectPatchBody)]
pub(crate) struct PatchBody {
    name: Option<String>,
    allowed_models: Option<Vec<String>>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    priority_class: Option<Option<String>>,
    policies: Option<Vec<String>>,
    allowed_prompts: Option<Vec<String>>,
    allowed_plugins: Option<Vec<String>>,
    allowed_search_tools: Option<Vec<String>>,
    allowed_harnesses: Option<Vec<String>>,
}

async fn update<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PatchBody = json_body(&parts.headers, body).await?;
    let patch = ProjectPatch {
        name: body.name,
        allowed_models: body.allowed_models,
        priority_class: body.priority_class,
        policies: body.policies,
        allowed_prompts: body.allowed_prompts,
        allowed_plugins: body.allowed_plugins,
        allowed_search_tools: body.allowed_search_tools,
        allowed_harnesses: body.allowed_harnesses,
    };
    let new_version = st
        .service
        .update_project(&caller.actor, path_id(&id)?, version, patch)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

async fn put_policy<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: LimitPolicyBody = json_body(&parts.headers, body).await?;
    let project: ProjectId = path_id(&id)?;
    let new_version = st
        .service
        .set_limit_policy(
            &caller.actor,
            LimitTarget::Project(project),
            body.policy,
            version,
        )
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

/// A project as listed and shown; the single read also carries its version as `ETag`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ProjectView {
    pub id: String,
    pub org_id: String,
    pub team_id: String,
    pub name: String,
    pub version: u64,
    pub allowed_models: Vec<String>,
    pub priority_class: Option<String>,
    pub policies: Vec<String>,
    pub allowed_prompts: Vec<String>,
    pub allowed_plugins: Vec<String>,
    pub allowed_search_tools: Vec<String>,
    pub allowed_harnesses: Vec<String>,
}
