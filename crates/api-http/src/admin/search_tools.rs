//! `/admin/v1/search-tools` (design §8.23.9; plan Task 32): the search tools a caller may name, with
//! their grants. A create answers `201`, updates carry `If-Match` with the row's version. A tool
//! shows its provider, its plain settings and the id of its credential, never the credential.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{delete, get};
use http::StatusCode;
use litellm_app::inference::search::{
    CreateSearchTool, Grantee, SearchToolError, SearchToolFlows, SearchToolSettings,
    StoredSearchTool,
};
use litellm_domain::ids::{CredentialId, GrantId, OrgId, ProjectId, SearchToolId, TeamId};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, no_content, ok, path_id};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SearchToolFlows,
{
    Router::new()
        .route(
            "/admin/v1/search-tools",
            get(list::<Au, S>).post(create_tool::<Au, S>),
        )
        .route("/admin/v1/search-tools/providers", get(providers::<Au, S>))
        .route(
            "/admin/v1/search-tools/{id}",
            get(read::<Au, S>).put(put::<Au, S>).delete(remove::<Au, S>),
        )
        .route(
            "/admin/v1/search-tools/{id}/grants",
            get(grants::<Au, S>).post(grant::<Au, S>),
        )
        .route(
            "/admin/v1/search-tools/{id}/grants/{grant_id}",
            delete(revoke::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<SearchToolError> for AdminError {
    fn from(error: SearchToolError) -> AdminError {
        match error {
            SearchToolError::NotFound => AdminError::not_found(),
            SearchToolError::Forbidden => AdminError::forbidden(),
            SearchToolError::InvalidName => AdminError::bad_request("`name` is not valid"),
            SearchToolError::UnknownProvider => AdminError::new(
                StatusCode::BAD_REQUEST,
                "unknown_provider",
                "`provider` is not served for search",
            ),
            SearchToolError::InvalidParams(reason) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_params",
                &reason.to_string(),
            ),
            SearchToolError::CredentialNotUsable => AdminError::new(
                StatusCode::BAD_REQUEST,
                "credential_not_usable",
                "the credential cannot be used by this tool",
            ),
            SearchToolError::Duplicate => AdminError::new(
                StatusCode::CONFLICT,
                "duplicate",
                "a search tool of this owner already uses the name",
            ),
            SearchToolError::VersionConflict => AdminError::version_conflict(),
            SearchToolError::Unavailable => AdminError::unavailable(),
        }
    }
}

fn tool_json(tool: &StoredSearchTool) -> Value {
    json!({
        "id": tool.id,
        "owner_org_id": tool.owner_org,
        "name": tool.name,
        "provider": tool.provider,
        "credential_id": tool.credential,
        "params": tool.params,
        "info": tool.info,
        "created_at": tool.created_at.to_string(),
        "updated_at": tool.updated_at.to_string(),
        "version": tool.version,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateBody {
    name: String,
    #[serde(default)]
    owner_org_id: Option<OrgId>,
    provider: String,
    #[serde(default)]
    credential_id: Option<CredentialId>,
    #[serde(default)]
    params: Map<String, Value>,
    #[serde(default)]
    info: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PutBody {
    provider: String,
    #[serde(default)]
    credential_id: Option<CredentialId>,
    #[serde(default)]
    params: Map<String, Value>,
    #[serde(default)]
    info: Map<String, Value>,
}

async fn list<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let tools = st.service.list(&caller.actor).await?;
    Ok(page.reply(tools, |tool| tool.id.to_string(), tool_json))
}

async fn providers<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    _caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&json!({"items": st.service.providers()})))
}

async fn create_tool<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateBody = json_body(&parts.headers, body).await?;
    let tool = st
        .service
        .create(
            &caller.actor,
            CreateSearchTool {
                owner_org: body.owner_org_id,
                name: body.name,
                provider: body.provider,
                credential: body.credential_id,
                params: body.params,
                info: body.info,
            },
        )
        .await?;
    Ok(created(&tool_json(&tool)))
}

async fn read<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SearchToolId = path_id(&id)?;
    let tool = st.service.get(&caller.actor, id).await?;
    Ok(ok(&tool_json(&tool)))
}

async fn put<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let id: SearchToolId = path_id(&id)?;
    let expected = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PutBody = json_body(&parts.headers, body).await?;
    st.service
        .update(
            &caller.actor,
            id,
            expected,
            SearchToolSettings {
                provider: body.provider,
                credential: body.credential_id,
                params: body.params,
                info: body.info,
            },
        )
        .await?;
    let tool = st.service.get(&caller.actor, id).await?;
    Ok(ok(&tool_json(&tool)))
}

async fn remove<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SearchToolId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GrantBody {
    kind: String,
    id: String,
}

fn grantee_of(body: &GrantBody) -> Result<Grantee, AdminError> {
    let bad = || AdminError::bad_request("`id` is not valid");
    match body.kind.as_str() {
        "org" => body
            .id
            .parse::<OrgId>()
            .map(Grantee::Org)
            .map_err(|_| bad()),
        "team" => body
            .id
            .parse::<TeamId>()
            .map(Grantee::Team)
            .map_err(|_| bad()),
        "project" => body
            .id
            .parse::<ProjectId>()
            .map(Grantee::Project)
            .map_err(|_| bad()),
        _ => Err(AdminError::bad_request("`kind` is not valid")),
    }
}

fn grantee_json(grantee: Grantee) -> Value {
    match grantee {
        Grantee::Org(id) => json!({"kind": "org", "id": id}),
        Grantee::Team(id) => json!({"kind": "team", "id": id}),
        Grantee::Project(id) => json!({"kind": "project", "id": id}),
    }
}

async fn grants<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SearchToolId = path_id(&id)?;
    let grants = st.service.grants(&caller.actor, id).await?;
    let items: Vec<Value> = grants
        .iter()
        .map(|grant| json!({"id": grant.id, "grantee": grantee_json(grant.grantee)}))
        .collect();
    Ok(ok(&json!({"items": items})))
}

async fn grant<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let id: SearchToolId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: GrantBody = json_body(&parts.headers, body).await?;
    let grantee = grantee_of(&body)?;
    let grant = st.service.grant(&caller.actor, id, grantee).await?;
    Ok(created(
        &json!({"id": grant, "grantee": grantee_json(grantee)}),
    ))
}

async fn revoke<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((id, grant_id)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let id: SearchToolId = path_id(&id)?;
    let grant_id: GrantId = path_id(&grant_id)?;
    st.service.revoke_grant(&caller.actor, id, grant_id).await?;
    Ok(no_content())
}
