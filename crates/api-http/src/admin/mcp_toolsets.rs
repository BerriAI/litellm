//! `/admin/v1/mcp-toolsets` (design §8.10.7; plan P7 Task 31): named sets of tools per server,
//! the unit a grant names and a route scope (`/toolset/{name}/mcp`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::StatusCode;
use litellm_app::mcp::toolsets::{McpToolsetRow, ToolsetError, ToolsetFlows};
use litellm_domain::ids::{McpServerId, McpToolsetId, OrgId};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, no_content, ok, parsed, path_id, query_param, shape};

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ToolsetFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-toolsets",
            get(list::<Au, S>).post(create_toolset::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-toolsets/{id}",
            get(read::<Au, S>)
                .put(replace::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<ToolsetError> for AdminError {
    fn from(error: ToolsetError) -> AdminError {
        match error {
            ToolsetError::Forbidden => AdminError::forbidden(),
            ToolsetError::NotFound => AdminError::not_found(),
            ToolsetError::Invalid => AdminError::bad_request("the toolset is not valid"),
            ToolsetError::NameTaken => AdminError::new(
                StatusCode::CONFLICT,
                "name_taken",
                "a toolset with this name already exists",
            ),
            ToolsetError::VersionConflict => AdminError::version_conflict(),
            ToolsetError::UnknownServer => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "unknown_server",
                "a listed server does not exist or is not visible to the toolset",
            ),
            ToolsetError::InUse => AdminError::new(
                StatusCode::CONFLICT,
                "toolset_in_use",
                "the toolset is still granted",
            ),
            ToolsetError::Unavailable => AdminError::unavailable(),
        }
    }
}

/// A toolset to create; `tools` maps a server id to the names of its tools in the set.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpToolsetCreateBody)]
pub(super) struct CreateBody {
    #[serde(default)]
    owner_org: Option<String>,
    name: String,
    #[serde(default)]
    tools: BTreeMap<String, BTreeSet<String>>,
}

/// The tools a toolset has from now on, by server id.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpToolsetReplaceBody)]
pub(super) struct ReplaceBody {
    tools: BTreeMap<String, BTreeSet<String>>,
}

/// A toolset: a named set of tools per server.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpToolsetView {
    pub id: String,
    pub owner_org: Option<String>,
    pub name: String,
    pub tools: BTreeMap<String, BTreeSet<String>>,
    pub version: u64,
}

fn tools_of(
    raw: BTreeMap<String, BTreeSet<String>>,
) -> Result<BTreeMap<McpServerId, BTreeSet<String>>, AdminError> {
    raw.into_iter()
        .map(|(server, tools)| Ok((parsed::<McpServerId>(&server, "tools")?, tools)))
        .collect()
}

fn row_json(row: &McpToolsetRow) -> Value {
    shape(&McpToolsetView {
        id: row.id.to_string(),
        owner_org: row.owner_org.map(|org| org.to_string()),
        name: row.name.clone(),
        tools: row
            .tools
            .tools
            .iter()
            .map(|(server, tools)| (server.to_string(), tools.clone()))
            .collect(),
        version: row.version,
    })
}

async fn list<Au: AdminAuthority, S: ToolsetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let owner: Option<OrgId> = query_param(&query, "org_id")?;
    let rows = st.service.list(&caller.actor, owner).await?;
    Ok(page.reply(rows, |row| row.id.to_string(), row_json))
}

async fn read<Au: AdminAuthority, S: ToolsetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpToolsetId = path_id(&id)?;
    Ok(ok(&row_json(&st.service.get(&caller.actor, id).await?)))
}

async fn create_toolset<Au: AdminAuthority, S: ToolsetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let body: CreateBody = json_body(&parts.headers, body).await?;
    let owner = body
        .owner_org
        .as_deref()
        .map(|raw| parsed::<OrgId>(raw, "owner_org"))
        .transpose()?;
    let id = st
        .service
        .create(&caller.actor, owner, body.name, tools_of(body.tools)?)
        .await?;
    Ok(created(&row_json(
        &st.service.get(&caller.actor, id).await?,
    )))
}

async fn replace<Au: AdminAuthority, S: ToolsetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    request: Request,
) -> Result<Response, AdminError> {
    let id: McpToolsetId = path_id(&id)?;
    let version = if_match.require()?;
    let (parts, body) = request.into_parts();
    let body: ReplaceBody = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .replace_tools(&caller.actor, id, version, tools_of(body.tools)?)
        .await?;
    Ok(ok(&row_json(&row)))
}

async fn remove<Au: AdminAuthority, S: ToolsetFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpToolsetId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}
