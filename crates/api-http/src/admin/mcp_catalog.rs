//! `/admin/v1/mcp-grants`, `/admin/v1/mcp-permissions` and `/admin/v1/mcp-tool-prices` (design
//! §8.10.7, §8.10.16; plan P7 Task 31): who reaches which MCP servers and what a tool call costs.
//! The use cases decide who may do what; this module only reads bodies and shows rows.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::StatusCode;
use litellm_app::mcp::access::{CatalogAdminError, GrantFlows, GrantResource, GrantRow, Grantee};
use litellm_app::mcp::permissions::{
    PermissionFlows, StoredPermissions, SubjectRef, ToolPriceFlows, ToolPriceRow,
};
use litellm_domain::ids::{
    AccessGroupId, GrantId, McpServerId, McpToolsetId, OrgId, ProjectId, TeamId,
};
use litellm_domain::mcp::permission::{McpPermissionSet, TriState};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, no_content, ok, parsed, path_id, query_param, shape};

impl From<CatalogAdminError> for AdminError {
    fn from(error: CatalogAdminError) -> AdminError {
        let message = error.to_string();
        let unprocessable =
            |code: &'static str| AdminError::new(StatusCode::UNPROCESSABLE_ENTITY, code, &message);
        let conflict = |code: &'static str| AdminError::new(StatusCode::CONFLICT, code, &message);
        match error {
            CatalogAdminError::Forbidden => AdminError::forbidden(),
            CatalogAdminError::NotFound => AdminError::not_found(),
            CatalogAdminError::Invalid => AdminError::bad_request("the request is not valid"),
            CatalogAdminError::NameTaken => conflict("name_taken"),
            CatalogAdminError::VersionConflict => AdminError::version_conflict(),
            CatalogAdminError::UnknownServer => unprocessable("unknown_server"),
            CatalogAdminError::UnknownToolset => unprocessable("unknown_toolset"),
            CatalogAdminError::InUse => conflict("in_use"),
            CatalogAdminError::UnknownGrantee => unprocessable("unknown_grantee"),
            CatalogAdminError::Duplicate => conflict("already_exists"),
            CatalogAdminError::OutOfScope => unprocessable("out_of_scope"),
            CatalogAdminError::WidensUpperLayer => unprocessable("widens_upper_layer"),
            CatalogAdminError::Unavailable => AdminError::unavailable(),
        }
    }
}

pub fn grants_router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: GrantFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-grants",
            get(list_grants::<Au, S>).post(create_grant::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-grants/{id}",
            axum::routing::delete(remove_grant::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

pub fn permissions_router<Au, S>(
    auth: Au,
    service: Arc<S>,
    edge: crate::session::PublicEdge,
) -> Router
where
    Au: AdminAuthority,
    S: PermissionFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-permissions/{subject_kind}/{subject_id}",
            get(read_permissions::<Au, S>)
                .put(put_permissions::<Au, S>)
                .delete(remove_permissions::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

pub fn tool_prices_router<Au, S>(
    auth: Au,
    service: Arc<S>,
    edge: crate::session::PublicEdge,
) -> Router
where
    Au: AdminAuthority,
    S: ToolPriceFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-tool-prices",
            get(list_prices::<Au, S>)
                .put(put_price::<Au, S>)
                .delete(remove_price::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn server_set(raw: &[String], field: &str) -> Result<BTreeSet<McpServerId>, AdminError> {
    raw.iter().map(|id| parsed(id, field)).collect()
}

// ---------------------------------------------------------------------------------------------
// Grants
// ---------------------------------------------------------------------------------------------

/// The resource and grantee a grant body names; each side names exactly one.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpGrantBody)]
pub(super) struct GrantBody {
    #[serde(default)]
    mcp_server_id: Option<String>,
    #[serde(default)]
    mcp_toolset_id: Option<String>,
    #[serde(default)]
    access_group_id: Option<String>,
    #[serde(default)]
    org_id: Option<String>,
    #[serde(default)]
    team_id: Option<String>,
    #[serde(default)]
    project_id: Option<String>,
}

fn one_of<T>(candidates: Vec<Option<T>>, what: &str) -> Result<Option<T>, AdminError> {
    let mut named = candidates.into_iter().flatten();
    let first = named.next();
    match named.next() {
        None => Ok(first),
        Some(_) => Err(AdminError::bad_request(&format!("name exactly one {what}"))),
    }
}

fn resource_of(
    server: Option<&str>,
    toolset: Option<&str>,
    group: Option<&str>,
) -> Result<Option<GrantResource>, AdminError> {
    one_of(
        vec![
            server
                .map(|raw| parsed::<McpServerId>(raw, "mcp_server_id").map(GrantResource::Server))
                .transpose()?,
            toolset
                .map(|raw| {
                    parsed::<McpToolsetId>(raw, "mcp_toolset_id").map(GrantResource::Toolset)
                })
                .transpose()?,
            group
                .map(|raw| {
                    parsed::<AccessGroupId>(raw, "access_group_id").map(GrantResource::AccessGroup)
                })
                .transpose()?,
        ],
        "resource",
    )
}

fn grantee_of(
    org: Option<&str>,
    team: Option<&str>,
    project: Option<&str>,
) -> Result<Option<Grantee>, AdminError> {
    one_of(
        vec![
            org.map(|raw| parsed::<OrgId>(raw, "org_id").map(Grantee::Org))
                .transpose()?,
            team.map(|raw| parsed::<TeamId>(raw, "team_id").map(Grantee::Team))
                .transpose()?,
            project
                .map(|raw| parsed::<ProjectId>(raw, "project_id").map(Grantee::Project))
                .transpose()?,
        ],
        "grantee",
    )
}

/// What a grant names on either side: `kind` is `mcp_server`, `mcp_toolset` or `access_group` for
/// a resource, `org`, `team` or `project` for a grantee.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpGrantTargetView {
    pub kind: String,
    pub id: String,
}

/// A grant of an MCP server, toolset or access group to an organization, team or project.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpGrantView {
    pub id: String,
    pub resource: McpGrantTargetView,
    pub grantee: McpGrantTargetView,
    pub grantee_org: String,
    pub resource_owner: Option<String>,
}

fn grant_json(row: &GrantRow) -> Value {
    let (resource_kind, resource_id) = match row.resource {
        GrantResource::Server(id) => ("mcp_server", id.to_string()),
        GrantResource::Toolset(id) => ("mcp_toolset", id.to_string()),
        GrantResource::AccessGroup(id) => ("access_group", id.to_string()),
    };
    let (grantee_kind, grantee_id) = match row.grantee {
        Grantee::Org(id) => ("org", id.to_string()),
        Grantee::Team(id) => ("team", id.to_string()),
        Grantee::Project(id) => ("project", id.to_string()),
    };
    shape(&McpGrantView {
        id: row.id.to_string(),
        resource: McpGrantTargetView {
            kind: resource_kind.to_owned(),
            id: resource_id,
        },
        grantee: McpGrantTargetView {
            kind: grantee_kind.to_owned(),
            id: grantee_id,
        },
        grantee_org: row.grantee_org.to_string(),
        resource_owner: row.resource_owner.map(|org| org.to_string()),
    })
}

async fn list_grants<Au: AdminAuthority, S: GrantFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let server: Option<String> = query_param(&query, "mcp_server_id")?;
    let toolset: Option<String> = query_param(&query, "mcp_toolset_id")?;
    let group: Option<String> = query_param(&query, "access_group_id")?;
    let grantee_org: Option<OrgId> = query_param(&query, "org_id")?;
    let resource = resource_of(server.as_deref(), toolset.as_deref(), group.as_deref())?;
    let rows = st
        .service
        .list(&caller.actor, resource, grantee_org)
        .await?;
    Ok(page.reply(rows, |row| row.id.to_string(), grant_json))
}

async fn create_grant<Au: AdminAuthority, S: GrantFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let body: GrantBody = json_body(&parts.headers, body).await?;
    let resource = resource_of(
        body.mcp_server_id.as_deref(),
        body.mcp_toolset_id.as_deref(),
        body.access_group_id.as_deref(),
    )?
    .ok_or_else(|| AdminError::bad_request("name the resource to grant"))?;
    let grantee = grantee_of(
        body.org_id.as_deref(),
        body.team_id.as_deref(),
        body.project_id.as_deref(),
    )?
    .ok_or_else(|| AdminError::bad_request("name the grantee"))?;
    let row = st.service.create(&caller.actor, resource, grantee).await?;
    Ok(created(&grant_json(&row)))
}

async fn remove_grant<Au: AdminAuthority, S: GrantFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: GrantId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}

// ---------------------------------------------------------------------------------------------
// Permissions
// ---------------------------------------------------------------------------------------------

/// A tool of a server that is blocked.
#[derive(Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct McpBlockedTool {
    pub server: String,
    pub tool: String,
}

/// A permission row as written: an absent or null whitelist inherits the layer above. `tool_allow`
/// maps a server id to its allowed tool names; `tool_search` is on, off or (absent) inherited.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpPermissionsBody)]
pub(super) struct PermissionsBody {
    #[serde(default)]
    servers: Option<Vec<String>>,
    #[serde(default)]
    toolsets: Option<Vec<String>>,
    #[serde(default)]
    tool_allow: Option<BTreeMap<String, BTreeSet<String>>>,
    #[serde(default)]
    tool_block: Vec<McpBlockedTool>,
    #[serde(default)]
    tool_search: Option<bool>,
}

/// A permission row as stored; `null` members inherit the layer above.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpPermissionsView {
    pub servers: Option<Vec<String>>,
    pub toolsets: Option<Vec<String>>,
    pub tool_allow: Option<BTreeMap<String, BTreeSet<String>>>,
    pub tool_block: Vec<McpBlockedTool>,
    pub tool_search: Option<bool>,
    pub version: u64,
}

fn subject_of(kind: &str, id: &str) -> Result<SubjectRef, AdminError> {
    SubjectRef::parse(kind, id).ok_or_else(AdminError::not_found)
}

fn permission_set_of(body: PermissionsBody) -> Result<McpPermissionSet, AdminError> {
    Ok(McpPermissionSet {
        servers: body
            .servers
            .map(|ids| server_set(&ids, "servers"))
            .transpose()?,
        toolsets: body
            .toolsets
            .map(|ids| {
                ids.iter()
                    .map(|id| parsed::<McpToolsetId>(id, "toolsets"))
                    .collect::<Result<BTreeSet<_>, _>>()
            })
            .transpose()?,
        tool_allow: body
            .tool_allow
            .map(|map| {
                map.into_iter()
                    .map(|(server, tools)| {
                        Ok((parsed::<McpServerId>(&server, "tool_allow")?, tools))
                    })
                    .collect::<Result<BTreeMap<_, _>, AdminError>>()
            })
            .transpose()?,
        tool_block: body
            .tool_block
            .into_iter()
            .map(|blocked: McpBlockedTool| {
                Ok((
                    parsed::<McpServerId>(&blocked.server, "tool_block")?,
                    blocked.tool,
                ))
            })
            .collect::<Result<BTreeSet<_>, AdminError>>()?,
        tool_search: match body.tool_search {
            None => TriState::Inherit,
            Some(true) => TriState::On,
            Some(false) => TriState::Off,
        },
    })
}

fn permissions_json(row: &StoredPermissions) -> Value {
    let set = &row.set;
    shape(&McpPermissionsView {
        servers: set
            .servers
            .as_ref()
            .map(|s| s.iter().map(ToString::to_string).collect()),
        toolsets: set
            .toolsets
            .as_ref()
            .map(|s| s.iter().map(ToString::to_string).collect()),
        tool_allow: set.tool_allow.as_ref().map(|map| {
            map.iter()
                .map(|(server, tools)| (server.to_string(), tools.clone()))
                .collect()
        }),
        tool_block: set
            .tool_block
            .iter()
            .map(|(server, tool)| McpBlockedTool {
                server: server.to_string(),
                tool: tool.clone(),
            })
            .collect(),
        tool_search: match set.tool_search {
            TriState::Inherit => None,
            TriState::On => Some(true),
            TriState::Off => Some(false),
        },
        version: row.version,
    })
}

async fn read_permissions<Au: AdminAuthority, S: PermissionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((kind, id)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let subject = subject_of(&kind, &id)?;
    match st.service.get(&caller.actor, subject).await? {
        Some(row) => Ok(ok(&permissions_json(&row))),
        None => Err(AdminError::not_found()),
    }
}

/// Without `If-Match` the row is created; with it the row is replaced at that version.
async fn put_permissions<Au: AdminAuthority, S: PermissionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((kind, id)): Path<(String, String)>,
    if_match: IfMatch,
    request: Request,
) -> Result<Response, AdminError> {
    let subject = subject_of(&kind, &id)?;
    let (parts, body) = request.into_parts();
    let body: PermissionsBody = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .put(&caller.actor, subject, permission_set_of(body)?, if_match.0)
        .await?;
    let reply = permissions_json(&row);
    Ok(if if_match.0.is_some() {
        ok(&reply)
    } else {
        created(&reply)
    })
}

async fn remove_permissions<Au: AdminAuthority, S: PermissionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((kind, id)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let subject = subject_of(&kind, &id)?;
    st.service.delete(&caller.actor, subject).await?;
    Ok(no_content())
}

// ---------------------------------------------------------------------------------------------
// Tool prices
// ---------------------------------------------------------------------------------------------

/// The price of one call of a tool (`*` names every tool of the server without its own price).
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpToolPriceBody)]
pub(super) struct PriceBody {
    server_id: String,
    tool: String,
    /// The price of one call as a decimal string, so no precision is lost.
    unit_price: String,
}

/// A tool price; the amount is a decimal string.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpToolPriceView {
    pub server_id: String,
    pub tool: String,
    pub unit_price: String,
}

fn price_json(row: &ToolPriceRow) -> Value {
    shape(&McpToolPriceView {
        server_id: row.server.to_string(),
        tool: row.tool.clone(),
        unit_price: row.unit_price.amount().to_string(),
    })
}

fn required_query<T: std::str::FromStr>(
    query: &Option<String>,
    name: &str,
) -> Result<T, AdminError> {
    query_param(query, name)?
        .ok_or_else(|| AdminError::bad_request(&format!("`{name}` is required")))
}

async fn list_prices<Au: AdminAuthority, S: ToolPriceFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let server: McpServerId = required_query(&query, "server_id")?;
    let rows = st.service.list(&caller.actor, server).await?;
    Ok(page.reply(rows, |row| row.tool.clone(), price_json))
}

async fn put_price<Au: AdminAuthority, S: ToolPriceFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let body: PriceBody = json_body(&parts.headers, body).await?;
    let server: McpServerId = parsed(&body.server_id, "server_id")?;
    let unit_price: Decimal = body
        .unit_price
        .parse()
        .map_err(|_| AdminError::bad_request("`unit_price` is not a decimal number"))?;
    let row = st
        .service
        .put(&caller.actor, server, body.tool, unit_price)
        .await?;
    Ok(ok(&price_json(&row)))
}

async fn remove_price<Au: AdminAuthority, S: ToolPriceFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let server: McpServerId = required_query(&query, "server_id")?;
    let tool: String = required_query(&query, "tool")?;
    st.service.delete(&caller.actor, server, tool).await?;
    Ok(no_content())
}
