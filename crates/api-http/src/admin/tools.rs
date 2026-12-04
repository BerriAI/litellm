//! `/admin/v1/tools` and `/admin/v1/mcp-tools` (design §8.10.7, §8.10.23; plan P7 Task 31): the
//! registry of the tools seen on MCP servers, the policy each carries, the overrides per key and
//! per team, and what a tool has cost. The use case decides who may do what.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::admin::request_logs::{ListRequest, LogFilter, RequestLogFlows};
use litellm_app::mcp::tool_registry::{
    OverrideTarget, SeenMcpTool, ToolDetail, ToolOverrideRow, ToolPolicy, ToolRegistryFlows,
    ToolRow, Uuid,
};
use litellm_domain::ids::{ApiKeyId, TeamId, ToolId};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::request_logs;
use super::{created, no_content, ok, parsed, path_id, query_param, shape};

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ToolRegistryFlows,
{
    Router::new()
        .route("/admin/v1/tools", get(list::<Au, S>))
        .route("/admin/v1/tools/policy-options", get(policy_options))
        .route("/admin/v1/tools/{id}", get(read::<Au, S>))
        .route(
            "/admin/v1/tools/{id}/policy",
            get(read_policy::<Au, S>).put(set_policy::<Au, S>),
        )
        .route(
            "/admin/v1/tools/{id}/overrides",
            get(list_overrides::<Au, S>).post(put_override::<Au, S>),
        )
        .route(
            "/admin/v1/tools/{id}/overrides/{override_id}",
            axum::routing::delete(remove_override::<Au, S>),
        )
        .route("/admin/v1/tools/{id}/spend", get(spend::<Au, S>))
        .route("/admin/v1/mcp-tools", get(mcp_tools::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// The policy a tool carries and the version a later write sends in `If-Match`.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ToolPolicyState {
    pub policy: String,
    pub version: u64,
}

/// What the override of a key or a team applies to: `kind` is `key` or `team`.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ToolOverrideTargetView {
    pub kind: String,
    pub id: String,
}

/// The policy a key or a team has for a tool in place of the tool's own.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ToolOverrideView {
    pub id: String,
    pub target: ToolOverrideTargetView,
    pub policy: String,
    pub version: u64,
}

/// A tool of the registry: an MCP tool seen on a server (`kind` `mcp`) or a function tool. The
/// detail also lists its `overrides`.
#[derive(Serialize, utoipa::ToSchema)]
pub struct RegistryToolView {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub server_id: Option<String>,
    pub owner_org: Option<String>,
    pub policy: Option<ToolPolicyState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overrides: Option<Vec<ToolOverrideView>>,
}

/// The policy of a tool, `null` while none is set.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ToolPolicyReply {
    pub policy: Option<String>,
    pub version: Option<u64>,
}

/// The values a tool policy takes.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ToolPolicyOptionsReply {
    pub options: Vec<String>,
}

/// What a tool has cost: a decimal string and the number of requests.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ToolSpendReply {
    pub cost: String,
    pub requests: u64,
}

/// The request logs of the calls of a tool: the rows of `GET /admin/v1/request-logs`, filtered to the
/// tool, a keyset page.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ToolLogsReply {
    #[schema(value_type = Vec<Object>)]
    pub items: Vec<Value>,
    pub next_cursor: Option<String>,
}

/// An MCP tool seen on a live server.
#[derive(Serialize, utoipa::ToSchema)]
pub struct SeenMcpToolView {
    pub id: String,
    pub server_id: String,
    pub server_owner_org: Option<String>,
    pub name: String,
}

fn tool_view(tool: &ToolRow) -> RegistryToolView {
    RegistryToolView {
        id: tool.id.to_string(),
        name: tool.name.clone(),
        kind: if tool.mcp_tool.is_some() {
            "mcp"
        } else {
            "function"
        }
        .to_owned(),
        server_id: tool.server.map(|server| server.to_string()),
        owner_org: tool.owner_org.map(|org| org.to_string()),
        policy: tool.policy.map(|p| ToolPolicyState {
            policy: p.policy.name().to_owned(),
            version: p.version,
        }),
        overrides: None,
    }
}

fn tool_json(tool: &ToolRow) -> Value {
    shape(&tool_view(tool))
}

fn override_view(row: &ToolOverrideRow) -> ToolOverrideView {
    let (kind, id) = match row.target {
        OverrideTarget::Key(key) => ("key", key.to_string()),
        OverrideTarget::Team(team) => ("team", team.to_string()),
    };
    ToolOverrideView {
        id: row.id.to_string(),
        target: ToolOverrideTargetView {
            kind: kind.to_owned(),
            id,
        },
        policy: row.policy.name().to_owned(),
        version: row.version,
    }
}

fn override_json(row: &ToolOverrideRow) -> Value {
    shape(&override_view(row))
}

fn detail_json(detail: &ToolDetail) -> Value {
    let mut view = tool_view(&detail.tool);
    view.overrides = Some(detail.overrides.iter().map(override_view).collect());
    shape(&view)
}

fn seen_json(tool: &SeenMcpTool) -> Value {
    shape(&SeenMcpToolView {
        id: tool.id.to_string(),
        server_id: tool.server.to_string(),
        server_owner_org: tool.server_owner.map(|org| org.to_string()),
        name: tool.name.clone(),
    })
}

fn policy_of(raw: &str) -> Result<ToolPolicy, AdminError> {
    ToolPolicy::parse(raw).ok_or_else(|| AdminError::bad_request("`policy` is not valid"))
}

async fn list<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let name: Option<String> = query_param(&query, "name")?;
    let rows = st.service.list(&caller.actor, name).await?;
    Ok(page.reply(rows, |row| row.id.to_string(), tool_json))
}

/// The values a tool policy takes, for a console to offer.
async fn policy_options() -> Response {
    ok(&shape(&ToolPolicyOptionsReply {
        options: ToolPolicy::ALL
            .iter()
            .map(|policy| policy.name().to_owned())
            .collect(),
    }))
}

async fn read<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ToolId = path_id(&id)?;
    Ok(ok(&detail_json(&st.service.get(&caller.actor, id).await?)))
}

async fn read_policy<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ToolId = path_id(&id)?;
    let detail = st.service.get(&caller.actor, id).await?;
    Ok(ok(&shape(&ToolPolicyReply {
        policy: detail.tool.policy.map(|p| p.policy.name().to_owned()),
        version: detail.tool.policy.map(|p| p.version),
    })))
}

/// A tool policy by name (see `GET /admin/v1/tools/policy-options`).
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ToolPolicyBody)]
pub(super) struct PolicyBody {
    policy: String,
}

/// Without `If-Match` the tool's policy is set the first time; with it, replaced at that version.
async fn set_policy<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    request: Request,
) -> Result<Response, AdminError> {
    let id: ToolId = path_id(&id)?;
    let (parts, body) = request.into_parts();
    let body: PolicyBody = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .set_policy(&caller.actor, id, policy_of(&body.policy)?, if_match.0)
        .await?;
    let reply = shape(&ToolPolicyReply {
        policy: Some(row.policy.name().to_owned()),
        version: Some(row.version),
    });
    Ok(if if_match.0.is_some() {
        ok(&reply)
    } else {
        created(&reply)
    })
}

async fn list_overrides<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    page: Page,
) -> Result<Response, AdminError> {
    let id: ToolId = path_id(&id)?;
    let detail = st.service.get(&caller.actor, id).await?;
    Ok(page.reply(detail.overrides, |row| row.id.to_string(), override_json))
}

/// An override of a tool's policy for exactly one of a key (`key_id`) and a team (`team_id`).
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ToolOverrideBody)]
pub(super) struct OverrideBody {
    #[serde(default)]
    key_id: Option<String>,
    #[serde(default)]
    team_id: Option<String>,
    policy: String,
}

async fn put_override<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, AdminError> {
    let id: ToolId = path_id(&id)?;
    let (parts, body) = request.into_parts();
    let body: OverrideBody = json_body(&parts.headers, body).await?;
    let target = match (body.key_id.as_deref(), body.team_id.as_deref()) {
        (Some(key), None) => OverrideTarget::Key(parsed::<ApiKeyId>(key, "key_id")?),
        (None, Some(team)) => OverrideTarget::Team(parsed::<TeamId>(team, "team_id")?),
        _ => {
            return Err(AdminError::bad_request(
                "name exactly one of `key_id`, `team_id`",
            ));
        }
    };
    let row = st
        .service
        .put_override(&caller.actor, id, target, policy_of(&body.policy)?)
        .await?;
    Ok(created(&override_json(&row)))
}

async fn remove_override<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((id, override_id)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let id: ToolId = path_id(&id)?;
    let override_id: Uuid = override_id.parse().map_err(|_| AdminError::not_found())?;
    st.service
        .delete_override(&caller.actor, id, override_id)
        .await?;
    Ok(no_content())
}

async fn spend<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ToolId = path_id(&id)?;
    let spend = st.service.spend(&caller.actor, id).await?;
    Ok(ok(&shape(&ToolSpendReply {
        cost: spend.cost.to_string(),
        requests: spend.requests,
    })))
}

/// What the tool logs route reads: the registry (to prove the caller may read the tool and to
/// name its calls) and the request log (which applies the caller's visible scope).
pub struct ToolLogs<S, L> {
    tools: Arc<S>,
    logs: Arc<L>,
}

/// `GET /admin/v1/tools/{id}/logs`, the request logs of one tool's calls (design §8.26.5): the
/// same `from`/`to` window (at most 31 days), cursor, limit and visible scope as
/// `GET /admin/v1/request-logs`, narrowed to the tool's name, its server when it has one and its
/// organization when it has one. A tool the caller cannot read is a 404, as for every tool route.
pub fn logs_router<Au, S, L>(
    auth: Au,
    tools: Arc<S>,
    logs: Arc<L>,
    edge: crate::session::PublicEdge,
) -> Router
where
    Au: AdminAuthority,
    S: ToolRegistryFlows,
    L: RequestLogFlows,
{
    Router::new()
        .route("/admin/v1/tools/{id}/logs", get(logs_of::<Au, S, L>))
        .with_state(Group {
            auth,
            service: Arc::new(ToolLogs { tools, logs }),
            edge,
        })
}

async fn logs_of<Au: AdminAuthority, S: ToolRegistryFlows, L: RequestLogFlows>(
    State(st): State<Group<Au, ToolLogs<S, L>>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let id: ToolId = path_id(&id)?;
    let tool = st.service.tools.get(&caller.actor, id).await?.tool;
    let from = request_logs::timestamp(&query, "from")?
        .ok_or_else(|| AdminError::bad_request("`from` is required"))?;
    let to = request_logs::timestamp(&query, "to")?
        .ok_or_else(|| AdminError::bad_request("`to` is required"))?;
    let page = st
        .service
        .logs
        .list(
            &caller.actor,
            ListRequest {
                from,
                to,
                filter: LogFilter {
                    tool: Some(tool.name),
                    mcp_server_id: tool.server.map(|server| server.ulid()),
                    org_id: tool.owner_org.map(|org| org.ulid()),
                    ..LogFilter::default()
                },
                me: false,
                cursor: request_logs::cursor_of(&query)?,
                limit: request_logs::limit_of(&query)?,
            },
        )
        .await?;
    Ok(ok(&request_logs::page_json(&page)))
}

async fn mcp_tools<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let tools = st.service.mcp_tools(&caller.actor).await?;
    Ok(page.reply(tools, |tool| tool.id.to_string(), seen_json))
}
