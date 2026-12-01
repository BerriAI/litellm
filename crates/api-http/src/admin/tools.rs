//! `/admin/v1/tools` and `/admin/v1/mcp-tools` (design §8.10.7, §8.10.23; plan P7 Task 31): the
//! registry of the tools seen on MCP servers, the policy each carries, the overrides per key and
//! per team, and what a tool has cost. The use case decides who may do what.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::mcp::tool_registry::{
    OverrideTarget, SeenMcpTool, ToolDetail, ToolOverrideRow, ToolPolicy, ToolRegistryFlows,
    ToolRow, Uuid,
};
use litellm_domain::ids::{ApiKeyId, TeamId, ToolId};
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, no_content, ok, parsed, path_id, query_param};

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
        .route("/admin/v1/tools/{id}/logs", get(logs::<Au, S>))
        .route("/admin/v1/mcp-tools", get(mcp_tools::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn tool_json(tool: &ToolRow) -> Value {
    json!({
        "id": tool.id.to_string(),
        "name": tool.name,
        "kind": if tool.mcp_tool.is_some() { "mcp" } else { "function" },
        "server_id": tool.server.map(|server| server.to_string()),
        "owner_org": tool.owner_org.map(|org| org.to_string()),
        "policy": tool.policy.map(|p| json!({"policy": p.policy.name(), "version": p.version})),
    })
}

fn override_json(row: &ToolOverrideRow) -> Value {
    let (kind, id) = match row.target {
        OverrideTarget::Key(key) => ("key", key.to_string()),
        OverrideTarget::Team(team) => ("team", team.to_string()),
    };
    json!({
        "id": row.id.to_string(),
        "target": {"kind": kind, "id": id},
        "policy": row.policy.name(),
        "version": row.version,
    })
}

fn detail_json(detail: &ToolDetail) -> Value {
    let mut body = tool_json(&detail.tool);
    if let Some(map) = body.as_object_mut() {
        map.insert(
            "overrides".to_owned(),
            Value::Array(detail.overrides.iter().map(override_json).collect()),
        );
    }
    body
}

fn seen_json(tool: &SeenMcpTool) -> Value {
    json!({
        "id": tool.id.to_string(),
        "server_id": tool.server.to_string(),
        "server_owner_org": tool.server_owner.map(|org| org.to_string()),
        "name": tool.name,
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
    ok(&json!({"options": ToolPolicy::ALL.iter().map(ToolPolicy::name).collect::<Vec<_>>()}))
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
    Ok(ok(&json!({
        "policy": detail.tool.policy.map(|p| p.policy.name()),
        "version": detail.tool.policy.map(|p| p.version),
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyBody {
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
    let reply = json!({"policy": row.policy.name(), "version": row.version});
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OverrideBody {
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
    Ok(ok(&json!({
        "cost": spend.cost.to_string(),
        "requests": spend.requests,
    })))
}

/// The request logs of a tool come from the observability phase (P10); until it lands the page is
/// empty and says so, after the caller proved it may read the tool.
async fn logs<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ToolId = path_id(&id)?;
    st.service.get(&caller.actor, id).await?;
    Ok(ok(&json!({
        "items": [],
        "next_cursor": null,
        "source": "request_logs_not_available_until_observability",
    })))
}

async fn mcp_tools<Au: AdminAuthority, S: ToolRegistryFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let tools = st.service.mcp_tools(&caller.actor).await?;
    Ok(page.reply(tools, |tool| tool.id.to_string(), seen_json))
}
