//! `/admin/v1/claude-code-plugins` (design §8.23.16, §8.23.26): the marketplace registry. A plugin
//! is metadata and a source reference; the gateway never fetches plugin files. Creating, replacing,
//! enabling, disabling and deleting a global plugin is a platform administrator's, a private
//! plugin's its organization administrator's. Replacing and toggling carry `If-Match`.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use litellm_app::platform::claude_code_marketplace::ClaudeCodePlugin;
use litellm_app::platform::claude_code_marketplace::{
    NewPlugin, PluginAdminFlows, PluginError, PluginSubmission,
};
use litellm_domain::ids::{ClaudeCodePluginId, OrgId};
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, no_content, ok, path_id, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: PluginAdminFlows,
{
    Router::new()
        .route(
            "/admin/v1/claude-code-plugins",
            get(list::<Au, S>).post(create::<Au, S>),
        )
        .route(
            "/admin/v1/claude-code-plugins/{id}",
            get(read::<Au, S>)
                .put(replace::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .route(
            "/admin/v1/claude-code-plugins/{id}/enable",
            post(enable::<Au, S>),
        )
        .route(
            "/admin/v1/claude-code-plugins/{id}/disable",
            post(disable::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<PluginError> for AdminError {
    fn from(error: PluginError) -> AdminError {
        match error {
            PluginError::NotFound => AdminError::not_found(),
            PluginError::Forbidden => AdminError::forbidden(),
            PluginError::Invalid(issue) => AdminError::bad_request(&issue.to_string()),
            PluginError::InvalidField => {
                AdminError::bad_request("a text field is empty or too long")
            }
            PluginError::Duplicate => AdminError::new(
                StatusCode::CONFLICT,
                "duplicate",
                "a plugin of this owner already uses the name",
            ),
            PluginError::VersionConflict => AdminError::version_conflict(),
            PluginError::Unavailable => AdminError::unavailable(),
        }
    }
}

/// A marketplace plugin. `plugin_version` is the plugin's own version, `version` the row's (what
/// `If-Match` names).
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ClaudeCodePluginView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub plugin_version: Option<String>,
    pub description: Option<String>,
    #[schema(value_type = Object)]
    pub manifest: Value,
    pub enabled: bool,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}

fn plugin_json(plugin: &ClaudeCodePlugin) -> Value {
    shape(&ClaudeCodePluginView {
        id: plugin.id.to_string(),
        owner_org_id: plugin.owner_org.map(|org| org.to_string()),
        name: plugin.name.clone(),
        plugin_version: plugin.plugin_version.clone(),
        description: plugin.description.clone(),
        manifest: plugin.manifest.clone(),
        enabled: plugin.enabled,
        created_at: plugin.created_at.to_string(),
        updated_at: plugin.updated_at.to_string(),
        version: plugin.version,
    })
}

fn yes() -> bool {
    true
}

/// The body of a registration.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ClaudeCodePluginBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    name: String,
    #[serde(default)]
    plugin_version: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[schema(value_type = Object)]
    manifest: Value,
    #[serde(default = "yes")]
    enabled: bool,
}

/// The body of a replacement: every mutable field, the owner and the name never change.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ClaudeCodePluginReplaceBody {
    #[serde(default)]
    plugin_version: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[schema(value_type = Object)]
    manifest: Value,
    #[serde(default = "yes")]
    enabled: bool,
}

async fn list<Au: AdminAuthority, S: PluginAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let plugins = st.service.list(&caller.actor).await?;
    Ok(page.reply(plugins, |plugin| plugin.id.to_string(), plugin_json))
}

async fn create<Au: AdminAuthority, S: PluginAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: ClaudeCodePluginBody = json_body(&parts.headers, body).await?;
    let plugin = st
        .service
        .create(
            &caller.actor,
            NewPlugin {
                owner_org: body.owner_org_id,
                name: body.name,
                plugin: PluginSubmission {
                    plugin_version: body.plugin_version,
                    description: body.description,
                    manifest: body.manifest,
                    enabled: body.enabled,
                },
            },
        )
        .await?;
    Ok(created(&plugin_json(&plugin)))
}

async fn read<Au: AdminAuthority, S: PluginAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ClaudeCodePluginId = path_id(&id)?;
    let plugin = st.service.get(&caller.actor, id).await?;
    Ok(ok(&plugin_json(&plugin)))
}

async fn replace<Au: AdminAuthority, S: PluginAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let id: ClaudeCodePluginId = path_id(&id)?;
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: ClaudeCodePluginReplaceBody = json_body(&parts.headers, body).await?;
    let plugin = st
        .service
        .replace(
            &caller.actor,
            id,
            version,
            PluginSubmission {
                plugin_version: body.plugin_version,
                description: body.description,
                manifest: body.manifest,
                enabled: body.enabled,
            },
        )
        .await?;
    Ok(ok(&plugin_json(&plugin)))
}

async fn toggle<Au: AdminAuthority, S: PluginAdminFlows>(
    st: &Group<Au, S>,
    caller: &AdminCaller,
    id: &str,
    if_match: IfMatch,
    enabled: bool,
) -> Result<Response, AdminError> {
    let id: ClaudeCodePluginId = path_id(id)?;
    let version = if_match.require()?;
    let plugin = st
        .service
        .set_enabled(&caller.actor, id, version, enabled)
        .await?;
    Ok(ok(&plugin_json(&plugin)))
}

async fn enable<Au: AdminAuthority, S: PluginAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
) -> Result<Response, AdminError> {
    toggle(&st, &caller, &id, if_match, true).await
}

async fn disable<Au: AdminAuthority, S: PluginAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
) -> Result<Response, AdminError> {
    toggle(&st, &caller, &id, if_match, false).await
}

async fn remove<Au: AdminAuthority, S: PluginAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ClaudeCodePluginId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}
