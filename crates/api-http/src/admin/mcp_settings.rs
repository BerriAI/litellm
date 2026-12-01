//! `/admin/v1/mcp-settings/semantic-filter` and
//! `/admin/v1/organizations/{id}/mcp-settings/semantic-filter` (design §8.10.11; plan P7 Task 24):
//! the platform document of semantic tool discovery and the override of one organization. The use
//! case decides who reads and who writes; a write carries the version last read in `If-Match`
//! (absent before the first write).

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::StatusCode;
use litellm_app::mcp::settings::{
    OrgSemanticSettings, PlatformSemanticSettings, Section, SectionFlows, SectionView,
    SettingsError, SettingsFlows,
};
use litellm_domain::ids::OrgId;
use litellm_domain::mcp::semantic::{SemanticFilterOverride, SemanticFilterSettings};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, json_body};
use super::{ok, path_id, shape};

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SettingsFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-settings/semantic-filter",
            get(read_platform::<Au, S>).put(write_platform::<Au, S>),
        )
        .route(
            "/admin/v1/organizations/{id}/mcp-settings/semantic-filter",
            get(read_org::<Au, S>).put(write_org::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<SettingsError> for AdminError {
    fn from(error: SettingsError) -> AdminError {
        match error {
            SettingsError::Forbidden => AdminError::forbidden(),
            SettingsError::NotFound => AdminError::not_found(),
            SettingsError::Invalid(reason) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_settings",
                "the settings are not valid",
            )
            .with_details(json!({"reason": reason.to_string()})),
            SettingsError::Rejected(reason) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_settings",
                "the settings are not valid",
            )
            .with_details(json!({"reason": reason})),
            SettingsError::VersionConflict => AdminError::new(
                StatusCode::PRECONDITION_FAILED,
                "version_conflict",
                "the settings changed since they were read",
            ),
            SettingsError::Unreadable => AdminError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "settings_unreadable",
                "the stored settings are unreadable",
            ),
            SettingsError::Unavailable => AdminError::unavailable(),
        }
    }
}

fn platform_json(view: &PlatformSemanticSettings) -> Value {
    shape(&PlatformSemanticReply {
        settings: shape(&view.settings),
        version: view.version,
    })
}

fn org_json(view: &OrgSemanticSettings) -> Value {
    shape(&OrgSemanticReply {
        over: shape(&view.over),
        effective: shape(&view.effective),
        version: view.version,
    })
}

async fn read_platform<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&platform_json(
        &st.service.platform(&caller.actor).await?,
    )))
}

async fn write_platform<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    if_match: IfMatch,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let settings: SemanticFilterSettings = json_body(&parts.headers, body).await?;
    let saved = st
        .service
        .put_platform(&caller.actor, settings, if_match.0)
        .await?;
    Ok(ok(&platform_json(&saved)))
}

async fn read_org<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let org: OrgId = path_id(&id)?;
    Ok(ok(&org_json(&st.service.org(&caller.actor, org).await?)))
}

async fn write_org<Au: AdminAuthority, S: SettingsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    request: Request,
) -> Result<Response, AdminError> {
    let org: OrgId = path_id(&id)?;
    let (parts, body) = request.into_parts();
    let over: SemanticFilterOverride = json_body(&parts.headers, body).await?;
    let saved = st
        .service
        .put_org(&caller.actor, org, over, if_match.0)
        .await?;
    Ok(ok(&org_json(&saved)))
}

/// The platform document of semantic tool discovery (`SemanticFilterSettings`); this is also the
/// body of the platform `PUT`.
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct SemanticFilterSettingsBody {
    pub enabled: bool,
    pub embedding_model_group: Option<String>,
    pub top_k: u32,
    pub similarity_threshold: f32,
    pub min_tools: u32,
}

/// What an organization overrides (`SemanticFilterOverride`); the embedding model group is not
/// overridable. This is the body of the organization `PUT`.
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct SemanticFilterOverrideBody {
    pub enabled: Option<bool>,
    pub top_k: Option<u32>,
    pub similarity_threshold: Option<f32>,
    pub min_tools: Option<u32>,
}

/// The platform settings and the version a later write sends in `If-Match` (null before the first
/// write).
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PlatformSemanticReply {
    #[schema(value_type = SemanticFilterSettingsBody)]
    pub settings: Value,
    pub version: Option<u64>,
}

/// An organization's override, the settings that result from it and the override's version.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct OrgSemanticReply {
    #[serde(rename = "override")]
    #[schema(value_type = SemanticFilterOverrideBody)]
    pub over: Value,
    #[schema(value_type = SemanticFilterSettingsBody)]
    pub effective: Value,
    pub version: Option<u64>,
}

/// The other sections of the settings document: tool search, the client allowlist and the public
/// catalog switch (design §8.10.11, §8.10.7). The platform section is read and written under
/// `/admin/v1/mcp-settings/{section}`, an organization's override under
/// `/admin/v1/organizations/{id}/mcp-settings/{section}` (the public catalog has none).
pub fn sections_router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SectionFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-settings/{section}",
            get(read_section::<Au, S>).put(write_section::<Au, S>),
        )
        .route(
            "/admin/v1/organizations/{id}/mcp-settings/{section}",
            get(read_org_section::<Au, S>).put(write_org_section::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn section_of(name: &str) -> Result<Section, AdminError> {
    match name {
        "tool-search" => Ok(Section::ToolSearch),
        "client-allowlist" => Ok(Section::ClientAllowlist),
        "public-catalog" => Ok(Section::PublicCatalog),
        _ => Err(AdminError::not_found()),
    }
}

/// One section (`tool-search`, `client-allowlist` or `public-catalog`) of the platform document or
/// of an organization's: `value` is what is stored (an organization's override, `null` when it has
/// none), `effective` what the scope runs under, `version` the version of the whole document to
/// send back as `If-Match`. The members of the documents depend on the section.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpSectionReply {
    #[schema(value_type = Object, nullable)]
    pub value: Value,
    #[schema(value_type = Object, nullable)]
    pub effective: Value,
    pub version: Option<u64>,
}

fn section_json(view: &SectionView) -> Value {
    shape(&McpSectionReply {
        value: view.value.clone(),
        effective: view.effective.clone(),
        version: view.version,
    })
}

async fn read_section<Au: AdminAuthority, S: SectionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(name): Path<String>,
) -> Result<Response, AdminError> {
    let section = section_of(&name)?;
    Ok(ok(&section_json(
        &st.service.read(&caller.actor, section, None).await?,
    )))
}

async fn write_section<Au: AdminAuthority, S: SectionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(name): Path<String>,
    if_match: IfMatch,
    request: Request,
) -> Result<Response, AdminError> {
    let section = section_of(&name)?;
    let (parts, body) = request.into_parts();
    let value: Value = json_body(&parts.headers, body).await?;
    let saved = st
        .service
        .write(&caller.actor, section, None, value, if_match.0)
        .await?;
    Ok(ok(&section_json(&saved)))
}

async fn read_org_section<Au: AdminAuthority, S: SectionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((id, name)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let org: OrgId = path_id(&id)?;
    let section = section_of(&name)?;
    Ok(ok(&section_json(
        &st.service.read(&caller.actor, section, Some(org)).await?,
    )))
}

async fn write_org_section<Au: AdminAuthority, S: SectionFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((id, name)): Path<(String, String)>,
    if_match: IfMatch,
    request: Request,
) -> Result<Response, AdminError> {
    let org: OrgId = path_id(&id)?;
    let section = section_of(&name)?;
    let (parts, body) = request.into_parts();
    let value: Value = json_body(&parts.headers, body).await?;
    let saved = st
        .service
        .write(&caller.actor, section, Some(org), value, if_match.0)
        .await?;
    Ok(ok(&section_json(&saved)))
}
