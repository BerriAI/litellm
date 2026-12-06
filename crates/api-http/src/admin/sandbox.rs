//! `/admin/v1/sandbox-profiles` and `/admin/v1/sandbox-tools` (design §8.23.6; plan Task 20):
//! the profiles a harness session runs under, their grants, and the `code_interpreter` tools.
//! A create answers `201`, updates carry `If-Match` with the row's version. A tool shows only its
//! plain settings: the backend credentials of a tool live in the runner and are not stored here.

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{delete, get};
use http::StatusCode;
use litellm_app::sandbox::{
    CreateTool, DeriveProfile, Grantee, RegisterProfile, SandboxError, SandboxProfileFlows,
    StoredSandboxProfile, StoredSandboxTool,
};
use litellm_domain::ids::{GrantId, OrgId, ProjectId, SandboxProfileId, SandboxToolId, TeamId};
use litellm_domain::sandbox::harness::Harness;
use litellm_domain::sandbox::profile::{
    Backend, DeriveRequest, EgressPolicy, ImageDigest, SandboxPrice, SandboxProfile,
};
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::openapi::{GrantList, GrantView, GranteeView};
use super::{created, no_content, ok, path_id, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SandboxProfileFlows,
{
    Router::new()
        .route(
            "/admin/v1/sandbox-profiles",
            get(list_profiles::<Au, S>).post(create_profile::<Au, S>),
        )
        .route(
            "/admin/v1/sandbox-profiles/{id}",
            get(read_profile::<Au, S>)
                .put(put_profile::<Au, S>)
                .delete(remove_profile::<Au, S>),
        )
        .route(
            "/admin/v1/sandbox-profiles/{id}/grants",
            get(grants::<Au, S>).post(grant::<Au, S>),
        )
        .route(
            "/admin/v1/sandbox-profiles/{id}/grants/{grant_id}",
            delete(revoke::<Au, S>),
        )
        .route(
            "/admin/v1/sandbox-tools",
            get(list_tools::<Au, S>).post(create_tool::<Au, S>),
        )
        .route(
            "/admin/v1/sandbox-tools/{id}",
            get(read_tool::<Au, S>)
                .put(put_tool::<Au, S>)
                .delete(remove_tool::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<SandboxError> for AdminError {
    fn from(error: SandboxError) -> AdminError {
        match error {
            SandboxError::NotFound => AdminError::not_found(),
            SandboxError::Forbidden => AdminError::forbidden(),
            SandboxError::InvalidName => AdminError::bad_request("`name` is not valid"),
            SandboxError::InvalidProfile(reason) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_profile",
                &reason.to_string(),
            ),
            SandboxError::NotTightening(reason) => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "not_tightening",
                &reason.to_string(),
            ),
            SandboxError::InvalidToolConfig(reason) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_tool_config",
                &reason.to_string(),
            ),
            SandboxError::Duplicate => AdminError::new(
                StatusCode::CONFLICT,
                "duplicate",
                "a sandbox resource of this owner already uses the name",
            ),
            SandboxError::VersionConflict => AdminError::version_conflict(),
            SandboxError::InUse => AdminError::new(
                StatusCode::CONFLICT,
                "in_use",
                "the profile is derived from, or used by, another resource",
            ),
            SandboxError::ToolBackendMismatch => AdminError::new(
                StatusCode::BAD_REQUEST,
                "tool_backend_mismatch",
                "a tool runs on the backend of its profile",
            ),
            SandboxError::Unavailable => AdminError::unavailable(),
        }
    }
}

fn decimal_text(value: Option<Decimal>) -> Option<String> {
    value.map(|decimal| decimal.normalize().to_string())
}

fn profile_json(stored: &StoredSandboxProfile) -> Value {
    let profile = &stored.profile;
    shape(&SandboxProfileView {
        id: stored.id.to_string(),
        owner_org_id: stored.owner_org.map(|org| org.to_string()),
        parent_profile_id: stored.parent.map(|parent| parent.to_string()),
        name: stored.name.clone(),
        backend: profile.backend.as_str().to_owned(),
        image: profile
            .image
            .as_ref()
            .map(|image| image.as_str().to_owned()),
        cpu: decimal_text(profile.cpu),
        memory_mib: profile.memory_mib,
        disk_mib: profile.disk_mib,
        pids: profile.pids,
        max_session_seconds: profile.max_session_seconds,
        max_turn_seconds: profile.max_turn_seconds,
        egress_policy: profile.egress.to_json(),
        allowed_harnesses: profile
            .allowed_harnesses
            .iter()
            .map(|harness| harness.as_str().to_owned())
            .collect(),
        price_per_second: profile.price.per_second.normalize().to_string(),
        price_per_session: profile.price.per_session.normalize().to_string(),
        price_unstated: stored.price_unstated,
        created_at: stored.created_at.to_string(),
        updated_at: stored.updated_at.to_string(),
        version: stored.version,
    })
}

fn tool_json(tool: &StoredSandboxTool) -> Value {
    shape(&SandboxToolView {
        id: tool.id.to_string(),
        owner_org_id: tool.owner_org.map(|org| org.to_string()),
        name: tool.name.clone(),
        backend: tool.backend.as_str().to_owned(),
        profile_id: tool.profile.to_string(),
        config: Value::Object(tool.config.clone()),
        enabled: tool.enabled,
        created_at: tool.created_at.to_string(),
        updated_at: tool.updated_at.to_string(),
        version: tool.version,
    })
}

fn decimal_of(value: Option<Value>, field: &str) -> Result<Option<Decimal>, AdminError> {
    let bad = || AdminError::bad_request(&format!("`{field}` is not a valid number"));
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => Decimal::from_str_exact(&number.to_string())
            .map(Some)
            .map_err(|_| bad()),
        Some(Value::String(text)) => Decimal::from_str_exact(&text).map(Some).map_err(|_| bad()),
        Some(_) => Err(bad()),
    }
}

fn harnesses_of(names: Option<Vec<String>>) -> Result<Option<BTreeSet<Harness>>, AdminError> {
    names
        .map(|names| {
            names
                .iter()
                .map(|name| name.parse::<Harness>())
                .collect::<Result<BTreeSet<_>, _>>()
                .map_err(|()| {
                    AdminError::bad_request("`allowed_harnesses` names an unknown harness")
                })
        })
        .transpose()
}

fn egress_of(value: Option<Value>) -> Result<Option<EgressPolicy>, AdminError> {
    value
        .map(|value| {
            EgressPolicy::from_json(&value)
                .map_err(|reason| AdminError::bad_request(&reason.to_string()))
        })
        .transpose()
}

fn image_of(text: Option<String>) -> Result<Option<ImageDigest>, AdminError> {
    text.as_deref()
        .map(ImageDigest::parse)
        .transpose()
        .map_err(|reason| AdminError::bad_request(&reason.to_string()))
}

fn backend_of(text: &str) -> Result<Backend, AdminError> {
    text.parse()
        .map_err(|reason: litellm_domain::sandbox::profile::ProfileInvalid| {
            AdminError::bad_request(&reason.to_string())
        })
}

/// Both prices of a profile, each required (ruling 94): a missing or null price is refused naming
/// the field, and a free profile states 0.
fn price_of(
    per_second: Option<Value>,
    per_session: Option<Value>,
) -> Result<SandboxPrice, AdminError> {
    let required = |value: Option<Value>, field: &str| {
        decimal_of(value, field)?.ok_or_else(|| {
            AdminError::bad_request(&format!(
                "`{field}` is required; state 0 for a free profile"
            ))
        })
    };
    Ok(SandboxPrice {
        per_second: required(per_second, "price_per_second")?,
        per_session: required(per_session, "price_per_session")?,
    })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = SandboxProfileCreateBody)]
pub(crate) struct CreateProfileBody {
    name: String,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    parent_profile_id: Option<SandboxProfileId>,
    #[serde(default)]
    backend: Option<String>,
    #[serde(default)]
    image: Option<String>,
    /// A decimal, as a number or a string.
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    cpu: Option<Value>,
    #[serde(default)]
    memory_mib: Option<u64>,
    #[serde(default)]
    disk_mib: Option<u64>,
    #[serde(default)]
    pids: Option<u32>,
    #[serde(default)]
    max_session_seconds: Option<u32>,
    #[serde(default)]
    max_turn_seconds: Option<u32>,
    #[serde(default)]
    #[schema(value_type = Option<SandboxEgressPolicy>)]
    egress_policy: Option<Value>,
    #[serde(default)]
    allowed_harnesses: Option<Vec<String>>,
    /// Required: a decimal, as a number or a string; 0 for a free profile.
    #[serde(default)]
    #[schema(value_type = String, required = true)]
    price_per_second: Option<Value>,
    /// Required: a decimal, as a number or a string; 0 for a free profile.
    #[serde(default)]
    #[schema(value_type = String, required = true)]
    price_per_session: Option<Value>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = SandboxProfilePutBody)]
pub(crate) struct PutProfileBody {
    backend: String,
    #[serde(default)]
    image: Option<String>,
    /// A decimal, as a number or a string.
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    cpu: Option<Value>,
    #[serde(default)]
    memory_mib: Option<u64>,
    #[serde(default)]
    disk_mib: Option<u64>,
    #[serde(default)]
    pids: Option<u32>,
    max_session_seconds: u32,
    max_turn_seconds: u32,
    #[serde(default)]
    #[schema(value_type = Option<SandboxEgressPolicy>)]
    egress_policy: Option<Value>,
    #[serde(default)]
    allowed_harnesses: Vec<String>,
    /// Required: a decimal, as a number or a string; 0 for a free profile.
    #[serde(default)]
    #[schema(value_type = String, required = true)]
    price_per_second: Option<Value>,
    /// Required: a decimal, as a number or a string; 0 for a free profile.
    #[serde(default)]
    #[schema(value_type = String, required = true)]
    price_per_session: Option<Value>,
}

async fn list_profiles<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let profiles = st.service.list(&caller.actor).await?;
    Ok(page.reply(profiles, |profile| profile.id.to_string(), profile_json))
}

async fn create_profile<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateProfileBody = json_body(&parts.headers, body).await?;
    let price = price_of(
        body.price_per_second.clone(),
        body.price_per_session.clone(),
    )?;
    let stored = match body.parent_profile_id {
        Some(parent) => derive_profile(&st, &caller, parent, body, price).await?,
        None => register_profile(&st, &caller, body, price).await?,
    };
    Ok(created(&profile_json(&stored)))
}

async fn derive_profile<Au: AdminAuthority, S: SandboxProfileFlows>(
    st: &Group<Au, S>,
    caller: &AdminCaller,
    parent: SandboxProfileId,
    body: CreateProfileBody,
    price: SandboxPrice,
) -> Result<StoredSandboxProfile, AdminError> {
    if body.backend.is_some() {
        return Err(AdminError::bad_request(
            "a derived profile keeps the backend of its parent",
        ));
    }
    let owner_org = body
        .owner_org_id
        .ok_or_else(|| AdminError::bad_request("`owner_org_id` is required"))?;
    let request = DeriveRequest {
        image: image_of(body.image)?,
        cpu: decimal_of(body.cpu, "cpu")?,
        memory_mib: body.memory_mib,
        disk_mib: body.disk_mib,
        pids: body.pids,
        max_session_seconds: body.max_session_seconds,
        max_turn_seconds: body.max_turn_seconds,
        egress: egress_of(body.egress_policy)?,
        allowed_harnesses: harnesses_of(body.allowed_harnesses)?,
        price,
    };
    Ok(st
        .service
        .derive(
            &caller.actor,
            DeriveProfile {
                owner_org,
                parent,
                name: body.name,
                request,
            },
        )
        .await?)
}

async fn register_profile<Au: AdminAuthority, S: SandboxProfileFlows>(
    st: &Group<Au, S>,
    caller: &AdminCaller,
    body: CreateProfileBody,
    price: SandboxPrice,
) -> Result<StoredSandboxProfile, AdminError> {
    let required = |value: Option<u32>, field: &str| {
        value.ok_or_else(|| AdminError::bad_request(&format!("`{field}` is required")))
    };
    let backend = backend_of(
        body.backend
            .as_deref()
            .ok_or_else(|| AdminError::bad_request("`backend` is required"))?,
    )?;
    let profile = SandboxProfile {
        backend,
        image: image_of(body.image)?,
        cpu: decimal_of(body.cpu, "cpu")?,
        memory_mib: body.memory_mib,
        disk_mib: body.disk_mib,
        pids: body.pids,
        max_session_seconds: required(body.max_session_seconds, "max_session_seconds")?,
        max_turn_seconds: required(body.max_turn_seconds, "max_turn_seconds")?,
        egress: egress_of(body.egress_policy)?.unwrap_or(EgressPolicy::DenyAllExceptGateway),
        allowed_harnesses: harnesses_of(body.allowed_harnesses)?.unwrap_or_default(),
        price,
    };
    Ok(st
        .service
        .register(
            &caller.actor,
            RegisterProfile {
                owner_org: body.owner_org_id,
                name: body.name,
                profile,
            },
        )
        .await?)
}

async fn read_profile<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SandboxProfileId = path_id(&id)?;
    let stored = st.service.get(&caller.actor, id).await?;
    Ok(ok(&profile_json(&stored)))
}

async fn put_profile<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let id: SandboxProfileId = path_id(&id)?;
    let expected = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PutProfileBody = json_body(&parts.headers, body).await?;
    let profile = SandboxProfile {
        backend: backend_of(&body.backend)?,
        image: image_of(body.image)?,
        cpu: decimal_of(body.cpu, "cpu")?,
        memory_mib: body.memory_mib,
        disk_mib: body.disk_mib,
        pids: body.pids,
        max_session_seconds: body.max_session_seconds,
        max_turn_seconds: body.max_turn_seconds,
        egress: egress_of(body.egress_policy)?.unwrap_or(EgressPolicy::DenyAllExceptGateway),
        allowed_harnesses: harnesses_of(Some(body.allowed_harnesses))?.unwrap_or_default(),
        price: price_of(body.price_per_second, body.price_per_session)?,
    };
    st.service
        .update(&caller.actor, id, expected, profile)
        .await?;
    let stored = st.service.get(&caller.actor, id).await?;
    Ok(ok(&profile_json(&stored)))
}

async fn remove_profile<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SandboxProfileId = path_id(&id)?;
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

fn grantee_view(grantee: Grantee) -> GranteeView {
    let (kind, id) = match grantee {
        Grantee::Org(id) => ("org", id.to_string()),
        Grantee::Team(id) => ("team", id.to_string()),
        Grantee::Project(id) => ("project", id.to_string()),
    };
    GranteeView {
        kind: kind.to_owned(),
        id,
    }
}

async fn grants<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SandboxProfileId = path_id(&id)?;
    let grants = st.service.grants(&caller.actor, id).await?;
    let items: Vec<GrantView> = grants
        .iter()
        .map(|grant| GrantView {
            id: grant.id.to_string(),
            grantee: grantee_view(grant.grantee),
        })
        .collect();
    Ok(ok(&shape(&GrantList { items })))
}

async fn grant<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let id: SandboxProfileId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: GrantBody = json_body(&parts.headers, body).await?;
    let grantee = grantee_of(&body)?;
    let grant = st.service.grant(&caller.actor, id, grantee).await?;
    Ok(created(&shape(&GrantView {
        id: grant.to_string(),
        grantee: grantee_view(grantee),
    })))
}

async fn revoke<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((id, grant_id)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let id: SandboxProfileId = path_id(&id)?;
    let grant_id: GrantId = path_id(&grant_id)?;
    st.service.revoke_grant(&caller.actor, id, grant_id).await?;
    Ok(no_content())
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = SandboxToolCreateBody)]
pub(crate) struct CreateToolBody {
    name: String,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    backend: String,
    #[schema(value_type = String)]
    profile_id: SandboxProfileId,
    #[serde(default)]
    #[schema(value_type = Object)]
    config: Map<String, Value>,
    #[serde(default = "enabled_by_default")]
    enabled: bool,
}

fn enabled_by_default() -> bool {
    true
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = SandboxToolPutBody)]
pub(crate) struct PutToolBody {
    #[serde(default)]
    #[schema(value_type = Object)]
    config: Map<String, Value>,
    enabled: bool,
}

async fn list_tools<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let tools = st.service.list_tools(&caller.actor).await?;
    Ok(page.reply(tools, |tool| tool.id.to_string(), tool_json))
}

async fn create_tool<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateToolBody = json_body(&parts.headers, body).await?;
    let tool = st
        .service
        .create_tool(
            &caller.actor,
            CreateTool {
                owner_org: body.owner_org_id,
                name: body.name,
                backend: backend_of(&body.backend)?,
                profile: body.profile_id,
                config: body.config,
                enabled: body.enabled,
            },
        )
        .await?;
    Ok(created(&tool_json(&tool)))
}

async fn read_tool<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SandboxToolId = path_id(&id)?;
    let tool = st.service.get_tool(&caller.actor, id).await?;
    Ok(ok(&tool_json(&tool)))
}

async fn put_tool<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let id: SandboxToolId = path_id(&id)?;
    let expected = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PutToolBody = json_body(&parts.headers, body).await?;
    st.service
        .update_tool(&caller.actor, id, expected, body.config, body.enabled)
        .await?;
    let tool = st.service.get_tool(&caller.actor, id).await?;
    Ok(ok(&tool_json(&tool)))
}

async fn remove_tool<Au: AdminAuthority, S: SandboxProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SandboxToolId = path_id(&id)?;
    st.service.delete_tool(&caller.actor, id).await?;
    Ok(no_content())
}

/// One egress target of an allowlist: a `host` with its `port`, or a `cidr`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SandboxEgressTarget {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub cidr: Option<String>,
}

/// What a sandbox may reach: `mode` is `deny_all_except_gateway` or `allowlist` (with `targets`).
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SandboxEgressPolicy {
    pub mode: String,
    pub targets: Option<Vec<SandboxEgressTarget>>,
}

/// A sandbox profile; decimals (`cpu` and the prices) are strings.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SandboxProfileView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub parent_profile_id: Option<String>,
    pub name: String,
    pub backend: String,
    pub image: Option<String>,
    pub cpu: Option<String>,
    pub memory_mib: Option<u64>,
    pub disk_mib: Option<u64>,
    pub pids: Option<u32>,
    pub max_session_seconds: u32,
    pub max_turn_seconds: u32,
    #[schema(value_type = SandboxEgressPolicy)]
    pub egress_policy: Value,
    pub allowed_harnesses: Vec<String>,
    pub price_per_second: String,
    pub price_per_session: String,
    /// The profile was written before prices were required and bills 0 until it is repriced.
    pub price_unstated: bool,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}

/// A `code_interpreter` tool: its plain settings only.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SandboxToolView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub backend: String,
    pub profile_id: String,
    #[schema(value_type = Object)]
    pub config: Value,
    pub enabled: bool,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}
