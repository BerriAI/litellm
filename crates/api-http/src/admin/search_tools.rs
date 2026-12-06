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
    AllowanceError, CallableSearchTool, CreateSearchTool, Grantee, PolicyHolder, ProbeError,
    ProbeReport, SearchAllowanceFlows, SearchToolError, SearchToolFlows, SearchToolProbes,
    SearchToolSettings, StoredSearchTool,
};
use litellm_domain::ids::{CredentialId, GrantId, OrgId, ProjectId, SearchToolId, TeamId, UserId};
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
    S: SearchToolFlows,
{
    Router::new()
        .route(
            "/admin/v1/search-tools",
            get(list::<Au, S>).post(create_tool::<Au, S>),
        )
        .route("/admin/v1/search-tools/callable", get(callable::<Au, S>))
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
            SearchToolError::InvalidFallbacks(reason) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_fallbacks",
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
    shape(&SearchToolView {
        id: tool.id.to_string(),
        owner_org_id: tool.owner_org.map(|org| org.to_string()),
        name: tool.name.clone(),
        provider: tool.provider.clone(),
        credential_id: tool.credential.map(|credential| credential.to_string()),
        params: Value::Object(tool.params.clone()),
        info: Value::Object(tool.info.clone()),
        fallbacks: tool.fallbacks.clone(),
        created_at: tool.created_at.to_string(),
        updated_at: tool.updated_at.to_string(),
        version: tool.version,
    })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = SearchToolCreateBody)]
pub(crate) struct CreateBody {
    name: String,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    provider: String,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    credential_id: Option<CredentialId>,
    #[serde(default)]
    #[schema(value_type = Object)]
    params: Map<String, Value>,
    #[serde(default)]
    #[schema(value_type = Object)]
    info: Map<String, Value>,
    /// Names of tools of the same owner tried in order after a failure proven unbilled.
    #[serde(default)]
    fallbacks: Vec<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = SearchToolPutBody)]
pub(crate) struct PutBody {
    provider: String,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    credential_id: Option<CredentialId>,
    #[serde(default)]
    #[schema(value_type = Object)]
    params: Map<String, Value>,
    #[serde(default)]
    #[schema(value_type = Object)]
    info: Map<String, Value>,
    /// The whole fallback list; left out, the tool has none.
    #[serde(default)]
    fallbacks: Vec<String>,
}

async fn list<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let tools = st.service.list(&caller.actor).await?;
    Ok(page.reply(tools, |tool| tool.id.to_string(), tool_json))
}

fn callable_json(tool: &CallableSearchTool) -> Value {
    shape(&CallableSearchToolView {
        id: tool.id.to_string(),
        owner_org_id: tool.owner_org.map(|org| org.to_string()),
        name: tool.name.clone(),
        provider: tool.provider.clone(),
        info: Value::Object(tool.info.clone()),
    })
}

/// `GET /admin/v1/search-tools/callable` ([用户裁定 2026-12-06：ruling 86]): the tools the caller
/// can see, members included, with the fields needed to call one and nothing else.
async fn callable<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let tools = st.service.list_callable(&caller.actor).await?;
    Ok(page.reply(tools, |tool| tool.id.to_string(), callable_json))
}

async fn providers<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    _caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&shape(&SearchToolProvidersReply {
        items: st.service.providers(),
    })))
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
                fallbacks: body.fallbacks,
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
                fallbacks: body.fallbacks,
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

async fn grants<Au: AdminAuthority, S: SearchToolFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SearchToolId = path_id(&id)?;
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
    Ok(created(&shape(&GrantView {
        id: grant.to_string(),
        grantee: grantee_view(grantee),
    })))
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

impl From<AllowanceError> for AdminError {
    fn from(error: AllowanceError) -> AdminError {
        match error {
            AllowanceError::NotFound => AdminError::not_found(),
            AllowanceError::Forbidden => AdminError::forbidden(),
            AllowanceError::Invalid => {
                AdminError::bad_request("a tool name is not valid, or too many are listed")
            }
            AllowanceError::Conflict => AdminError::version_conflict(),
            AllowanceError::Unavailable => AdminError::unavailable(),
        }
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = SearchToolAllowanceBody)]
pub(crate) struct AllowanceBody {
    search_tools: Vec<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = SearchToolDenyBody)]
pub(crate) struct DenyBody {
    deny_by_default: bool,
}

/// The search tools a team, a project or a user lists, and the organization switch that makes
/// every layer list its tools.
pub fn allowances_router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SearchAllowanceFlows,
{
    Router::new()
        .route(
            "/admin/v1/teams/{id}/search-tools",
            get(read_allowance::<Au, S, TeamId>).put(set_allowance::<Au, S, TeamId>),
        )
        .route(
            "/admin/v1/projects/{id}/search-tools",
            get(read_allowance::<Au, S, ProjectId>).put(set_allowance::<Au, S, ProjectId>),
        )
        .route(
            "/admin/v1/users/{id}/search-tools",
            get(read_allowance::<Au, S, UserId>).put(set_allowance::<Au, S, UserId>),
        )
        .route(
            "/admin/v1/organizations/{id}/search-tool-deny-by-default",
            get(read_deny::<Au, S>).put(set_deny::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

trait HolderId: std::str::FromStr + Send + 'static {
    fn holder(self) -> PolicyHolder;
}

impl HolderId for TeamId {
    fn holder(self) -> PolicyHolder {
        PolicyHolder::Team(self)
    }
}

impl HolderId for ProjectId {
    fn holder(self) -> PolicyHolder {
        PolicyHolder::Project(self)
    }
}

impl HolderId for UserId {
    fn holder(self) -> PolicyHolder {
        PolicyHolder::User(self)
    }
}

async fn read_allowance<Au, S, H>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: SearchAllowanceFlows,
    H: HolderId,
{
    let id: H = path_id(&id)?;
    let names = st.service.get(&caller.actor, id.holder()).await?;
    Ok(ok(&shape(&SearchAllowanceReply {
        search_tools: names,
    })))
}

async fn set_allowance<Au, S, H>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: SearchAllowanceFlows,
    H: HolderId,
{
    let id: H = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: AllowanceBody = json_body(&parts.headers, body).await?;
    st.service
        .set(&caller.actor, id.holder(), body.search_tools)
        .await?;
    Ok(no_content())
}

async fn read_deny<Au: AdminAuthority, S: SearchAllowanceFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let org: OrgId = path_id(&id)?;
    let value = st.service.deny_by_default(&caller.actor, org).await?;
    Ok(ok(&shape(&SearchDenyByDefaultReply {
        deny_by_default: value,
    })))
}

async fn set_deny<Au: AdminAuthority, S: SearchAllowanceFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let org: OrgId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: DenyBody = json_body(&parts.headers, body).await?;
    st.service
        .set_deny_by_default(&caller.actor, org, body.deny_by_default)
        .await?;
    Ok(no_content())
}

impl From<ProbeError> for AdminError {
    fn from(error: ProbeError) -> AdminError {
        match error {
            ProbeError::Tool(error) => error.into(),
            ProbeError::RateLimited {
                retry_after_seconds,
            } => AdminError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limited",
                "the tool was checked a moment ago",
            )
            .with_retry_after(retry_after_seconds),
        }
    }
}

/// `POST /admin/v1/search-tools/{id}/test-connection`: whether the tool could serve a query. No
/// query is sent to the vendor.
pub fn probe_router<Au, P>(auth: Au, probes: Arc<P>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    P: SearchToolProbes,
{
    Router::new()
        .route(
            "/admin/v1/search-tools/{id}/test-connection",
            axum::routing::post(test_connection::<Au, P>),
        )
        .with_state(Group {
            auth,
            service: probes,
            edge,
        })
}

async fn test_connection<Au: AdminAuthority, P: SearchToolProbes>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SearchToolId = path_id(&id)?;
    let reply = match st.service.probe(&caller.actor, id).await? {
        ProbeReport::Ready {
            provider,
            base_host,
        } => SearchProbeReply {
            ok: true,
            provider: Some(provider),
            base_host: Some(base_host),
            failed_check: None,
        },
        ProbeReport::Failed { check } => SearchProbeReply {
            ok: false,
            provider: None,
            base_host: None,
            failed_check: Some(check.name().to_owned()),
        },
    };
    Ok(ok(&shape(&reply)))
}

/// A search tool: its provider, its plain settings and the id of its credential.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SearchToolView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub provider: String,
    pub credential_id: Option<String>,
    #[schema(value_type = Object)]
    pub params: Value,
    #[schema(value_type = Object)]
    pub info: Value,
    pub fallbacks: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}

/// A search tool as a caller names it: no credential, no settings, no fallbacks.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CallableSearchToolView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub provider: String,
    #[schema(value_type = Object)]
    pub info: Value,
}

/// The providers a search tool can name.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SearchToolProvidersReply {
    pub items: Vec<String>,
}

/// The tool names a team, a project or a user lists.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SearchAllowanceReply {
    pub search_tools: Vec<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SearchDenyByDefaultReply {
    pub deny_by_default: bool,
}

/// Whether a tool could serve a query: `provider` and `base_host` when `ok`, `failed_check` when
/// not.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SearchProbeReply {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_host: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed_check: Option<String>,
}
