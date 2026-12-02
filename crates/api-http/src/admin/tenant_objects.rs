//! `/admin/v1/limit-policy-templates`, `/access-groups`, `/grants` and `/meta/roles` (design
//! §8.11.2; plan P10 Task 12b). A grant's resource and grantee come from the stored rows; the
//! request names them and the use case checks the names against the rows before it writes.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, put};
use litellm_app::admin::grants::GrantFlows;
use litellm_app::admin::limits::LimitTemplateFlows;
use litellm_app::admin::types::{
    AccessGroupRow, GrantFilter, GrantRow, Grantee, MemberSet, NewGrant, TemplateRow,
};
use litellm_domain::authz::Role;
use litellm_domain::ids::{
    AccessGroupId, ClaudeCodePluginId, GrantId, LimitTemplateId, McpServerId, ModelGroupId, OrgId,
    ProjectId, TeamId,
};
use litellm_domain::limits::LimitPolicy;
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::etag::with_etag;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::identity::present;
use super::openapi::GranteeView;
use super::paging::{decode_cursor, encode_cursor, paged};
use super::{
    created, id_reply, no_content, ok, parsed, path_id, query_param, shape, tenancy_error,
    version_reply,
};
use crate::session::PublicEdge;

/// The state of these routes: templates, grants with access groups.
pub struct TenantObjects<T, G> {
    pub templates: Arc<T>,
    pub grants: Arc<G>,
}

impl<T, G> Clone for TenantObjects<T, G> {
    fn clone(&self) -> Self {
        TenantObjects {
            templates: Arc::clone(&self.templates),
            grants: Arc::clone(&self.grants),
        }
    }
}

type St<Au, T, G> = State<Group<Au, TenantObjects<T, G>>>;

pub fn router<Au, T, G>(auth: Au, templates: Arc<T>, grants: Arc<G>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    T: LimitTemplateFlows,
    G: GrantFlows,
{
    Router::new()
        .route(
            "/admin/v1/limit-policy-templates",
            get(list_templates::<Au, T, G>).post(create_template::<Au, T, G>),
        )
        .route(
            "/admin/v1/limit-policy-templates/{id}",
            get(read_template::<Au, T, G>)
                .patch(update_template::<Au, T, G>)
                .delete(delete_template::<Au, T, G>),
        )
        .route(
            "/admin/v1/limit-policy-templates/{id}/referrers",
            get(template_referrers::<Au, T, G>),
        )
        .route(
            "/admin/v1/access-groups",
            get(list_groups::<Au, T, G>).post(create_group::<Au, T, G>),
        )
        .route(
            "/admin/v1/access-groups/{id}",
            get(read_group::<Au, T, G>)
                .patch(update_group::<Au, T, G>)
                .delete(delete_group::<Au, T, G>),
        )
        .route(
            "/admin/v1/access-groups/{id}/members",
            put(set_members::<Au, T, G>),
        )
        .route(
            "/admin/v1/grants",
            get(list_grants::<Au, T, G>).post(create_grant::<Au, T, G>),
        )
        .route(
            "/admin/v1/grants/{id}",
            get(read_grant::<Au, T, G>).delete(revoke_grant::<Au, T, G>),
        )
        .with_state(Group {
            auth,
            service: Arc::new(TenantObjects { templates, grants }),
            edge,
        })
}

/// `GET /admin/v1/meta/roles`: every role with the permission names it holds where it applies. No
/// state: the answer is the authorization matrix, not data.
pub fn roles_router<Au>(auth: Au, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
{
    Router::new()
        .route("/admin/v1/meta/roles", get(roles::<Au>))
        .with_state(Group {
            auth,
            service: Arc::new(()),
            edge,
        })
}

async fn roles<Au: AdminAuthority>(
    State(_st): State<Group<Au, ()>>,
    _caller: AdminCaller,
) -> Result<Response, AdminError> {
    let all = [
        Role::PlatformAdmin,
        Role::PlatformViewer,
        Role::BillingAdmin,
        Role::OrgAdmin,
        Role::TeamAdmin,
        Role::ProjectAdmin,
        Role::Member,
        Role::Viewer,
    ];
    Ok(ok(&shape(&RolesReply {
        roles: all
            .iter()
            .map(|role| RoleView {
                name: role.name().to_owned(),
                permissions: shape(&litellm_domain::permissions::role_permissions(*role)),
            })
            .collect(),
    })))
}

fn cursor_id<T: std::str::FromStr>(page: &Page) -> Result<Option<T>, AdminError> {
    match page.cursor.as_deref() {
        None => Ok(None),
        Some(cursor) => {
            let ((), id): ((), String) = decode_cursor(cursor)?;
            parsed::<T>(&id, "cursor").map(Some)
        }
    }
}

fn page_reply<T>(
    rows: Vec<T>,
    page: &Page,
    id: impl Fn(&T) -> String,
    render: impl Fn(&T) -> Value,
) -> Response {
    let (rows, next_cursor) = paged(rows, page.limit, |row| encode_cursor(&(), &id(row)));
    ok(&super::page_reply(
        rows.iter().map(render).collect(),
        next_cursor,
    ))
}

fn fetch_limit(page: &Page) -> u32 {
    u32::try_from(page.limit + 1).unwrap_or(u32::MAX)
}

fn template_json(row: &TemplateRow) -> Value {
    shape(&LimitTemplateView {
        id: row.id.to_string(),
        owner_org_id: row.owner_org.map(|org| org.to_string()),
        name: row.name.clone(),
        policy: shape(&row.policy),
        version: row.version,
    })
}

async fn list_templates<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let rows = st
        .service
        .templates
        .list_templates(&caller.actor, cursor_id(&page)?, fetch_limit(&page))
        .await
        .map_err(tenancy_error)?;
    Ok(page_reply(rows, &page, |t| t.id.to_string(), template_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = LimitTemplateCreateBody)]
pub(crate) struct NewTemplateBody {
    #[serde(default)]
    owner_org_id: Option<String>,
    name: String,
    #[schema(value_type = Object)]
    policy: LimitPolicy,
}

async fn create_template<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: NewTemplateBody = json_body(&parts.headers, body).await?;
    let owner = body
        .owner_org_id
        .map(|o| parsed::<OrgId>(&o, "owner_org_id"))
        .transpose()?;
    let id = st
        .service
        .templates
        .create_template(&caller.actor, owner, body.name, body.policy)
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

async fn read_template<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .templates
        .get_template(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&template_json(&row)), row.version))
}

async fn template_referrers<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let found = st
        .service
        .templates
        .template_referrers(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    let referrer = |id: String, org: OrgId, name: Option<String>| ReferrerView {
        id,
        org_id: org.to_string(),
        name,
    };
    Ok(ok(&shape(&TemplateReferrersView {
        teams: found
            .teams
            .into_iter()
            .map(|(id, org, name)| referrer(id.to_string(), org, Some(name)))
            .collect(),
        keys: found
            .keys
            .into_iter()
            .map(|(id, org, name)| referrer(id.to_string(), org, name))
            .collect(),
        end_users: found
            .end_users
            .into_iter()
            .map(|(id, org, external_id)| referrer(id.to_string(), org, Some(external_id)))
            .collect(),
        truncated: found.truncated,
    })))
}

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = LimitTemplatePatchBody)]
pub(crate) struct TemplatePatchBody {
    name: Option<String>,
    #[schema(value_type = Option<Object>)]
    policy: Option<LimitPolicy>,
}

async fn update_template<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: TemplatePatchBody = json_body(&parts.headers, body).await?;
    let new_version = st
        .service
        .templates
        .update_template(
            &caller.actor,
            path_id::<LimitTemplateId>(&id)?,
            version,
            body.name,
            body.policy,
        )
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

async fn delete_template<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .templates
        .delete_template(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(no_content())
}

fn group_view(row: &AccessGroupRow) -> AccessGroupView {
    AccessGroupView {
        id: row.id.to_string(),
        owner_org_id: row.owner_org.map(|org| org.to_string()),
        name: row.name.clone(),
        description: row.description.clone(),
        version: row.version,
    }
}

fn group_json(row: &AccessGroupRow) -> Value {
    shape(&group_view(row))
}

async fn list_groups<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let rows = st
        .service
        .grants
        .list_access_groups(&caller.actor, cursor_id(&page)?, fetch_limit(&page))
        .await
        .map_err(tenancy_error)?;
    Ok(page_reply(rows, &page, |g| g.id.to_string(), group_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = AccessGroupCreateBody)]
pub(crate) struct NewGroupBody {
    #[serde(default)]
    owner_org_id: Option<String>,
    name: String,
    #[serde(default)]
    description: Option<String>,
}

async fn create_group<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: NewGroupBody = json_body(&parts.headers, body).await?;
    let owner = body
        .owner_org_id
        .map(|o| parsed::<OrgId>(&o, "owner_org_id"))
        .transpose()?;
    let id = st
        .service
        .grants
        .create_access_group(&caller.actor, owner, body.name, body.description)
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

async fn read_group<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: AccessGroupId = path_id(&id)?;
    let row = st
        .service
        .grants
        .get_access_group(&caller.actor, id)
        .await
        .map_err(tenancy_error)?;
    let members = st
        .service
        .grants
        .access_group_members(&caller.actor, id)
        .await
        .map_err(tenancy_error)?;
    let view = AccessGroupDetailView {
        group: group_view(&row),
        model_group_ids: members
            .iter()
            .filter_map(|m| m.model_group)
            .map(|id| id.to_string())
            .collect(),
        mcp_server_ids: members
            .iter()
            .filter_map(|m| m.mcp_server)
            .map(|id| id.to_string())
            .collect(),
        claude_code_plugin_ids: members
            .iter()
            .filter_map(|m| m.claude_code_plugin)
            .map(|id| id.to_string())
            .collect(),
        agent_ids: members
            .iter()
            .filter_map(|m| m.agent)
            .map(|id| id.to_string())
            .collect(),
    };
    Ok(with_etag(ok(&shape(&view)), row.version))
}

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = AccessGroupPatchBody)]
pub(crate) struct GroupPatchBody {
    name: Option<String>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    description: Option<Option<String>>,
}

async fn update_group<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: GroupPatchBody = json_body(&parts.headers, body).await?;
    let new_version = st
        .service
        .grants
        .update_access_group(
            &caller.actor,
            path_id::<AccessGroupId>(&id)?,
            version,
            body.name,
            body.description,
        )
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

async fn delete_group<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .grants
        .delete_access_group(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(no_content())
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = AccessGroupMembersBody)]
pub(crate) struct MembersBody {
    model_group_ids: Option<Vec<String>>,
    mcp_server_ids: Option<Vec<String>>,
    claude_code_plugin_ids: Option<Vec<String>>,
}

async fn set_members<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: MembersBody = json_body(&parts.headers, body).await?;
    if body.model_group_ids.is_none()
        && body.mcp_server_ids.is_none()
        && body.claude_code_plugin_ids.is_none()
    {
        return Err(AdminError::bad_request(
            "name model_group_ids, mcp_server_ids, claude_code_plugin_ids or any of them",
        ));
    }
    let members = MemberSet {
        model_groups: body
            .model_group_ids
            .map(|ids| {
                ids.iter()
                    .map(|m| parsed::<ModelGroupId>(m, "model_group_ids"))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
        mcp_servers: body
            .mcp_server_ids
            .map(|ids| {
                ids.iter()
                    .map(|m| parsed::<McpServerId>(m, "mcp_server_ids"))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
        claude_code_plugins: body
            .claude_code_plugin_ids
            .map(|ids| {
                ids.iter()
                    .map(|p| parsed::<ClaudeCodePluginId>(p, "claude_code_plugin_ids"))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?,
    };
    let new_version = st
        .service
        .grants
        .set_members(
            &caller.actor,
            path_id::<AccessGroupId>(&id)?,
            version,
            members,
        )
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

fn grant_json(row: &GrantRow) -> Value {
    let (kind, id) = match row.grantee {
        Grantee::Org(id) => ("org", id.to_string()),
        Grantee::Team(id) => ("team", id.to_string()),
        Grantee::Project(id) => ("project", id.to_string()),
    };
    shape(&ModelGrantView {
        id: row.id.to_string(),
        resource_kind: shape(&row.resource_kind),
        resource_id: shape(&row.resource_id),
        grantee: GranteeView {
            kind: kind.to_owned(),
            id,
        },
        created_by_user_id: shape(&row.created_by),
    })
}

async fn list_grants<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let filter = GrantFilter {
        grantee_org: query_param::<OrgId>(&query, "grantee_org_id")?,
        grantee_team: query_param::<TeamId>(&query, "grantee_team_id")?,
        grantee_project: query_param::<ProjectId>(&query, "grantee_project_id")?,
        resource_kind: query_param::<String>(&query, "resource_kind")?,
    };
    let rows = st
        .service
        .grants
        .list_grants(&caller.actor, filter, cursor_id(&page)?, fetch_limit(&page))
        .await
        .map_err(tenancy_error)?;
    Ok(page_reply(rows, &page, |g| g.id.to_string(), grant_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ModelGrantCreateBody)]
pub(crate) struct NewGrantBody {
    model_group_id: String,
    grantee_kind: String,
    grantee_id: String,
}

async fn create_grant<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: NewGrantBody = json_body(&parts.headers, body).await?;
    let grantee = match body.grantee_kind.as_str() {
        "org" => Grantee::Org(parsed::<OrgId>(&body.grantee_id, "grantee_id")?),
        "team" => Grantee::Team(parsed::<TeamId>(&body.grantee_id, "grantee_id")?),
        "project" => Grantee::Project(parsed::<ProjectId>(&body.grantee_id, "grantee_id")?),
        _ => {
            return Err(AdminError::bad_request(
                "`grantee_kind` is `org`, `team` or `project`",
            ));
        }
    };
    let id = st
        .service
        .grants
        .create_grant(
            &caller.actor,
            NewGrant {
                model_group: parsed::<ModelGroupId>(&body.model_group_id, "model_group_id")?,
                grantee,
            },
        )
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

async fn read_grant<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .grants
        .get_grant(&caller.actor, path_id::<GrantId>(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&grant_json(&row)))
}

async fn revoke_grant<Au: AdminAuthority, T: LimitTemplateFlows, G: GrantFlows>(
    State(st): St<Au, T, G>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .grants
        .revoke_grant(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(no_content())
}

/// A role and the permission names it holds.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RoleView {
    pub name: String,
    #[schema(value_type = Vec<String>)]
    pub permissions: Value,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RolesReply {
    pub roles: Vec<RoleView>,
}

/// A named limit policy that others refer to; the single read carries its version as `ETag`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LimitTemplateView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    #[schema(value_type = Object)]
    pub policy: Value,
    pub version: u64,
}

/// A team, key lineage or end user that refers to a template: its id, organization and name (the
/// external id of an end user).
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ReferrerView {
    pub id: String,
    pub org_id: String,
    pub name: Option<String>,
}

/// What refers to a template inside the caller's visible scope, at most 200 of each kind;
/// `truncated` is true when one kind had more.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct TemplateReferrersView {
    pub teams: Vec<ReferrerView>,
    pub keys: Vec<ReferrerView>,
    pub end_users: Vec<ReferrerView>,
    pub truncated: bool,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AccessGroupView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub description: Option<String>,
    pub version: u64,
}

/// An access group with its members; the response carries its version as `ETag`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AccessGroupDetailView {
    #[serde(flatten)]
    pub group: AccessGroupView,
    pub model_group_ids: Vec<String>,
    pub mcp_server_ids: Vec<String>,
    pub claude_code_plugin_ids: Vec<String>,
    pub agent_ids: Vec<String>,
}

/// A grant of a model group (or another resource) to an organization, team or project.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ModelGrantView {
    pub id: String,
    #[schema(value_type = String)]
    pub resource_kind: Value,
    #[schema(value_type = String)]
    pub resource_id: Value,
    pub grantee: GranteeView,
    #[schema(value_type = Option<String>)]
    pub created_by_user_id: Value,
}
