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
    AccessGroupId, GrantId, LimitTemplateId, McpServerId, ModelGroupId, OrgId, ProjectId, TeamId,
};
use litellm_domain::limits::LimitPolicy;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::etag::with_etag;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::identity::present;
use super::paging::{decode_cursor, encode_cursor, paged};
use super::{created, no_content, ok, parsed, path_id, query_param, tenancy_error};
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
    Ok(ok(&json!({
        "roles": all.iter().map(|role| json!({
            "name": role.name(),
            "permissions": litellm_domain::permissions::role_permissions(*role),
        })).collect::<Vec<_>>(),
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
    ok(&json!({"items": rows.iter().map(render).collect::<Vec<_>>(), "next_cursor": next_cursor}))
}

fn fetch_limit(page: &Page) -> u32 {
    u32::try_from(page.limit + 1).unwrap_or(u32::MAX)
}

fn template_json(row: &TemplateRow) -> Value {
    json!({
        "id": row.id,
        "owner_org_id": row.owner_org,
        "name": row.name,
        "policy": row.policy,
        "version": row.version,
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NewTemplateBody {
    #[serde(default)]
    owner_org_id: Option<String>,
    name: String,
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
    Ok(created(&json!({"id": id})))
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

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct TemplatePatchBody {
    name: Option<String>,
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
    Ok(with_etag(ok(&json!({"version": new_version})), new_version))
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

fn group_json(row: &AccessGroupRow) -> Value {
    json!({
        "id": row.id,
        "owner_org_id": row.owner_org,
        "name": row.name,
        "description": row.description,
        "version": row.version,
    })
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NewGroupBody {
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
    Ok(created(&json!({"id": id})))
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
    let mut view = group_json(&row);
    if let Value::Object(map) = &mut view {
        map.insert(
            "model_group_ids".to_owned(),
            json!(
                members
                    .iter()
                    .filter_map(|m| m.model_group)
                    .collect::<Vec<_>>()
            ),
        );
        map.insert(
            "mcp_server_ids".to_owned(),
            json!(
                members
                    .iter()
                    .filter_map(|m| m.mcp_server)
                    .collect::<Vec<_>>()
            ),
        );
        map.insert(
            "agent_ids".to_owned(),
            json!(members.iter().filter_map(|m| m.agent).collect::<Vec<_>>()),
        );
    }
    Ok(with_etag(ok(&view), row.version))
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct GroupPatchBody {
    name: Option<String>,
    #[serde(default, deserialize_with = "present")]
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
    Ok(with_etag(ok(&json!({"version": new_version})), new_version))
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MembersBody {
    model_group_ids: Option<Vec<String>>,
    mcp_server_ids: Option<Vec<String>>,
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
    if body.model_group_ids.is_none() && body.mcp_server_ids.is_none() {
        return Err(AdminError::bad_request(
            "name model_group_ids, mcp_server_ids or both",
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
    Ok(with_etag(ok(&json!({"version": new_version})), new_version))
}

fn grant_json(row: &GrantRow) -> Value {
    let (kind, id) = match row.grantee {
        Grantee::Org(id) => ("org", id.to_string()),
        Grantee::Team(id) => ("team", id.to_string()),
        Grantee::Project(id) => ("project", id.to_string()),
    };
    json!({
        "id": row.id,
        "resource_kind": row.resource_kind,
        "resource_id": row.resource_id,
        "grantee": {"kind": kind, "id": id},
        "created_by_user_id": row.created_by,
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NewGrantBody {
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
    Ok(created(&json!({"id": id})))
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
