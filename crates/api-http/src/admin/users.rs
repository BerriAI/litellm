//! `/admin/v1/users`, `/service-accounts`, `/end-users`, `/tags` and `/meta/roles` (design §8.11.2;
//! plan P10 Task 12a). Bulk requests are atomic: one failing item rolls the whole batch back and the
//! reply names the item. `/customer/*` and `/end_user/*` of the old API are the same end-user
//! resource.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post, put};
use litellm_app::admin::end_user_admin::EndUserFlows;
use litellm_app::admin::types::{
    BulkFailure, EndUserAdminRow, NewServiceAccount, NewTag, NewUser, ServiceAccountPatch,
    ServiceAccountRow, TagRow, UserFilter, UserPatch, UserRow,
};
use litellm_app::admin::users::UserFlows;
use litellm_domain::authz::Role;
use litellm_domain::ids::{EndUserId, OrgId, ServiceAccountId, TagId, TeamId, UserId};
use litellm_domain::limits::LimitPolicy;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::etag::with_etag;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::identity::present;
use super::openapi::IdReply;
use super::paging::{decode_cursor, encode_cursor, paged};
use super::{
    LimitPolicyBody, count, created, id_reply, no_content, ok, parsed, path_id, query_param, shape,
    tenancy_error, version_reply,
};
use crate::session::PublicEdge;

/// The state of the user routes: users, ServiceAccounts and tags, and end users.
pub struct UserState<U, E> {
    pub users: Arc<U>,
    pub end_users: Arc<E>,
}

impl<U, E> Clone for UserState<U, E> {
    fn clone(&self) -> Self {
        UserState {
            users: Arc::clone(&self.users),
            end_users: Arc::clone(&self.end_users),
        }
    }
}

type St<Au, U, E> = State<Group<Au, UserState<U, E>>>;

pub fn router<Au, U, E>(auth: Au, users: Arc<U>, end_users: Arc<E>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    U: UserFlows,
    E: EndUserFlows,
{
    Router::new()
        .route(
            "/admin/v1/users",
            get(list_users::<Au, U, E>).post(create_user::<Au, U, E>),
        )
        .route(
            "/admin/v1/users/{id}",
            get(read_user::<Au, U, E>)
                .patch(update_user::<Au, U, E>)
                .delete(delete_user::<Au, U, E>),
        )
        .route("/admin/v1/users/bulk-create", post(bulk_create::<Au, U, E>))
        .route("/admin/v1/users/bulk-update", post(bulk_update::<Au, U, E>))
        .route("/admin/v1/users/{id}/block", post(block_user::<Au, U, E>))
        .route(
            "/admin/v1/users/{id}/unblock",
            post(unblock_user::<Au, U, E>),
        )
        .route(
            "/admin/v1/service-accounts",
            get(list_service_accounts::<Au, U, E>).post(create_service_account::<Au, U, E>),
        )
        .route(
            "/admin/v1/service-accounts/{id}",
            get(read_service_account::<Au, U, E>)
                .patch(update_service_account::<Au, U, E>)
                .delete(delete_service_account::<Au, U, E>),
        )
        .route(
            "/admin/v1/tags",
            get(list_tags::<Au, U, E>).post(create_tag::<Au, U, E>),
        )
        .route(
            "/admin/v1/tags/{id}",
            get(read_tag::<Au, U, E>)
                .patch(update_tag::<Au, U, E>)
                .delete(delete_tag::<Au, U, E>),
        )
        .route(
            "/admin/v1/end-users",
            get(list_end_users::<Au, U, E>).post(create_end_user::<Au, U, E>),
        )
        .route(
            "/admin/v1/end-users/{id}",
            get(read_end_user::<Au, U, E>).delete(delete_end_user::<Au, U, E>),
        )
        .route(
            "/admin/v1/end-users/{id}/limit-policy",
            put(put_end_user_policy::<Au, U, E>),
        )
        .route(
            "/admin/v1/end-users/{id}/block",
            post(block_end_user::<Au, U, E>),
        )
        .route(
            "/admin/v1/end-users/{id}/unblock",
            post(unblock_end_user::<Au, U, E>),
        )
        .with_state(Group {
            auth,
            service: Arc::new(UserState { users, end_users }),
            edge,
        })
}

fn user_json(row: &UserRow) -> Value {
    shape(&UserView {
        id: row.id.to_string(),
        email: row.email.clone(),
        status: row.status.clone(),
        platform_role: row.platform_role.map(|r| r.name().to_owned()),
        display_name: row.display_name.clone(),
        version: row.version,
    })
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

fn fetch_limit(page: &Page) -> u32 {
    u32::try_from(page.limit + 1).unwrap_or(u32::MAX)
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

async fn list_users<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let filter = UserFilter {
        q: query_param(&query, "q")?,
        role: query_param::<Role>(&query, "role")?,
        org: query_param::<OrgId>(&query, "org_id")?,
    };
    let rows = st
        .service
        .users
        .list_users(&caller.actor, filter, cursor_id(&page)?, fetch_limit(&page))
        .await
        .map_err(tenancy_error)?;
    Ok(page_reply(rows, &page, |u| u.id.to_string(), user_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = UserCreateBody)]
pub(crate) struct NewUserBody {
    email: String,
    platform_role: Option<String>,
}

impl NewUserBody {
    fn into_new(self) -> Result<NewUser, AdminError> {
        Ok(NewUser {
            email: self.email,
            platform_role: self
                .platform_role
                .map(|r| parsed::<Role>(&r, "platform_role"))
                .transpose()?,
        })
    }
}

async fn create_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: NewUserBody = json_body(&parts.headers, body).await?;
    let id = st
        .service
        .users
        .create_user(&caller.actor, body.into_new()?)
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

async fn read_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .users
        .get_user(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&user_json(&row)), row.version))
}

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct UserPatchBody {
    email: Option<String>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    display_name: Option<Option<String>>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    platform_role: Option<Option<String>>,
}

impl UserPatchBody {
    fn into_patch(self) -> Result<UserPatch, AdminError> {
        Ok(UserPatch {
            email: self.email,
            display_name: self.display_name,
            platform_role: self
                .platform_role
                .map(|role| {
                    role.map(|r| parsed::<Role>(&r, "platform_role"))
                        .transpose()
                })
                .transpose()?,
        })
    }
}

async fn update_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: UserPatchBody = json_body(&parts.headers, body).await?;
    let new_version = st
        .service
        .users
        .update_user(&caller.actor, path_id(&id)?, version, body.into_patch()?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

async fn delete_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let effects = st
        .service
        .users
        .delete_user(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&shape(&UserDeleteEffects {
        blocked_keys: count(effects.blocked_keys),
        revoked_keys: count(effects.revoked_keys),
        revoked_pending: count(effects.revoked_pending),
    })))
}

async fn block_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let effects = st
        .service
        .users
        .block_user(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&shape(&UserBlockEffects {
        blocked_keys: count(effects.blocked_keys),
        revoked_keys: count(effects.revoked_keys),
    })))
}

async fn unblock_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let changed = st
        .service
        .users
        .unblock_user(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&shape(&UserUnblockReply { changed })))
}

/// A failed bulk request: the status of the item's refusal, with `details.index` naming the item.
fn bulk_error(failure: BulkFailure) -> AdminError {
    let index = failure.index;
    let error = tenancy_error(failure.error);
    let (status, code) = (error.status(), error.code());
    AdminError::new(status, code, "a bulk item was refused; nothing was written")
        .with_details(json!({"index": index}))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = UserBulkCreateBody)]
pub(crate) struct BulkCreateBody {
    items: Vec<NewUserBody>,
}

async fn bulk_create<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: BulkCreateBody = json_body(&parts.headers, body).await?;
    let items = body
        .items
        .into_iter()
        .map(NewUserBody::into_new)
        .collect::<Result<Vec<_>, _>>()?;
    let ids = st
        .service
        .users
        .bulk_create_users(&caller.actor, items)
        .await
        .map_err(bulk_error)?;
    Ok(created(&shape(&UserBulkCreateReply {
        results: ids
            .iter()
            .map(|id| IdReply { id: id.to_string() })
            .collect(),
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = UserBulkUpdateItem)]
pub(crate) struct BulkUpdateItem {
    id: String,
    version: u64,
    #[serde(flatten)]
    patch: UserPatchBody,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = UserBulkUpdateBody)]
pub(crate) struct BulkUpdateBody {
    items: Vec<BulkUpdateItem>,
}

async fn bulk_update<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: BulkUpdateBody = json_body(&parts.headers, body).await?;
    let items = body
        .items
        .into_iter()
        .map(|item| {
            Ok((
                parsed::<UserId>(&item.id, "id")?,
                item.version,
                item.patch.into_patch()?,
            ))
        })
        .collect::<Result<Vec<_>, AdminError>>()?;
    let ids: Vec<UserId> = items.iter().map(|(id, _, _)| *id).collect();
    let versions = st
        .service
        .users
        .bulk_update_users(&caller.actor, items)
        .await
        .map_err(bulk_error)?;
    Ok(ok(&shape(&UserBulkUpdateReply {
        results: ids
            .iter()
            .zip(versions)
            .map(|(id, version)| UserBulkUpdated {
                id: id.to_string(),
                version,
            })
            .collect(),
    })))
}

fn service_account_json(row: &ServiceAccountRow) -> Value {
    shape(&ServiceAccountView {
        id: row.id.to_string(),
        org_id: row.org.to_string(),
        team_id: row.team.to_string(),
        name: row.name.clone(),
        role: row.role.name().to_owned(),
        status: row.status.clone(),
        version: row.version,
    })
}

async fn list_service_accounts<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let rows = st
        .service
        .users
        .list_service_accounts(&caller.actor, cursor_id(&page)?, fetch_limit(&page))
        .await
        .map_err(tenancy_error)?;
    Ok(page_reply(
        rows,
        &page,
        |s| s.id.to_string(),
        service_account_json,
    ))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ServiceAccountCreateBody)]
pub(crate) struct NewServiceAccountBody {
    team_id: String,
    name: String,
    role: String,
}

async fn create_service_account<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: NewServiceAccountBody = json_body(&parts.headers, body).await?;
    let id = st
        .service
        .users
        .create_service_account(
            &caller.actor,
            NewServiceAccount {
                team: parsed::<TeamId>(&body.team_id, "team_id")?,
                name: body.name,
                role: parsed::<Role>(&body.role, "role")?,
            },
        )
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

async fn read_service_account<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .users
        .get_service_account(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&service_account_json(&row)), row.version))
}

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ServiceAccountPatchBody)]
pub(crate) struct ServiceAccountPatchBody {
    name: Option<String>,
    role: Option<String>,
    disabled: Option<bool>,
}

async fn update_service_account<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: ServiceAccountPatchBody = json_body(&parts.headers, body).await?;
    let patch = ServiceAccountPatch {
        name: body.name,
        role: body.role.map(|r| parsed::<Role>(&r, "role")).transpose()?,
        disabled: body.disabled,
    };
    let new_version = st
        .service
        .users
        .update_service_account(
            &caller.actor,
            path_id::<ServiceAccountId>(&id)?,
            version,
            patch,
        )
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

async fn delete_service_account<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let effects = st
        .service
        .users
        .delete_service_account(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&shape(&ServiceAccountDeleteEffects {
        revoked_keys: count(effects.revoked_keys),
    })))
}

fn tag_json(row: &TagRow) -> Value {
    shape(&TagView {
        id: row.id.to_string(),
        org_id: row.org.to_string(),
        name: row.name.clone(),
        version: row.version,
    })
}

async fn list_tags<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let rows = st
        .service
        .users
        .list_tags(&caller.actor, cursor_id(&page)?, fetch_limit(&page))
        .await
        .map_err(tenancy_error)?;
    Ok(page_reply(rows, &page, |t| t.id.to_string(), tag_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = TagCreateBody)]
pub(crate) struct NewTagBody {
    org_id: String,
    name: String,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    policy: Option<LimitPolicy>,
}

async fn create_tag<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: NewTagBody = json_body(&parts.headers, body).await?;
    let id = st
        .service
        .users
        .create_tag(
            &caller.actor,
            NewTag {
                org: parsed::<OrgId>(&body.org_id, "org_id")?,
                name: body.name,
                policy: body.policy,
            },
        )
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

async fn read_tag<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .users
        .get_tag(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&tag_json(&row)), row.version))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct TagPatchBody {
    name: String,
}

async fn update_tag<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: TagPatchBody = json_body(&parts.headers, body).await?;
    let new_version = st
        .service
        .users
        .update_tag(&caller.actor, path_id::<TagId>(&id)?, version, body.name)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

async fn delete_tag<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let cleanup = st
        .service
        .users
        .delete_tag(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&shape(&TagDeleteCleanup {
        cleaned_keys: count(cleanup.keys),
        cleaned_teams: count(cleanup.teams),
    })))
}

fn end_user_json(row: &EndUserAdminRow) -> Value {
    shape(&EndUserView {
        id: row.id.to_string(),
        org_id: row.org.to_string(),
        external_id: row.external_id.clone(),
        blocked: row.blocked,
        limit_policy: row.policy.as_ref().map(shape),
        limit_template_id: row.template.map(|t| t.to_string()),
        version: row.version,
    })
}

async fn list_end_users<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org = query_param::<OrgId>(&query, "org_id")?;
    let rows = st
        .service
        .end_users
        .list_end_users(&caller.actor, org, cursor_id(&page)?, fetch_limit(&page))
        .await
        .map_err(tenancy_error)?;
    Ok(page_reply(rows, &page, |e| e.id.to_string(), end_user_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EndUserCreateBody)]
pub(crate) struct NewEndUserBody {
    org_id: String,
    external_id: String,
}

async fn create_end_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: NewEndUserBody = json_body(&parts.headers, body).await?;
    let id = st
        .service
        .end_users
        .create_end_user(
            &caller.actor,
            parsed::<OrgId>(&body.org_id, "org_id")?,
            body.external_id,
        )
        .await
        .map_err(tenancy_error)?;
    Ok(created(&id_reply(&id)))
}

async fn read_end_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .end_users
        .get_end_user(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&end_user_json(&row)), row.version))
}

async fn put_end_user_policy<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: LimitPolicyBody = json_body(&parts.headers, body).await?;
    let end_user: EndUserId = path_id(&id)?;
    let new_version = st
        .service
        .end_users
        .update_policy(&caller.actor, end_user, version, body.policy)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

async fn block_end_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .end_users
        .set_blocked(&caller.actor, path_id(&id)?, true)
        .await
        .map_err(tenancy_error)?;
    Ok(no_content())
}

async fn unblock_end_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .end_users
        .set_blocked(&caller.actor, path_id(&id)?, false)
        .await
        .map_err(tenancy_error)?;
    Ok(no_content())
}

async fn delete_end_user<Au: AdminAuthority, U: UserFlows, E: EndUserFlows>(
    State(st): St<Au, U, E>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .end_users
        .delete_end_user(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(no_content())
}

/// A user as listed and shown; the single read also carries its version as `ETag`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct UserView {
    pub id: String,
    pub email: String,
    /// `active`, `disabled` or `scim_deactivated`.
    pub status: String,
    pub platform_role: Option<String>,
    pub display_name: Option<String>,
    pub version: u64,
}

/// What deleting a user did to the user's keys.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct UserDeleteEffects {
    pub blocked_keys: u64,
    pub revoked_keys: u64,
    pub revoked_pending: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct UserBlockEffects {
    pub blocked_keys: u64,
    pub revoked_keys: u64,
}

/// `changed` is false when the user was not blocked.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct UserUnblockReply {
    pub changed: bool,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct UserBulkCreateReply {
    pub results: Vec<IdReply>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct UserBulkUpdated {
    pub id: String,
    pub version: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct UserBulkUpdateReply {
    pub results: Vec<UserBulkUpdated>,
}

/// A service account; `status` is `active` or `disabled`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ServiceAccountView {
    pub id: String,
    pub org_id: String,
    pub team_id: String,
    pub name: String,
    pub role: String,
    pub status: String,
    pub version: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ServiceAccountDeleteEffects {
    pub revoked_keys: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct TagView {
    pub id: String,
    pub org_id: String,
    pub name: String,
    pub version: u64,
}

/// What deleting a tag removed it from.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct TagDeleteCleanup {
    pub cleaned_keys: u64,
    pub cleaned_teams: u64,
}

/// An end user of an organization; `limit_policy` is the user's own policy, if any.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct EndUserView {
    pub id: String,
    pub org_id: String,
    pub external_id: String,
    pub blocked: bool,
    #[schema(value_type = Option<Object>)]
    pub limit_policy: Option<Value>,
    pub limit_template_id: Option<String>,
    pub version: u64,
}
