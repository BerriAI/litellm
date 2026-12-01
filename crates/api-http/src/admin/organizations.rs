//! `/admin/v1/organizations` (design §8.11.2; plan P10 Task 11): list, create, read, update and
//! delete, and the organization's own limit policy. A platform administrator does all of it; an
//! organization administrator reads its organization and changes its name only (the use case
//! checks which fields a patch touches).

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, put};
use litellm_app::admin::tenancy::TenancyFlows;
use litellm_app::admin::types::{OrgPatch, OrgRow};
use litellm_domain::ids::OrgId;
use litellm_domain::limits::LimitPolicy;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::etag::with_etag;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::identity::present;
use super::paging::{decode_cursor, encode_cursor, paged};
use super::{LimitPolicyBody, created, ok, parsed, path_id, tenancy_error};
use crate::session::PublicEdge;

pub fn router<Au, T>(auth: Au, service: Arc<T>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    T: TenancyFlows,
{
    Router::new()
        .route(
            "/admin/v1/organizations",
            get(list::<Au, T>).post(create::<Au, T>),
        )
        .route(
            "/admin/v1/organizations/{id}",
            get(read::<Au, T>)
                .patch(update::<Au, T>)
                .delete(remove::<Au, T>),
        )
        .route(
            "/admin/v1/organizations/{id}/limit-policy",
            put(put_policy::<Au, T>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn org_json(row: &OrgRow) -> Value {
    json!({
        "id": row.id,
        "name": row.name,
        "version": row.version,
        "allowed_models": row.allowed_models,
        "end_user_auto_create": row.end_user_auto_create,
        "end_user_cap": row.end_user_cap,
    })
}

async fn list<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(_query): RawQuery,
) -> Result<Response, AdminError> {
    let after = match page.cursor.as_deref() {
        None => None,
        Some(cursor) => {
            let ((), id): ((), String) = decode_cursor(cursor)?;
            Some(parsed::<OrgId>(&id, "cursor")?)
        }
    };
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let rows = st
        .service
        .list_orgs(&caller.actor, after, limit)
        .await
        .map_err(tenancy_error)?;
    let (rows, next_cursor) = paged(rows, page.limit, |o| encode_cursor(&(), &o.id.to_string()));
    Ok(ok(&json!({
        "items": rows.iter().map(org_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateBody {
    name: String,
}

async fn create<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateBody = json_body(&parts.headers, body).await?;
    let id = st
        .service
        .create_org(&caller.actor, body.name)
        .await
        .map_err(tenancy_error)?;
    Ok(created(&json!({"id": id})))
}

async fn read<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .get_org(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&org_json(&row)), row.version))
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct PatchBody {
    name: Option<String>,
    allowed_models: Option<Vec<String>>,
    end_user_auto_create: Option<bool>,
    end_user_cap: Option<i32>,
    #[serde(default, deserialize_with = "present")]
    end_user_default_policy: Option<Option<LimitPolicy>>,
}

async fn update<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PatchBody = json_body(&parts.headers, body).await?;
    let patch = OrgPatch {
        name: body.name,
        allowed_models: body.allowed_models,
        end_user_auto_create: body.end_user_auto_create,
        end_user_cap: body.end_user_cap,
        end_user_default_policy: body.end_user_default_policy,
    };
    let new_version = st
        .service
        .update_org(&caller.actor, path_id(&id)?, version, patch)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&json!({"version": new_version})), new_version))
}

async fn remove<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let effects = st
        .service
        .delete_org(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&json!({
        "revoked_keys": effects.revoked_keys,
        "revoked_pending": effects.revoked_pending,
        "disabled_service_accounts": effects.disabled_service_accounts,
    })))
}

async fn put_policy<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: LimitPolicyBody = json_body(&parts.headers, body).await?;
    let org: OrgId = path_id(&id)?;
    let new_version = st
        .service
        .set_limit_policy(
            &caller.actor,
            litellm_app::admin::types::LimitTarget::Org(org),
            body.policy,
            version,
        )
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&json!({"version": new_version})), new_version))
}
