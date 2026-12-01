//! `/admin/v1/teams` (design §8.11.2; plan P10 Tasks 8 and 11): the visible teams, the teams a user
//! may join (`?joinable=true`), `POST /teams/{id}/join`, create, read, update, block and unblock,
//! delete, the team's limit policy and the read-only permission set of a plain member.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post, put};
use litellm_app::admin::scope::failure as to_failure;
use litellm_app::admin::tenancy::{ListedTeam as TeamRow, TenancyFlows};
use litellm_app::admin::types::{CascadeMode, LimitTarget, NewTeam, TeamDetail, TeamPatch};
use litellm_domain::ids::{OrgId, TeamId};
use litellm_domain::limits::LimitPolicy;
use litellm_domain::responses::StorePolicy;
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

use super::error::AdminError;
use super::etag::with_etag;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::identity::present;
use super::paging::{decode_cursor, encode_cursor, paged};
use super::{LimitPolicyBody, created, ok, parsed, path_id, query_param, tenancy_error};
use crate::session::PublicEdge;

pub fn router<Au, T>(auth: Au, service: Arc<T>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    T: TenancyFlows,
{
    Router::new()
        .route("/admin/v1/teams", get(list::<Au, T>).post(create::<Au, T>))
        .route(
            "/admin/v1/teams/{id}",
            get(read::<Au, T>).patch(update::<Au, T>).delete(remove::<Au, T>),
        )
        .route("/admin/v1/teams/{id}/join", post(join::<Au, T>))
        .route("/admin/v1/teams/{id}/block", post(block::<Au, T>))
        .route("/admin/v1/teams/{id}/unblock", post(unblock::<Au, T>))
        .route(
            "/admin/v1/teams/{id}/member-permissions",
            get(member_permissions::<Au, T>),
        )
        .route("/admin/v1/teams/{id}/limit-policy", put(put_policy::<Au, T>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn team_json(row: &TeamRow) -> Value {
    json!({
        "id": row.id,
        "org_id": row.org,
        "name": row.name,
        "version": row.version,
        "blocked": row.blocked,
        "deleted": row.deleted,
    })
}

#[utoipa::path(get, path = "/admin/v1/teams", tag = "teams", operation_id = "teams_list", params(("joinable" = Option<String>, Query, description = "true: the teams the caller may join"), ("state" = Option<String>, Query, description = "deleted"), ("org_id" = Option<String>, Query, description = "only the teams of this organization, within the caller's visible scope"), ("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, body = crate::admin::openapi::TeamPage), (status = 400, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let joinable: Option<String> = query_param(&query, "joinable")?;
    let state: Option<String> = query_param(&query, "state")?;
    let q: Option<String> = query_param(&query, "q")?;
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let deleted = match state.as_deref() {
        None | Some("active") => false,
        Some("deleted") => true,
        Some(_) => return Err(AdminError::bad_request("`state` is `deleted` or absent")),
    };
    // A cursor names the last team of the previous page by its name and id.
    let after = match page.cursor.as_deref() {
        None => None,
        Some(cursor) => {
            let (name, id): (String, String) = decode_cursor(cursor)?;
            Some((name, parsed::<TeamId>(&id, "cursor")?))
        }
    };
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let rows = match joinable.as_deref() {
        None => {
            st.service
                .list_teams(&caller.actor, deleted, q, org, after, limit)
                .await
        }
        Some("true") if !deleted => {
            st.service
                .list_joinable_teams(&caller.actor, after, limit)
                .await
        }
        Some(_) => {
            return Err(AdminError::bad_request(
                "`joinable` is `true` and cannot be combined with `state=deleted`",
            ));
        }
    }
    .map_err(|e| AdminError::from(to_failure(e)))?;
    let (rows, next_cursor) = paged(rows, page.limit, |t| {
        encode_cursor(&t.name, &t.id.to_string())
    });
    Ok(ok(&json!({
        "items": rows.iter().map(team_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(post, path = "/admin/v1/teams/{id}/join", tag = "teams", params(("id" = String, Path)), responses((status = 201, body = crate::admin::openapi::JoinReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn join<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let team: TeamId = path_id(&id)?;
    let membership = st
        .service
        .join_team(&caller.actor, team)
        .await
        .map_err(|e| AdminError::from(to_failure(e)))?;
    Ok(created(
        &json!({"membership_id": membership, "team_id": team}),
    ))
}

fn detail_json(detail: &TeamDetail) -> Value {
    let mut view = team_json(&detail.row);
    if let Value::Object(map) = &mut view {
        for (name, value) in [
            ("allowed_models", json!(detail.allowed_models)),
            ("model_aliases", detail.model_aliases.clone()),
            ("allowed_tags", json!(detail.allowed_tags)),
            ("default_tags", json!(detail.default_tags)),
            ("end_user_sources", json!(detail.end_user_sources)),
            ("priority_class", json!(detail.priority_class)),
            ("ptu_share", json!(detail.ptu_share)),
            ("store_policy", json!(detail.store_policy)),
            ("joinable", json!(detail.joinable)),
            ("policies", json!(detail.policies)),
            ("allowed_prompts", json!(detail.allowed_prompts)),
            ("allowed_plugins", json!(detail.allowed_plugins)),
            ("allowed_search_tools", json!(detail.allowed_search_tools)),
            ("allowed_harnesses", json!(detail.allowed_harnesses)),
        ] {
            map.insert(name.to_owned(), value);
        }
    }
    view
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateBody {
    org_id: String,
    name: String,
    limit_policy: Option<LimitPolicy>,
    allowed_models: Option<Vec<String>>,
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
        .create_team(
            &caller.actor,
            NewTeam {
                org: parsed::<OrgId>(&body.org_id, "org_id")?,
                name: body.name,
                limit_policy: body.limit_policy,
                allowed_models: body.allowed_models,
            },
        )
        .await
        .map_err(tenancy_error)?;
    Ok(created(&json!({"id": id})))
}

async fn read<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let detail = st
        .service
        .get_team(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&detail_json(&detail)), detail.row.version))
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct PatchBody {
    name: Option<String>,
    allowed_models: Option<Vec<String>>,
    model_aliases: Option<BTreeMap<String, String>>,
    blocked: Option<bool>,
    allowed_tags: Option<Vec<String>>,
    default_tags: Option<Vec<String>>,
    end_user_sources: Option<Vec<String>>,
    #[serde(default, deserialize_with = "present")]
    priority_class: Option<Option<String>>,
    #[serde(default, deserialize_with = "present")]
    ptu_share: Option<Option<Decimal>>,
    #[serde(default, deserialize_with = "present")]
    store_policy: Option<Option<StorePolicy>>,
    joinable: Option<bool>,
    policies: Option<Vec<String>>,
    allowed_prompts: Option<Vec<String>>,
    allowed_plugins: Option<Vec<String>>,
    allowed_search_tools: Option<Vec<String>>,
    allowed_harnesses: Option<Vec<String>>,
}

impl From<PatchBody> for TeamPatch {
    fn from(body: PatchBody) -> TeamPatch {
        TeamPatch {
            name: body.name,
            allowed_models: body.allowed_models,
            model_aliases: body.model_aliases,
            blocked: body.blocked,
            allowed_tags: body.allowed_tags,
            default_tags: body.default_tags,
            end_user_sources: body.end_user_sources,
            priority_class: body.priority_class,
            ptu_share: body.ptu_share,
            store_policy: body.store_policy,
            joinable: body.joinable,
            policies: body.policies,
            allowed_prompts: body.allowed_prompts,
            allowed_plugins: body.allowed_plugins,
            allowed_search_tools: body.allowed_search_tools,
            allowed_harnesses: body.allowed_harnesses,
        }
    }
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
    let new_version = st
        .service
        .update_team(&caller.actor, path_id(&id)?, version, body.into())
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&json!({"version": new_version})), new_version))
}

async fn set_blocked<Au: AdminAuthority, T: TenancyFlows>(
    st: &Group<Au, T>,
    caller: &AdminCaller,
    if_match: IfMatch,
    id: &str,
    blocked: bool,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let patch = TeamPatch {
        blocked: Some(blocked),
        ..TeamPatch::default()
    };
    let new_version = st
        .service
        .update_team(&caller.actor, path_id(id)?, version, patch)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&json!({"version": new_version})), new_version))
}

async fn block<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    set_blocked(&st, &caller, if_match, &id, true).await
}

async fn unblock<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    set_blocked(&st, &caller, if_match, &id, false).await
}

async fn remove<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let cascade: Option<String> = query_param(&query, "cascade")?;
    let mode = match cascade.as_deref() {
        None | Some("reject") => CascadeMode::Reject,
        Some("revoke") => CascadeMode::Revoke,
        Some(_) => {
            return Err(AdminError::bad_request(
                "`cascade` is `revoke`, `reject` or absent",
            ));
        }
    };
    let effects = st
        .service
        .delete_team(&caller.actor, path_id(&id)?, mode)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&json!({
        "revoked_keys": effects.revoked_keys,
        "revoked_pending": effects.revoked_pending,
        "disabled_service_accounts": effects.disabled_service_accounts,
    })))
}

async fn member_permissions<Au: AdminAuthority, T: TenancyFlows>(
    State(st): State<Group<Au, T>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let permissions = st
        .service
        .member_permissions(&caller.actor, path_id(&id)?)
        .await
        .map_err(tenancy_error)?;
    Ok(ok(&json!({"permissions": permissions})))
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
    let team: TeamId = path_id(&id)?;
    let new_version = st
        .service
        .set_limit_policy(&caller.actor, LimitTarget::Team(team), body.policy, version)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&json!({"version": new_version})), new_version))
}
