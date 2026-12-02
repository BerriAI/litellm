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
use litellm_domain::ids::{AgentId, GuardrailId, OrgId, TeamId};
use litellm_domain::limits::LimitPolicy;
use litellm_domain::responses::StorePolicy;
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

use super::error::AdminError;
use super::etag::with_etag;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::identity::present;
use super::openapi::{JoinReply, TeamView};
use super::paging::{decode_cursor, encode_cursor, paged};
use super::{
    LimitPolicyBody, count, created, id_reply, ok, page_reply, parsed, path_id, query_param, shape,
    tenancy_error, version_reply,
};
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
            get(read::<Au, T>)
                .patch(update::<Au, T>)
                .delete(remove::<Au, T>),
        )
        .route("/admin/v1/teams/{id}/join", post(join::<Au, T>))
        .route("/admin/v1/teams/{id}/block", post(block::<Au, T>))
        .route("/admin/v1/teams/{id}/unblock", post(unblock::<Au, T>))
        .route(
            "/admin/v1/teams/{id}/member-permissions",
            get(member_permissions::<Au, T>),
        )
        .route(
            "/admin/v1/teams/{id}/limit-policy",
            put(put_policy::<Au, T>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn team_view(row: &TeamRow) -> TeamView {
    TeamView {
        id: row.id.to_string(),
        org_id: row.org.to_string(),
        name: row.name.clone(),
        version: row.version,
        blocked: row.blocked,
        deleted: row.deleted,
    }
}

fn team_json(row: &TeamRow) -> Value {
    shape(&team_view(row))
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
    Ok(ok(&page_reply(
        rows.iter().map(team_json).collect(),
        next_cursor,
    )))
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
    Ok(created(&shape(&JoinReply {
        membership_id: membership.to_string(),
        team_id: team.to_string(),
    })))
}

fn detail_json(detail: &TeamDetail) -> Value {
    let row = &detail.row;
    shape(&TeamDetailView {
        id: row.id.to_string(),
        org_id: row.org.to_string(),
        name: row.name.clone(),
        version: row.version,
        blocked: row.blocked,
        deleted: row.deleted,
        allowed_models: detail.allowed_models.clone(),
        model_aliases: detail.model_aliases.clone(),
        allowed_tags: detail.allowed_tags.clone(),
        default_tags: detail.default_tags.clone(),
        end_user_sources: detail.end_user_sources.clone(),
        priority_class: detail.priority_class.clone(),
        ptu_share: detail.ptu_share.clone(),
        store_policy: detail.store_policy.clone(),
        joinable: detail.joinable,
        policies: detail.policies.clone(),
        allowed_prompts: detail.allowed_prompts.clone(),
        allowed_plugins: detail.allowed_plugins.clone(),
        allowed_search_tools: detail.allowed_search_tools.clone(),
        allowed_harnesses: detail.allowed_harnesses.clone(),
        allow_request_modification: detail.allow_request_modification,
        disable_global_guardrails: detail.disable_global_guardrails,
        opted_out_global_guardrails: detail
            .opted_out_global_guardrails
            .iter()
            .map(ToString::to_string)
            .collect(),
        allowed_agents: detail
            .allowed_agents
            .as_ref()
            .map(|ids| ids.iter().map(ToString::to_string).collect()),
    })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = TeamCreateBody)]
pub(crate) struct CreateBody {
    org_id: String,
    name: String,
    #[schema(value_type = Option<Object>)]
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
    Ok(created(&id_reply(&id)))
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

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = TeamPatchBody)]
pub(crate) struct PatchBody {
    name: Option<String>,
    allowed_models: Option<Vec<String>>,
    model_aliases: Option<BTreeMap<String, String>>,
    blocked: Option<bool>,
    allowed_tags: Option<Vec<String>>,
    default_tags: Option<Vec<String>>,
    end_user_sources: Option<Vec<String>>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    priority_class: Option<Option<String>>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    ptu_share: Option<Option<Decimal>>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<Object>)]
    store_policy: Option<Option<StorePolicy>>,
    joinable: Option<bool>,
    policies: Option<Vec<String>>,
    allowed_prompts: Option<Vec<String>>,
    allowed_plugins: Option<Vec<String>>,
    allowed_search_tools: Option<Vec<String>>,
    allowed_harnesses: Option<Vec<String>>,
    allow_request_modification: Option<bool>,
    disable_global_guardrails: Option<bool>,
    #[schema(value_type = Option<Vec<String>>)]
    opted_out_global_guardrails: Option<Vec<GuardrailId>>,
    /// Absent: unchanged; null: no restriction; a list of agent ids: the agents its keys may reach.
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<Vec<String>>)]
    allowed_agents: Option<Option<Vec<String>>>,
}

impl TryFrom<PatchBody> for TeamPatch {
    type Error = AdminError;

    fn try_from(body: PatchBody) -> Result<TeamPatch, AdminError> {
        let allowed_agents = match body.allowed_agents {
            None => None,
            Some(None) => Some(None),
            Some(Some(ids)) => Some(Some(
                ids.iter()
                    .map(|id| parsed::<AgentId>(id, "allowed_agents"))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
        };
        Ok(TeamPatch {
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
            allow_request_modification: body.allow_request_modification,
            disable_global_guardrails: body.disable_global_guardrails,
            opted_out_global_guardrails: body.opted_out_global_guardrails,
            allowed_agents,
        })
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
        .update_team(&caller.actor, path_id(&id)?, version, body.try_into()?)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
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
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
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
    Ok(ok(&shape(&super::organizations::OrgDeleteEffects {
        revoked_keys: count(effects.revoked_keys),
        revoked_pending: count(effects.revoked_pending),
        disabled_service_accounts: count(effects.disabled_service_accounts),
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
    Ok(ok(&shape(&TeamMemberPermissionsReply {
        permissions: permissions.into_iter().map(str::to_owned).collect(),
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
    let team: TeamId = path_id(&id)?;
    let new_version = st
        .service
        .set_limit_policy(&caller.actor, LimitTarget::Team(team), body.policy, version)
        .await
        .map_err(tenancy_error)?;
    Ok(with_etag(ok(&version_reply(new_version)), new_version))
}

/// A team in full: the listed members and the settings `GET /teams/{id}` adds; the response also
/// carries its version as `ETag`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct TeamDetailView {
    pub id: String,
    pub org_id: String,
    pub name: String,
    pub version: u64,
    pub blocked: bool,
    pub deleted: bool,
    pub allowed_models: Vec<String>,
    #[schema(value_type = Object)]
    pub model_aliases: Value,
    pub allowed_tags: Vec<String>,
    pub default_tags: Vec<String>,
    pub end_user_sources: Vec<String>,
    pub priority_class: Option<String>,
    pub ptu_share: Option<String>,
    #[schema(value_type = Option<Object>)]
    pub store_policy: Option<Value>,
    pub joinable: bool,
    pub policies: Vec<String>,
    pub allowed_prompts: Vec<String>,
    pub allowed_plugins: Vec<String>,
    pub allowed_search_tools: Vec<String>,
    pub allowed_harnesses: Vec<String>,
    pub allow_request_modification: bool,
    pub disable_global_guardrails: bool,
    pub opted_out_global_guardrails: Vec<String>,
    /// The agents the team's keys may reach; null is unrestricted.
    pub allowed_agents: Option<Vec<String>>,
}

/// The permissions a plain member of the team holds.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct TeamMemberPermissionsReply {
    pub permissions: Vec<String>,
}
