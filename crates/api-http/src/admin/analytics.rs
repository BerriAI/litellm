//! `/admin/v1/analytics/*` (design §8.26.5; plan P10 Task 31): read-only reports over the request
//! rollups and the ledger's rollups. `from` and `to` are UTC dates, both included; the use case
//! decides what the caller may see and how wide a window may be.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::admin::analytics::{
    AnalyticsAdmin, AnalyticsQuery, Days, DeploymentQuery, KeyBreakdown, KeyOwner, RequestGrouping,
    RequesterKind, UserOwner, paging, search_text,
};
use litellm_domain::ids::{AgentId, ApiKeyId, EndUserId, ModelGroupId, OrgId, TeamId, UserId};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{ok, path_id, query_param};
use crate::session::PublicEdge;

pub fn router<Au, A>(auth: Au, service: Arc<AnalyticsAdmin<A>>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    A: AnalyticsQuery + 'static,
{
    Router::new()
        .route("/admin/v1/analytics/overview", get(overview::<Au, A>))
        .route("/admin/v1/analytics/requests", get(requests::<Au, A>))
        .route("/admin/v1/analytics/errors", get(errors::<Au, A>))
        .route("/admin/v1/analytics/cache", get(cache::<Au, A>))
        .route("/admin/v1/analytics/model-insights", get(insights::<Au, A>))
        .route("/admin/v1/analytics/tags", get(tags::<Au, A>))
        .route("/admin/v1/analytics/user-agents", get(user_agents::<Au, A>))
        .route("/admin/v1/analytics/tools", get(tools::<Au, A>))
        .route("/admin/v1/analytics/guardrails", get(guardrails::<Au, A>))
        .route(
            "/admin/v1/analytics/guardrails/{id}",
            get(guardrail::<Au, A>),
        )
        .route(
            "/admin/v1/analytics/prompt-caching",
            get(prompt_caching::<Au, A>),
        )
        .route(
            "/admin/v1/analytics/prompt-caching/leaky-keys",
            get(leaky_keys::<Au, A>),
        )
        .route("/admin/v1/analytics/keys", get(keys::<Au, A>))
        .route("/admin/v1/analytics/users", get(users::<Au, A>))
        .route("/admin/v1/analytics/requesters", get(requesters::<Au, A>))
        .route("/admin/v1/analytics/deployments", get(deployments::<Au, A>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn days(query: &Option<String>) -> Result<Days, AdminError> {
    let need = |name: &str| {
        query_param::<jiff::civil::Date>(query, name)?
            .ok_or_else(|| AdminError::bad_request(&format!("`{name}` is required")))
    };
    Ok(Days {
        from: need("from")?,
        to: need("to")?,
    })
}

type AnalyticsState<Au, A> = State<Group<Au, AnalyticsAdmin<A>>>;

fn series<T: serde::Serialize>(items: &[T]) -> Value {
    json!({ "items": items })
}

macro_rules! report {
    ($(#[$meta:meta])* $name:ident, $path:literal, $id:literal, |$st:ident, $actor:ident, $d:ident| $body:expr) => {
        $(#[$meta])*
        #[utoipa::path(get, path = $path, tag = "analytics", operation_id = $id,
            params(("from" = String, Query, description = "first UTC day"), ("to" = String, Query, description = "last UTC day, included")),
            responses((status = 200, body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope),
                      (status = 422, body = crate::admin::openapi::ErrorEnvelope), (status = 503, body = crate::admin::openapi::ErrorEnvelope)))]
        async fn $name<Au: AdminAuthority, A: AnalyticsQuery + 'static>(
            State($st): AnalyticsState<Au, A>,
            caller: AdminCaller,
            RawQuery(query): RawQuery,
        ) -> Result<Response, AdminError> {
            let $d = days(&query)?;
            let $actor = &caller.actor;
            let value: Value = $body;
            Ok(ok(&value))
        }
    };
}

report!(
    overview,
    "/admin/v1/analytics/overview",
    "analytics_overview",
    |st, actor, d| {
        let daily = st.service.requests(actor, d, RequestGrouping::None).await?;
        let errors = st.service.errors(actor, d).await?;
        let cache = st.service.cache(actor, d).await?;
        json!({
            "requests": series(&daily),
            "errors_by_status": series(&errors.by_status),
            "cache": series(&cache),
        })
    }
);

report!(
    errors,
    "/admin/v1/analytics/errors",
    "analytics_errors",
    |st, actor, d| {
        let report = st.service.errors(actor, d).await?;
        json!({
            "daily": series(&report.daily),
            "by_status": series(&report.by_status),
            "top_keys": series(&report.top_keys),
            "top_teams": series(&report.top_teams),
            "top_users": series(&report.top_users),
            "top_groups": series(&report.top_groups),
            "top_deployments": series(&report.top_deployments),
        })
    }
);

report!(
    cache,
    "/admin/v1/analytics/cache",
    "analytics_cache",
    |st, actor, d| { series(&st.service.cache(actor, d).await?) }
);

report!(
    prompt_caching,
    "/admin/v1/analytics/prompt-caching",
    "analytics_prompt_caching",
    |st, actor, d| { series(&st.service.prompt_caching(actor, d).await?) }
);

report!(
    tags,
    "/admin/v1/analytics/tags",
    "analytics_tags",
    |st, actor, d| { series(&st.service.tag_activity(actor, d).await?) }
);

report!(
    leaky_keys,
    "/admin/v1/analytics/prompt-caching/leaky-keys",
    "analytics_leaky_keys",
    |st, actor, d| { series(&st.service.leaky_keys(actor, d).await?) }
);

report!(
    tools,
    "/admin/v1/analytics/tools",
    "analytics_tools",
    |st, actor, d| { series(&st.service.tools(actor, d).await?) }
);

report!(
    guardrails,
    "/admin/v1/analytics/guardrails",
    "analytics_guardrails",
    |st, actor, d| { series(&st.service.guardrails(actor, d, None).await?) }
);

report!(
    user_agents,
    "/admin/v1/analytics/user-agents",
    "analytics_user_agents",
    |st, actor, d| {
        let (activity, users) = st.service.user_agents(actor, d).await?;
        json!({ "activity": series(&activity), "users": series(&users) })
    }
);

#[utoipa::path(get, path = "/admin/v1/analytics/requests", tag = "analytics", operation_id = "analytics_requests",
    params(("from" = String, Query), ("to" = String, Query), ("group_by" = Option<String>, Query, description = "route_family or status")),
    responses((status = 200, body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope),
              (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn requests<Au: AdminAuthority, A: AnalyticsQuery + 'static>(
    State(st): AnalyticsState<Au, A>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let grouping = match query_param::<String>(&query, "group_by")?.as_deref() {
        None => RequestGrouping::None,
        Some("route_family") => RequestGrouping::RouteFamily,
        Some("status") => RequestGrouping::Status,
        Some(_) => {
            return Err(AdminError::bad_request(
                "`group_by` is route_family or status",
            ));
        }
    };
    let rows = st
        .service
        .requests(&caller.actor, days(&query)?, grouping)
        .await?;
    Ok(ok(&series(&rows)))
}

#[utoipa::path(get, path = "/admin/v1/analytics/model-insights", tag = "analytics", operation_id = "analytics_model_insights",
    params(("from" = String, Query), ("to" = String, Query), ("granularity" = Option<String>, Query, description = "day or week")),
    responses((status = 200, body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope),
              (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn insights<Au: AdminAuthority, A: AnalyticsQuery + 'static>(
    State(st): AnalyticsState<Au, A>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let weekly = match query_param::<String>(&query, "granularity")?.as_deref() {
        None | Some("day") => false,
        Some("week") => true,
        Some(_) => return Err(AdminError::bad_request("`granularity` is day or week")),
    };
    let rows = st
        .service
        .model_insights(&caller.actor, days(&query)?, weekly)
        .await?;
    Ok(ok(&series(&rows)))
}

#[utoipa::path(get, path = "/admin/v1/analytics/guardrails/{id}", tag = "analytics", operation_id = "analytics_guardrail",
    params(("id" = String, Path), ("from" = String, Query), ("to" = String, Query)),
    responses((status = 200, body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope),
              (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn guardrail<Au: AdminAuthority, A: AnalyticsQuery + 'static>(
    State(st): AnalyticsState<Au, A>,
    caller: AdminCaller,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let id = path_id::<litellm_domain::ids::GuardrailId>(&id)?;
    let rows = st
        .service
        .guardrails(&caller.actor, days(&query)?, Some(id.ulid()))
        .await?;
    Ok(ok(&series(&rows)))
}

/// At most one owner parameter (`org_id`, `team_id`, `user_id`, `end_user_id`, `agent_id`) narrows a
/// breakdown.
fn one_owner(query: &Option<String>, names: &[&str]) -> Result<(), AdminError> {
    let named = names
        .iter()
        .filter(|name| query_param::<String>(query, name).is_ok_and(|v| v.is_some()))
        .count();
    if named > 1 {
        return Err(AdminError::bad_request(&format!(
            "at most one of {} may be given",
            names.join(", ")
        )));
    }
    Ok(())
}

#[utoipa::path(get, path = "/admin/v1/analytics/keys", tag = "analytics", operation_id = "analytics_keys",
    params(("from" = String, Query, description = "first UTC day"), ("to" = String, Query, description = "last UTC day, included"),
           ("org_id" = Option<String>, Query), ("team_id" = Option<String>, Query), ("user_id" = Option<String>, Query, description = "the keys this user owns"),
           ("end_user_id" = Option<String>, Query, description = "the keys that served this end user, by its spend only"),
           ("agent_id" = Option<String>, Query, description = "the keys whose calls were billed to this agent, by that spend only"),
           ("model_group_id" = Option<String>, Query, description = "only the spend on this model group"),
           ("search" = Option<String>, Query, description = "part of the key name or prefix, at most 64 characters"),
           ("limit" = Option<u32>, Query, description = "1 to 200, default 50"), ("offset" = Option<u32>, Query, description = "at most 10000")),
    responses((status = 200, body = Object), (status = 400, body = crate::admin::openapi::ErrorEnvelope),
              (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn keys<Au: AdminAuthority, A: AnalyticsQuery + 'static>(
    State(st): AnalyticsState<Au, A>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    one_owner(
        &query,
        &["org_id", "team_id", "user_id", "end_user_id", "agent_id"],
    )?;
    let owner = if let Some(org) = query_param::<OrgId>(&query, "org_id")? {
        KeyOwner::Org(org.ulid())
    } else if let Some(team) = query_param::<TeamId>(&query, "team_id")? {
        KeyOwner::Team(team.ulid())
    } else if let Some(user) = query_param::<UserId>(&query, "user_id")? {
        KeyOwner::User(user.ulid())
    } else if let Some(end_user) = query_param::<EndUserId>(&query, "end_user_id")? {
        KeyOwner::EndUser(end_user.ulid())
    } else if let Some(agent) = query_param::<AgentId>(&query, "agent_id")? {
        KeyOwner::Agent(agent.ulid())
    } else {
        KeyOwner::Any
    };
    let breakdown = KeyBreakdown {
        owner,
        model_group: query_param::<ModelGroupId>(&query, "model_group_id")?.map(|g| g.ulid()),
        search: search_text(query_param(&query, "search")?)?,
        page: paging(
            query_param(&query, "limit")?,
            query_param(&query, "offset")?,
        )?,
    };
    let ranked = st
        .service
        .key_spend(&caller.actor, days(&query)?, breakdown)
        .await?;
    Ok(ok(&json!(ranked)))
}

#[utoipa::path(get, path = "/admin/v1/analytics/users", tag = "analytics", operation_id = "analytics_users",
    params(("from" = String, Query, description = "first UTC day"), ("to" = String, Query, description = "last UTC day, included"),
           ("org_id" = Option<String>, Query), ("team_id" = Option<String>, Query),
           ("limit" = Option<u32>, Query, description = "1 to 200, default 50"), ("offset" = Option<u32>, Query, description = "at most 10000")),
    responses((status = 200, body = Object), (status = 400, body = crate::admin::openapi::ErrorEnvelope),
              (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn users<Au: AdminAuthority, A: AnalyticsQuery + 'static>(
    State(st): AnalyticsState<Au, A>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    one_owner(&query, &["org_id", "team_id"])?;
    let owner = if let Some(org) = query_param::<OrgId>(&query, "org_id")? {
        UserOwner::Org(org.ulid())
    } else if let Some(team) = query_param::<TeamId>(&query, "team_id")? {
        UserOwner::Team(team.ulid())
    } else {
        UserOwner::Any
    };
    let page = paging(
        query_param(&query, "limit")?,
        query_param(&query, "offset")?,
    )?;
    let ranked = st
        .service
        .user_spend(&caller.actor, days(&query)?, owner, page)
        .await?;
    Ok(ok(&json!(ranked)))
}

#[utoipa::path(get, path = "/admin/v1/analytics/requesters", tag = "analytics", operation_id = "analytics_requesters",
    params(("from" = String, Query, description = "first UTC day"), ("to" = String, Query, description = "last UTC day, included"),
           ("kind" = String, Query, description = "user or end_user"),
           ("search" = Option<String>, Query, description = "part of the user's email or the end user's external id, at most 64 characters"),
           ("limit" = Option<u32>, Query, description = "1 to 200, default 50"), ("offset" = Option<u32>, Query, description = "at most 10000")),
    responses((status = 200, body = Object), (status = 400, body = crate::admin::openapi::ErrorEnvelope),
              (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn requesters<Au: AdminAuthority, A: AnalyticsQuery + 'static>(
    State(st): AnalyticsState<Au, A>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let kind = match query_param::<String>(&query, "kind")?.as_deref() {
        Some("user") => RequesterKind::User,
        Some("end_user") => RequesterKind::EndUser,
        _ => return Err(AdminError::bad_request("`kind` is user or end_user")),
    };
    let search = search_text(query_param(&query, "search")?)?;
    let page = paging(
        query_param(&query, "limit")?,
        query_param(&query, "offset")?,
    )?;
    let ranked = st
        .service
        .requesters(&caller.actor, days(&query)?, kind, search.as_deref(), page)
        .await?;
    Ok(ok(&json!(ranked)))
}

#[utoipa::path(get, path = "/admin/v1/analytics/deployments", tag = "analytics", operation_id = "analytics_deployments",
    params(("from" = String, Query, description = "first UTC day"), ("to" = String, Query, description = "last UTC day, included"),
           ("model_group_id" = String, Query), ("key_id" = Option<String>, Query), ("end_user_id" = Option<String>, Query),
           ("slow_ms" = Option<u32>, Query, description = "count the requests that took this long or longer, 1 to 3600000; the window is then at most 31 days")),
    responses((status = 200, body = Object), (status = 400, body = crate::admin::openapi::ErrorEnvelope),
              (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn deployments<Au: AdminAuthority, A: AnalyticsQuery + 'static>(
    State(st): AnalyticsState<Au, A>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let group = query_param::<ModelGroupId>(&query, "model_group_id")?
        .ok_or_else(|| AdminError::bad_request("`model_group_id` is required"))?;
    let q = DeploymentQuery {
        model_group: group.ulid(),
        key: query_param::<ApiKeyId>(&query, "key_id")?.map(|k| k.ulid()),
        end_user: query_param::<EndUserId>(&query, "end_user_id")?.map(|e| e.ulid()),
        slow_ms: query_param(&query, "slow_ms")?,
    };
    let report = st
        .service
        .deployments(&caller.actor, days(&query)?, q)
        .await?;
    Ok(ok(&json!({
        "daily": series(&report.daily),
        "errors_by_status": series(&report.errors_by_status),
        "slow": series(&report.slow),
    })))
}
