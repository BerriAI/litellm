//! `/admin/v1/analytics/*` (design §8.26.5; plan P10 Task 31): read-only reports over the request
//! rollups and the ledger's rollups. `from` and `to` are UTC dates, both included; the use case
//! decides what the caller may see and how wide a window may be.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::admin::analytics::{AnalyticsAdmin, AnalyticsQuery, Days, RequestGrouping};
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
