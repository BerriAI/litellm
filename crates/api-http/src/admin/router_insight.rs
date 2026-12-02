//! `/admin/v1/router-profiles/{id}/adaptive-state`, `.../adaptive-state`, `.../session` and
//! `.../availability` (design §8.24.4, §8.24.7): the adaptive router's state, the caller's own
//! auto-routed session and the license allowances of the gated router capabilities.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::router::smart::insight::{
    AvailabilityQuery, BenchmarkQuery, RouterProfileInsightFlows,
};
use litellm_domain::ids::{ApiKeyId, OrgId, RouterProfileId, UserId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page, json_body};
use super::{ok, parsed, path_id, query_param};
use crate::session::{PublicEdge, form_pairs, only};

/// The routes behind a management session or key.
pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: RouterProfileInsightFlows,
{
    Router::new()
        .route(
            "/admin/v1/router-profiles/adaptive-state",
            get(adaptive_states::<Au, S>),
        )
        .route(
            "/admin/v1/router-profiles/{id}/adaptive-state",
            get(adaptive_state::<Au, S>),
        )
        .route("/admin/v1/router-profiles/session", get(session::<Au, S>))
        .route(
            "/admin/v1/router-profiles/{id}/benchmarks",
            get(benchmarks::<Au, S>),
        )
        .route(
            "/admin/v1/router-profiles/availability",
            post(availability::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// One cell of the bandit: only the deltas to the prior are stored.
#[derive(Serialize, utoipa::ToSchema)]
pub struct AdaptiveCellView {
    pub request_type: String,
    pub model: String,
    pub alpha_delta: f64,
    pub beta_delta: f64,
    pub total_samples: u64,
}

/// The counters of one model's sessions, summed; no message content.
#[derive(Serialize, utoipa::ToSchema)]
pub struct AdaptiveSessionView {
    pub model: String,
    pub sessions: u64,
    pub misalignment: u64,
    pub stagnation: u64,
    pub disengagement: u64,
    pub satisfaction: u64,
    pub failure: u64,
    pub loops: u64,
    pub exhaustion: u64,
}

/// What the instance that answers has done with its own unflushed updates.
#[derive(Serialize, utoipa::ToSchema)]
pub struct AdaptiveInstanceView {
    pub pending_updates: u64,
    pub flushed_updates: u64,
    pub dropped_over_cap: u64,
    pub unknown_model: u64,
    pub failed_flushes: u64,
    pub dropped_pending_full: u64,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct AdaptiveStateView {
    pub profile_id: String,
    pub org_id: Option<String>,
    pub name: String,
    pub cells: Vec<AdaptiveCellView>,
    pub sessions: Vec<AdaptiveSessionView>,
    pub instance: AdaptiveInstanceView,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct AdaptiveStatePage {
    pub items: Vec<AdaptiveStateView>,
    pub next_cursor: Option<String>,
}

/// One auto-routed session of the caller.
#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterSessionView {
    pub session_id: String,
    pub router: String,
    pub router_type: String,
    pub turns: u64,
    pub last_model: String,
    #[schema(value_type = String)]
    pub spend: Value,
    pub savings_estimated_turns: u64,
    #[schema(value_type = String)]
    pub savings_estimated_actual_spend: Value,
    /// Unknown (null) when routed turns have neither a recorded saving nor an estimate.
    #[schema(value_type = Option<String>)]
    pub saved_spend: Option<Value>,
    #[schema(value_type = Option<String>)]
    pub baseline_spend: Option<Value>,
    #[schema(value_type = Option<String>)]
    pub savings_estimated_baseline_spend: Option<Value>,
    pub baseline_model: Option<String>,
    #[schema(value_type = Object)]
    pub baseline_models: Value,
}

/// The figures of the router groups of one profile over a window of UTC days.
#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterBenchmarksView {
    pub profile_id: String,
    pub start_date: String,
    pub end_date: String,
    /// One entry per router group of the profile; a group with no traffic reads as zeros.
    #[schema(value_type = Vec<Object>)]
    pub routers: Vec<Value>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterAllowanceView {
    /// `heuristic_v2`, `capability`, `llm_v2` or `customization`.
    pub key: String,
    /// Routers that may use the capability; null is unlimited.
    pub limit: Option<u64>,
    pub remaining: Option<u64>,
    pub used_by_this_router: bool,
    pub available: bool,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterAvailabilityReply {
    pub allowances: Vec<RouterAllowanceView>,
    pub error: Option<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct RouterAvailabilityBody {
    /// The owning organization of a configuration not saved yet; absent for a gateway-wide one.
    org_id: Option<String>,
    /// A saved profile: its capabilities count as held by this router.
    profile_id: Option<String>,
    /// A complexity configuration about to be saved.
    #[schema(value_type = Option<Object>)]
    config: Option<Value>,
}

#[utoipa::path(get, path = "/admin/v1/router-profiles/adaptive-state", tag = "router-profiles", operation_id = "router_profiles_adaptive_states", params(("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, description = "The state of every adaptive profile the caller may read", body = AdaptiveStatePage), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn adaptive_states<Au: AdminAuthority, S: RouterProfileInsightFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after: Option<RouterProfileId> = page
        .cursor
        .as_deref()
        .map(|c| parsed(c, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = st
        .service
        .adaptive_states(&caller.actor, after, limit)
        .await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(|(id, _)| id.to_string())
    } else {
        None
    };
    Ok(ok(&json!({
        "items": rows.into_iter().map(|(_, state)| state).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(get, path = "/admin/v1/router-profiles/{id}/adaptive-state", tag = "router-profiles", operation_id = "router_profiles_adaptive_state", params(("id" = String, Path)), responses((status = 200, body = AdaptiveStateView), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn adaptive_state<Au: AdminAuthority, S: RouterProfileInsightFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let state = st
        .service
        .adaptive_state(&caller.actor, path_id(&id)?)
        .await?;
    Ok(ok(&state))
}

#[utoipa::path(get, path = "/admin/v1/router-profiles/session", tag = "router-profiles", operation_id = "router_profiles_session", params(("session_id" = String, Query)), responses((status = 200, description = "The caller's own auto-routed session", body = RouterSessionView), (status = 404, description = "No flushed turn of the session under the caller's identity", body = crate::admin::openapi::ErrorEnvelope)))]
async fn session<Au: AdminAuthority, S: RouterProfileInsightFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let pairs = form_pairs(req.uri().query().unwrap_or("").as_bytes());
    let session_id = only(&pairs, "session_id")
        .ok_or_else(|| AdminError::bad_request("`session_id` is required"))?
        .to_owned();
    let row = st.service.session(&caller.actor, &session_id).await?;
    Ok(ok(&row))
}

#[utoipa::path(post, path = "/admin/v1/router-profiles/availability", tag = "router-profiles", operation_id = "router_profiles_availability", request_body = RouterAvailabilityBody, responses((status = 200, body = RouterAvailabilityReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn availability<Au: AdminAuthority, S: RouterProfileInsightFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: RouterAvailabilityBody = json_body(&parts.headers, body).await?;
    let query = AvailabilityQuery {
        org: body
            .org_id
            .as_deref()
            .map(|raw| parsed::<OrgId>(raw, "org_id"))
            .transpose()?,
        profile: body
            .profile_id
            .as_deref()
            .map(|raw| parsed::<RouterProfileId>(raw, "profile_id"))
            .transpose()?,
        config: body.config,
    };
    let reply = st.service.availability(&caller.actor, query).await?;
    Ok(ok(&reply))
}

#[utoipa::path(get, path = "/admin/v1/router-profiles/{id}/benchmarks", tag = "router-profiles", operation_id = "router_profiles_benchmarks", params(("id" = String, Path), ("start_date" = Option<String>, Query), ("end_date" = Option<String>, Query), ("api_key_id" = Option<String>, Query), ("user_id" = Option<String>, Query)), responses((status = 200, description = "Turns, spend, savings, session shape and caching of each router group of the profile", body = RouterBenchmarksView), (status = 400, body = crate::admin::openapi::ErrorEnvelope), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn benchmarks<Au: AdminAuthority, S: RouterProfileInsightFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let id: RouterProfileId = path_id(&id)?;
    let query = req.uri().query().map(str::to_owned);
    let window = BenchmarkQuery {
        start: query_param(&query, "start_date")?,
        end: query_param(&query, "end_date")?,
        key: query_param::<ApiKeyId>(&query, "api_key_id")?,
        user: query_param::<UserId>(&query, "user_id")?,
    };
    let reply = st.service.benchmarks(&caller.actor, id, window).await?;
    Ok(ok(&reply))
}
