//! `/admin/v1/shadow-evals` (design §8.24.7): start, list, read and stop the offline evaluation of
//! smart routers against sampled real traffic. A job on a gateway-wide router is the platform's,
//! one on an organization's router is its administrator's.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::router::smart::shadow_evals::{ShadowEvalFlows, StartSpec};
use litellm_domain::ids::{ApiKeyId, OrgId, ShadowEvalJobId, TeamId, UserId};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use ulid::Ulid;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page, json_body};
use super::{created, ok, parsed, path_id};
use crate::session::PublicEdge;

/// The routes behind a management session or key.
pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ShadowEvalFlows,
{
    Router::new()
        .route(
            "/admin/v1/shadow-evals",
            get(list::<Au, S>).post(start::<Au, S>),
        )
        .route("/admin/v1/shadow-evals/{id}", get(read::<Au, S>))
        .route("/admin/v1/shadow-evals/{id}/stop", post(stop::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct ShadowEvalFunnelView {
    pub not_sampled: u64,
    pub unjudgeable: u64,
    pub shed: u64,
    pub withheld: u64,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct ShadowEvalOutcomesView {
    pub real: u64,
    pub shadow: u64,
    pub tie: u64,
    pub error: u64,
    #[schema(value_type = String)]
    pub judge_cost: String,
    #[schema(value_type = String)]
    pub shadow_cost: String,
}

/// One target of a job, with its own budget and stop state.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ShadowEvalLegView {
    pub id: String,
    /// `key`, `team` or `user`.
    pub target_type: String,
    pub target_id: String,
    /// A key's name, a team's name or a user's email; on the read of one job only, `null` in a
    /// list and when the target is deleted or has none.
    pub target_name: Option<String>,
    #[schema(value_type = Option<String>)]
    pub max_budget: Option<String>,
    pub ends_at: String,
    pub stopped_at: Option<String>,
    pub funnel: ShadowEvalFunnelView,
    pub outcomes: ShadowEvalOutcomesView,
    /// This target's own verdicts (`group` is the target id); on the read of one job only, `null`
    /// in a list and while the leg has no judged attempt.
    pub verdicts: Option<ShadowEvalSliceView>,
}

/// The judged attempts of one slice of a job (error attempts left out).
#[derive(Serialize, utoipa::ToSchema)]
pub struct ShadowEvalSliceView {
    /// The tier (`UNCLASSIFIED` when the real turn was not classified), the model that served the
    /// real arm, the router group id (`unknown` when not recorded), or the target id.
    pub group: String,
    pub turns: u64,
    /// Share of judged turns the real arm won, in percent with one decimal.
    pub real_win_rate_pct: f64,
    pub shadow_win_rate_pct: f64,
    pub tie_rate_pct: f64,
    /// Mean of the recorded judge confidences, three decimals.
    pub avg_judge_confidence: f64,
    /// What the real arm cost on the turns the response cache did not serve: the call plus the
    /// classifier cost that was reported.
    #[schema(value_type = String)]
    pub real_spend: String,
    /// What the shadow arm cost on the same turns, the judge left out.
    #[schema(value_type = String)]
    pub shadow_spend: String,
    /// Judged turns the response cache served; left out of both spends.
    pub cache_hit_turns: u64,
    /// Judged turns whose real-arm classifier cost was not recorded; `real_spend` counts that cost
    /// as nothing on them.
    pub unpriced_turns: u64,
}

/// A job's verdicts, computed at read time from its judged attempts.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ShadowEvalSummariesView {
    pub by_tier: Vec<ShadowEvalSliceView>,
    /// By the model that served the real arm.
    pub by_model: Vec<ShadowEvalSliceView>,
    /// By router arm; every arm of a job is judged on the same sampled turns.
    pub by_router: Vec<ShadowEvalSliceView>,
    pub judged: u64,
    /// Judged turns whose real-arm classifier cost was not recorded.
    pub unpriced_turns: u64,
    pub errors: u64,
    #[schema(value_type = String)]
    pub judge_cost: String,
    pub overall_shadow_win_rate_pct: f64,
    pub overall_tie_rate_pct: f64,
    #[schema(value_type = String)]
    pub sampled_real_spend: String,
    #[schema(value_type = String)]
    pub sampled_shadow_spend: String,
    /// The funnel summed over the legs.
    pub funnel: ShadowEvalFunnelView,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct ShadowEvalView {
    pub id: String,
    pub org_id: Option<String>,
    /// `forward` or `reverse`.
    pub direction: String,
    pub router_group_ids: Vec<String>,
    pub models: Vec<String>,
    pub baseline_model: Option<String>,
    pub judge_model: String,
    #[schema(value_type = String)]
    pub shadow_percentage: String,
    pub created_at: String,
    pub active: bool,
    pub legs: Vec<ShadowEvalLegView>,
    /// On the read of one job only; `null` in a list and while nothing was judged.
    pub summaries: Option<ShadowEvalSummariesView>,
    /// The text of the most recent error attempt: an error code or message the gateway wrote
    /// itself, never an upstream body. On the read of one job only; `null` in a list and when no
    /// attempt failed.
    pub last_error: Option<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct ShadowEvalPage {
    pub items: Vec<ShadowEvalView>,
    pub next_cursor: Option<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct ShadowEvalStartBody {
    /// The organization whose routers the names resolve to; absent for gateway-wide routers.
    org_id: Option<String>,
    #[serde(default)]
    key_ids: Vec<String>,
    #[serde(default)]
    team_ids: Vec<String>,
    #[serde(default)]
    user_ids: Vec<String>,
    /// `forward` (default) or `reverse`.
    direction: Option<String>,
    router_names: Vec<String>,
    /// A reverse job's fixed comparison model.
    baseline_model: Option<String>,
    judge_model: Option<String>,
    /// 0.1 to 100, at most two decimals.
    #[schema(value_type = String)]
    shadow_percentage: Decimal,
    duration_days: Option<u32>,
    /// Per target, 0.01 to 10000; a hard limit.
    #[schema(value_type = Option<String>)]
    max_budget: Option<Decimal>,
    /// Limits the sampling to these requested model groups; a forward job only.
    #[serde(default)]
    models: Vec<String>,
    /// Refused: the attempts of a job are capped internally.
    #[schema(value_type = Option<Object>)]
    max_turns: Option<Value>,
}

fn ulids<T>(raw: &[String], field: &str, ulid: impl Fn(&T) -> Ulid) -> Result<Vec<Ulid>, AdminError>
where
    T: std::str::FromStr,
{
    raw.iter()
        .map(|id| parsed::<T>(id, field).map(|id| ulid(&id)))
        .collect()
}

#[utoipa::path(post, path = "/admin/v1/shadow-evals", tag = "shadow-evals", operation_id = "shadow_evals_start", request_body = ShadowEvalStartBody, responses((status = 201, body = ShadowEvalView), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, description = "A target already has an active leg of this direction", body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn start<Au: AdminAuthority, S: ShadowEvalFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: ShadowEvalStartBody = json_body(&parts.headers, body).await?;
    let reverse = match body.direction.as_deref() {
        None | Some("forward") => false,
        Some("reverse") => true,
        Some(_) => return Err(AdminError::bad_request("`direction` is not valid")),
    };
    let spec = StartSpec {
        org: body
            .org_id
            .as_deref()
            .map(|raw| parsed::<OrgId>(raw, "org_id"))
            .transpose()?,
        key_ids: ulids::<ApiKeyId>(&body.key_ids, "key_ids", ApiKeyId::ulid)?,
        team_ids: ulids::<TeamId>(&body.team_ids, "team_ids", TeamId::ulid)?,
        user_ids: ulids::<UserId>(&body.user_ids, "user_ids", UserId::ulid)?,
        reverse,
        router_names: body.router_names,
        baseline_model: body.baseline_model,
        judge_model: body.judge_model,
        shadow_percentage: body.shadow_percentage,
        duration_days: body.duration_days,
        max_budget: body.max_budget,
        models: body.models,
        max_turns_given: body.max_turns.is_some(),
    };
    let job = st.service.start(&caller.actor, spec).await?;
    Ok(created(&job))
}

#[utoipa::path(get, path = "/admin/v1/shadow-evals", tag = "shadow-evals", operation_id = "shadow_evals_list", params(("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, body = ShadowEvalPage), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, S: ShadowEvalFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after: Option<ShadowEvalJobId> = page
        .cursor
        .as_deref()
        .map(|c| parsed(c, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut jobs = st
        .service
        .list(&caller.actor, after.map(|id| id.ulid()), limit)
        .await?;
    let more = jobs.len() > page.limit;
    jobs.truncate(page.limit);
    let next_cursor = if more {
        jobs.last()
            .and_then(|job| job["id"].as_str())
            .map(str::to_owned)
    } else {
        None
    };
    Ok(ok(&json!({ "items": jobs, "next_cursor": next_cursor })))
}

#[utoipa::path(get, path = "/admin/v1/shadow-evals/{id}", tag = "shadow-evals", operation_id = "shadow_evals_read", params(("id" = String, Path)), responses((status = 200, body = ShadowEvalView), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read<Au: AdminAuthority, S: ShadowEvalFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ShadowEvalJobId = path_id(&id)?;
    Ok(ok(&st.service.get(&caller.actor, id.ulid()).await?))
}

#[utoipa::path(post, path = "/admin/v1/shadow-evals/{id}/stop", tag = "shadow-evals", operation_id = "shadow_evals_stop", params(("id" = String, Path)), responses((status = 200, body = ShadowEvalView), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn stop<Au: AdminAuthority, S: ShadowEvalFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: ShadowEvalJobId = path_id(&id)?;
    Ok(ok(&st.service.stop(&caller.actor, id.ulid()).await?))
}
