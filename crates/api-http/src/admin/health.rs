//! `/admin/v1/deployments/{id}/health-checks`, `…/contract-pause`, `…/clear-contract-pause`,
//! `…/k8s-pods` and `/admin/v1/health/latest` (design §8.26.6, §8.11.4, §8.14.1; plan P10 Task
//! 21). Visibility follows the deployment's owner; the use cases decide.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use jiff::Timestamp;
use litellm_app::admin::health::{CheckSource, HealthCheckEntry, StoredHealthCheck};
use litellm_app::admin::health::{HealthFlows, HistoryRequest, PodsOutcome};
use litellm_domain::ids::DeploymentId;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, Page};
use super::{count, created, no_content, ok, page_reply, path_id, query_param, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: HealthFlows,
{
    Router::new()
        .route(
            "/admin/v1/deployments/{id}/health-checks",
            get(history::<Au, S>).post(manual_check::<Au, S>),
        )
        .route("/admin/v1/health/latest", get(latest::<Au, S>))
        .route(
            "/admin/v1/deployments/{id}/contract-pause",
            get(contract_pause::<Au, S>),
        )
        .route(
            "/admin/v1/deployments/{id}/clear-contract-pause",
            post(clear_contract_pause::<Au, S>),
        )
        .route(
            "/admin/v1/deployments/{id}/k8s-pods",
            get(k8s_pods::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn entry_view(entry: &HealthCheckEntry, check_id: Option<String>) -> HealthCheckView {
    HealthCheckView {
        check_id,
        deployment_id: entry.deployment_id.to_string(),
        model_group_id: entry.model_group_id.map(|id| id.to_string()),
        checked_at: entry.checked_at.to_string(),
        source: entry.source.name().to_owned(),
        status: entry.status.clone(),
        latency_ms: entry.latency_ms,
        error_class: entry.error_class.clone(),
        error_message: entry.error_message.clone(),
        checked_by: entry.checked_by.clone(),
        instance_id: entry.instance_id.map(|id| id.to_string()),
    }
}

fn stored_view(row: &StoredHealthCheck) -> HealthCheckView {
    entry_view(&row.entry, Some(row.check_id.clone()))
}

/// `<microseconds>.<check id>`: where the previous page of a history ended.
fn cursor_of(row: &StoredHealthCheck) -> String {
    format!("{}.{}", row.entry.checked_at.as_microsecond(), row.check_id)
}

fn parse_cursor(raw: &str) -> Result<(Timestamp, String), AdminError> {
    let invalid = || AdminError::bad_request("`cursor` is not valid");
    let (micros, id) = raw.split_once('.').ok_or_else(invalid)?;
    let at = Timestamp::from_microsecond(micros.parse().map_err(|_| invalid())?)
        .map_err(|_| invalid())?;
    Ok((at, id.to_owned()))
}

async fn history<Au: AdminAuthority, S: HealthFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let deployment: DeploymentId = path_id(&id)?;
    let source = match query_param::<String>(&query, "source")? {
        Some(name) => Some(
            CheckSource::parse(&name)
                .ok_or_else(|| AdminError::bad_request("`source` is probe, manual or circuit"))?,
        ),
        None => None,
    };
    let request = HistoryRequest {
        deployment,
        source,
        from: query_param(&query, "from")?,
        to: query_param(&query, "to")?,
        after: page.cursor.as_deref().map(parse_cursor).transpose()?,
        limit: u32::try_from(page.limit + 1).unwrap_or(u32::MAX),
    };
    let mut rows = st.service.history(&caller.actor, request).await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(cursor_of)
    } else {
        None
    };
    Ok(ok(&page_reply(
        rows.iter().map(|row| shape(&stored_view(row))).collect(),
        next_cursor,
    )))
}

async fn manual_check<Au: AdminAuthority, S: HealthFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let deployment: DeploymentId = path_id(&id)?;
    let entry = st.service.manual_check(&caller.actor, deployment).await?;
    Ok(created(&shape(&entry_view(&entry, None))))
}

async fn latest<Au: AdminAuthority, S: HealthFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let rows = st.service.latest(&caller.actor).await?;
    Ok(page.reply(
        rows,
        |row| row.check.entry.deployment_id.to_string(),
        |row| {
            shape(&HealthLatestView {
                check: stored_view(&row.check),
                breaker: row.breaker.map(|state| state.name().to_owned()),
            })
        },
    ))
}

async fn contract_pause<Au: AdminAuthority, S: HealthFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let deployment: DeploymentId = path_id(&id)?;
    let view = st.service.contract_pause(&caller.actor, deployment).await?;
    Ok(ok(&shape(&ContractPauseReply {
        deployment_id: deployment.to_string(),
        paused: view.paused,
    })))
}

async fn clear_contract_pause<Au: AdminAuthority, S: HealthFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    idem: IdempotencyKey,
) -> Result<Response, AdminError> {
    let deployment: DeploymentId = path_id(&id)?;
    st.service
        .clear_contract_pause(&caller.actor, deployment, idem.0.as_deref())
        .await?;
    Ok(no_content())
}

async fn k8s_pods<Au: AdminAuthority, S: HealthFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let deployment: DeploymentId = path_id(&id)?;
    match st.service.k8s_pods(&caller.actor, deployment).await? {
        PodsOutcome::NotK8sService => Err(AdminError::new(
            StatusCode::BAD_REQUEST,
            "not_k8s_service",
            "the deployment is not a Kubernetes Service",
        )),
        PodsOutcome::Pods(view) => Ok(ok(&shape(&K8sPodsReply {
            deployment_id: view.deployment.to_string(),
            service_host: view.service_host.clone(),
            port: view.port,
            pod_ips: view.pod_ips.iter().map(ToString::to_string).collect(),
            pod_count: count(view.pod_ips.len()),
            selection: view.selection.clone(),
            error: view.error.clone(),
        }))),
    }
}

/// One health check of a deployment; `check_id` is absent on the reply of a manual check, `source`
/// is `probe`, `manual` or `circuit`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct HealthCheckView {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub check_id: Option<String>,
    pub deployment_id: String,
    pub model_group_id: Option<String>,
    pub checked_at: String,
    pub source: String,
    pub status: String,
    pub latency_ms: Option<u32>,
    pub error_class: Option<String>,
    pub error_message: Option<String>,
    pub checked_by: Option<String>,
    pub instance_id: Option<String>,
}

/// The latest check of a deployment and the state of its circuit breaker.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct HealthLatestView {
    #[serde(flatten)]
    pub check: HealthCheckView,
    pub breaker: Option<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ContractPauseReply {
    pub deployment_id: String,
    pub paused: bool,
}

/// The pods behind a Kubernetes Service deployment.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct K8sPodsReply {
    pub deployment_id: String,
    pub service_host: String,
    pub port: u16,
    pub pod_ips: Vec<String>,
    pub pod_count: u64,
    #[schema(value_type = Object)]
    pub selection: Value,
    pub error: Option<String>,
}
