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
use litellm_app::admin::health::{HealthFlows, HistoryRequest, PodsOutcome};
use litellm_app::admin::health::{CheckSource, HealthCheckEntry, StoredHealthCheck};
use litellm_domain::ids::DeploymentId;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, Page};
use super::{created, no_content, ok, path_id, query_param};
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
        .route("/admin/v1/deployments/{id}/k8s-pods", get(k8s_pods::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn entry_json(entry: &HealthCheckEntry) -> Value {
    json!({
        "deployment_id": entry.deployment_id,
        "model_group_id": entry.model_group_id,
        "checked_at": entry.checked_at.to_string(),
        "source": entry.source.name(),
        "status": entry.status,
        "latency_ms": entry.latency_ms,
        "error_class": entry.error_class,
        "error_message": entry.error_message,
        "checked_by": entry.checked_by,
        "instance_id": entry.instance_id,
    })
}

fn stored_json(row: &StoredHealthCheck) -> Value {
    let mut value = entry_json(&row.entry);
    value["check_id"] = json!(row.check_id);
    value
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
    let next_cursor = if more { rows.last().map(cursor_of) } else { None };
    Ok(ok(&json!({
        "items": rows.iter().map(stored_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

async fn manual_check<Au: AdminAuthority, S: HealthFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let deployment: DeploymentId = path_id(&id)?;
    let entry = st.service.manual_check(&caller.actor, deployment).await?;
    Ok(created(&entry_json(&entry)))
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
            let mut value = stored_json(&row.check);
            value["breaker"] = json!(row.breaker.map(|state| state.name()));
            value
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
    Ok(ok(&json!({"deployment_id": deployment, "paused": view.paused})))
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
        PodsOutcome::Pods(view) => Ok(ok(&json!({
            "deployment_id": view.deployment,
            "service_host": view.service_host,
            "port": view.port,
            "pod_ips": view.pod_ips.iter().map(ToString::to_string).collect::<Vec<_>>(),
            "pod_count": view.pod_ips.len(),
            "selection": view.selection,
            "error": view.error,
        }))),
    }
}
