//! `/admin/v1/system/*` and `/admin/v1/job-runs` (design §8.11.8, §8.26.6, §8.13; plan P10 Task
//! 22). Platform roles only, except the egress addresses, which any signed-in caller reads. The
//! connectivity tests take no body: their targets are the bootstrap configuration's, never a
//! request's. Nothing here returns secret material.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, patch, post};
use jiff::Timestamp;
use litellm_app::admin::system::{AckKind, DependencyStatus, KekId, SystemFlows};
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page, json_body};
use super::{ok, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SystemFlows,
{
    Router::new()
        .route("/admin/v1/system/warnings", get(warnings::<Au, S>))
        .route(
            "/admin/v1/system/warnings/{id}",
            patch(acknowledge::<Au, S>),
        )
        .route("/admin/v1/system/instances", get(instances::<Au, S>))
        .route("/admin/v1/system/dependencies", get(dependencies::<Au, S>))
        .route(
            "/admin/v1/system/dependencies:test",
            post(dependencies_test::<Au, S>),
        )
        .route(
            "/admin/v1/system/secret-backends",
            get(secret_backends::<Au, S>),
        )
        .route(
            "/admin/v1/system/secret-backends:test",
            post(secret_backends_test::<Au, S>),
        )
        .route("/admin/v1/system/egress-ips", get(egress_ips::<Au, S>))
        .route(
            "/admin/v1/system/kek",
            get(kek::<Au, S>).post(rotate_kek::<Au, S>),
        )
        .route("/admin/v1/job-runs", get(job_runs::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

async fn warnings<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let items = st.service.warnings(&caller.actor).await?;
    Ok(page.reply(
        items,
        |w| w.id.clone(),
        |w| {
            shape(&SystemWarningView {
                id: w.id.clone(),
                kind: shape(&w.kind),
                severity: w.severity.name().to_owned(),
                message: shape(&w.message),
            })
        },
    ))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct AckBody {
    /// `ignore` or `snooze`.
    action: String,
    #[schema(value_type = String, format = DateTime)]
    until: Timestamp,
}

async fn acknowledge<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: AckBody = json_body(&parts.headers, body).await?;
    let kind = match body.action.as_str() {
        "ignore" => AckKind::Ignore,
        "snooze" => AckKind::Snooze,
        _ => return Err(AdminError::bad_request("`action` is `ignore` or `snooze`")),
    };
    st.service
        .acknowledge(&caller.actor, &id, kind, body.until)
        .await?;
    Ok(super::no_content())
}

async fn instances<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let items = st.service.instances(&caller.actor).await?;
    Ok(page.reply(
        items,
        |hb| hb.instance.to_string(),
        |hb| {
            shape(&SystemInstanceView {
                instance_id: hb.instance.to_string(),
                role: hb.role.name().to_owned(),
                binary_version: shape(&hb.binary_version),
                schema_sha256: shape(&hb.schema_sha256),
                kek_ids: hb.kek_ids.iter().map(|k| k.0.clone()).collect(),
                ready: hb.ready,
                started_at: hb.started_at.to_string(),
                last_seen_at: hb.last_seen_at.to_string(),
            })
        },
    ))
}

fn statuses(items: &[DependencyStatus]) -> Value {
    shape(&DependencyStatusReply {
        items: items
            .iter()
            .map(|d| DependencyStatusView {
                name: shape(&d.name),
                configured: d.configured,
                reachable: shape(&d.reachable),
                latency_ms: shape(&d.latency_ms),
                error_class: shape(&d.error_class),
                basis: shape(&d.basis),
            })
            .collect(),
    })
}

async fn dependencies<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&statuses(
        &st.service.dependencies(&caller.actor, false).await?,
    )))
}

async fn dependencies_test<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&statuses(
        &st.service.dependencies(&caller.actor, true).await?,
    )))
}

async fn secret_backends<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&statuses(
        &st.service.secret_backends(&caller.actor, false).await?,
    )))
}

async fn secret_backends_test<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&statuses(
        &st.service.secret_backends(&caller.actor, true).await?,
    )))
}

async fn egress_ips<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&shape(&EgressIpsReply {
        items: shape(&st.service.egress_ips(&caller.actor)?),
    })))
}

async fn kek<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let view = st.service.kek(&caller.actor).await?;
    Ok(ok(&shape(&KekView {
        active: view.state.active.0.clone(),
        target: view.state.target.map(|k| k.0),
        phase: view.state.phase.name().to_owned(),
        instances: view
            .instances
            .iter()
            .map(|(id, keks)| KekInstanceView {
                instance_id: shape(id),
                kek_ids: keks.iter().map(|k| k.0.clone()).collect(),
            })
            .collect(),
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct KekBody {
    target_kek_id: String,
}

async fn rotate_kek<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: KekBody = json_body(&parts.headers, body).await?;
    let state = st
        .service
        .rotate_kek(&caller.actor, KekId(body.target_kek_id))
        .await?;
    Ok(ok(&shape(&KekRotationView {
        active: state.active.0.clone(),
        target: state.target.map(|k| k.0),
        phase: state.phase.name().to_owned(),
    })))
}

async fn job_runs<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(_): RawQuery,
) -> Result<Response, AdminError> {
    let items = st.service.job_runs(&caller.actor).await?;
    let stamp = |t: Option<Timestamp>| t.map(|t| t.to_string());
    Ok(page.reply(
        items,
        |r| r.job_name.clone(),
        |r| {
            shape(&JobRunView {
                job_name: r.job_name.clone(),
                leader_epoch: shape(&r.leader_epoch),
                leader_instance_id: shape(&r.leader_instance),
                elected_at: stamp(r.elected_at),
                last_started_at: stamp(r.last_started_at),
                last_success_at: stamp(r.last_success_at),
                last_error: shape(&r.last_error),
                consecutive_failures: shape(&r.consecutive_failures),
                total_failures: shape(&r.total_failures),
            })
        },
    ))
}

/// A standing warning of the deployment; `severity` is the level the warning carries.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SystemWarningView {
    pub id: String,
    #[schema(value_type = String)]
    pub kind: Value,
    pub severity: String,
    #[schema(value_type = String)]
    pub message: Value,
}

/// A running gateway instance and the keys it holds.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SystemInstanceView {
    pub instance_id: String,
    pub role: String,
    #[schema(value_type = String)]
    pub binary_version: Value,
    #[schema(value_type = String)]
    pub schema_sha256: Value,
    pub kek_ids: Vec<String>,
    pub ready: bool,
    pub started_at: String,
    pub last_seen_at: String,
}

/// The state of one dependency or secret backend; a test call also fills `reachable` and
/// `latency_ms`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DependencyStatusView {
    #[schema(value_type = String)]
    pub name: Value,
    pub configured: bool,
    #[schema(value_type = Option<bool>)]
    pub reachable: Value,
    #[schema(value_type = Option<u64>)]
    pub latency_ms: Value,
    /// The failure class of a probe that failed; never a message of the backend.
    #[schema(value_type = Option<String>)]
    pub error_class: Value,
    /// `live`, `canary` or `configuration_only`: what the answer rests on.
    #[schema(value_type = String)]
    pub basis: Value,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DependencyStatusReply {
    pub items: Vec<DependencyStatusView>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct EgressIpsReply {
    #[schema(value_type = Vec<String>)]
    pub items: Value,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct KekInstanceView {
    #[schema(value_type = String)]
    pub instance_id: Value,
    pub kek_ids: Vec<String>,
}

/// The key-encryption-key state: the active key, the target of a rotation and the phase.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct KekView {
    pub active: String,
    pub target: Option<String>,
    pub phase: String,
    pub instances: Vec<KekInstanceView>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct KekRotationView {
    pub active: String,
    pub target: Option<String>,
    pub phase: String,
}

/// The last runs of a background job.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct JobRunView {
    pub job_name: String,
    #[schema(value_type = u64)]
    pub leader_epoch: Value,
    #[schema(value_type = Option<String>)]
    pub leader_instance_id: Value,
    pub elected_at: Option<String>,
    pub last_started_at: Option<String>,
    pub last_success_at: Option<String>,
    #[schema(value_type = Option<String>)]
    pub last_error: Value,
    #[schema(value_type = u64)]
    pub consecutive_failures: Value,
    #[schema(value_type = u64)]
    pub total_failures: Value,
}
