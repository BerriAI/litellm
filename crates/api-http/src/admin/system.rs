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
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page, json_body};
use super::ok;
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
        .route("/admin/v1/system/kek", get(kek::<Au, S>).post(rotate_kek::<Au, S>))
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
            json!({
                "id": w.id, "kind": w.kind, "severity": w.severity.name(), "message": w.message,
            })
        },
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AckBody {
    action: String,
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
            json!({
                "instance_id": hb.instance, "role": hb.role.name(),
                "binary_version": hb.binary_version, "schema_sha256": hb.schema_sha256,
                "kek_ids": hb.kek_ids.iter().map(|k| k.0.clone()).collect::<Vec<_>>(),
                "ready": hb.ready, "started_at": hb.started_at.to_string(),
                "last_seen_at": hb.last_seen_at.to_string(),
            })
        },
    ))
}

fn statuses(items: &[DependencyStatus]) -> Value {
    json!({"items": items.iter().map(|d| json!({
        "name": d.name, "configured": d.configured, "reachable": d.reachable,
        "latency_ms": d.latency_ms,
    })).collect::<Vec<_>>()})
}

async fn dependencies<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&statuses(&st.service.dependencies(&caller.actor, false).await?)))
}

async fn dependencies_test<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&statuses(&st.service.dependencies(&caller.actor, true).await?)))
}

async fn secret_backends<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&statuses(&st.service.secret_backends(&caller.actor, false).await?)))
}

async fn secret_backends_test<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&statuses(&st.service.secret_backends(&caller.actor, true).await?)))
}

async fn egress_ips<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&json!({"items": st.service.egress_ips(&caller.actor)})))
}

async fn kek<Au: AdminAuthority, S: SystemFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let view = st.service.kek(&caller.actor).await?;
    Ok(ok(&json!({
        "active": view.state.active.0,
        "target": view.state.target.map(|k| k.0),
        "phase": view.state.phase.name(),
        "instances": view.instances.iter().map(|(id, keks)| json!({
            "instance_id": id,
            "kek_ids": keks.iter().map(|k| k.0.clone()).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KekBody {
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
    Ok(ok(&json!({
        "active": state.active.0,
        "target": state.target.map(|k| k.0),
        "phase": state.phase.name(),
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
            json!({
                "job_name": r.job_name, "leader_epoch": r.leader_epoch,
                "leader_instance_id": r.leader_instance,
                "elected_at": stamp(r.elected_at), "last_started_at": stamp(r.last_started_at),
                "last_success_at": stamp(r.last_success_at), "last_error": r.last_error,
                "consecutive_failures": r.consecutive_failures,
                "total_failures": r.total_failures,
            })
        },
    ))
}
