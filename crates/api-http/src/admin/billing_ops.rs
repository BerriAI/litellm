//! `/admin/v1/billing-operations` and `/admin/v1/spend/capture-rate` (design §8.7.1, §8.11.8; plan
//! P10 Task 26): the review of the ledger and the manual resolution of an uncertain operation.
//! Resolving must carry `Idempotency-Key`; who may read or resolve is decided in the use case.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::admin::billing_ops::{
    BillingOpsFlows, CaptureCheck, ListRequest, OperationView, ResolveRequest,
};

use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, json_body};
use super::{ok, query_param};
use crate::session::PublicEdge;

pub fn router<Au, B>(auth: Au, service: Arc<B>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    B: BillingOpsFlows,
{
    Router::new()
        .route("/admin/v1/billing-operations", get(list::<Au, B>))
        .route("/admin/v1/billing-operations/{id}", get(read::<Au, B>))
        .route(
            "/admin/v1/billing-operations/{id}/resolve",
            post(resolve::<Au, B>),
        )
        .route("/admin/v1/spend/capture-rate", get(capture_rate::<Au, B>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn operation_json(op: &OperationView) -> Value {
    json!({
        "id": op.id.to_string(),
        "request_id": op.request_id,
        "org_id": op.org.to_string(),
        "team_id": op.team,
        "role": op.role,
        "origin": op.origin,
        "state": op.state,
        "charge_policy": op.charge_policy,
        "settlement_contract": op.settlement_contract,
        "upper_bound": op.upper_bound.amount().to_string(),
        "settled_amount": op.settled_amount.map(|m| m.amount().to_string()),
        "event_at": op.event_at,
        "resolution": op.resolution.as_ref().map(|z| json!({
            "decision": z.decision,
            "verified_amount": z.verified_amount.map(|m| m.amount().to_string()),
            "evidence": z.evidence,
            "actor_user_id": z.actor_user_id,
            "created_at": z.created_at,
        })),
    })
}

async fn list<Au: AdminAuthority, B: BillingOpsFlows>(
    State(st): State<Group<Au, B>>,
    caller: AdminCaller,
    RawQuery(raw): RawQuery,
) -> Result<Response, AdminError> {
    let limit: Option<usize> = query_param(&raw, "limit")?;
    let request = ListRequest {
        state: query_param(&raw, "state")?,
        org_id: query_param(&raw, "org_id")?,
        request_id: query_param(&raw, "request_id")?,
        from: query_param(&raw, "from")?,
        to: query_param(&raw, "to")?,
        cursor: query_param(&raw, "cursor")?,
        limit,
    };
    let page = st.service.list(&caller.actor, request).await?;
    Ok(ok(&json!({
        "items": page.items.iter().map(operation_json).collect::<Vec<_>>(),
        "next_cursor": page.next_cursor,
    })))
}

async fn read<Au: AdminAuthority, B: BillingOpsFlows>(
    State(st): State<Group<Au, B>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let op = st.service.get(&caller.actor, &id).await?;
    Ok(ok(&operation_json(&op)))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResolveBody {
    verified_amount: Option<String>,
    #[serde(default)]
    not_executed: bool,
    evidence: Value,
}

async fn resolve<Au: AdminAuthority, B: BillingOpsFlows>(
    State(st): State<Group<Au, B>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let body: ResolveBody = serde_json::from_value(raw.clone())
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let request = ResolveRequest {
        verified_amount: body.verified_amount,
        not_executed: body.not_executed,
        evidence: body.evidence,
    };
    let resolved = st
        .service
        .resolve(&caller.actor, &id, request, &idem, &raw)
        .await?;
    let mut reply = resolved.body;
    if let Value::Object(map) = &mut reply {
        map.insert("replayed".to_owned(), Value::Bool(resolved.replayed));
    }
    Ok(ok(&reply))
}

fn check_json(check: &CaptureCheck) -> Value {
    json!({
        "day": check.day,
        "provider": check.provider,
        "captured": check.captured.amount().to_string(),
        "billed": check.billed.amount().to_string(),
        "ratio": check.ratio.map(|m| m.amount().to_string()),
    })
}

async fn capture_rate<Au: AdminAuthority, B: BillingOpsFlows>(
    State(st): State<Group<Au, B>>,
    caller: AdminCaller,
    RawQuery(raw): RawQuery,
) -> Result<Response, AdminError> {
    let from: Option<String> = query_param(&raw, "from")?;
    let to: Option<String> = query_param(&raw, "to")?;
    let checks = st
        .service
        .capture_rate(&caller.actor, from.as_deref(), to.as_deref())
        .await?;
    Ok(ok(
        &json!({"items": checks.iter().map(check_json).collect::<Vec<_>>()}),
    ))
}
