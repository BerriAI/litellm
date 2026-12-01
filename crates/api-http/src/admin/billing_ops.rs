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
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, json_body};
use super::{ok, page_reply, query_param, shape};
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
    shape(&BillingOperationView {
        id: op.id.to_string(),
        request_id: op.request_id.clone(),
        org_id: op.org.to_string(),
        team_id: op.team.clone(),
        role: op.role.clone(),
        origin: op.origin.clone(),
        state: op.state.clone(),
        charge_policy: op.charge_policy.clone(),
        settlement_contract: op.settlement_contract.clone(),
        upper_bound: op.upper_bound.amount().to_string(),
        settled_amount: op.settled_amount.map(|m| m.amount().to_string()),
        event_at: op.event_at.clone(),
        resolution: op.resolution.as_ref().map(|z| BillingResolutionView {
            decision: z.decision.clone(),
            verified_amount: z.verified_amount.map(|m| m.amount().to_string()),
            evidence: z.evidence.clone(),
            actor_user_id: z.actor_user_id.clone(),
            created_at: z.created_at.clone(),
        }),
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
    Ok(ok(&page_reply(
        page.items.iter().map(operation_json).collect(),
        page.next_cursor,
    )))
}

async fn read<Au: AdminAuthority, B: BillingOpsFlows>(
    State(st): State<Group<Au, B>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let op = st.service.get(&caller.actor, &id).await?;
    Ok(ok(&operation_json(&op)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = BillingResolveBody)]
pub(crate) struct ResolveBody {
    verified_amount: Option<String>,
    #[serde(default)]
    not_executed: bool,
    #[schema(value_type = Object)]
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

fn check_view(check: &CaptureCheck) -> CaptureCheckView {
    CaptureCheckView {
        day: check.day.clone(),
        provider: check.provider.clone(),
        captured: check.captured.amount().to_string(),
        billed: check.billed.amount().to_string(),
        ratio: check.ratio.map(|m| m.amount().to_string()),
    }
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
    Ok(ok(&shape(&CaptureRateReply {
        items: checks.iter().map(check_view).collect(),
    })))
}

/// How a billing operation that was uncertain got resolved.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct BillingResolutionView {
    pub decision: String,
    pub verified_amount: Option<String>,
    #[schema(value_type = Object)]
    pub evidence: Value,
    pub actor_user_id: String,
    pub created_at: String,
}

/// A billing operation; money is a decimal string.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct BillingOperationView {
    pub id: String,
    pub request_id: String,
    pub org_id: String,
    pub team_id: String,
    pub role: String,
    pub origin: String,
    pub state: String,
    pub charge_policy: String,
    pub settlement_contract: String,
    pub upper_bound: String,
    pub settled_amount: Option<String>,
    pub event_at: String,
    pub resolution: Option<BillingResolutionView>,
}

/// The answer of a resolution (`resolution_body` of the ports crate, stored and replayed by the
/// idempotency record) and whether this call was a replay.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct BillingResolveReply {
    pub id: String,
    pub decision: String,
    pub state: String,
    pub amount: Option<String>,
    pub replayed: bool,
}

/// Captured against billed spend of one provider and day; `ratio` is null when nothing was billed.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CaptureCheckView {
    pub day: String,
    pub provider: String,
    pub captured: String,
    pub billed: String,
    pub ratio: Option<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CaptureRateReply {
    pub items: Vec<CaptureCheckView>,
}
