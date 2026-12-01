//! `/admin/v1/budget-balances` and `/admin/v1/budget-adjustments` (design §8.11.3, §8.11.8; plan
//! P10 Task 13). An adjustment must carry `Idempotency-Key`; it credits the current period of one
//! account and never touches the ledger.

use std::sync::Arc;

use axum::Router;
use axum::extract::{RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::admin::budgets::{AdjustOutcome, AdjustRequest, BudgetFlows};
use litellm_domain::limits::BudgetPeriod;
use litellm_domain::money::Money;
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, json_body};
use super::{created, ok, query_param};
use crate::session::PublicEdge;

pub fn router<Au, B>(auth: Au, service: Arc<B>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    B: BudgetFlows,
{
    Router::new()
        .route("/admin/v1/budget-balances", get(balances::<Au, B>))
        .route("/admin/v1/budget-adjustments", post(adjust::<Au, B>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

#[utoipa::path(get, path = "/admin/v1/budget-balances", tag = "budgets", params(("scope_type" = Option<String>, Query), ("scope_id" = Option<String>, Query), ("scope" = Option<String>, Query, description = "me"), ("resource_kind" = Option<String>, Query)), responses((status = 200, body = crate::admin::openapi::BalancePage), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn balances<Au: AdminAuthority, B: BudgetFlows>(
    State(st): State<Group<Au, B>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let resource_kind: Option<String> = query_param(&query, "resource_kind")?;
    let scope: Option<String> = query_param(&query, "scope")?;
    let rows = match scope.as_deref() {
        Some("me") => {
            st.service
                .my_balances(&caller.actor, resource_kind.as_deref())
                .await?
        }
        Some(_) => return Err(AdminError::bad_request("`scope` is `me` or absent")),
        None => {
            let scope_type: String = query_param(&query, "scope_type")?
                .ok_or_else(|| AdminError::bad_request("`scope_type` is required"))?;
            let scope_id: String = query_param(&query, "scope_id")?
                .ok_or_else(|| AdminError::bad_request("`scope_id` is required"))?;
            st.service
                .balances(
                    &caller.actor,
                    &scope_type,
                    &scope_id,
                    resource_kind.as_deref(),
                )
                .await?
        }
    };
    let items: Vec<Value> = rows
        .iter()
        .map(|row| {
            json!({
                "scope_type": row.scope_kind,
                "scope_id": row.scope_id,
                "resource_kind": row.resource_kind,
                "resource_id": row.resource_id,
                "period": row.period,
                "period_start": row.period_start,
                "hard_limit": row.hard_limit.map(|m| m.amount().to_string()),
                "soft_limit": row.soft_limit.map(|m| m.amount().to_string()),
                "settled": row.settled.amount().to_string(),
                "reserved": row.reserved.amount().to_string(),
                "adjustments": row.adjustments.amount().to_string(),
            })
        })
        .collect();
    Ok(ok(&json!({"items": items})))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct AdjustBody {
    scope_type: String,
    scope_id: String,
    period: String,
    /// A decimal string, so no float ever carries money.
    amount: String,
    reason: String,
}

fn period_of(name: &str) -> Result<BudgetPeriod, AdminError> {
    match name {
        "day" => Ok(BudgetPeriod::Day),
        "week" => Ok(BudgetPeriod::Week),
        "month" => Ok(BudgetPeriod::Month),
        "total" => Ok(BudgetPeriod::Total),
        _ => Err(AdminError::bad_request(
            "`period` is one of day, week, month, total",
        )),
    }
}

#[utoipa::path(post, path = "/admin/v1/budget-adjustments", tag = "budgets", request_body = AdjustBody, params(("Idempotency-Key" = String, Header)), responses((status = 201, body = crate::admin::openapi::AdjustReply), (status = 200, description = "A replay: nothing was credited again", body = crate::admin::openapi::AdjustReply), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn adjust<Au: AdminAuthority, B: BudgetFlows>(
    State(st): State<Group<Au, B>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let body: AdjustBody = serde_json::from_value(raw.clone())
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let amount: Decimal = body
        .amount
        .parse()
        .map_err(|_| AdminError::bad_request("`amount` is not a decimal number"))?;
    let request = AdjustRequest {
        scope_type: body.scope_type,
        scope_id: body.scope_id,
        period: period_of(&body.period)?,
        amount: Money::new(amount),
        reason: body.reason,
    };
    let outcome = st
        .service
        .adjust(&caller.actor, request, &idem, &raw)
        .await?;
    Ok(match outcome {
        AdjustOutcome::Applied { adjustment_id } => {
            created(&json!({"adjustment_id": adjustment_id}))
        }
        AdjustOutcome::Replayed { adjustment_id } => {
            ok(&json!({"adjustment_id": adjustment_id, "replayed": true}))
        }
    })
}
