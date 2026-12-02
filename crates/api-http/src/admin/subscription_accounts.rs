//! `/admin/v1/subscription-accounts` (design §8.23.20, §8.11.7): the recurring fee of a provider
//! account whose requests a flat subscription covers, and the fixed cost of a date range. A
//! gateway-wide account is the platform's, an organization's account is its administrator's.

use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::HeaderValue;
use http::header::ETAG;
use jiff::civil::Date;
use litellm_app::platform::subscription_accounts::{
    AccountPatch, Created, SubscriptionAccountFlows, account_json, usage_json,
};
use litellm_domain::ids::{OrgId, SubscriptionAccountId};
use litellm_domain::platform::subscription::AccountFields;
use litellm_ports::subscription::{AccountDraft, AccountRow};
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::json;

use super::error::AdminError;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::{created, ok, parsed, path_id, query_param};
use crate::session::PublicEdge;

/// The routes behind a management session or key.
pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SubscriptionAccountFlows,
{
    Router::new()
        .route(
            "/admin/v1/subscription-accounts",
            get(list::<Au, S>).post(create::<Au, S>),
        )
        .route("/admin/v1/subscription-accounts/usage", get(usage::<Au, S>))
        .route(
            "/admin/v1/subscription-accounts/{id}",
            get(read::<Au, S>)
                .patch(update::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// An account as shown.
#[derive(Serialize, utoipa::ToSchema)]
pub struct SubscriptionAccountView {
    pub id: String,
    pub org_id: Option<String>,
    pub name: String,
    pub provider: String,
    pub account_id: String,
    pub label: Option<String>,
    /// A decimal string.
    pub monthly_fee: String,
    pub currency: String,
    /// The day the billing periods are anchored on, `YYYY-MM-DD`.
    pub billing_period_start: String,
    pub version: u64,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct SubscriptionAccountPage {
    pub items: Vec<SubscriptionAccountView>,
    pub next_cursor: Option<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct SubscriptionBillingPeriodView {
    pub start: String,
    pub end: String,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct SubscriptionUsageAccountView {
    pub account: SubscriptionAccountView,
    /// The model groups whose deployments the account covers.
    pub deployments: Vec<String>,
    pub billing_periods: Vec<SubscriptionBillingPeriodView>,
    /// A decimal string in the account's own currency.
    pub fixed_cost: String,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct SubscriptionUsageReply {
    pub start_date: String,
    pub end_date: String,
    pub subscription_providers: Vec<String>,
    pub accounts: Vec<SubscriptionUsageAccountView>,
}

fn with_etag(mut resp: Response, version: u64) -> Response {
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{version}\"")) {
        resp.headers_mut().insert(ETAG, etag);
    }
    resp
}

fn decimal(raw: &str, field: &str) -> Result<Decimal, AdminError> {
    Decimal::from_str(raw)
        .map_err(|_| AdminError::bad_request(&format!("`{field}` is not a decimal number")))
}

fn day(raw: &str, field: &str) -> Result<Date, AdminError> {
    raw.parse::<Date>()
        .map_err(|_| AdminError::bad_request(&format!("`{field}` must be a day as YYYY-MM-DD")))
}

/// A field present in a PATCH body, whether null or not.
fn present<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct SubscriptionAccountCreateBody {
    /// The owning organization; absent for a gateway-wide account.
    org_id: Option<String>,
    name: String,
    provider: String,
    account_id: String,
    label: Option<String>,
    /// A decimal string.
    monthly_fee: String,
    /// A three letter upper case code; default `USD`.
    currency: Option<String>,
    /// `YYYY-MM-DD`.
    billing_period_start: String,
}

impl SubscriptionAccountCreateBody {
    fn draft(self) -> Result<AccountDraft, AdminError> {
        Ok(AccountDraft {
            org: self
                .org_id
                .as_deref()
                .map(|raw| parsed::<OrgId>(raw, "org_id"))
                .transpose()?,
            fields: AccountFields {
                name: self.name,
                provider: self.provider,
                account_id: self.account_id,
                label: self.label,
                monthly_fee: decimal(&self.monthly_fee, "monthly_fee")?,
                currency: self.currency.unwrap_or_else(|| "USD".to_owned()),
                billing_period_start: day(&self.billing_period_start, "billing_period_start")?,
            },
        })
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct SubscriptionAccountPatchBody {
    name: Option<String>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    label: Option<Option<String>>,
    monthly_fee: Option<String>,
    currency: Option<String>,
    billing_period_start: Option<String>,
}

impl SubscriptionAccountPatchBody {
    fn patch(self) -> Result<AccountPatch, AdminError> {
        Ok(AccountPatch {
            name: self.name,
            label: self.label,
            monthly_fee: self
                .monthly_fee
                .as_deref()
                .map(|raw| decimal(raw, "monthly_fee"))
                .transpose()?,
            currency: self.currency,
            billing_period_start: self
                .billing_period_start
                .as_deref()
                .map(|raw| day(raw, "billing_period_start"))
                .transpose()?,
        })
    }
}

#[utoipa::path(get, path = "/admin/v1/subscription-accounts", tag = "subscription-accounts", operation_id = "subscription_accounts_list", params(("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, body = SubscriptionAccountPage), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, S: SubscriptionAccountFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after: Option<SubscriptionAccountId> = page
        .cursor
        .as_deref()
        .map(|c| parsed::<SubscriptionAccountId>(c, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = st.service.list(&caller.actor, after, limit).await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(|row| row.id.to_string())
    } else {
        None
    };
    Ok(ok(&json!({
        "items": rows.iter().map(account_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(get, path = "/admin/v1/subscription-accounts/usage", tag = "subscription-accounts", operation_id = "subscription_accounts_usage", params(("start_date" = String, Query, description = "First day of the range, YYYY-MM-DD"), ("end_date" = String, Query, description = "Last day of the range, YYYY-MM-DD")), responses((status = 200, description = "The fee once per billing period that starts inside the range", body = SubscriptionUsageReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn usage<Au: AdminAuthority, S: SubscriptionAccountFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(raw): RawQuery,
) -> Result<Response, AdminError> {
    let start: Option<String> = query_param(&raw, "start_date")?;
    let end: Option<String> = query_param(&raw, "end_date")?;
    let usage = st
        .service
        .usage(&caller.actor, start.as_deref(), end.as_deref())
        .await?;
    Ok(ok(&usage_json(&usage)))
}

#[utoipa::path(get, path = "/admin/v1/subscription-accounts/{id}", tag = "subscription-accounts", operation_id = "subscription_accounts_read", params(("id" = String, Path)), responses((status = 200, description = "The account; ETag is its version", body = SubscriptionAccountView), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read<Au: AdminAuthority, S: SubscriptionAccountFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row: AccountRow = st.service.get(&caller.actor, path_id(&id)?).await?;
    Ok(with_etag(ok(&account_json(&row)), row.version))
}

#[utoipa::path(post, path = "/admin/v1/subscription-accounts", tag = "subscription-accounts", operation_id = "subscription_accounts_create", request_body = SubscriptionAccountCreateBody, params(("Idempotency-Key" = String, Header)), responses((status = 201, body = SubscriptionAccountView), (status = 200, description = "A replay of an earlier create", body = SubscriptionAccountView), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn create<Au: AdminAuthority, S: SubscriptionAccountFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let body: SubscriptionAccountCreateBody = json_body(&parts.headers, body).await?;
    let draft = body.draft()?;
    match st.service.create(&caller.actor, &idem, draft).await? {
        Created::New(row) => Ok(with_etag(created(&account_json(&row)), row.version)),
        Created::Replay(original) => Ok(ok(&original)),
    }
}

#[utoipa::path(patch, path = "/admin/v1/subscription-accounts/{id}", tag = "subscription-accounts", operation_id = "subscription_accounts_update", request_body = SubscriptionAccountPatchBody, params(("id" = String, Path), ("If-Match" = String, Header, description = "the quoted version last read")), responses((status = 200, body = SubscriptionAccountView), (status = 409, description = "version_conflict", body = crate::admin::openapi::ErrorEnvelope), (status = 428, body = crate::admin::openapi::ErrorEnvelope)))]
async fn update<Au: AdminAuthority, S: SubscriptionAccountFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: SubscriptionAccountPatchBody = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .update(&caller.actor, path_id(&id)?, version, body.patch()?)
        .await?;
    Ok(with_etag(ok(&account_json(&row)), row.version))
}

#[utoipa::path(delete, path = "/admin/v1/subscription-accounts/{id}", tag = "subscription-accounts", operation_id = "subscription_accounts_delete", params(("id" = String, Path), ("If-Match" = Option<String>, Header)), responses((status = 204, description = "Deleted; past requests stay marked as covered"), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope)))]
async fn remove<Au: AdminAuthority, S: SubscriptionAccountFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .delete(&caller.actor, path_id(&id)?, if_match.0)
        .await?;
    Ok(super::no_content())
}
