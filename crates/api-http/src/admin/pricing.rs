//! `/admin/v1/price-overrides`, `/admin/v1/cost-adjustments` and `/admin/v1/pricing/estimate`
//! (design §8.11.4, §8.8). Gateway-wide overrides and adjustments are the platform's; an
//! organization's overrides are addressed with `org_id` and written by its own administrators; the
//! estimate writes nothing and answers any signed-in caller.

use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, patch, post};
use litellm_app::admin::pricing::{
    AdjustmentDraft, AdjustmentTarget, CachePredictionAsk, CostAdjustment, CostAdjustmentPatch,
    EstimateRequest, PricingFlows, RequestedVersion,
};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId, OrgId, TeamId};
use litellm_domain::usage::Usage;
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};
use ulid::Ulid;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, ok, parsed, path_id, query_param};
use crate::session::PublicEdge;

pub fn router<Au, P>(auth: Au, service: Arc<P>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    P: PricingFlows,
{
    Router::new()
        .route(
            "/admin/v1/price-overrides",
            get(list_overrides::<Au, P>).post(create_override::<Au, P>),
        )
        .route(
            "/admin/v1/price-overrides/{key}",
            patch(update_override::<Au, P>).delete(delete_override::<Au, P>),
        )
        .route(
            "/admin/v1/cost-adjustments",
            get(list_adjustments::<Au, P>).post(create_adjustment::<Au, P>),
        )
        .route(
            "/admin/v1/cost-adjustments/{id}",
            get(read_adjustment::<Au, P>)
                .patch(update_adjustment::<Au, P>)
                .delete(delete_adjustment::<Au, P>),
        )
        .route("/admin/v1/pricing/estimate", post(estimate::<Au, P>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct CreateOverrideBody {
    /// The model name the entry prices: `<model>` or `<provider>/<model>`.
    key: String,
    /// Catalog price fields, such as `input_cost_per_token`.
    #[schema(value_type = Object)]
    price: Map<String, Value>,
    /// The organization whose private deployments the entry prices; absent for a gateway-wide
    /// entry, which only the platform writes.
    org_id: Option<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct PatchOverrideBody {
    /// Fields to set; a `null` removes the field.
    #[schema(value_type = Object)]
    price: Map<String, Value>,
}

#[utoipa::path(get, path = "/admin/v1/price-overrides", tag = "pricing", operation_id = "price_overrides_list", params(("cursor" = Option<String>, Query, description = "the last key of the previous page"), ("limit" = Option<u32>, Query), ("org_id" = Option<String>, Query, description = "list the entries of this organization instead of the gateway-wide ones")), responses((status = 200, description = "`{items: [{key, price}], next_cursor, revision}` of the newest revision", body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 404, description = "an organization the caller cannot read prices of", body = crate::admin::openapi::ErrorEnvelope)))]
async fn list_overrides<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let mut found = st
        .service
        .list_overrides(&caller.actor, org, page.cursor.as_deref(), page.limit + 1)
        .await?;
    let more = found.items.len() > page.limit;
    found.items.truncate(page.limit);
    let next_cursor = if more {
        found.items.last().map(|entry| entry.key.clone())
    } else {
        None
    };
    Ok(ok(&json!({
        "items": found
            .items
            .iter()
            .map(|entry| json!({"key": entry.key, "price": entry.price}))
            .collect::<Vec<_>>(),
        "next_cursor": next_cursor,
        "revision": found.revision,
    })))
}

#[utoipa::path(post, path = "/admin/v1/price-overrides", tag = "pricing", operation_id = "price_overrides_create", request_body = CreateOverrideBody, responses((status = 201, description = "`{key, revision}`: the revision the entry was published in", body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn create_override<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateOverrideBody = json_body(&parts.headers, body).await?;
    let org = body
        .org_id
        .as_deref()
        .map(|raw| parsed::<OrgId>(raw, "org_id"))
        .transpose()?;
    let revision = st
        .service
        .create_override(&caller.actor, org, &body.key, body.price)
        .await?;
    Ok(created(&json!({"key": body.key, "revision": revision})))
}

#[utoipa::path(patch, path = "/admin/v1/price-overrides/{key}", tag = "pricing", operation_id = "price_overrides_update", request_body = PatchOverrideBody, params(("key" = String, Path, description = "the entry key, percent-encoded"), ("org_id" = Option<String>, Query, description = "the organization whose entry it is; absent for a gateway-wide entry")), responses((status = 200, description = "`{key, revision}`", body = Object), (status = 404, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn update_override<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    Path(key): Path<String>,
    RawQuery(query): RawQuery,
    req: Request,
) -> Result<Response, AdminError> {
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let (parts, body) = req.into_parts();
    let body: PatchOverrideBody = json_body(&parts.headers, body).await?;
    let revision = st
        .service
        .update_override(&caller.actor, org, &key, body.price)
        .await?;
    Ok(ok(&json!({"key": key, "revision": revision})))
}

#[utoipa::path(delete, path = "/admin/v1/price-overrides/{key}", tag = "pricing", operation_id = "price_overrides_delete", params(("key" = String, Path, description = "the entry key, percent-encoded"), ("org_id" = Option<String>, Query, description = "the organization whose entry it is; absent for a gateway-wide entry")), responses((status = 200, description = "`{key, revision}`", body = Object), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn delete_override<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    Path(key): Path<String>,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let revision = st.service.delete_override(&caller.actor, org, &key).await?;
    Ok(ok(&json!({"key": key, "revision": revision})))
}

fn adjustment_json(adjustment: &CostAdjustment) -> Value {
    let (provider, group) = match &adjustment.target {
        AdjustmentTarget::Provider(provider) => (Some(provider.clone()), None),
        AdjustmentTarget::ModelGroup(group) => (None, Some(group.to_string())),
    };
    json!({
        "id": adjustment.id.to_string(),
        "provider": provider,
        "model_group_id": group,
        "margin": adjustment.margin.to_string(),
        "discount": adjustment.discount.to_string(),
        "effective_from": adjustment.effective_from.to_string(),
        "effective_to": adjustment.effective_to.map(|at| at.to_string()),
        "overrides_revision": adjustment.overrides_revision,
        "created_by": adjustment.created_by,
        "version": adjustment.version,
        "created_at": adjustment.created_at.to_string(),
    })
}

fn with_etag(mut resp: Response, version: u64) -> Response {
    if let Ok(etag) = http::HeaderValue::from_str(&format!("\"{version}\"")) {
        resp.headers_mut().insert(http::header::ETAG, etag);
    }
    resp
}

fn decimal(raw: &str, field: &str) -> Result<Decimal, AdminError> {
    Decimal::from_str(raw)
        .map_err(|_| AdminError::bad_request(&format!("`{field}` is not a decimal")))
}

fn timestamp(raw: &str, field: &str) -> Result<jiff::Timestamp, AdminError> {
    raw.parse()
        .map_err(|_| AdminError::bad_request(&format!("`{field}` is not an RFC 3339 timestamp")))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct CreateAdjustmentBody {
    provider: Option<String>,
    model_group_id: Option<String>,
    /// A decimal string; default 0.
    margin: Option<String>,
    /// A decimal string below 1; default 0.
    discount: Option<String>,
    effective_from: String,
    effective_to: Option<String>,
}

fn present<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Option<String>>, D::Error> {
    Option::<String>::deserialize(d).map(Some)
}

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct PatchAdjustmentBody {
    margin: Option<String>,
    discount: Option<String>,
    effective_from: Option<String>,
    /// `null` removes the end of the interval.
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    effective_to: Option<Option<String>>,
}

#[utoipa::path(get, path = "/admin/v1/cost-adjustments", tag = "pricing", operation_id = "cost_adjustments_list", params(("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, description = "`{items, next_cursor}`", body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list_adjustments<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after: Option<Ulid> = page
        .cursor
        .as_deref()
        .map(|cursor| parsed::<Ulid>(cursor, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = st
        .service
        .list_adjustments(&caller.actor, after, limit)
        .await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(|row| row.id.to_string())
    } else {
        None
    };
    Ok(ok(&json!({
        "items": rows.iter().map(adjustment_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(get, path = "/admin/v1/cost-adjustments/{id}", tag = "pricing", operation_id = "cost_adjustments_read", params(("id" = String, Path)), responses((status = 200, description = "The adjustment; ETag is its version", body = Object), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read_adjustment<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .get_adjustment(&caller.actor, path_id(&id)?)
        .await?;
    Ok(with_etag(ok(&adjustment_json(&row)), row.version))
}

#[utoipa::path(post, path = "/admin/v1/cost-adjustments", tag = "pricing", operation_id = "cost_adjustments_create", request_body = CreateAdjustmentBody, responses((status = 201, description = "The adjustment; ETag is its version", body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn create_adjustment<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateAdjustmentBody = json_body(&parts.headers, body).await?;
    let draft = AdjustmentDraft {
        provider: body.provider,
        model_group: body
            .model_group_id
            .as_deref()
            .map(|raw| parsed::<ModelGroupId>(raw, "model_group_id"))
            .transpose()?,
        margin: body
            .margin
            .as_deref()
            .map(|raw| decimal(raw, "margin"))
            .transpose()?
            .unwrap_or(Decimal::ZERO),
        discount: body
            .discount
            .as_deref()
            .map(|raw| decimal(raw, "discount"))
            .transpose()?
            .unwrap_or(Decimal::ZERO),
        effective_from: timestamp(&body.effective_from, "effective_from")?,
        effective_to: body
            .effective_to
            .as_deref()
            .map(|raw| timestamp(raw, "effective_to"))
            .transpose()?,
    };
    let row = st.service.create_adjustment(&caller.actor, draft).await?;
    Ok(with_etag(created(&adjustment_json(&row)), row.version))
}

#[utoipa::path(patch, path = "/admin/v1/cost-adjustments/{id}", tag = "pricing", operation_id = "cost_adjustments_update", request_body = PatchAdjustmentBody, params(("id" = String, Path), ("If-Match" = String, Header, description = "the quoted version last read")), responses((status = 200, description = "The adjustment; ETag is its new version", body = Object), (status = 409, description = "version_conflict", body = crate::admin::openapi::ErrorEnvelope), (status = 428, body = crate::admin::openapi::ErrorEnvelope)))]
async fn update_adjustment<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let id: Ulid = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: PatchAdjustmentBody = json_body(&parts.headers, body).await?;
    let patch = CostAdjustmentPatch {
        margin: body
            .margin
            .as_deref()
            .map(|raw| decimal(raw, "margin"))
            .transpose()?,
        discount: body
            .discount
            .as_deref()
            .map(|raw| decimal(raw, "discount"))
            .transpose()?,
        effective_from: body
            .effective_from
            .as_deref()
            .map(|raw| timestamp(raw, "effective_from"))
            .transpose()?,
        effective_to: match body.effective_to {
            None => None,
            Some(None) => Some(None),
            Some(Some(raw)) => Some(Some(timestamp(&raw, "effective_to")?)),
        },
    };
    let row = st
        .service
        .update_adjustment(&caller.actor, id, version, patch)
        .await?;
    Ok(with_etag(ok(&adjustment_json(&row)), row.version))
}

#[utoipa::path(delete, path = "/admin/v1/cost-adjustments/{id}", tag = "pricing", operation_id = "cost_adjustments_delete", params(("id" = String, Path)), responses((status = 204, description = "Deleted"), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn delete_adjustment<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .delete_adjustment(&caller.actor, path_id(&id)?)
        .await?;
    Ok(super::no_content())
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct RequestedVersionBody {
    catalog_version_id: Option<String>,
    overrides_revision: Option<u64>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct EstimateBody {
    /// The catalog name of the model, or its name under `provider`.
    model: String,
    provider: Option<String>,
    /// The model group the call would go to; a cost adjustment of the group applies when set.
    model_group_id: Option<String>,
    /// Prices a private deployment of this organization under its own price overrides.
    org_id: Option<String>,
    /// Metered usage, as the gateway records it (token counts including cache reads and writes).
    #[schema(value_type = Object)]
    usage: Value,
    /// The instant the price applies at (off-peak rates); default now.
    at: Option<String>,
    price_version: Option<RequestedVersionBody>,
    /// Asks for the prompt-cache state of a native Anthropic messages request, from what the
    /// provider reported for the owner team; needs `org_id`. The estimate is then priced with the
    /// expected cached tokens as cache reads, and the response gains `cache_prediction`.
    predict_cache: Option<PredictCacheBody>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct PredictCacheBody {
    /// The team whose observations are read; the caller must be able to read its prices.
    team_id: String,
    deployment_id: String,
    /// The native Anthropic messages request the next call would send.
    #[schema(value_type = Object)]
    request: Value,
}

#[utoipa::path(post, path = "/admin/v1/pricing/estimate", tag = "pricing", operation_id = "pricing_estimate", request_body = EstimateBody, responses((status = 200, description = "The priced lines, the total, the meters without a price and the price version used", body = Object), (status = 422, description = "validation_failed: unknown model, version or usage", body = crate::admin::openapi::ErrorEnvelope)))]
async fn estimate<Au: AdminAuthority, P: PricingFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: EstimateBody = json_body(&parts.headers, body).await?;
    let usage: Usage = serde_json::from_value(body.usage)
        .map_err(|_| AdminError::bad_request("`usage` is not valid metered usage"))?;
    let version = match body.price_version {
        None => RequestedVersion {
            catalog: None,
            overrides: None,
        },
        Some(version) => RequestedVersion {
            catalog: version
                .catalog_version_id
                .as_deref()
                .map(|raw| parsed::<CatalogVersionId>(raw, "price_version.catalog_version_id"))
                .transpose()?,
            overrides: version.overrides_revision,
        },
    };
    let request = EstimateRequest {
        model: body.model,
        provider: body.provider,
        usage,
        at: body
            .at
            .as_deref()
            .map(|raw| timestamp(raw, "at"))
            .transpose()?,
        version,
        model_group: body
            .model_group_id
            .as_deref()
            .map(|raw| parsed::<ModelGroupId>(raw, "model_group_id"))
            .transpose()?,
        org: body
            .org_id
            .as_deref()
            .map(|raw| parsed::<OrgId>(raw, "org_id"))
            .transpose()?,
        cache_prediction: body
            .predict_cache
            .map(|ask| {
                Ok::<_, AdminError>(CachePredictionAsk {
                    team: parsed::<TeamId>(&ask.team_id, "predict_cache.team_id")?,
                    deployment: parsed::<DeploymentId>(
                        &ask.deployment_id,
                        "predict_cache.deployment_id",
                    )?,
                    request: ask.request,
                })
            })
            .transpose()?,
    };
    let estimate = st.service.estimate(&caller.actor, request).await?;
    let mut breakdown =
        serde_json::to_value(&estimate.breakdown).map_err(|e| AdminError::internal(&e))?;
    if let (Some(fields), Some(markup)) = (breakdown.as_object_mut(), &estimate.adjustment) {
        fields.insert(
            "cost_adjustment".to_owned(),
            json!({
                "id": markup.id,
                "margin": markup.margin.to_string(),
                "discount": markup.discount.to_string(),
            }),
        );
    }
    if let (Some(fields), Some(prediction)) =
        (breakdown.as_object_mut(), &estimate.cache_prediction)
    {
        let expires_at = prediction
            .expires_at_ms
            .and_then(|ms| jiff::Timestamp::from_millisecond(ms).ok())
            .map(|at| at.to_string());
        fields.insert(
            "cache_prediction".to_owned(),
            json!({
                "cached_tokens_expected": prediction.cached_tokens_expected,
                "expires_at": expires_at,
                "deployment_id": prediction.deployment,
            }),
        );
    }
    Ok(ok(&breakdown))
}
