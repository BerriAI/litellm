//! `/admin/v1/deployments` (design §8.11.4; plan P10 Task 17): deployments of a model group, their
//! enable and disable, and the connection check of a saved or an unsaved definition. The check
//! sends no credential, follows no redirect and goes through the outbound policy.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::admin::models::{
    DeploymentDraft, DeploymentPatch, DeploymentRow, ModelsFlows, ProbeTarget,
};
use litellm_domain::ids::{CredentialId, DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::models::{typed, with_etag};
use super::{created, no_content, ok, parsed, path_id, query_param};
use crate::session::PublicEdge;

pub fn router<Au, M>(auth: Au, service: Arc<M>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    M: ModelsFlows,
{
    Router::new()
        .route(
            "/admin/v1/deployments",
            get(list::<Au, M>).post(create::<Au, M>),
        )
        .route(
            "/admin/v1/deployments/{id}",
            get(read::<Au, M>)
                .patch(update::<Au, M>)
                .delete(remove::<Au, M>),
        )
        .route("/admin/v1/deployments/{id}/enable", post(enable::<Au, M>))
        .route("/admin/v1/deployments/{id}/disable", post(disable::<Au, M>))
        .route(
            "/admin/v1/deployments/{id}/test-connection",
            post(test_saved::<Au, M>),
        )
        .route(
            "/admin/v1/deployments:test-connection",
            post(test_draft::<Au, M>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

pub(crate) fn deployment_json(d: &DeploymentRow) -> Value {
    json!({
        "id": d.id,
        "model_group_id": d.model_group_id,
        "owner_org_id": d.owner_org,
        "provider": d.provider,
        "endpoint": d.endpoint,
        "upstream_model": d.upstream_model,
        "protocol": d.protocol,
        "weight": d.weight,
        "region": d.region,
        "tags": d.tags,
        "params": d.params,
        "credential_id": d.credential_id,
        "state": if d.enabled { "enabled" } else { "disabled" },
        "rpm": d.rpm,
        "tpm": d.tpm,
        "ptu_count": d.ptu_count,
        "cost_per_ptu_per_hour": d.cost_per_ptu_per_hour.map(|c| c.to_string()),
        "version": d.version,
    })
}

/// A field that may be absent (leave it), null (clear it) or a value (set it).
fn nullable<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

fn decimal(raw: &str) -> Result<Decimal, AdminError> {
    Decimal::from_str_exact(raw)
        .map_err(|_| AdminError::bad_request("`cost_per_ptu_per_hour` is not a decimal number"))
}

async fn list<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let group: Option<String> = query_param(&query, "group_id")?;
    let group = group
        .as_deref()
        .map(|g| parsed::<ModelGroupId>(g, "group_id"))
        .transpose()?;
    let after = page
        .cursor
        .as_deref()
        .map(|c| parsed::<DeploymentId>(c, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = st
        .service
        .list_deployments(&caller.actor, group, after, limit)
        .await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(|d| d.id.to_string())
    } else {
        None
    };
    Ok(ok(&json!({
        "items": rows.iter().map(deployment_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

async fn read<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .get_deployment(&caller.actor, path_id(&id)?)
        .await?;
    Ok(with_etag(ok(&deployment_json(&row)), row.version))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateBody {
    group_id: String,
    provider: String,
    endpoint: Value,
    upstream_model: String,
    protocol: Option<String>,
    weight: Option<u32>,
    region: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    params: Value,
    credential_id: Option<String>,
    enabled: Option<bool>,
    rpm: Option<u64>,
    tpm: Option<u64>,
    ptu_count: Option<u32>,
    cost_per_ptu_per_hour: Option<String>,
}

fn params(value: Value) -> Result<DeploymentParams, AdminError> {
    if value.is_null() {
        Ok(DeploymentParams::default())
    } else {
        typed(value, "params")
    }
}

async fn create<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateBody = json_body(&parts.headers, body).await?;
    let draft = DeploymentDraft {
        group: parsed::<ModelGroupId>(&body.group_id, "group_id")?,
        provider: body.provider,
        endpoint: typed::<Endpoint>(body.endpoint, "endpoint")?,
        upstream_model: body.upstream_model,
        protocol: body.protocol,
        weight: body.weight.unwrap_or(1),
        region: body.region,
        tags: body.tags,
        params: params(body.params)?,
        credential: body
            .credential_id
            .as_deref()
            .map(|c| parsed::<CredentialId>(c, "credential_id"))
            .transpose()?,
        enabled: body.enabled.unwrap_or(true),
        rpm: body.rpm,
        tpm: body.tpm,
        ptu_count: body.ptu_count,
        cost_per_ptu_per_hour: body
            .cost_per_ptu_per_hour
            .as_deref()
            .map(decimal)
            .transpose()?,
    };
    let row = st.service.create_deployment(&caller.actor, draft).await?;
    Ok(with_etag(created(&deployment_json(&row)), row.version))
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct PatchBody {
    provider: Option<String>,
    endpoint: Option<Value>,
    upstream_model: Option<String>,
    #[serde(default, deserialize_with = "nullable")]
    protocol: Option<Option<String>>,
    weight: Option<u32>,
    #[serde(default, deserialize_with = "nullable")]
    region: Option<Option<String>>,
    tags: Option<Vec<String>>,
    params: Option<Value>,
    #[serde(default, deserialize_with = "nullable")]
    credential_id: Option<Option<String>>,
    #[serde(default, deserialize_with = "nullable")]
    rpm: Option<Option<u64>>,
    #[serde(default, deserialize_with = "nullable")]
    tpm: Option<Option<u64>>,
    #[serde(default, deserialize_with = "nullable")]
    ptu_count: Option<Option<u32>>,
    #[serde(default, deserialize_with = "nullable")]
    cost_per_ptu_per_hour: Option<Option<String>>,
}

impl PatchBody {
    fn into_patch(self) -> Result<DeploymentPatch, AdminError> {
        Ok(DeploymentPatch {
            provider: self.provider,
            endpoint: self
                .endpoint
                .map(|e| typed::<Endpoint>(e, "endpoint"))
                .transpose()?,
            upstream_model: self.upstream_model,
            protocol: self.protocol,
            weight: self.weight,
            region: self.region,
            tags: self.tags,
            params: self.params.map(params).transpose()?,
            credential: self
                .credential_id
                .map(|c| {
                    c.as_deref()
                        .map(|c| parsed::<CredentialId>(c, "credential_id"))
                        .transpose()
                })
                .transpose()?,
            rpm: self.rpm,
            tpm: self.tpm,
            ptu_count: self.ptu_count,
            cost_per_ptu_per_hour: self
                .cost_per_ptu_per_hour
                .map(|c| c.as_deref().map(decimal).transpose())
                .transpose()?,
        })
    }
}

async fn update<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let patch: PatchBody = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .update_deployment(&caller.actor, path_id(&id)?, version, patch.into_patch()?)
        .await?;
    Ok(with_etag(ok(&deployment_json(&row)), row.version))
}

async fn set_enabled<Au: AdminAuthority, M: ModelsFlows>(
    st: &Group<Au, M>,
    caller: &AdminCaller,
    id: &str,
    if_match: IfMatch,
    enabled: bool,
) -> Result<Response, AdminError> {
    let row = st
        .service
        .set_enabled(&caller.actor, path_id(id)?, if_match.0, enabled)
        .await?;
    Ok(with_etag(ok(&deployment_json(&row)), row.version))
}

async fn enable<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    set_enabled(&st, &caller, &id, if_match, true).await
}

async fn disable<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    set_enabled(&st, &caller, &id, if_match, false).await
}

async fn remove<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .delete_deployment(&caller.actor, path_id(&id)?, if_match.0)
        .await?;
    Ok(no_content())
}

fn summary_json(summary: &litellm_app::admin::models::ProbeSummary) -> Value {
    json!({
        "reachable": summary.reachable,
        "status": summary.status,
        "latency_ms": summary.latency_ms,
    })
}

async fn test_saved<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let summary = st
        .service
        .test_connection(
            &caller.actor,
            ProbeTarget::Saved(path_id::<DeploymentId>(&id)?),
        )
        .await?;
    Ok(ok(&summary_json(&summary)))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DraftBody {
    /// Absent: a global definition.
    owner_org_id: Option<String>,
    provider: String,
    endpoint: Value,
    credential_secret: Option<String>,
}

async fn test_draft<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: DraftBody = json_body(&parts.headers, body).await?;
    let target = ProbeTarget::Draft {
        owner_org: body
            .owner_org_id
            .as_deref()
            .map(|o| parsed::<OrgId>(o, "owner_org_id"))
            .transpose()?,
        provider: body.provider,
        endpoint: typed::<Endpoint>(body.endpoint, "endpoint")?,
        credential_secret: body.credential_secret.map(SecretValue::new),
    };
    let summary = st.service.test_connection(&caller.actor, target).await?;
    Ok(ok(&summary_json(&summary)))
}
