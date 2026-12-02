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
use litellm_domain::ids::{CredentialId, DeploymentId, ModelGroupId, OrgId, SubscriptionAccountId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::models::{typed, with_etag};
use super::{created, no_content, ok, page_reply, parsed, path_id, query_param, shape};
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
    shape(&DeploymentView {
        id: d.id.to_string(),
        model_group_id: d.model_group_id.to_string(),
        owner_org_id: d.owner_org.map(|org| org.to_string()),
        provider: d.provider.clone(),
        endpoint: shape(&d.endpoint),
        upstream_model: d.upstream_model.clone(),
        protocol: d.protocol.clone(),
        weight: d.weight,
        region: d.region.clone(),
        tags: d.tags.clone(),
        params: shape(&d.params),
        credential_id: d.credential_id.map(|c| c.to_string()),
        state: if d.enabled { "enabled" } else { "disabled" }.to_owned(),
        rpm: d.rpm,
        tpm: d.tpm,
        ptu_count: d.ptu_count,
        cost_per_ptu_per_hour: d.cost_per_ptu_per_hour.map(|c| c.to_string()),
        subscription_account_id: d.subscription_account.map(|a| a.to_string()),

        lar1_type: d.lar1_type.clone(),
        version: d.version,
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
    Ok(ok(&page_reply(
        rows.iter().map(deployment_json).collect(),
        next_cursor,
    )))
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

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = DeploymentCreateBody)]
pub(crate) struct CreateBody {
    group_id: String,
    provider: String,
    /// The deployment's endpoint document (`Endpoint`).
    #[schema(value_type = Object)]
    endpoint: Value,
    upstream_model: String,
    protocol: Option<String>,
    weight: Option<u32>,
    region: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    /// The deployment's parameters document (`DeploymentParams`).
    #[serde(default)]
    #[schema(value_type = Object)]
    params: Value,
    credential_id: Option<String>,
    enabled: Option<bool>,
    rpm: Option<u64>,
    tpm: Option<u64>,
    ptu_count: Option<u32>,
    cost_per_ptu_per_hour: Option<String>,
    lar1_type: Option<String>,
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
        lar1_type: body.lar1_type,
    };
    let row = st.service.create_deployment(&caller.actor, draft).await?;
    Ok(with_etag(created(&deployment_json(&row)), row.version))
}

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = DeploymentPatchBody)]
pub(crate) struct PatchBody {
    provider: Option<String>,
    #[schema(value_type = Option<Object>)]
    endpoint: Option<Value>,
    upstream_model: Option<String>,
    #[serde(default, deserialize_with = "nullable")]
    #[schema(value_type = Option<String>)]
    protocol: Option<Option<String>>,
    weight: Option<u32>,
    #[serde(default, deserialize_with = "nullable")]
    #[schema(value_type = Option<String>)]
    region: Option<Option<String>>,
    tags: Option<Vec<String>>,
    #[schema(value_type = Option<Object>)]
    params: Option<Value>,
    #[serde(default, deserialize_with = "nullable")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<String>>,
    #[serde(default, deserialize_with = "nullable")]
    #[schema(value_type = Option<u64>)]
    rpm: Option<Option<u64>>,
    #[serde(default, deserialize_with = "nullable")]
    #[schema(value_type = Option<u64>)]
    tpm: Option<Option<u64>>,
    #[serde(default, deserialize_with = "nullable")]
    #[schema(value_type = Option<u32>)]
    ptu_count: Option<Option<u32>>,
    #[serde(default, deserialize_with = "nullable")]
    #[schema(value_type = Option<String>)]
    cost_per_ptu_per_hour: Option<Option<String>>,
    /// The subscription account that covers the deployment's calls; null ends the coverage.
    #[serde(default, deserialize_with = "nullable")]
    #[schema(value_type = Option<String>)]
    subscription_account_id: Option<Option<String>>,

    #[serde(default, deserialize_with = "nullable")]
    #[schema(value_type = Option<String>)]
    lar1_type: Option<Option<String>>,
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
            subscription_account: self
                .subscription_account_id
                .map(|a| {
                    a.as_deref()
                        .map(|a| parsed::<SubscriptionAccountId>(a, "subscription_account_id"))
                        .transpose()
                })
                .transpose()?,

            lar1_type: self.lar1_type,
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
    shape(&ProbeSummaryView {
        reachable: summary.reachable,
        status: shape(&summary.status),
        latency_ms: shape(&summary.latency_ms),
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

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = DeploymentDraftBody)]
pub(crate) struct DraftBody {
    /// Absent: a global definition.
    owner_org_id: Option<String>,
    provider: String,
    #[schema(value_type = Object)]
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

/// A deployment of a model group; `endpoint` and `params` are its own documents, `state` is
/// `enabled` or `disabled`. The single read and the writes carry the version as `ETag`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DeploymentView {
    pub id: String,
    pub model_group_id: String,
    pub owner_org_id: Option<String>,
    pub provider: String,
    #[schema(value_type = Object)]
    pub endpoint: Value,
    pub upstream_model: String,
    pub protocol: Option<String>,
    pub weight: u32,
    pub region: Option<String>,
    pub tags: Vec<String>,
    #[schema(value_type = Object)]
    pub params: Value,
    pub credential_id: Option<String>,
    pub state: String,
    pub rpm: Option<u64>,
    pub tpm: Option<u64>,
    pub ptu_count: Option<u32>,
    pub cost_per_ptu_per_hour: Option<String>,
    pub subscription_account_id: Option<String>,

    pub lar1_type: Option<String>,
    pub version: u64,
}

/// The result of a connection check; no credential is sent.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ProbeSummaryView {
    pub reachable: bool,
    #[schema(value_type = Option<u16>)]
    pub status: Value,
    #[schema(value_type = Option<u64>)]
    pub latency_ms: Value,
}
