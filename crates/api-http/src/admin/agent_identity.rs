//! `/admin/v1/agents/identity-providers` and `/admin/v1/agents/{id}/identity` (design §8.23.7):
//! the issuers an owner scope trusts for its managed agents, and the identity status of an agent.
//! A gateway-wide agent trusts only the platform's issuers, an organization's agent only its own.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::agents::identity::{AgentIdentityFlows, IdentityStatus, TrustedIssuer};
use litellm_domain::ids::{AgentId, OrgId};
use serde::Serialize;
use serde_json::json;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{ok, path_id, query_param};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: AgentIdentityFlows,
{
    Router::new()
        .route("/admin/v1/agents/identity-providers", get(issuers::<Au, S>))
        .route("/admin/v1/agents/{id}/identity", get(status::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct TrustedIssuerView {
    pub provider_id: String,
    pub issuer: String,
    pub audience: String,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct TrustedIssuersReply {
    pub items: Vec<TrustedIssuerView>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct AgentIdentityBindingView {
    pub active: bool,
    pub issuer: String,
    pub tenant_id: String,
    pub client_id: String,
    pub service_principal_id: Option<String>,
    pub required_roles: Vec<String>,
    pub required_scopes: Vec<String>,
    pub revision: i64,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct AgentIdentityStatusReply {
    pub identity_managed: bool,
    pub enabled: bool,
    pub execution_mode: String,
    pub binding: Option<AgentIdentityBindingView>,
}

fn issuer_view(issuer: &TrustedIssuer) -> TrustedIssuerView {
    TrustedIssuerView {
        provider_id: issuer.provider.to_string(),
        issuer: issuer.issuer.clone(),
        audience: issuer.audience.clone(),
    }
}

fn status_view(status: IdentityStatus) -> AgentIdentityStatusReply {
    AgentIdentityStatusReply {
        identity_managed: status.identity_managed,
        enabled: status.enabled,
        execution_mode: status.execution_mode.to_owned(),
        binding: status.binding.map(|b| AgentIdentityBindingView {
            active: b.active,
            issuer: b.issuer,
            tenant_id: b.tenant_id,
            client_id: b.client_id,
            service_principal_id: b.service_principal_id,
            required_roles: b.required_roles.into_iter().collect(),
            required_scopes: b.required_scopes.into_iter().collect(),
            revision: b.revision,
        }),
    }
}

#[utoipa::path(get, path = "/admin/v1/agents/identity-providers", tag = "agents", operation_id = "agent_identity_providers_list", params(("org_id" = Option<String>, Query, description = "the organization whose agents trust these issuers; absent for the gateway-wide agents")), responses((status = 200, body = TrustedIssuersReply), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn issuers<Au: AdminAuthority, S: AgentIdentityFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let owner: Option<OrgId> = query_param(&query, "org_id")?;
    let issuers = st.service.issuers(&caller.actor, owner)?;
    Ok(ok(&json!({
        "items": issuers.iter().map(issuer_view).collect::<Vec<_>>(),
    })))
}

#[utoipa::path(get, path = "/admin/v1/agents/{id}/identity", tag = "agents", operation_id = "agent_identity_status", params(("id" = String, Path)), responses((status = 200, body = AgentIdentityStatusReply), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn status<Au: AdminAuthority, S: AgentIdentityFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let agent: AgentId = path_id(&id)?;
    let status = st.service.status(&caller.actor, agent).await?;
    Ok(ok(&super::shape(&status_view(status))))
}
