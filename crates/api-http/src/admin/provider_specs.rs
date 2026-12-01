//! `/admin/v1/provider-specs` (design §7.4.6, §8.11.4): the provider specs in force with their
//! trust, and the attestation a platform admin gives to the exact hash of an appended one.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::admin::provider_specs::ProviderSpecFlows;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::{created, ok};
use crate::session::PublicEdge;

/// The routes behind a management session or key.
pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ProviderSpecFlows,
{
    Router::new()
        .route("/admin/v1/provider-specs", get(list::<Au, S>))
        .route(
            "/admin/v1/provider-specs/{id}/attestations",
            post(attest::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// A provider spec in force.
#[derive(Serialize, utoipa::ToSchema)]
pub struct SpecView {
    pub id: String,
    /// The sha256 of the canonical text, as hexadecimal.
    pub hash: String,
    /// `builtin`, `unverified` or `attested` as the spec declares it.
    pub trust: String,
    /// An attestation of exactly this hash counts now.
    pub attested: bool,
    /// An attestation of exactly this hash was flagged for review by a contract overage.
    pub breach_pending: bool,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct SpecList {
    pub items: Vec<SpecView>,
}

#[utoipa::path(get, path = "/admin/v1/provider-specs", tag = "provider-specs", operation_id = "provider_specs_list", responses((status = 200, body = SpecList), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, S: ProviderSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let specs = st.service.list(&caller.actor).await?;
    Ok(ok(&json!({
        "items": specs.iter().map(|spec| spec.json()).collect::<Vec<_>>(),
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct AttestBody {
    /// The hash of the spec in force, as shown by the listing.
    spec_hash: String,
    /// Upstream document links, check dates and quoted text: a non-empty list of objects.
    #[schema(value_type = Vec<Object>)]
    contract_evidence: Value,
}

#[utoipa::path(post, path = "/admin/v1/provider-specs/{id}/attestations", tag = "provider-specs", operation_id = "provider_specs_attest", request_body = AttestBody, params(("id" = String, Path)), responses((status = 201, body = SpecView), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 404, body = crate::admin::openapi::ErrorEnvelope), (status = 409, description = "the hash is not the one of the spec in force", body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn attest<Au: AdminAuthority, S: ProviderSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: AttestBody = json_body(&parts.headers, body).await?;
    let spec = st
        .service
        .attest(&caller.actor, &id, &body.spec_hash, body.contract_evidence)
        .await?;
    Ok(created(&spec.json()))
}
