//! `/admin/v1/passthrough-endpoints` (design §8.11.4, §8.18.9): the endpoints the gateway forwards
//! to an upstream under its own credential. A gateway-wide endpoint is the platform's, an
//! organization's endpoint is its administrator's.

use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::HeaderValue;
use http::header::ETAG;
use litellm_app::admin::passthrough::{
    Created, EndpointAuth, EndpointDraft, EndpointPatch, EndpointRow, HttpMethod, PassthroughFlows,
    cost_unstated, endpoint_json,
};
use litellm_domain::ids::{CredentialId, OrgId, PassthroughEndpointId};
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::{created, ok, parsed, path_id};
use crate::session::PublicEdge;

/// The routes behind a management session or key.
pub fn router<Au, P>(auth: Au, service: Arc<P>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    P: PassthroughFlows,
{
    Router::new()
        .route(
            "/admin/v1/passthrough-endpoints",
            get(list::<Au, P>).post(create::<Au, P>),
        )
        .route(
            "/admin/v1/passthrough-endpoints/{id}",
            get(read::<Au, P>)
                .patch(update::<Au, P>)
                .delete(remove::<Au, P>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// An endpoint as shown.
#[derive(Serialize, utoipa::ToSchema)]
pub struct EndpointView {
    pub id: String,
    pub org_id: Option<String>,
    pub path: String,
    pub target: String,
    pub credential_id: Option<String>,
    pub auth: String,
    pub cost_per_request: String,
    pub max_cost_per_request: Option<String>,
    #[schema(value_type = Option<Object>)]
    pub usage_parser: Option<Value>,
    pub body_limit_bytes: Option<u64>,
    pub allow_streaming: bool,
    pub methods: Vec<String>,
    pub include_subpath: bool,
    pub allowed_headers: Vec<String>,
    /// The stored endpoint states no price (written before it was required, ruling 107): it bills 0
    /// and must be repriced; a patch of it states `cost_per_request`.
    pub price_unstated: bool,
    pub version: u64,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct EndpointPage {
    pub items: Vec<EndpointView>,
    pub next_cursor: Option<String>,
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

fn methods(names: &[String]) -> Result<Vec<HttpMethod>, AdminError> {
    names
        .iter()
        .map(|name| parsed::<HttpMethod>(name, "methods"))
        .collect()
}

fn auth_of(raw: &str) -> Result<EndpointAuth, AdminError> {
    EndpointAuth::parse(raw)
        .ok_or_else(|| AdminError::bad_request("`auth` is `required` or `none`"))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct PassthroughCreateBody {
    /// The owning organization; absent for a gateway-wide endpoint.
    org_id: Option<String>,
    path: String,
    target: String,
    credential_id: Option<String>,
    /// `required` (default) or `none`.
    auth: Option<String>,
    /// A decimal string, required; `0` for a free endpoint (ruling 107).
    #[schema(value_type = String, required = true)]
    cost_per_request: Option<String>,
    max_cost_per_request: Option<String>,
    #[schema(value_type = Option<Object>)]
    usage_parser: Option<Value>,
    body_limit_bytes: Option<u64>,
    allow_streaming: Option<bool>,
    methods: Option<Vec<String>>,
    include_subpath: Option<bool>,
    allowed_headers: Option<Vec<String>>,
}

impl PassthroughCreateBody {
    fn draft(self) -> Result<EndpointDraft, AdminError> {
        Ok(EndpointDraft {
            org: self
                .org_id
                .as_deref()
                .map(|raw| parsed::<OrgId>(raw, "org_id"))
                .transpose()?,
            path: self.path,
            target: self.target,
            credential: self
                .credential_id
                .as_deref()
                .map(|raw| parsed::<CredentialId>(raw, "credential_id"))
                .transpose()?,
            auth: self
                .auth
                .as_deref()
                .map(auth_of)
                .transpose()?
                .unwrap_or(EndpointAuth::Required),
            cost_per_request: match self.cost_per_request.as_deref() {
                Some(raw) => decimal(raw, "cost_per_request")?,
                None => return Err(cost_unstated().into()),
            },
            max_cost_per_request: self
                .max_cost_per_request
                .as_deref()
                .map(|raw| decimal(raw, "max_cost_per_request"))
                .transpose()?,
            usage_parser: self.usage_parser,
            body_limit_bytes: self.body_limit_bytes,
            allow_streaming: self.allow_streaming.unwrap_or(false),
            methods: self
                .methods
                .as_deref()
                .map(methods)
                .transpose()?
                .unwrap_or_default(),
            include_subpath: self.include_subpath.unwrap_or(false),
            allowed_headers: self.allowed_headers.unwrap_or_default(),
        })
    }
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
struct PassthroughPatchBody {
    path: Option<String>,
    target: Option<String>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<String>>,
    auth: Option<String>,
    cost_per_request: Option<String>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    max_cost_per_request: Option<Option<String>>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<Object>)]
    usage_parser: Option<Option<Value>>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<u64>)]
    body_limit_bytes: Option<Option<u64>>,
    allow_streaming: Option<bool>,
    methods: Option<Vec<String>>,
    include_subpath: Option<bool>,
    allowed_headers: Option<Vec<String>>,
}

impl PassthroughPatchBody {
    fn patch(self) -> Result<EndpointPatch, AdminError> {
        Ok(EndpointPatch {
            path: self.path,
            target: self.target,
            credential: self
                .credential_id
                .map(|inner| {
                    inner
                        .as_deref()
                        .map(|raw| parsed::<CredentialId>(raw, "credential_id"))
                        .transpose()
                })
                .transpose()?,
            auth: self.auth.as_deref().map(auth_of).transpose()?,
            cost_per_request: self
                .cost_per_request
                .as_deref()
                .map(|raw| decimal(raw, "cost_per_request"))
                .transpose()?,
            max_cost_per_request: self
                .max_cost_per_request
                .map(|inner| {
                    inner
                        .as_deref()
                        .map(|raw| decimal(raw, "max_cost_per_request"))
                        .transpose()
                })
                .transpose()?,
            usage_parser: self.usage_parser,
            body_limit_bytes: self.body_limit_bytes,
            allow_streaming: self.allow_streaming,
            methods: self.methods.as_deref().map(methods).transpose()?,
            include_subpath: self.include_subpath,
            allowed_headers: self.allowed_headers,
        })
    }
}

#[utoipa::path(get, path = "/admin/v1/passthrough-endpoints", tag = "passthrough", operation_id = "passthrough_endpoints_list", params(("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, body = EndpointPage), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, P: PassthroughFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after: Option<PassthroughEndpointId> = page
        .cursor
        .as_deref()
        .map(|c| parsed::<PassthroughEndpointId>(c, "cursor"))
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
        "items": rows.iter().map(endpoint_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(get, path = "/admin/v1/passthrough-endpoints/{id}", tag = "passthrough", operation_id = "passthrough_endpoints_read", params(("id" = String, Path)), responses((status = 200, description = "The endpoint; ETag is its version", body = EndpointView), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read<Au: AdminAuthority, P: PassthroughFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row: EndpointRow = st.service.get(&caller.actor, path_id(&id)?).await?;
    Ok(with_etag(ok(&endpoint_json(&row)), row.version))
}

#[utoipa::path(post, path = "/admin/v1/passthrough-endpoints", tag = "passthrough", operation_id = "passthrough_endpoints_create", request_body = PassthroughCreateBody, params(("Idempotency-Key" = String, Header)), responses((status = 201, body = EndpointView), (status = 200, description = "A replay of an earlier create", body = EndpointView), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn create<Au: AdminAuthority, P: PassthroughFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let body: PassthroughCreateBody = json_body(&parts.headers, body).await?;
    let draft = body.draft()?;
    match st.service.create(&caller.actor, &idem, draft).await? {
        Created::New(row) => Ok(with_etag(created(&endpoint_json(&row)), row.version)),
        Created::Replay(original) => Ok(ok(&original)),
    }
}

#[utoipa::path(patch, path = "/admin/v1/passthrough-endpoints/{id}", tag = "passthrough", operation_id = "passthrough_endpoints_update", request_body = PassthroughPatchBody, params(("id" = String, Path), ("If-Match" = String, Header, description = "the quoted version last read")), responses((status = 200, body = EndpointView), (status = 409, description = "version_conflict", body = crate::admin::openapi::ErrorEnvelope), (status = 428, body = crate::admin::openapi::ErrorEnvelope)))]
async fn update<Au: AdminAuthority, P: PassthroughFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PassthroughPatchBody = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .update(&caller.actor, path_id(&id)?, version, body.patch()?)
        .await?;
    Ok(with_etag(ok(&endpoint_json(&row)), row.version))
}

#[utoipa::path(delete, path = "/admin/v1/passthrough-endpoints/{id}", tag = "passthrough", operation_id = "passthrough_endpoints_delete", params(("id" = String, Path), ("If-Match" = Option<String>, Header)), responses((status = 204, description = "Deleted"), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope)))]
async fn remove<Au: AdminAuthority, P: PassthroughFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .delete(&caller.actor, path_id(&id)?, if_match.0)
        .await?;
    Ok(super::no_content())
}
