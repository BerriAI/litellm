//! `/admin/v1/plugins` (design §6.2, §8.6, §8.11.4): the configuration of plugin instances. A
//! gateway-wide plugin is the platform's, an organization's private plugin is its administrator's.
//! Parameters are never secrets and are shown redacted.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::HeaderValue;
use http::header::ETAG;
use litellm_app::admin::plugins::{
    Created, PluginDraft, PluginFlows, PluginPatch, PluginRow, plugin_json,
};
use litellm_domain::ids::{CredentialId, OrgId, PluginId};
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
    P: PluginFlows,
{
    Router::new()
        .route(
            "/admin/v1/plugins",
            get(list::<Au, P>).post(create::<Au, P>),
        )
        .route(
            "/admin/v1/plugins/{id}",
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

/// A plugin instance as shown: the parameters have their secret-shaped members redacted.
#[derive(Serialize, utoipa::ToSchema)]
pub struct PluginView {
    pub id: String,
    pub owner_org: Option<String>,
    pub kind: String,
    pub enabled: bool,
    pub position: u32,
    #[schema(value_type = Object)]
    pub params: Value,
    pub credential_id: Option<String>,
    pub version: u64,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct PluginPage {
    pub items: Vec<PluginView>,
    pub next_cursor: Option<String>,
}

fn with_etag(mut resp: Response, version: u64) -> Response {
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{version}\"")) {
        resp.headers_mut().insert(ETAG, etag);
    }
    resp
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct PluginCreateBody {
    /// The owning organization; absent for a gateway-wide plugin.
    owner_org: Option<String>,
    kind: String,
    enabled: Option<bool>,
    position: u32,
    #[schema(value_type = Option<Object>)]
    params: Option<Value>,
    credential_id: Option<String>,
}

#[utoipa::path(get, path = "/admin/v1/plugins", tag = "plugins", operation_id = "plugins_list", params(("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, body = PluginPage), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, P: PluginFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after: Option<PluginId> = page
        .cursor
        .as_deref()
        .map(|c| parsed::<PluginId>(c, "cursor"))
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
        "items": rows.iter().map(plugin_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(get, path = "/admin/v1/plugins/{id}", tag = "plugins", operation_id = "plugins_read", params(("id" = String, Path)), responses((status = 200, description = "The plugin; ETag is its version", body = PluginView), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read<Au: AdminAuthority, P: PluginFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row: PluginRow = st.service.get(&caller.actor, path_id(&id)?).await?;
    Ok(with_etag(ok(&plugin_json(&row)), row.version))
}

#[utoipa::path(post, path = "/admin/v1/plugins", tag = "plugins", operation_id = "plugins_create", request_body = PluginCreateBody, params(("Idempotency-Key" = String, Header)), responses((status = 201, body = PluginView), (status = 200, description = "A replay of an earlier create", body = PluginView), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn create<Au: AdminAuthority, P: PluginFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let body: PluginCreateBody = json_body(&parts.headers, body).await?;
    let draft = PluginDraft {
        owner_org: body
            .owner_org
            .as_deref()
            .map(|raw| parsed::<OrgId>(raw, "owner_org"))
            .transpose()?,
        kind: body.kind,
        enabled: body.enabled.unwrap_or(true),
        position: body.position,
        params: body.params.unwrap_or_else(|| json!({})),
        credential: body
            .credential_id
            .as_deref()
            .map(|raw| parsed::<CredentialId>(raw, "credential_id"))
            .transpose()?,
    };
    match st.service.create(&caller.actor, &idem, draft).await? {
        Created::New(row) => Ok(with_etag(created(&plugin_json(&row)), row.version)),
        Created::Replay(original) => Ok(ok(&original)),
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
struct PluginPatchBody {
    enabled: Option<bool>,
    position: Option<u32>,
    #[schema(value_type = Option<Object>)]
    params: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<String>>,
}

#[utoipa::path(patch, path = "/admin/v1/plugins/{id}", tag = "plugins", operation_id = "plugins_update", request_body = PluginPatchBody, params(("id" = String, Path), ("If-Match" = String, Header, description = "the quoted version last read")), responses((status = 200, body = PluginView), (status = 409, description = "version_conflict", body = crate::admin::openapi::ErrorEnvelope), (status = 428, body = crate::admin::openapi::ErrorEnvelope)))]
async fn update<Au: AdminAuthority, P: PluginFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PluginPatchBody = json_body(&parts.headers, body).await?;
    let patch = PluginPatch {
        enabled: body.enabled,
        position: body.position,
        params: body.params,
        credential: body
            .credential_id
            .map(|inner| {
                inner
                    .as_deref()
                    .map(|raw| parsed::<CredentialId>(raw, "credential_id"))
                    .transpose()
            })
            .transpose()?,
    };
    let row = st
        .service
        .update(&caller.actor, path_id(&id)?, version, patch)
        .await?;
    Ok(with_etag(ok(&plugin_json(&row)), row.version))
}

#[utoipa::path(delete, path = "/admin/v1/plugins/{id}", tag = "plugins", operation_id = "plugins_delete", params(("id" = String, Path), ("If-Match" = Option<String>, Header)), responses((status = 204, description = "Deleted"), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope)))]
async fn remove<Au: AdminAuthority, P: PluginFlows>(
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
