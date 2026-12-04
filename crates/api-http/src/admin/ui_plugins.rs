//! `/admin/v1/ui-plugins` (design §8.23.21, §8.23.26): the registry of UI plugins. Plugins are
//! gateway-wide and the platform administrator's; the plugin's key is a credential this API only
//! names by id.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::HeaderValue;
use http::header::ETAG;
use litellm_app::platform::ui_plugins::{UiPluginDraft, UiPluginFlows, UiPluginPatch, UiPluginRow};
use litellm_domain::ids::{CredentialId, UiPluginId};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::json;
use url::Url;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, ok, parsed, path_id};
use crate::session::PublicEdge;

/// The routes behind a management session or key.
pub fn router<Au, P>(auth: Au, service: Arc<P>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    P: UiPluginFlows,
{
    Router::new()
        .route(
            "/admin/v1/ui-plugins",
            get(list::<Au, P>).post(create::<Au, P>),
        )
        .route(
            "/admin/v1/ui-plugins/{id}",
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

/// A plugin as shown: the credential holding its key is named by id, never opened.
#[derive(Serialize, utoipa::ToSchema)]
pub struct UiPluginView {
    pub id: String,
    pub name: String,
    pub display_name: Option<String>,
    pub url: String,
    pub credential_id: Option<String>,
    pub enabled: bool,
    pub version: u64,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct UiPluginPage {
    pub items: Vec<UiPluginView>,
    pub next_cursor: Option<String>,
}

fn view(row: &UiPluginRow) -> serde_json::Value {
    let d = &row.draft;
    json!({
        "id": row.id,
        "name": d.name,
        "display_name": d.display_name,
        "url": d.url.as_str(),
        "credential_id": d.credential,
        "enabled": d.enabled,
        "version": row.version,
    })
}

fn with_etag(mut resp: Response, version: u64) -> Response {
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{version}\"")) {
        resp.headers_mut().insert(ETAG, etag);
    }
    resp
}

fn plugin_url(raw: &str) -> Result<Url, AdminError> {
    Url::parse(raw).map_err(|_| AdminError::bad_request("`url` is not a URL"))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct UiPluginCreateBody {
    name: String,
    display_name: Option<String>,
    url: String,
    credential_id: Option<String>,
    enabled: Option<bool>,
}

#[utoipa::path(get, path = "/admin/v1/ui-plugins", tag = "ui-plugins", operation_id = "ui_plugins_list", params(("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, body = UiPluginPage), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, P: UiPluginFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after: Option<UiPluginId> = page
        .cursor
        .as_deref()
        .map(|c| parsed::<UiPluginId>(c, "cursor"))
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
        "items": rows.iter().map(view).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(get, path = "/admin/v1/ui-plugins/{id}", tag = "ui-plugins", operation_id = "ui_plugins_read", params(("id" = String, Path)), responses((status = 200, description = "The plugin; ETag is its version", body = UiPluginView), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read<Au: AdminAuthority, P: UiPluginFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row = st.service.get(&caller.actor, path_id(&id)?).await?;
    Ok(with_etag(ok(&view(&row)), row.version))
}

#[utoipa::path(post, path = "/admin/v1/ui-plugins", tag = "ui-plugins", operation_id = "ui_plugins_create", request_body = UiPluginCreateBody, responses((status = 201, body = UiPluginView), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn create<Au: AdminAuthority, P: UiPluginFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: UiPluginCreateBody = json_body(&parts.headers, body).await?;
    let draft = UiPluginDraft {
        name: body.name,
        display_name: body.display_name,
        url: plugin_url(&body.url)?,
        credential: body
            .credential_id
            .as_deref()
            .map(|raw| parsed::<CredentialId>(raw, "credential_id"))
            .transpose()?,
        enabled: body.enabled.unwrap_or(true),
    };
    let row = st.service.create(&caller.actor, draft).await?;
    Ok(with_etag(created(&view(&row)), row.version))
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
struct UiPluginPatchBody {
    name: Option<String>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    display_name: Option<Option<String>>,
    url: Option<String>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<String>>,
    enabled: Option<bool>,
}

#[utoipa::path(patch, path = "/admin/v1/ui-plugins/{id}", tag = "ui-plugins", operation_id = "ui_plugins_update", request_body = UiPluginPatchBody, params(("id" = String, Path), ("If-Match" = String, Header, description = "the quoted version last read")), responses((status = 200, body = UiPluginView), (status = 409, description = "version_conflict", body = crate::admin::openapi::ErrorEnvelope), (status = 428, body = crate::admin::openapi::ErrorEnvelope)))]
async fn update<Au: AdminAuthority, P: UiPluginFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: UiPluginPatchBody = json_body(&parts.headers, body).await?;
    let patch = UiPluginPatch {
        name: body.name,
        display_name: body.display_name,
        url: body.url.as_deref().map(plugin_url).transpose()?,
        credential: body
            .credential_id
            .map(|inner| {
                inner
                    .as_deref()
                    .map(|raw| parsed::<CredentialId>(raw, "credential_id"))
                    .transpose()
            })
            .transpose()?,
        enabled: body.enabled,
    };
    let row = st
        .service
        .update(&caller.actor, path_id(&id)?, version, patch)
        .await?;
    Ok(with_etag(ok(&view(&row)), row.version))
}

#[utoipa::path(delete, path = "/admin/v1/ui-plugins/{id}", tag = "ui-plugins", operation_id = "ui_plugins_delete", params(("id" = String, Path), ("If-Match" = Option<String>, Header)), responses((status = 204, description = "Deleted"), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope)))]
async fn remove<Au: AdminAuthority, P: UiPluginFlows>(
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
