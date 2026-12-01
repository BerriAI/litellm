//! A user's own MCP credentials and variables, the administrators' view of other users'
//! credentials, and the built-in catalogs (design §8.10.9, §8.10.15; plan P7 Task 32).
//!
//! No response carries a key, a token or a variable value: a credential is shown as kind, expiry
//! and scopes, a variable as set or unset. Writes of a user's own credentials are the user's
//! alone; the use cases decide, no handler does.

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{delete, get, put};
use http::StatusCode;
use litellm_app::mcp::embedded_catalog::{CatalogReadError, EmbeddedCatalogFlows};
use litellm_app::mcp::me::{
    CredentialAdminError, CredentialAdminFlows, CredentialInfo, UserCredentialRow,
};
use litellm_domain::ids::{McpServerId, UserId};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::{no_content, ok, path_id};
use crate::session::{form_pairs, only};

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: CredentialAdminFlows,
{
    Router::new()
        .route(
            "/admin/v1/me/mcp-credentials",
            get(own_credentials::<Au, S>),
        )
        .route("/admin/v1/me/mcp-servers", get(visible_servers::<Au, S>))
        .route(
            "/admin/v1/me/mcp-servers/{id}/credential",
            put(store_key::<Au, S>).delete(remove_key::<Au, S>),
        )
        .route(
            "/admin/v1/me/mcp-servers/{id}/oauth-credential",
            delete(remove_authorization::<Au, S>),
        )
        .route(
            "/admin/v1/me/mcp-servers/{id}/oauth-credential/status",
            get(authorization_status::<Au, S>),
        )
        .route(
            "/admin/v1/me/mcp-servers/{id}/variables",
            get(variables::<Au, S>)
                .put(store_variables::<Au, S>)
                .delete(clear_variables::<Au, S>),
        )
        .route(
            "/admin/v1/me/mcp-variables/status",
            get(variable_status::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-servers/{id}/user-credentials",
            get(list_user_credentials::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-servers/{id}/user-credentials/{user_id}",
            delete(revoke_user_credentials::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

pub fn catalog_router<Au, C>(auth: Au, service: Arc<C>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    C: EmbeddedCatalogFlows,
{
    Router::new()
        .route("/admin/v1/mcp-catalog/discover", get(discover::<Au, C>))
        .route("/admin/v1/mcp-catalog/openapi", get(openapi::<Au, C>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<CredentialAdminError> for AdminError {
    fn from(error: CredentialAdminError) -> AdminError {
        match error {
            CredentialAdminError::Forbidden => AdminError::forbidden(),
            CredentialAdminError::NotFound => AdminError::not_found(),
            CredentialAdminError::NotByok => AdminError::new(
                StatusCode::CONFLICT,
                "not_byok",
                "the server does not take a user supplied key",
            ),
            CredentialAdminError::NotOauth => AdminError::new(
                StatusCode::CONFLICT,
                "not_oauth",
                "the server does not authorize users with an authorization code",
            ),
            CredentialAdminError::InvalidKey => {
                AdminError::bad_request("the key is empty, too long or contains control characters")
            }
            CredentialAdminError::UndeclaredVariable(name) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "undeclared_variable",
                "the server does not declare this variable for users",
            )
            .with_details(json!({"variable": name})),
            CredentialAdminError::KekRotating => AdminError::kek_rotating(),
            CredentialAdminError::Unavailable => AdminError::unavailable(),
        }
    }
}

impl From<CatalogReadError> for AdminError {
    fn from(error: CatalogReadError) -> AdminError {
        match error {
            CatalogReadError::Forbidden => AdminError::forbidden(),
            CatalogReadError::Unreadable => AdminError::unavailable(),
        }
    }
}

fn info_json(info: &CredentialInfo) -> Value {
    json!({
        "kind": info.kind.name(),
        "expires_at": info.expires_at.map(|at| at.to_string()),
        "scopes": info.scopes,
        "updated_at": info.updated_at.to_string(),
    })
}

fn row_json(row: &UserCredentialRow) -> Value {
    let mut body = info_json(&row.info);
    if let Some(map) = body.as_object_mut() {
        map.insert("user_id".to_owned(), json!(row.user.to_string()));
        map.insert("org_id".to_owned(), json!(row.org.to_string()));
    }
    body
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KeyBody {
    key: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VariablesBody {
    values: BTreeMap<String, String>,
}

async fn own_credentials<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let servers = st.service.own_credentials(&caller.actor).await?;
    let items: Vec<Value> = servers
        .iter()
        .map(|server| {
            json!({
                "server_id": server.server.to_string(),
                "name": server.name,
                "auth": server.auth,
                "credential": server.credential.as_ref().map(info_json),
                "missing_variables": server.missing_variables,
            })
        })
        .collect();
    Ok(ok(&json!({ "items": items })))
}

async fn visible_servers<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let servers = st.service.visible_servers(&caller.actor).await?;
    let items: Vec<Value> = servers
        .iter()
        .map(|server| {
            json!({
                "server_id": server.server.to_string(),
                "name": server.name,
                "transport": server.transport,
                "auth": server.auth,
                "credential": server.credential.as_ref().map(info_json),
                "missing_variables": server.missing_variables,
            })
        })
        .collect();
    Ok(ok(&json!({ "items": items })))
}

async fn store_key<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, AdminError> {
    let server: McpServerId = path_id(&id)?;
    let (parts, body) = request.into_parts();
    let KeyBody { key } = json_body(&parts.headers, body).await?;
    st.service
        .store_key(&caller.actor, server, SecretValue::new(key))
        .await?;
    Ok(no_content())
}

async fn remove_key<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service.remove_key(&caller.actor, path_id(&id)?).await?;
    Ok(no_content())
}

async fn remove_authorization<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .remove_authorization(&caller.actor, path_id(&id)?)
        .await?;
    Ok(no_content())
}

async fn authorization_status<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let info = st
        .service
        .authorization_status(&caller.actor, path_id(&id)?)
        .await?;
    Ok(ok(&json!({
        "authorized": info.is_some(),
        "credential": info.as_ref().map(info_json),
    })))
}

async fn variables<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let states = st.service.variables(&caller.actor, path_id(&id)?).await?;
    let items: Vec<Value> = states
        .iter()
        .map(|state| {
            json!({
                "name": state.name,
                "secret": state.secret,
                "description": state.description,
                "set": state.set,
            })
        })
        .collect();
    Ok(ok(&json!({ "items": items })))
}

async fn store_variables<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, AdminError> {
    let server: McpServerId = path_id(&id)?;
    let (parts, body) = request.into_parts();
    let VariablesBody { values } = json_body(&parts.headers, body).await?;
    st.service
        .store_variables(&caller.actor, server, values)
        .await?;
    Ok(no_content())
}

async fn clear_variables<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .clear_variables(&caller.actor, path_id(&id)?)
        .await?;
    Ok(no_content())
}

async fn variable_status<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let status = st.service.variable_status(&caller.actor).await?;
    let items: Vec<Value> = status
        .iter()
        .map(|(server, names)| json!({"server_id": server.to_string(), "missing": names}))
        .collect();
    Ok(ok(&json!({ "items": items })))
}

async fn list_user_credentials<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let rows = st
        .service
        .list_user_credentials(&caller.actor, path_id(&id)?)
        .await?;
    let items: Vec<Value> = rows.iter().map(row_json).collect();
    Ok(ok(&json!({ "items": items })))
}

async fn revoke_user_credentials<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((id, user)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let server: McpServerId = path_id(&id)?;
    let user: UserId = path_id(&user)?;
    st.service
        .revoke_user_credentials(&caller.actor, server, user)
        .await?;
    Ok(no_content())
}

async fn discover<Au: AdminAuthority, C: EmbeddedCatalogFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let pairs = form_pairs(query.as_deref().unwrap_or("").as_bytes());
    let entries = st.service.discover(
        &caller.actor,
        only(&pairs, "query"),
        only(&pairs, "category"),
    )?;
    Ok(ok(&json!({ "items": entries })))
}

async fn openapi<Au: AdminAuthority, C: EmbeddedCatalogFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&json!({ "items": st.service.openapi(&caller.actor)? })))
}
