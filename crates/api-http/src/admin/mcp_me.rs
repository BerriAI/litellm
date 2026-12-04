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
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::{no_content, ok, path_id, shape};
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

/// What a stored credential is, never what it holds: `kind` is `api_key` or `oauth`.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpCredentialInfoView {
    pub kind: String,
    pub expires_at: Option<String>,
    pub scopes: Vec<String>,
    pub updated_at: String,
}

/// The credential of one user for a server, as an administrator sees it.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpUserCredentialView {
    pub kind: String,
    pub expires_at: Option<String>,
    pub scopes: Vec<String>,
    pub updated_at: String,
    pub user_id: String,
    pub org_id: String,
}

/// One server of the user's own credential view: how it authenticates the user (`byok`, `oauth`
/// or `none`), the credential if the user has one, and the user variables still unset.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpOwnServerView {
    pub server_id: String,
    pub name: String,
    pub auth: String,
    pub credential: Option<McpCredentialInfoView>,
    pub missing_variables: Vec<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct McpOwnServerList {
    pub items: Vec<McpOwnServerView>,
}

/// A server the user may see and how the user stands with it.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpVisibleServerView {
    pub server_id: String,
    pub name: String,
    pub transport: String,
    pub auth: String,
    pub credential: Option<McpCredentialInfoView>,
    pub missing_variables: Vec<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct McpVisibleServerList {
    pub items: Vec<McpVisibleServerView>,
}

/// Whether the user has authorized an OAuth server, and the credential's metadata.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpAuthorizationStatus {
    pub authorized: bool,
    pub credential: Option<McpCredentialInfoView>,
}

/// A user variable of a server: whether it is secret and whether the user has set it; never the
/// value.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpVariableStateView {
    pub name: String,
    pub secret: bool,
    pub description: Option<String>,
    pub set: bool,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct McpVariableStateList {
    pub items: Vec<McpVariableStateView>,
}

/// The variables of a server the user has not set.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpMissingVariablesView {
    pub server_id: String,
    pub missing: Vec<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct McpMissingVariablesList {
    pub items: Vec<McpMissingVariablesView>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct McpUserCredentialList {
    pub items: Vec<McpUserCredentialView>,
}

/// An entry of the built-in MCP server catalog.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpCatalogEntryView {
    pub id: String,
    pub title: String,
    pub description: String,
    pub category: String,
    pub transport: String,
    pub url: String,
    pub auth: String,
    pub homepage: String,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct McpCatalogList {
    pub items: Vec<McpCatalogEntryView>,
}

/// An entry of the built-in catalog of OpenAPI specs.
#[derive(Serialize, utoipa::ToSchema)]
pub struct OpenapiCatalogEntryView {
    pub id: String,
    pub title: String,
    pub description: String,
    pub category: String,
    pub spec_url: String,
    pub homepage: String,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct OpenapiCatalogList {
    pub items: Vec<OpenapiCatalogEntryView>,
}

fn info_view(info: &CredentialInfo) -> McpCredentialInfoView {
    McpCredentialInfoView {
        kind: info.kind.name().to_owned(),
        expires_at: info.expires_at.map(|at| at.to_string()),
        scopes: info.scopes.clone(),
        updated_at: info.updated_at.to_string(),
    }
}

fn row_view(row: &UserCredentialRow) -> McpUserCredentialView {
    let info = info_view(&row.info);
    McpUserCredentialView {
        kind: info.kind,
        expires_at: info.expires_at,
        scopes: info.scopes,
        updated_at: info.updated_at,
        user_id: row.user.to_string(),
        org_id: row.org.to_string(),
    }
}

/// The body that stores a user's own key for a BYOK server; write-only.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpKeyBody)]
pub(super) struct KeyBody {
    key: String,
}

/// The values of the user variables a server declares; write-only.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpVariablesBody)]
pub(super) struct VariablesBody {
    values: BTreeMap<String, String>,
}

async fn own_credentials<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let servers = st.service.own_credentials(&caller.actor).await?;
    Ok(ok(&shape(&McpOwnServerList {
        items: servers
            .iter()
            .map(|server| McpOwnServerView {
                server_id: server.server.to_string(),
                name: server.name.clone(),
                auth: server.auth.to_owned(),
                credential: server.credential.as_ref().map(info_view),
                missing_variables: server.missing_variables.clone(),
            })
            .collect(),
    })))
}

async fn visible_servers<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let servers = st.service.visible_servers(&caller.actor).await?;
    Ok(ok(&shape(&McpVisibleServerList {
        items: servers
            .iter()
            .map(|server| McpVisibleServerView {
                server_id: server.server.to_string(),
                name: server.name.clone(),
                transport: server.transport.to_owned(),
                auth: server.auth.to_owned(),
                credential: server.credential.as_ref().map(info_view),
                missing_variables: server.missing_variables.clone(),
            })
            .collect(),
    })))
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
    Ok(ok(&shape(&McpAuthorizationStatus {
        authorized: info.is_some(),
        credential: info.as_ref().map(info_view),
    })))
}

async fn variables<Au: AdminAuthority, S: CredentialAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let states = st.service.variables(&caller.actor, path_id(&id)?).await?;
    Ok(ok(&shape(&McpVariableStateList {
        items: states
            .iter()
            .map(|state| McpVariableStateView {
                name: state.name.clone(),
                secret: state.secret,
                description: state.description.clone(),
                set: state.set,
            })
            .collect(),
    })))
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
    Ok(ok(&shape(&McpMissingVariablesList {
        items: status
            .iter()
            .map(|(server, names)| McpMissingVariablesView {
                server_id: server.to_string(),
                missing: names.clone(),
            })
            .collect(),
    })))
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
    Ok(ok(&shape(&McpUserCredentialList {
        items: rows.iter().map(row_view).collect(),
    })))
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
    Ok(ok(&shape(&McpCatalogList {
        items: entries
            .into_iter()
            .map(|entry| McpCatalogEntryView {
                id: entry.id,
                title: entry.title,
                description: entry.description,
                category: entry.category,
                transport: entry.transport,
                url: entry.url,
                auth: entry.auth,
                homepage: entry.homepage,
            })
            .collect(),
    })))
}

async fn openapi<Au: AdminAuthority, C: EmbeddedCatalogFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&shape(&OpenapiCatalogList {
        items: st
            .service
            .openapi(&caller.actor)?
            .into_iter()
            .map(|entry| OpenapiCatalogEntryView {
                id: entry.id,
                title: entry.title,
                description: entry.description,
                category: entry.category,
                spec_url: entry.spec_url,
                homepage: entry.homepage,
            })
            .collect(),
    })))
}
