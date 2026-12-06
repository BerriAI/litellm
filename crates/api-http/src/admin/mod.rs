//! The management API under `/admin/v1` (design §8.11, §8.17.15, §8.21.14; plan Task 29, D1,
//! D36, D45): the skeleton later phases extend and the resources of the identity and license
//! phase.
//!
//! A request is authenticated by an administration key (a header) or by the console session
//! (cookie, plus the CSRF token on unsafe methods). Every handler hands the actor to an `app` use
//! case, which authorizes against the rows it loads; no handler decides permissions. Writes that
//! create things carry `Idempotency-Key`, updates `If-Match` with the version last read, and lists
//! are paged by `?cursor=&limit=` (default 50, at most 200). Errors are
//! `{"error": {"code", "message", "details"}}`.

pub mod agent_identity;
pub mod agents;
pub mod analytics;
pub mod audit;
pub mod beta_headers;
pub mod billing_import;
pub mod billing_ops;
pub mod bootstrap;
pub mod budgets;
pub mod cache;
pub mod catalog;
pub mod claude_code_plugins;
pub mod compliance;
pub mod credentials;
pub mod deployments;
pub mod diagnostics;
pub mod error;
pub mod etag;
pub mod exports;
pub mod external_logs;
pub mod extract;
pub mod health;
pub mod identity;
pub mod invitations;
pub mod keys;
pub mod license;
pub mod mcp_catalog;
pub mod mcp_me;
pub mod mcp_network;
pub mod mcp_server_ops;
pub mod mcp_servers;
pub mod mcp_sessions;
pub mod mcp_settings;
pub mod mcp_stdio;
pub mod mcp_toolsets;
pub mod me;
pub mod members;
pub mod memories;
pub mod models;
pub mod oauth_clients;
pub mod openapi;
pub mod organizations;
pub mod paging;
pub mod passthrough;
pub mod plugins;
pub mod policies;
pub mod policy_templates;
pub mod pricing;
pub mod projects;
pub mod prompts;
pub mod provider_budgets;
pub mod provider_connections;
pub mod provider_specs;
pub mod release_check;
pub mod request_logs;
pub mod router_insight;
pub mod router_profiles;
pub mod routing;
pub mod sandbox;
pub mod search_tools;
pub mod settings;
pub mod shadow_evals;
pub mod skills;
pub mod spend;
pub mod subscription_accounts;
pub mod system;
pub mod teams;
pub mod tenant_objects;
pub mod tools;
pub mod ui_plugins;
pub mod users;
pub mod vector_stores;
pub mod workflows;

use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::response::{IntoResponse, Response};
use http::StatusCode;
use litellm_app::auth::bootstrap::BootstrapFlows;
use litellm_app::identity::diagnostics::DiagnosticsFlows;
use litellm_app::identity::domains::{EmailDomainFlows, IdentityLinkFlows};
use litellm_app::identity::local::LocalFlows;
use litellm_app::identity::onboarding::InvitationAdminFlows;
use litellm_app::identity::providers::ProviderFlows;
use litellm_app::identity::scim::ScimAdminFlows;
use litellm_app::identity::sessions::SessionAdminFlows;
use litellm_app::license::LicenseAdminFlows;
use serde_json::Value;

use crate::session::{PublicEdge, json_reply};
use error::AdminError;
use extract::AdminAuthority;
pub use invitations::InvitationCreation;

/// The services behind `/admin/v1`.
pub struct AdminState<Au, B, L, P, Sc, D, I, Se, In, Lo, Dg> {
    pub auth: Au,
    pub bootstrap: Arc<B>,
    pub license: Arc<L>,
    pub providers: Arc<P>,
    pub scim: Arc<Sc>,
    pub domains: Arc<D>,
    pub identities: Arc<I>,
    pub sessions: Arc<Se>,
    pub invitations: Arc<In>,
    pub local: Arc<Lo>,
    pub diagnostics: Arc<Dg>,
    pub invitation_creation: InvitationCreation,
    pub edge: PublicEdge,
}

/// The management routes of this phase; later phases `merge` their own resources into it.
pub fn router<Au, B, L, P, Sc, D, I, Se, In, Lo, Dg>(
    state: AdminState<Au, B, L, P, Sc, D, I, Se, In, Lo, Dg>,
) -> Router
where
    Au: AdminAuthority,
    B: BootstrapFlows,
    L: LicenseAdminFlows,
    P: ProviderFlows,
    Sc: ScimAdminFlows,
    D: EmailDomainFlows,
    I: IdentityLinkFlows,
    Se: SessionAdminFlows,
    In: InvitationAdminFlows,
    Lo: LocalFlows,
    Dg: DiagnosticsFlows,
{
    let AdminState {
        auth,
        bootstrap,
        license,
        providers,
        scim,
        domains,
        identities,
        sessions,
        invitations,
        local,
        diagnostics,
        invitation_creation,
        edge,
    } = state;
    bootstrap::router(bootstrap, edge.clone())
        .merge(license::router(auth.clone(), license, edge.clone()))
        .merge(identity::providers_router(
            auth.clone(),
            providers,
            edge.clone(),
        ))
        .merge(identity::scim_router(auth.clone(), scim, edge.clone()))
        .merge(identity::domains_router(
            auth.clone(),
            domains,
            edge.clone(),
        ))
        .merge(identity::links_router(
            auth.clone(),
            identities,
            edge.clone(),
        ))
        .merge(identity::sessions_router(
            auth.clone(),
            sessions,
            edge.clone(),
        ))
        .merge(invitations::router(
            auth.clone(),
            invitations,
            edge.clone(),
            invitation_creation,
        ))
        .merge(me::router(auth.clone(), local, edge.clone()))
        .merge(openapi::router(auth.clone(), edge.clone()))
        .merge(diagnostics::router(auth, diagnostics, edge))
}

/// An id taken from a path: one that does not parse names nothing, so it is not found.
pub(crate) fn path_id<T: FromStr>(raw: &str) -> Result<T, AdminError> {
    raw.parse().map_err(|_| AdminError::not_found())
}

/// An id or name taken from a body or a query: one that does not parse is a bad request.
pub(crate) fn parsed<T: FromStr>(raw: &str, field: &str) -> Result<T, AdminError> {
    raw.parse()
        .map_err(|_| AdminError::bad_request(&format!("`{field}` is not valid")))
}

/// The optional query parameter `name`, parsed.
pub(crate) fn query_param<T: FromStr>(
    query: &Option<String>,
    name: &str,
) -> Result<Option<T>, AdminError> {
    let pairs = crate::session::form_pairs(query.as_deref().unwrap_or("").as_bytes());
    crate::session::only(&pairs, name)
        .map(|raw| parsed(raw, name))
        .transpose()
}

pub(crate) fn ok(body: &Value) -> Response {
    json_reply(StatusCode::OK, body)
}

pub(crate) fn created(body: &Value) -> Response {
    json_reply(StatusCode::CREATED, body)
}

pub(crate) fn no_content() -> Response {
    StatusCode::NO_CONTENT.into_response()
}

/// The JSON of a reply shape: the documentation struct of a reply is the reply, so the OpenAPI
/// document and the wire cannot differ. The shapes hold strings, numbers, options, sequences and
/// string-keyed maps only, so serialization does not fail; a failure is logged and answered as
/// null.
pub(crate) fn shape<T: serde::Serialize>(reply: &T) -> Value {
    serde_json::to_value(reply).unwrap_or_else(|error| {
        tracing::error!(%error, "a reply shape did not serialize");
        Value::Null
    })
}

/// `{"id"}`, the reply of a create that returns only the new id.
pub(crate) fn id_reply(id: &impl ToString) -> Value {
    shape(&openapi::IdReply { id: id.to_string() })
}

/// `{"version"}`, the reply of an update that returns only the new version.
pub(crate) fn version_reply(version: u64) -> Value {
    shape(&openapi::VersionReply { version })
}

#[derive(serde::Serialize)]
struct DataReply {
    data: Vec<Value>,
}

#[derive(serde::Serialize)]
struct DataPageReply {
    data: Vec<Value>,
    next_cursor: Option<String>,
}

/// `{"data": [..]}`, the list reply of integrations, alerting and guardrails; the generated
/// `<item>Data` components describe it.
pub fn data_reply(items: Vec<Value>) -> Value {
    shape(&DataReply { data: items })
}

/// `{"data": [..], "next_cursor"}`, the paged list reply of the same routes; the generated
/// `<item>DataPage` components describe it.
pub fn data_page_reply(items: Vec<Value>, next_cursor: Option<String>) -> Value {
    shape(&DataPageReply {
        data: items,
        next_cursor,
    })
}

/// A tenancy use case's refusal as the API's error.
pub(crate) fn tenancy_error(error: litellm_app::admin::types::TenancyError) -> AdminError {
    AdminError::from(litellm_app::admin::scope::failure(error))
}

/// The body of a `PUT .../limit-policy`: `{"policy": {...}}`, or `{"policy": null}` to clear.
#[derive(serde::Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct LimitPolicyBody {
    #[schema(value_type = Object, nullable)]
    pub(crate) policy: Option<litellm_domain::limits::LimitPolicy>,
}

/// A count of any integer width as the `u64` that replies carry.
pub(crate) fn count<T: TryInto<u64>>(value: T) -> u64 {
    value.try_into().unwrap_or(u64::MAX)
}

#[derive(serde::Serialize)]
struct PageReply {
    items: Vec<Value>,
    next_cursor: Option<String>,
}

/// `{"items": [..], "next_cursor"}`, the keyset page of the tenancy lists; the generated
/// `<item>Page` components describe it (as they do the replies of `Page::reply`).
pub fn page_reply(items: Vec<Value>, next_cursor: Option<String>) -> Value {
    shape(&PageReply { items, next_cursor })
}
