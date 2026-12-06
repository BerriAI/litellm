//! `/admin/v1/mcp-servers` and `/admin/v1/mcp-server-submissions` (design §8.10.15; plan P7
//! Task 30): the registration of upstream MCP servers and the review of the ones members propose.
//! The use case decides who may do what; this module only reads bodies and shows rows. A reply
//! shows the names of the static headers, never their values.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use litellm_app::mcp::servers::{
    CredentialEdit, DEFAULT_PRICE_FIELD, IdempotencyRequest, LinkedClientChange, LinkedClientWrite,
    McpServerRow, ServerAdminError, ServerCredentialEdits, ServerCredentialRefs, ServerFlows,
    ServerSettingsPatch, SigningKeyFlows, SigningKeyView,
};
use litellm_domain::ids::{
    CredentialId, McpOpenapiSpecId, McpServerId, McpStdioSpecId, ModelGroupId, OrgId,
};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, ProtocolVersion, UpstreamTransport,
    Visibility,
};
use litellm_domain::mcp::variable::VarScope;
use litellm_domain::money::Money;
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use url::Url;

use super::error::AdminError;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::{created, no_content, ok, parsed, path_id, query_param, shape};

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ServerFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-servers",
            get(list::<Au, S>).post(create_server::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-servers/{id}",
            get(read::<Au, S>)
                .put(update::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .route("/admin/v1/mcp-server-submissions", post(submit::<Au, S>))
        .route(
            "/admin/v1/mcp-server-submissions/{id}/approve",
            post(approve::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-server-submissions/{id}/reject",
            post(reject::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<ServerAdminError> for AdminError {
    fn from(error: ServerAdminError) -> AdminError {
        match error {
            ServerAdminError::Forbidden => AdminError::forbidden(),
            ServerAdminError::NotFound => AdminError::not_found(),
            ServerAdminError::Invalid(reason) => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_server",
                "the server definition is not valid",
            )
            .with_details(json!({"reason": reason.to_string()})),
            ServerAdminError::InvalidSettings(field) => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_server_settings",
                "the server settings are not valid",
            )
            .with_details(json!({"field": field})),
            ServerAdminError::NameTaken => AdminError::new(
                StatusCode::CONFLICT,
                "name_taken",
                "a server with this name already exists",
            ),
            ServerAdminError::PrefixTaken => AdminError::new(
                StatusCode::CONFLICT,
                "short_prefix_taken",
                "another server already uses this short prefix",
            ),
            ServerAdminError::VersionConflict => AdminError::version_conflict(),
            ServerAdminError::NotReviewable => AdminError::new(
                StatusCode::CONFLICT,
                "not_reviewable",
                "the server is not waiting for a decision",
            ),
            ServerAdminError::StdioSubmission => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "stdio_not_submittable",
                "a stdio server cannot be submitted for review",
            ),
            ServerAdminError::IdempotencyMismatch => AdminError::idempotency_mismatch(),
            ServerAdminError::NotTestable => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "not_testable",
                "a stdio or spec-backed server is not probed through the upstream",
            ),
            ServerAdminError::CredentialUnavailable => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "credential_unavailable",
                "the credential does not exist or cannot be used by the caller",
            ),
            ServerAdminError::SigningKeyRotationRequired => AdminError::new(
                StatusCode::CONFLICT,
                "signing_key_rotation_required",
                "the signing credential of a jwt_signer server changes only through key rotation: add the \
                 new key with POST /admin/v1/mcp-servers/{id}/signing-keys, then promote it with \
                 POST /admin/v1/mcp-servers/{id}/signing-keys/promote",
            ),
            ServerAdminError::PinRequiresCredential => AdminError::new(
                StatusCode::CONFLICT,
                "pin_requires_credential",
                "the server takes per-user credentials; connect it as yourself before pinning",
            ),
            ServerAdminError::TooLarge => AdminError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "too_large",
                "the request carries more servers than allowed",
            ),
            ServerAdminError::OauthClientExists => AdminError::new(
                StatusCode::CONFLICT,
                "oauth_client_exists",
                "the server already has an upstream OAuth client",
            ),
            ServerAdminError::DraftClientUnusable => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "draft_client_unusable",
                "the client registered for this draft cannot be saved; register it again",
            ),
            ServerAdminError::NotJwtSigner => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "not_jwt_signer",
                "only a jwt_signer server has signing keys",
            ),
            ServerAdminError::SigningKeyUnusable(reason) => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "signing_key_unusable",
                "the credential cannot be a signing key of this server",
            )
            .with_details(json!({"reason": reason})),
            ServerAdminError::NextKeyExists => AdminError::new(
                StatusCode::CONFLICT,
                "next_key_exists",
                "the server already has a next signing key; promote it first",
            ),
            ServerAdminError::NoNextKey => AdminError::new(
                StatusCode::CONFLICT,
                "no_next_key",
                "the server has no next signing key to promote",
            ),
            ServerAdminError::SigningKeyTaken => AdminError::new(
                StatusCode::CONFLICT,
                "signing_key_taken",
                "the credential is or was a signing key already",
            ),
            ServerAdminError::ProbeFailed(class) => AdminError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_check_failed",
                "the upstream server could not be read",
            )
            .with_details(json!({"error_class": class})),
            ServerAdminError::Unavailable => AdminError::unavailable(),
        }
    }
}

/// The definition of an MCP server as written. `auth` is the `kind`-tagged authentication document
/// of the domain (`none`, `static`, `aws_sigv4`, `oauth2_*`, `byok`, ...), validated on write; a
/// secret-named key anywhere in it is refused.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpServerBody)]
pub(super) struct ServerBody {
    #[serde(default)]
    owner_org: Option<String>,
    name: String,
    #[serde(default)]
    alias: Option<String>,
    #[serde(default)]
    short_prefix: Option<String>,
    transport: String,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    protocol_version: Option<String>,
    #[serde(default)]
    stdio_spec_id: Option<String>,
    #[serde(default)]
    openapi_spec_id: Option<String>,
    #[schema(value_type = Object)]
    auth: Value,
    #[serde(default)]
    static_headers: BTreeMap<String, String>,
    #[serde(default)]
    forward_headers: Vec<String>,
    #[serde(default)]
    visibility: Option<String>,
    #[serde(default)]
    network_exposure: Option<String>,
    /// The credential the auth uses, by reference only: a credential of the server's owner whose
    /// kind the auth variant takes, which the caller may use. A create or submission sets it, an
    /// update keeps it when absent and removes it with `null`; an import or a draft refuses it.
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<String>>,
    /// The `integration_secret` credential whose key/value map holds the values of the global
    /// variables, by reference only and under the same rules as `credential_id`. A read shows the
    /// names of the global variables, never their values.
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    variables_credential_id: Option<Option<String>>,
    /// The client of a `client_credentials` server that authenticates with `private_key_jwt` or
    /// `none`: the server takes its client id from it, and a `private_key_jwt` client names the
    /// `oauth_private_key` credential holding its key. An update that leaves it out keeps the
    /// client there is; one that carries it replaces that client.
    #[serde(default)]
    oauth_client: Option<LinkedClientBody>,
    /// Written by an update only; a create, submission or import that carries it is refused.
    #[serde(default)]
    settings: Option<SettingsBody>,
    /// The server's default per-call price as a decimal string, so no precision is lost (Python
    /// `mcp_server_cost_info.default_cost_per_query`): its `*` price row, the price of every tool
    /// without its own row. A create, submission, import or draft save must state it (`"0"` for a
    /// free server, user ruling 2026-12-06, ruling 108); an update that leaves it out keeps the
    /// price there is.
    #[serde(default)]
    default_cost_per_query: Option<String>,
}

/// The default price a write states, if any; a value that is not a decimal number is refused
/// naming the field.
fn stated_price(body: &mut ServerBody) -> Result<Option<Money>, AdminError> {
    body.default_cost_per_query
        .take()
        .map(|raw| {
            raw.trim()
                .parse::<Decimal>()
                .map(Money::new)
                .map_err(|_| price_refused())
        })
        .transpose()
}

/// The default price of a write that must state one (ruling 108): a body without it is refused
/// naming the field.
pub(super) fn required_price(body: &mut ServerBody) -> Result<Money, AdminError> {
    stated_price(body)?.ok_or_else(price_refused)
}

fn price_refused() -> AdminError {
    ServerAdminError::InvalidSettings(DEFAULT_PRICE_FIELD).into()
}

/// The linked client a server body names.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpLinkedClientBody)]
pub(super) struct LinkedClientBody {
    client_id: String,
    #[serde(default)]
    credential_id: Option<String>,
}

fn linked_client(body: LinkedClientBody) -> Result<LinkedClientWrite, AdminError> {
    if body.client_id.trim().is_empty() {
        return Err(AdminError::bad_request(
            "`oauth_client.client_id` must not be empty",
        ));
    }
    Ok(LinkedClientWrite {
        client_id: body.client_id,
        credential: body
            .credential_id
            .as_deref()
            .map(|raw| parsed::<CredentialId>(raw, "oauth_client.credential_id"))
            .transpose()?,
    })
}

/// Reads a field whose `null` means "remove" apart from an absent field, which means "keep".
fn present<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

/// The settings of a server an update changes; an absent field keeps its value and a `null` limit
/// removes it.
#[derive(Deserialize, utoipa::ToSchema, Default)]
#[serde(deny_unknown_fields)]
pub(super) struct SettingsBody {
    #[serde(default)]
    allow_sampling: Option<bool>,
    #[serde(default)]
    allow_elicitation: Option<bool>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    sampling_default_model_group: Option<Option<String>>,
    #[serde(default)]
    retry_read_only: Option<bool>,
    #[serde(default)]
    timeout_ms: Option<u64>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<u64>)]
    rpm: Option<Option<u64>>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<u32>)]
    max_concurrent_requests: Option<Option<u32>>,
}

fn settings_patch(body: SettingsBody) -> Result<ServerSettingsPatch, AdminError> {
    Ok(ServerSettingsPatch {
        allow_sampling: body.allow_sampling,
        allow_elicitation: body.allow_elicitation,
        sampling_default_model_group: body
            .sampling_default_model_group
            .map(|group| {
                group
                    .as_deref()
                    .map(|raw| parsed::<ModelGroupId>(raw, "sampling_default_model_group"))
                    .transpose()
            })
            .transpose()?,
        retry_read_only: body.retry_read_only,
        timeout: body.timeout_ms.map(Duration::from_millis),
        rpm: body.rpm,
        max_concurrent_requests: body.max_concurrent_requests,
        default_price: None,
    })
}

pub(super) fn definition(body: ServerBody) -> Result<McpServerDef, AdminError> {
    if body.settings.is_some() {
        return Err(AdminError::bad_request(
            "`settings` can only be written by an update",
        ));
    }
    if body.credential_id.is_some()
        || body.variables_credential_id.is_some()
        || body.oauth_client.is_some()
    {
        return Err(AdminError::bad_request(
            "credential references and the client can only be written by a create, a submission \
             or an update",
        ));
    }
    let protocol = match body.protocol_version.as_deref() {
        None | Some("auto") => ProtocolPin::Auto,
        Some(raw) => ProtocolPin::Fixed(parsed::<ProtocolVersion>(raw, "protocol_version")?),
    };
    Ok(McpServerDef {
        owner_org: body
            .owner_org
            .as_deref()
            .map(|raw| parsed::<OrgId>(raw, "owner_org"))
            .transpose()?,
        name: body.name,
        alias: body.alias,
        short_prefix: body.short_prefix,
        transport: parsed::<UpstreamTransport>(&body.transport, "transport")?,
        url: body
            .url
            .as_deref()
            .map(|raw| Url::parse(raw).map_err(|_| AdminError::bad_request("`url` is not valid")))
            .transpose()?,
        protocol,
        stdio_spec: body
            .stdio_spec_id
            .as_deref()
            .map(|raw| parsed::<McpStdioSpecId>(raw, "stdio_spec_id"))
            .transpose()?,
        openapi_spec: body
            .openapi_spec_id
            .as_deref()
            .map(|raw| parsed::<McpOpenapiSpecId>(raw, "openapi_spec_id"))
            .transpose()?,
        auth: UpstreamAuth::from_json(&body.auth).map_err(|reason| {
            AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_server",
                "the server definition is not valid",
            )
            .with_details(json!({"reason": reason.to_string()}))
        })?,
        static_headers: body.static_headers,
        forward_headers: body.forward_headers,
        visibility: match body.visibility.as_deref() {
            None => Visibility::Granted,
            Some(raw) => parsed::<Visibility>(raw, "visibility")?,
        },
        network_exposure: match body.network_exposure.as_deref() {
            None => NetworkExposure::Public,
            Some(raw) => parsed::<NetworkExposure>(raw, "network_exposure")?,
        },
        approval_status: ApprovalStatus::Active,
    })
}

/// The credentials a create or submission references; `null` is the same as absent.
fn credential_refs(body: &mut ServerBody) -> Result<ServerCredentialRefs, AdminError> {
    let reference = |raw: Option<Option<String>>, field: &'static str| {
        raw.flatten()
            .map(|raw| parsed::<CredentialId>(&raw, field))
            .transpose()
    };
    Ok(ServerCredentialRefs {
        credential: reference(body.credential_id.take(), "credential_id")?,
        variables: reference(
            body.variables_credential_id.take(),
            "variables_credential_id",
        )?,
        client: match body.oauth_client.take() {
            Some(client) => LinkedClientChange::Replace(linked_client(client)?),
            None => LinkedClientChange::Keep,
        },
    })
}

/// What an update does with a credential reference: absent keeps it, `null` removes it.
fn credential_edit(
    raw: Option<Option<String>>,
    field: &'static str,
) -> Result<CredentialEdit, AdminError> {
    Ok(match raw {
        None => CredentialEdit::Keep,
        Some(None) => CredentialEdit::Clear,
        Some(Some(raw)) => CredentialEdit::Set(parsed::<CredentialId>(&raw, field)?),
    })
}

pub(super) fn idempotent(
    key: IdempotencyKey,
    request_sha256: [u8; 32],
) -> Option<IdempotencyRequest> {
    key.0.map(|key| IdempotencyRequest {
        key,
        request_sha256,
    })
}

/// The digest an idempotency record keeps of a write: the request with the values of its static
/// headers reduced to their names.
pub(super) fn request_digest(request: &Value) -> [u8; 32] {
    let mut canonical = request.clone();
    super::mcp_server_ops::reduce_header_values(&mut canonical);
    Sha256::digest(canonical.to_string().as_bytes()).into()
}

/// A server definition read from a stored body (a draft).
pub(super) fn definition_from_value(value: &Value) -> Result<McpServerDef, AdminError> {
    let body: ServerBody = serde_json::from_value(value.clone())
        .map_err(|_| AdminError::bad_request("the body is not a valid server"))?;
    definition(body)
}

/// The definition of a draft's stored body, for the OAuth relay that reads the draft back at the
/// upstream's callback.
pub fn draft_definition(body: &Value) -> Option<McpServerDef> {
    definition_from_value(body).ok()
}

/// A server as listed and shown: the names of its static headers, never their values.
/// `public_listing` is there only in the reply of the listing flag's update.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpServerView {
    pub id: String,
    pub owner_org: Option<String>,
    pub name: String,
    pub alias: Option<String>,
    pub short_prefix: Option<String>,
    pub transport: String,
    pub url: Option<String>,
    pub protocol_version: String,
    pub stdio_spec_id: Option<String>,
    pub openapi_spec_id: Option<String>,
    #[schema(value_type = Object)]
    pub auth: Value,
    pub static_header_names: Vec<String>,
    pub forward_headers: Vec<String>,
    pub visibility: String,
    pub network_exposure: String,
    /// The id of the credential the auth uses; never its contents.
    pub credential_id: Option<String>,
    /// The id of the credential that holds the global variables' values; never its contents.
    pub variables_credential_id: Option<String>,
    /// The names of the global variables; their values are never shown.
    pub global_variable_names: Vec<String>,
    /// The id of the upstream OAuth client linked to the server; never its secret or key.
    pub linked_client_id: Option<String>,
    pub approval_status: String,
    pub version: u64,
    pub allow_sampling: bool,
    pub allow_elicitation: bool,
    pub sampling_default_model_group: Option<String>,
    pub retry_read_only: bool,
    pub timeout_ms: u64,
    pub rpm: Option<u64>,
    pub max_concurrent_requests: Option<u32>,
    /// The server's default per-call price as a decimal string (its `*` price row); `null` when
    /// the server states none.
    pub default_cost_per_query: Option<String>,
    /// True for a server stored before every server had to state a default price (user ruling
    /// 2026-12-06, ruling 108): a call of a tool without its own price row is refused with
    /// `price_missing` until an update or a `*` tool price states one.
    pub price_unstated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub public_listing: Option<bool>,
}

/// The reply of a submission: the pending row's id and its status; the submitter may not be able to
/// read the row back.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpServerSubmitted {
    pub id: String,
    pub approval_status: String,
}

pub(super) fn row_view(row: &McpServerRow) -> Result<McpServerView, AdminError> {
    let def = &row.def;
    let protocol = match def.protocol {
        ProtocolPin::Auto => "auto",
        ProtocolPin::Fixed(version) => version.name(),
    };
    Ok(McpServerView {
        id: row.id.to_string(),
        owner_org: def.owner_org.map(|org| org.to_string()),
        name: def.name.clone(),
        alias: def.alias.clone(),
        short_prefix: def.short_prefix.clone(),
        transport: def.transport.name().to_owned(),
        url: def.url.as_ref().map(|url| url.as_str().to_owned()),
        protocol_version: protocol.to_owned(),
        stdio_spec_id: def.stdio_spec.map(|id| id.to_string()),
        openapi_spec_id: def.openapi_spec.map(|id| id.to_string()),
        auth: serde_json::to_value(&def.auth).map_err(|e| AdminError::internal(&e))?,
        static_header_names: def.static_headers.keys().cloned().collect(),
        forward_headers: def.forward_headers.clone(),
        visibility: def.visibility.name().to_owned(),
        network_exposure: def.network_exposure.name().to_owned(),
        credential_id: row.credential_id.map(|id| id.to_string()),
        variables_credential_id: row.variables_credential_id.map(|id| id.to_string()),
        global_variable_names: row
            .variables
            .iter()
            .filter(|variable| variable.scope == VarScope::Global)
            .map(|variable| variable.name.clone())
            .collect(),
        linked_client_id: row
            .oauth_client
            .as_ref()
            .map(|client| client.client_id.clone()),
        approval_status: def.approval_status.name().to_owned(),
        version: row.version,
        allow_sampling: row.features.allow_sampling,
        allow_elicitation: row.features.allow_elicitation,
        sampling_default_model_group: row
            .features
            .sampling_default_model_group
            .map(|group| group.to_string()),
        retry_read_only: row.features.retry_read_only,
        timeout_ms: u64::try_from(row.timeout.as_millis()).unwrap_or(u64::MAX),
        rpm: row.rpm,
        max_concurrent_requests: row.max_concurrent_requests,
        default_cost_per_query: row.default_price.map(|price| price.amount().to_string()),
        price_unstated: row.default_price.is_none(),
        public_listing: None,
    })
}

pub(super) fn row_json(row: &McpServerRow) -> Result<Value, AdminError> {
    Ok(shape(&row_view(row)?))
}

async fn list<Au: AdminAuthority, S: ServerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let owner: Option<OrgId> = query_param(&query, "org_id")?;
    let rows = st.service.list(&caller.actor, owner).await?;
    let rendered = rows
        .iter()
        .map(|row| row_json(row).map(|body| (row.id.to_string(), body)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(page.reply(rendered, |(id, _)| id.clone(), |(_, body)| body.clone()))
}

async fn read<Au: AdminAuthority, S: ServerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    Ok(ok(&row_json(&st.service.get(&caller.actor, id).await?)?))
}

async fn create_server<Au: AdminAuthority, S: ServerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idempotency: IdempotencyKey,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let digest = request_digest(&raw);
    let mut body: ServerBody = serde_json::from_value(raw)
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let credentials = credential_refs(&mut body)?;
    let default_price = required_price(&mut body)?;
    let id = st
        .service
        .create(
            &caller.actor,
            definition(body)?,
            default_price,
            credentials,
            idempotent(idempotency, digest),
        )
        .await?;
    let row = st.service.get(&caller.actor, id).await?;
    Ok(created(&row_json(&row)?))
}

async fn submit<Au: AdminAuthority, S: ServerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idempotency: IdempotencyKey,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let digest = request_digest(&raw);
    let mut body: ServerBody = serde_json::from_value(raw)
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let credentials = credential_refs(&mut body)?;
    let default_price = required_price(&mut body)?;
    let id = st
        .service
        .submit(
            &caller.actor,
            definition(body)?,
            default_price,
            credentials,
            idempotent(idempotency, digest),
        )
        .await?;
    // The submitter may not be able to read the pending row back; the reply is the id alone.
    Ok(created(&shape(&McpServerSubmitted {
        id: id.to_string(),
        approval_status: "pending_review".to_owned(),
    })))
}

async fn update<Au: AdminAuthority, S: ServerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    request: Request,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    let version = if_match.require()?;
    let (parts, body) = request.into_parts();
    let mut body: ServerBody = json_body(&parts.headers, body).await?;
    let mut patch = body
        .settings
        .take()
        .map(settings_patch)
        .transpose()?
        .unwrap_or_default();
    let credentials = ServerCredentialEdits {
        credential: credential_edit(body.credential_id.take(), "credential_id")?,
        variables: credential_edit(
            body.variables_credential_id.take(),
            "variables_credential_id",
        )?,
        client: body.oauth_client.take().map(linked_client).transpose()?,
    };
    patch.default_price = stated_price(&mut body)?;
    let row = st
        .service
        .update(
            &caller.actor,
            id,
            definition(body)?,
            credentials,
            patch,
            version,
        )
        .await?;
    Ok(ok(&row_json(&row)?))
}

async fn remove<Au: AdminAuthority, S: ServerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}

/// The reviewer's note on an approval or a rejection.
#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields, default)]
#[schema(as = McpDecisionBody)]
pub(super) struct Decision {
    notes: Option<String>,
}

async fn decide<Au: AdminAuthority, S: ServerFlows>(
    st: &Group<Au, S>,
    caller: &AdminCaller,
    id: &str,
    request: Request,
    approve: bool,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(id)?;
    let (parts, body) = request.into_parts();
    let decision: Decision = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .review(&caller.actor, id, approve, decision.notes)
        .await?;
    Ok(ok(&row_json(&row)?))
}

async fn approve<Au: AdminAuthority, S: ServerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, AdminError> {
    decide(&st, &caller, &id, request, true).await
}

async fn reject<Au: AdminAuthority, S: ServerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, AdminError> {
    decide(&st, &caller, &id, request, false).await
}

/// `/admin/v1/mcp-servers/{id}/signing-keys` (design §8.10.9 E-JWT-4): the two-phase `kid`
/// rotation of a `jwt_signer` server. Adding a next key publishes it without letting it sign;
/// promoting it makes it the signing key and retires the old one for the overlap window.
pub fn signing_keys_router<Au, S>(
    auth: Au,
    service: Arc<S>,
    edge: crate::session::PublicEdge,
) -> Router
where
    Au: AdminAuthority,
    S: SigningKeyFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-servers/{id}/signing-keys",
            get(list_signing_keys::<Au, S>).post(add_signing_key::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-servers/{id}/signing-keys/promote",
            post(promote_signing_key::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// The next signing key to add: an `oauth_private_key` credential of the server's owner holding
/// an RSA key of at least 2048 bits and a `key_id` the server does not use.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpSigningKeyBody)]
pub(super) struct SigningKeyBody {
    credential_id: String,
}

/// A signing key of a server: its role, credential and `kid`, never key material.
/// `publish_until` is when a retired key leaves the JWK Set.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpSigningKeyView {
    pub state: String,
    pub credential_id: String,
    pub kid: Option<String>,
    pub retired_at: Option<String>,
    pub publish_until: Option<String>,
}

/// The signing keys of a server: the current key first, then the next key, then the retired keys
/// newest first.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpSigningKeyList {
    pub keys: Vec<McpSigningKeyView>,
}

fn signing_key_list(keys: &[SigningKeyView]) -> Value {
    shape(&McpSigningKeyList {
        keys: keys
            .iter()
            .map(|key| McpSigningKeyView {
                state: key.role.name().to_owned(),
                credential_id: key.credential.to_string(),
                kid: key.kid.clone(),
                retired_at: key.retired_at.map(|at| at.to_string()),
                publish_until: key.publish_until.map(|at| at.to_string()),
            })
            .collect(),
    })
}

async fn list_signing_keys<Au: AdminAuthority, S: SigningKeyFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    let keys = st.service.signing_keys(&caller.actor, id).await?;
    Ok(ok(&signing_key_list(&keys)))
}

async fn add_signing_key<Au: AdminAuthority, S: SigningKeyFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    let (parts, body) = request.into_parts();
    let body: SigningKeyBody = json_body(&parts.headers, body).await?;
    let credential: CredentialId = parsed(&body.credential_id, "credential_id")?;
    let keys = st
        .service
        .add_next_key(&caller.actor, id, credential)
        .await?;
    Ok(created(&signing_key_list(&keys)))
}

async fn promote_signing_key<Au: AdminAuthority, S: SigningKeyFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    let keys = st.service.promote_next_key(&caller.actor, id).await?;
    Ok(ok(&signing_key_list(&keys)))
}
