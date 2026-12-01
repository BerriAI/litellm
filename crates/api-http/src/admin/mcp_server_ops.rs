//! Server operations beyond CRUD (design §8.10.15; plan P7 Task 30): import, the connection
//! tests, health, pin, the public listing flag, drafts, and the OpenAPI specs. The use cases decide
//! who may do what; this module reads bodies and shows results. A reply never carries the text of
//! an upstream error, only a class, and never a header value.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use litellm_app::mcp::draft_oauth::{
    ClientRequest, DraftAuthorize, DraftOAuthError, DraftOAuthFlows, RelayFault,
};
use litellm_app::mcp::openapi_specs::{
    OpenApiSpecError, OpenApiSpecFlows, SpecSource, StoredOpenApiSpec,
};
use litellm_app::mcp::server_ops::{
    DRAFT_TTL, HealthView, ImportItem, ImportItemError, ImportReport, ProbeInput, ProbeOutcome,
    ServerOpsFlows,
};
use litellm_domain::ids::{McpOpenapiSpecId, McpServerId, OrgId};
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::server::McpServerDef;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, json_body};
use super::mcp_servers::{
    ServerBody, definition, definition_from_value, idempotent, request_digest, row_json,
};
use super::{created, no_content, ok, parsed, path_id, query_param};

/// The routes of the server operations: import, tests, health, pin, listing flag and drafts.
pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ServerOpsFlows,
{
    Router::new()
        .route("/admin/v1/mcp-servers:import", post(import::<Au, S>))
        .route(
            "/admin/v1/mcp-servers:test-connection",
            post(test_connection::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-servers:test-list-tools",
            post(test_list_tools::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-servers/{id}",
            axum::routing::patch(patch_server::<Au, S>),
        )
        .route("/admin/v1/mcp-servers/{id}/health", get(health::<Au, S>))
        .route(
            "/admin/v1/mcp-servers/{id}/pin",
            post(pin::<Au, S>).delete(unpin::<Au, S>),
        )
        .route("/admin/v1/mcp-servers/{id}/tools", get(tools::<Au, S>))
        .route("/admin/v1/mcp-server-drafts", post(create_draft::<Au, S>))
        .route(
            "/admin/v1/mcp-server-drafts/{id}",
            get(read_draft::<Au, S>).delete(discard_draft::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-server-drafts/{id}/save",
            post(save_draft::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// `/mcp-rest/test/connection` and `/mcp-rest/test/tools/list` (A.2): the data-plane faces of the
/// two tests, with the authentication and the capability check of the management routes.
pub fn rest_test_router<Au, S>(
    auth: Au,
    service: Arc<S>,
    edge: crate::session::PublicEdge,
) -> Router
where
    Au: AdminAuthority,
    S: ServerOpsFlows,
{
    Router::new()
        .route("/mcp-rest/test/connection", post(test_connection::<Au, S>))
        .route("/mcp-rest/test/tools/list", post(test_list_tools::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// The routes of `/admin/v1/mcp-openapi-specs`.
pub fn specs_router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: OpenApiSpecFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-openapi-specs",
            get(list_specs::<Au, S>).post(create_spec::<Au, S>),
        )
        .route("/admin/v1/mcp-openapi-specs/{id}", get(read_spec::<Au, S>))
        .route(
            "/admin/v1/mcp-openapi-specs/{id}/refresh",
            post(refresh_spec::<Au, S>),
        )
        .route(
            "/admin/v1/mcp-openapi-specs/{id}/tools",
            get(preview_spec::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<OpenApiSpecError> for AdminError {
    fn from(error: OpenApiSpecError) -> AdminError {
        match error {
            OpenApiSpecError::Forbidden => AdminError::forbidden(),
            OpenApiSpecError::NotFound => AdminError::not_found(),
            OpenApiSpecError::Invalid(reason) => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_openapi_spec",
                "the document is not a usable OpenAPI 3 spec",
            )
            .with_details(json!({"reason": reason})),
            OpenApiSpecError::NameTaken => AdminError::new(
                StatusCode::CONFLICT,
                "name_taken",
                "a spec with this name already exists",
            ),
            OpenApiSpecError::VersionConflict => AdminError::version_conflict(),
            OpenApiSpecError::FetchRefused => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "destination_refused",
                "the address may not be fetched",
            ),
            OpenApiSpecError::TooLarge => AdminError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "too_large",
                "the document is larger than allowed",
            ),
            OpenApiSpecError::FetchFailed => AdminError::new(
                StatusCode::BAD_GATEWAY,
                "fetch_failed",
                "the document could not be fetched",
            ),
            OpenApiSpecError::NoSource => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "no_source",
                "the spec has no address to refresh from",
            ),
            OpenApiSpecError::Unavailable => AdminError::unavailable(),
        }
    }
}

fn tool_json(tool: &ToolDef) -> Value {
    json!({
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    })
}

fn import_error_json(error: &ImportItemError) -> Value {
    match error {
        ImportItemError::Forbidden => json!({"code": "forbidden"}),
        ImportItemError::Invalid(reason) => {
            json!({"code": "invalid_server", "reason": reason.to_string()})
        }
        ImportItemError::NameTaken => json!({"code": "name_taken"}),
        ImportItemError::PrefixTaken => json!({"code": "short_prefix_taken"}),
        ImportItemError::NotApplied => json!({"code": "not_applied"}),
        ImportItemError::Unavailable => json!({"code": "unavailable"}),
    }
}

fn report_json(report: &ImportReport) -> Value {
    let results: Vec<Value> = report
        .items
        .iter()
        .enumerate()
        .map(|(index, item)| match item {
            ImportItem::Created(id) => {
                json!({"index": index, "status": "created", "id": id.to_string()})
            }
            ImportItem::Failed(error) => {
                json!({"index": index, "status": "failed", "error": import_error_json(error)})
            }
        })
        .collect();
    json!({"committed": report.committed, "results": results})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportBody {
    servers: Vec<ServerBody>,
}

async fn import<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let body: ImportBody = json_body(&parts.headers, body).await?;
    if body.servers.is_empty() {
        return Err(AdminError::bad_request("`servers` must not be empty"));
    }
    let defs = body
        .servers
        .into_iter()
        .map(definition)
        .collect::<Result<Vec<_>, _>>()?;
    let report = st.service.import(&caller.actor, defs).await?;
    let reply = report_json(&report);
    Ok(if report.committed {
        created(&reply)
    } else {
        crate::session::json_reply(StatusCode::UNPROCESSABLE_ENTITY, &reply)
    })
}

/// What a test is about: a definition in the body, a draft, or a saved server.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeBody {
    server: Option<ServerBody>,
    draft_id: Option<String>,
    server_id: Option<String>,
}

async fn run_probe<Au: AdminAuthority, S: ServerOpsFlows>(
    st: &Group<Au, S>,
    caller: &AdminCaller,
    request: Request,
) -> Result<ProbeOutcome, AdminError> {
    let (parts, body) = request.into_parts();
    let body: ProbeBody = json_body(&parts.headers, body).await?;
    match (body.server, body.draft_id, body.server_id) {
        (Some(server), None, None) => {
            let def = definition(server)?;
            Ok(st
                .service
                .probe(&caller.actor, ProbeInput::Unsaved(&def))
                .await?)
        }
        (None, Some(draft), None) => {
            let contents = st.service.open_draft(&caller.actor, &draft).await?;
            let def = definition_from_value(&contents.body)?;
            Ok(st
                .service
                .probe(&caller.actor, ProbeInput::Unsaved(&def))
                .await?)
        }
        (None, None, Some(id)) => {
            let id: McpServerId = parsed(&id, "server_id")?;
            Ok(st
                .service
                .probe(&caller.actor, ProbeInput::Saved(id))
                .await?)
        }
        _ => Err(AdminError::bad_request(
            "exactly one of `server`, `draft_id` and `server_id` is required",
        )),
    }
}

async fn test_connection<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    Ok(ok(&match run_probe(&st, &caller, request).await? {
        ProbeOutcome::Listed(tools) => json!({"ok": true, "tool_count": tools.len()}),
        ProbeOutcome::Failed(failure) => json!({"ok": false, "error_class": failure.name()}),
    }))
}

async fn test_list_tools<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    Ok(ok(&match run_probe(&st, &caller, request).await? {
        ProbeOutcome::Listed(tools) => {
            json!({"ok": true, "tools": tools.iter().map(tool_json).collect::<Vec<_>>()})
        }
        ProbeOutcome::Failed(failure) => json!({"ok": false, "error_class": failure.name()}),
    }))
}

fn health_json(view: &HealthView) -> Value {
    json!({
        "status": view.status.name(),
        "error_class": view.error_class.map(|class| class.name()),
        "checked_at": view.checked_at.map(|at| at.to_string()),
    })
}

async fn health<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    let refresh = query_param::<bool>(&query, "refresh")?.unwrap_or(false);
    Ok(ok(&health_json(
        &st.service.health(&caller.actor, id, refresh).await?,
    )))
}

async fn pin<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    let tools = st.service.pin(&caller.actor, id).await?;
    Ok(ok(&json!({
        "pinned": true,
        "tools": tools.iter().map(tool_json).collect::<Vec<_>>(),
    })))
}

async fn unpin<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    st.service.unpin(&caller.actor, id).await?;
    Ok(no_content())
}

/// What the upstream of a saved server offers now, under the administrator's credential for it.
async fn tools<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    Ok(ok(&match st
        .service
        .probe(&caller.actor, ProbeInput::Saved(id))
        .await?
    {
        ProbeOutcome::Listed(tools) => {
            json!({"ok": true, "tools": tools.iter().map(tool_json).collect::<Vec<_>>()})
        }
        ProbeOutcome::Failed(failure) => json!({"ok": false, "error_class": failure.name()}),
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListingBody {
    public_listing: bool,
}

async fn patch_server<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    request: Request,
) -> Result<Response, AdminError> {
    let id: McpServerId = path_id(&id)?;
    let version = if_match.require()?;
    let (parts, body) = request.into_parts();
    let body: ListingBody = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .set_public_listing(&caller.actor, id, body.public_listing, version)
        .await?;
    let mut reply = row_json(&row)?;
    if let Some(map) = reply.as_object_mut() {
        map.insert("public_listing".to_owned(), json!(body.public_listing));
    }
    Ok(ok(&reply))
}

async fn create_draft<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let parsed_body: ServerBody = serde_json::from_value(raw.clone())
        .map_err(|_| AdminError::bad_request("the body is not a valid server"))?;
    let def = definition(parsed_body)?;
    let id = st.service.create_draft(&caller.actor, &def, raw).await?;
    Ok(created(
        &json!({"id": id, "expires_in_secs": DRAFT_TTL.as_secs()}),
    ))
}

/// Replaces the `static_headers` object of a body with the list of its names.
pub(super) fn reduce_header_values(body: &mut Value) {
    let Some(map) = body.as_object_mut() else {
        return;
    };
    let names: Option<Vec<Value>> = match map.get("static_headers") {
        Some(Value::Object(headers)) => Some(headers.keys().cloned().map(Value::String).collect()),
        _ => None,
    };
    if let Some(names) = names {
        map.insert("static_headers".to_owned(), Value::Array(names));
    }
}

/// The body of a draft with its header values reduced to names.
fn redacted(body: &Value) -> Value {
    let mut shown = body.clone();
    reduce_header_values(&mut shown);
    shown
}

async fn read_draft<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let draft = st.service.open_draft(&caller.actor, &id).await?;
    Ok(ok(&json!({
        "id": draft.id,
        "server": redacted(&draft.body),
        "oauth_client": draft.oauth_client.as_ref().map(|client| json!({
            "issuer": client.issuer,
            "client_id": client.client_id,
            "redirect_uris": client.redirect_uris,
        })),
        "has_oauth_token": draft.has_oauth_token,
    })))
}

async fn discard_draft<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service.discard_draft(&caller.actor, &id).await?;
    Ok(no_content())
}

async fn save_draft<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    idempotency: IdempotencyKey,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let digest = request_digest(&raw);
    let body: ServerBody = serde_json::from_value(raw)
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let server = st
        .service
        .save_draft(
            &caller.actor,
            &id,
            definition(body)?,
            idempotent(idempotency, digest),
        )
        .await?;
    Ok(created(&json!({"id": server.to_string()})))
}

fn spec_json(spec: &StoredOpenApiSpec) -> Value {
    json!({
        "id": spec.id.to_string(),
        "owner_org": spec.owner_org.map(|org| org.to_string()),
        "name": spec.name,
        "source_url": spec.source_url,
        "content_sha256": spec.content_sha256.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "fetched_at": spec.fetched_at.map(|at| at.to_string()),
        "version": spec.version,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpecBody {
    #[serde(default)]
    owner_org: Option<String>,
    name: String,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    content: Option<String>,
}

async fn create_spec<Au: AdminAuthority, S: OpenApiSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let body: SpecBody = json_body(&parts.headers, body).await?;
    let owner = body
        .owner_org
        .as_deref()
        .map(|raw| parsed::<OrgId>(raw, "owner_org"))
        .transpose()?;
    let source = match (body.url, body.content) {
        (Some(raw), None) => SpecSource::Url(
            Url::parse(&raw).map_err(|_| AdminError::bad_request("`url` is not valid"))?,
        ),
        (None, Some(text)) => SpecSource::Inline(text),
        _ => {
            return Err(AdminError::bad_request(
                "exactly one of `url` and `content` is required",
            ));
        }
    };
    let spec = st
        .service
        .create(&caller.actor, owner, body.name, source)
        .await?;
    Ok(created(&spec_json(&spec)))
}

async fn list_specs<Au: AdminAuthority, S: OpenApiSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let owner: Option<OrgId> = query_param(&query, "org_id")?;
    let specs = st.service.list(&caller.actor, owner).await?;
    Ok(ok(
        &json!({"items": specs.iter().map(spec_json).collect::<Vec<_>>()}),
    ))
}

async fn read_spec<Au: AdminAuthority, S: OpenApiSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpOpenapiSpecId = path_id(&id)?;
    Ok(ok(&spec_json(&st.service.get(&caller.actor, id).await?)))
}

async fn refresh_spec<Au: AdminAuthority, S: OpenApiSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
) -> Result<Response, AdminError> {
    let id: McpOpenapiSpecId = path_id(&id)?;
    let version = if_match.require()?;
    Ok(ok(&spec_json(
        &st.service.refresh(&caller.actor, id, version).await?,
    )))
}

async fn preview_spec<Au: AdminAuthority, S: OpenApiSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpOpenapiSpecId = path_id(&id)?;
    let tools = st.service.preview(&caller.actor, id).await?;
    Ok(ok(
        &json!({"tools": tools.iter().map(tool_json).collect::<Vec<_>>()}),
    ))
}

/// What the draft OAuth routes work with: the server operations that open a draft for its
/// creator, and the relay that talks to the draft's authorization server.
pub struct DraftRoutes<S, O> {
    pub ops: Arc<S>,
    pub oauth: Arc<O>,
}

/// `/admin/v1/mcp-server-drafts/{id}/oauth/{register,authorize}` (design §8.10.15): the OAuth
/// relay of a draft, for its creator only. The upstream's callback comes back through the
/// gateway's `/callback`.
pub fn draft_oauth_router<Au, S, O>(
    auth: Au,
    ops: Arc<S>,
    oauth: Arc<O>,
    edge: crate::session::PublicEdge,
) -> Router
where
    Au: AdminAuthority,
    S: ServerOpsFlows,
    O: DraftOAuthFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-server-drafts/{id}/oauth/register",
            post(register_draft_client::<Au, S, O>),
        )
        .route(
            "/admin/v1/mcp-server-drafts/{id}/oauth/authorize",
            post(authorize_draft::<Au, S, O>),
        )
        .with_state(Group {
            auth,
            service: Arc::new(DraftRoutes { ops, oauth }),
            edge,
        })
}

impl From<DraftOAuthError> for AdminError {
    fn from(error: DraftOAuthError) -> AdminError {
        match error {
            DraftOAuthError::NotFound => AdminError::not_found(),
            DraftOAuthError::Forbidden => AdminError::forbidden(),
            DraftOAuthError::Invalid(reason) => AdminError::bad_request(reason),
            DraftOAuthError::NoClient => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "no_oauth_client",
                "the draft has no client: register one, supply a `client_id`, or use an \
                 authorization server that registers clients",
            ),
            DraftOAuthError::Busy => AdminError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "busy",
                "another request is registering the client",
            )
            .with_retry_after(1),
            DraftOAuthError::Unavailable => AdminError::unavailable(),
            DraftOAuthError::Upstream(fault) => upstream_error(fault),
        }
    }
}

/// An upstream refusal as a reply: a class, and for an RFC 7591 refusal its error code, never the
/// upstream's own text.
fn upstream_error(fault: RelayFault) -> AdminError {
    let refused = |status: StatusCode, code: &'static str, message: &str| {
        AdminError::new(status, code, message)
    };
    match fault {
        RelayFault::Rejected { code, .. } => refused(
            StatusCode::BAD_REQUEST,
            "upstream_registration_rejected",
            "the authorization server rejected the registration",
        )
        .with_details(json!({"oauth_error": code})),
        RelayFault::Refused(_) => refused(
            StatusCode::FORBIDDEN,
            "upstream_registration_refused",
            "the authorization server does not register this client",
        ),
        RelayFault::UpstreamFault(_) => refused(
            StatusCode::BAD_GATEWAY,
            "upstream_oauth_failed",
            "the authorization server failed",
        ),
        RelayFault::Unsupported(missing) => refused(
            StatusCode::UNPROCESSABLE_ENTITY,
            "oauth_unsupported",
            "the authorization server does not support this flow",
        )
        .with_details(json!({"missing": missing})),
        RelayFault::NoRegistration => refused(
            StatusCode::UNPROCESSABLE_ENTITY,
            "oauth_unsupported",
            "the authorization server does not support this flow",
        )
        .with_details(json!({"missing": "registration endpoint"})),
        RelayFault::Unavailable => AdminError::unavailable(),
        RelayFault::Blocked => refused(
            StatusCode::UNPROCESSABLE_ENTITY,
            "destination_refused",
            "the destination is refused by the outbound policy",
        ),
        RelayFault::NotOAuth => refused(
            StatusCode::UNPROCESSABLE_ENTITY,
            "not_oauth_server",
            "the server does not authorize with an authorization code",
        ),
    }
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct RegisterClientBody {
    #[serde(default)]
    client_name: Option<String>,
    #[serde(default)]
    token_endpoint_auth_method: Option<String>,
    #[serde(default)]
    application_type: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthorizeDraftBody {
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default)]
    scopes: Vec<String>,
    return_to: String,
}

/// The definition of a draft its creator opened.
async fn open_definition<S: ServerOpsFlows>(
    ops: &S,
    caller: &AdminCaller,
    id: &str,
) -> Result<McpServerDef, AdminError> {
    let contents = ops.open_draft(&caller.actor, id).await?;
    definition_from_value(&contents.body)
}

async fn register_draft_client<Au: AdminAuthority, S: ServerOpsFlows, O: DraftOAuthFlows>(
    State(st): State<Group<Au, DraftRoutes<S, O>>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let body: RegisterClientBody = json_body(&parts.headers, body).await?;
    let def = open_definition(st.service.ops.as_ref(), &caller, &id).await?;
    let client = st
        .service
        .oauth
        .register(
            &caller.actor,
            &id,
            &def,
            ClientRequest {
                client_name: body.client_name,
                token_endpoint_auth_method: body.token_endpoint_auth_method,
                application_type: body.application_type,
            },
        )
        .await?;
    Ok(created(&json!({
        "issuer": client.issuer,
        "client_id": client.client_id,
        "redirect_uris": client.redirect_uris,
        "token_endpoint_auth_method": client.token_endpoint_auth_method,
        "has_client_secret": client.has_secret,
    })))
}

async fn authorize_draft<Au: AdminAuthority, S: ServerOpsFlows, O: DraftOAuthFlows>(
    State(st): State<Group<Au, DraftRoutes<S, O>>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let body: AuthorizeDraftBody = json_body(&parts.headers, body).await?;
    let def = open_definition(st.service.ops.as_ref(), &caller, &id).await?;
    let url = st
        .service
        .oauth
        .authorize(
            &caller.actor,
            &id,
            &def,
            DraftAuthorize {
                client_id: body.client_id,
                scopes: body.scopes,
                return_to: body.return_to,
            },
        )
        .await?;
    Ok(ok(&json!({"authorization_url": url.as_str()})))
}
