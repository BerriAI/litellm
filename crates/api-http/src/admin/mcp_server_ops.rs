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
    ServerBody, definition, definition_from_value, idempotent, request_digest, required_price,
    row_view,
};
use super::{count, created, id_reply, no_content, ok, parsed, path_id, query_param, shape};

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

/// A tool of an upstream server: its name, description and JSON Schema of the arguments.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpToolDefView {
    pub name: String,
    pub description: Option<String>,
    #[schema(value_type = Object)]
    pub input_schema: Value,
}

fn tool_view(tool: &ToolDef) -> McpToolDefView {
    McpToolDefView {
        name: tool.name.clone(),
        description: tool.description.clone(),
        input_schema: tool.input_schema.clone(),
    }
}

fn tool_views(tools: &[ToolDef]) -> Vec<McpToolDefView> {
    tools.iter().map(tool_view).collect()
}

/// Why one server of an import was not written: `forbidden`, `invalid_server` (with `reason`),
/// `name_taken`, `short_prefix_taken`, `not_applied` or `unavailable`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpImportError {
    pub code: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// The outcome of one server of an import: `created` with its `id`, or `failed` with its `error`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpImportResult {
    pub index: u64,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<McpImportError>,
}

/// The per-item results of an import; `committed` is false when nothing was written (the reply
/// then answers `422`).
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpImportReply {
    pub committed: bool,
    pub results: Vec<McpImportResult>,
}

fn import_error_view(error: &ImportItemError) -> McpImportError {
    let (code, reason) = match error {
        ImportItemError::Forbidden => ("forbidden", None),
        ImportItemError::Invalid(reason) => ("invalid_server", Some(reason.to_string())),
        ImportItemError::NameTaken => ("name_taken", None),
        ImportItemError::PrefixTaken => ("short_prefix_taken", None),
        ImportItemError::NotApplied => ("not_applied", None),
        ImportItemError::Unavailable => ("unavailable", None),
    };
    McpImportError {
        code: code.to_owned(),
        reason,
    }
}

fn report_json(report: &ImportReport) -> Value {
    let results = report
        .items
        .iter()
        .enumerate()
        .map(|(index, item)| match item {
            ImportItem::Created(id) => McpImportResult {
                index: count(index),
                status: "created".to_owned(),
                id: Some(id.to_string()),
                error: None,
            },
            ImportItem::Failed(error) => McpImportResult {
                index: count(index),
                status: "failed".to_owned(),
                id: None,
                error: Some(import_error_view(error)),
            },
        })
        .collect();
    shape(&McpImportReply {
        committed: report.committed,
        results,
    })
}

/// The servers of an import, written all or none.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpImportBody)]
pub(super) struct ImportBody {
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
        .map(|mut server| {
            let default_price = required_price(&mut server)?;
            Ok((definition(server)?, default_price))
        })
        .collect::<Result<Vec<_>, AdminError>>()?;
    let report = st.service.import(&caller.actor, defs).await?;
    let reply = report_json(&report);
    Ok(if report.committed {
        created(&reply)
    } else {
        crate::session::json_reply(StatusCode::UNPROCESSABLE_ENTITY, &reply)
    })
}

/// What a test is about: a definition in the body, a draft, or a saved server (exactly one).
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpProbeBody)]
pub(crate) struct ProbeBody {
    server: Option<ServerBody>,
    draft_id: Option<String>,
    server_id: Option<String>,
}

/// The result of a connection test: `tool_count` when the upstream answered, `error_class` (never
/// the upstream's text) when it did not.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpConnectionTestReply {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_class: Option<String>,
}

/// What the upstream lists: `tools` when it answered, `error_class` when it did not.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpToolListReply {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<McpToolDefView>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_class: Option<String>,
}

fn tool_list_json(outcome: &ProbeOutcome) -> Value {
    shape(&match outcome {
        ProbeOutcome::Listed(tools) => McpToolListReply {
            ok: true,
            tools: Some(tool_views(tools)),
            error_class: None,
        },
        ProbeOutcome::Failed(failure) => McpToolListReply {
            ok: false,
            tools: None,
            error_class: Some(failure.name().to_owned()),
        },
    })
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
    Ok(ok(&shape(&match run_probe(&st, &caller, request).await? {
        ProbeOutcome::Listed(tools) => McpConnectionTestReply {
            ok: true,
            tool_count: Some(count(tools.len())),
            error_class: None,
        },
        ProbeOutcome::Failed(failure) => McpConnectionTestReply {
            ok: false,
            tool_count: None,
            error_class: Some(failure.name().to_owned()),
        },
    })))
}

async fn test_list_tools<Au: AdminAuthority, S: ServerOpsFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    Ok(ok(&tool_list_json(
        &run_probe(&st, &caller, request).await?,
    )))
}

/// The health of a server: `status`, the class of the last failure and when it was checked.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpHealthView {
    pub status: String,
    pub error_class: Option<String>,
    pub checked_at: Option<String>,
}

fn health_json(view: &HealthView) -> Value {
    shape(&McpHealthView {
        status: view.status.name().to_owned(),
        error_class: view.error_class.map(|class| class.name().to_owned()),
        checked_at: view.checked_at.map(|at| at.to_string()),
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
    Ok(ok(&shape(&McpPinReply {
        pinned: true,
        tools: tool_views(&tools),
    })))
}

/// The tools a server is pinned to.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpPinReply {
    pub pinned: bool,
    pub tools: Vec<McpToolDefView>,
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
    Ok(ok(&tool_list_json(
        &st.service
            .probe(&caller.actor, ProbeInput::Saved(id))
            .await?,
    )))
}

/// Whether the server shows in the public catalog.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpListingBody)]
pub(super) struct ListingBody {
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
    let mut view = row_view(&row)?;
    view.public_listing = Some(body.public_listing);
    Ok(ok(&shape(&view)))
}

/// A draft's creation: its id and how long it lives.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpDraftCreated {
    pub id: String,
    pub expires_in_secs: u64,
}

/// The client a draft's OAuth relay registered or was given.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpDraftOAuthClientView {
    pub issuer: String,
    pub client_id: String,
    pub redirect_uris: Vec<String>,
}

/// A draft as its creator sees it: the server body with the values of its static headers reduced
/// to their names, the OAuth client and whether a token is parked; never the token.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpDraftView {
    pub id: String,
    #[schema(value_type = Object)]
    pub server: Value,
    pub oauth_client: Option<McpDraftOAuthClientView>,
    pub has_oauth_token: bool,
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
    Ok(created(&shape(&McpDraftCreated {
        id,
        expires_in_secs: DRAFT_TTL.as_secs(),
    })))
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
    Ok(ok(&shape(&McpDraftView {
        server: redacted(&draft.body),
        oauth_client: draft
            .oauth_client
            .as_ref()
            .map(|client| McpDraftOAuthClientView {
                issuer: client.issuer.clone(),
                client_id: client.client_id.clone(),
                redirect_uris: client.redirect_uris.clone(),
            }),
        has_oauth_token: draft.has_oauth_token,
        id: draft.id,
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
    let mut body: ServerBody = serde_json::from_value(raw)
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let default_price = required_price(&mut body)?;
    let server = st
        .service
        .save_draft(
            &caller.actor,
            &id,
            definition(body)?,
            default_price,
            idempotent(idempotency, digest),
        )
        .await?;
    Ok(created(&id_reply(&server)))
}

/// A stored OpenAPI spec of an OpenAPI-backed server, without its text.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpOpenapiSpecView {
    pub id: String,
    pub owner_org: Option<String>,
    pub name: String,
    pub source_url: Option<String>,
    pub content_sha256: String,
    pub fetched_at: Option<String>,
    pub version: u64,
}

/// The specs a caller may see.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpOpenapiSpecList {
    pub items: Vec<McpOpenapiSpecView>,
}

/// The tools a spec would give a server.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpOpenapiToolList {
    pub tools: Vec<McpToolDefView>,
}

fn spec_view(spec: &StoredOpenApiSpec) -> McpOpenapiSpecView {
    McpOpenapiSpecView {
        id: spec.id.to_string(),
        owner_org: spec.owner_org.map(|org| org.to_string()),
        name: spec.name.clone(),
        source_url: spec.source_url.clone(),
        content_sha256: spec
            .content_sha256
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        fetched_at: spec.fetched_at.map(|at| at.to_string()),
        version: spec.version,
    }
}

fn spec_json(spec: &StoredOpenApiSpec) -> Value {
    shape(&spec_view(spec))
}

/// A spec to store: exactly one of `url` (fetched now and on refresh) and `content` (inline).
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpOpenapiSpecBody)]
pub(super) struct SpecBody {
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
    Ok(ok(&shape(&McpOpenapiSpecList {
        items: specs.iter().map(spec_view).collect(),
    })))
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
    Ok(ok(&shape(&McpOpenapiToolList {
        tools: tool_views(&tools),
    })))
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
        .route(
            "/admin/v1/mcp-servers/{id}/oauth-client/register",
            post(register_server_client::<Au, S, O>),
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
            DraftOAuthError::AlreadyRegistered => AdminError::new(
                StatusCode::CONFLICT,
                "oauth_client_exists",
                "the server already has an upstream OAuth client",
            ),
            DraftOAuthError::Busy => AdminError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "busy",
                "another request is registering the client",
            )
            .with_retry_after(1),
            DraftOAuthError::Unavailable => AdminError::unavailable(),
            DraftOAuthError::NoConsoleCallback => AdminError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "console_callback_unavailable",
                "the console is not served, so there is no page for the upstream to return the \
                 authorization to",
            ),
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

/// What a draft's creator says about the client to register (RFC 7591 members).
#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpDraftClientBody)]
pub(super) struct RegisterClientBody {
    #[serde(default)]
    client_name: Option<String>,
    #[serde(default)]
    token_endpoint_auth_method: Option<String>,
    #[serde(default)]
    application_type: Option<String>,
}

/// The registered client as the creator sees it: never the secret.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpDraftClientView {
    pub issuer: String,
    pub client_id: String,
    pub redirect_uris: Vec<String>,
    pub token_endpoint_auth_method: Option<String>,
    pub has_client_secret: bool,
}

/// Where the browser goes to authorize a draft.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct McpDraftAuthorizeReply {
    pub authorization_url: String,
}

/// The parameters of a draft's authorization: an optional `client_id` (otherwise the registered
/// one), the scopes, and the console path the browser returns to.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = McpDraftAuthorizeBody)]
pub(super) struct AuthorizeDraftBody {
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
    Ok(created(&shape(&McpDraftClientView {
        issuer: client.issuer,
        client_id: client.client_id,
        redirect_uris: client.redirect_uris,
        token_endpoint_auth_method: client.token_endpoint_auth_method,
        has_client_secret: client.has_secret,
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
    Ok(ok(&shape(&McpDraftAuthorizeReply {
        authorization_url: url.as_str().to_owned(),
    })))
}

/// Registers a client at the upstream authorization server of a saved server and stores it as the
/// server's client. The write permission on the server's owner scope decides; a server that has a
/// client already answers 409.
async fn register_server_client<Au: AdminAuthority, S: ServerOpsFlows, O: DraftOAuthFlows>(
    State(st): State<Group<Au, DraftRoutes<S, O>>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let body: RegisterClientBody = json_body(&parts.headers, body).await?;
    let server = id
        .parse::<litellm_domain::ids::McpServerId>()
        .map_err(|_| AdminError::not_found())?;
    let client = st
        .service
        .oauth
        .register_saved(
            &caller.actor,
            server,
            ClientRequest {
                client_name: body.client_name,
                token_endpoint_auth_method: body.token_endpoint_auth_method,
                application_type: body.application_type,
            },
        )
        .await?;
    Ok(created(&shape(&McpDraftClientView {
        issuer: client.issuer,
        client_id: client.client_id,
        redirect_uris: client.redirect_uris,
        token_endpoint_auth_method: client.token_endpoint_auth_method,
        has_client_secret: client.has_secret,
    })))
}
