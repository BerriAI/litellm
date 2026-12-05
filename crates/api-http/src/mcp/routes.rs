//! The MCP route table and the checks every route shares (design §8.10.5): host and origin,
//! protocol version, message size, authentication and authorization, removal of forged scope
//! headers, session mode selection and hand-off to the protocol service.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path, State};
use axum::response::Response;
use axum::routing::{any, get};
use http::header::{CONTENT_TYPE, RETRY_AFTER, WWW_AUTHENTICATE};
use http::request::Parts;
use http::{HeaderName, HeaderValue, Method, Request, StatusCode};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use litellm_app::auth::{AuthError, CredentialMode};
use litellm_app::mcp::authz::McpDenied;
use litellm_app::mcp::session::{McpAccessError, McpFlows, session_origin};
use litellm_domain::mcp::session::RouteScope;
use serde::Serialize;

use super::policy::{DownstreamTransport, OriginRefusal};
use super::stateless::{
    Backend, BodyKind, SESSION_HEADER, SessionMode, body_kind, initialize_versions, select,
};
use super::{Authenticated, McpHttpConfig};
use crate::auth::credentials_for;
use crate::client_ip::request_context;

const MCP_PATH: &str = "/mcp";
const PROTOCOL_VERSION_HEADER: &str = "mcp-protocol-version";
const X_MCP_SERVERS: &str = "x-mcp-servers";
const LAST_EVENT_ID_HEADER: &str = "last-event-id";
/// Scope headers a client can send but never decides: the toolset scope comes from the route alone
/// (design §8.10.5).
const FORGEABLE_SCOPE_HEADERS: [&str; 3] = ["x-mcp-toolset-id", "x-mcp-toolset", "x-mcp-scope"];

pub struct McpHttp<F> {
    pub flows: Arc<F>,
    pub config: McpHttpConfig,
    pub stateful: Arc<dyn Backend>,
    pub stateless: Arc<dyn Backend>,
}

pub fn routes<F: McpFlows>(state: Arc<McpHttp<F>>) -> Router {
    Router::new()
        .route("/mcp", any(aggregate::<F>))
        .route("/mcp/", any(aggregate::<F>))
        .route("/mcp/proxy", any(proxy::<F>))
        .route("/mcp/enabled", get(enabled::<F>))
        .route("/mcp/{server}", any(server_scoped::<F>))
        .route("/mcp/{server}/mcp", any(server_scoped::<F>))
        .route("/toolset/{name}/mcp", any(toolset_scoped::<F>))
        .route("/{server}/mcp", any(server_scoped::<F>))
        .with_state(state.clone())
        .merge(super::rest::routes(state.clone()))
        .merge(super::legacy::routes(state))
}

/// The refusal of a request before it reaches the protocol service: `{"error": "<code>"}` with the
/// code of the reason (`unauthenticated`, `forbidden`, `not_found`, `throttled`,
/// `unsupported_protocol_version`, `message_too_large`, ...).
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpRefusal {
    pub error: String,
}

/// `{"enabled": true}`, the answer of `GET /mcp/enabled` to a caller that may use MCP.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpEnabledReply {
    pub enabled: bool,
}

/// The id of a JSON-RPC request: a string or an integer.
#[derive(Serialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum JsonRpcId {
    Text(String),
    Number(i64),
}

/// A JSON-RPC 2.0 error object.
#[derive(Serialize, utoipa::ToSchema)]
pub struct JsonRpcError {
    pub code: i64,
    pub message: String,
    #[schema(value_type = Option<Object>)]
    pub data: Option<serde_json::Value>,
}

/// One JSON-RPC 2.0 message of the MCP protocol: a request or notification (`method`, `params`) or
/// a response (`result` or `error`). The protocol service (rmcp) reads and writes the messages;
/// `params` and `result` are the members the MCP specification defines for each method.
#[derive(Serialize, utoipa::ToSchema)]
pub struct JsonRpcEnvelope {
    pub jsonrpc: String,
    pub id: Option<JsonRpcId>,
    pub method: Option<String>,
    #[schema(value_type = Option<Object>)]
    pub params: Option<serde_json::Value>,
    #[schema(value_type = Option<Object>)]
    pub result: Option<serde_json::Value>,
    pub error: Option<JsonRpcError>,
}

/// The body of a POST to an MCP endpoint: one JSON-RPC message or a batch.
#[derive(Serialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum JsonRpcBody {
    One(JsonRpcEnvelope),
    Batch(Vec<JsonRpcEnvelope>),
}

pub(crate) fn refusal(status: StatusCode, code: &str) -> Response {
    let mut response = Response::new(Body::from(
        crate::admin::shape(&McpRefusal {
            error: code.to_owned(),
        })
        .to_string(),
    ));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

async fn aggregate<F: McpFlows>(
    State(st): State<Arc<McpHttp<F>>>,
    request: Request<Body>,
) -> Response {
    serve(&st, RouteScope::Aggregate, request).await
}

async fn proxy<F: McpFlows>(State(st): State<Arc<McpHttp<F>>>, request: Request<Body>) -> Response {
    serve(&st, RouteScope::Proxy, request).await
}

async fn server_scoped<F: McpFlows>(
    State(st): State<Arc<McpHttp<F>>>,
    Path(params): Path<std::collections::HashMap<String, String>>,
    request: Request<Body>,
) -> Response {
    let Some(server) = params.get("server") else {
        return refusal(StatusCode::NOT_FOUND, "not_found");
    };
    serve(&st, RouteScope::Server(server.clone()), request).await
}

async fn toolset_scoped<F: McpFlows>(
    State(st): State<Arc<McpHttp<F>>>,
    Path(name): Path<String>,
    request: Request<Body>,
) -> Response {
    serve(&st, RouteScope::Toolset(name), request).await
}

async fn enabled<F: McpFlows>(
    State(st): State<Arc<McpHttp<F>>>,
    request: Request<Body>,
) -> Response {
    let (mut parts, _) = request.into_parts();
    if let Err(response) = admit(&st, &mut parts, &RouteScope::Aggregate).await {
        return *response;
    }
    let mut response = Response::new(Body::from(
        crate::admin::shape(&McpEnabledReply { enabled: true }).to_string(),
    ));
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

/// The checks of the request line and the headers, then authentication and authorization.
pub(super) async fn admit<F: McpFlows>(
    st: &McpHttp<F>,
    parts: &mut Parts,
    scope: &RouteScope,
) -> Result<(Authenticated, std::net::IpAddr), Box<Response>> {
    let config = &st.config;
    for name in FORGEABLE_SCOPE_HEADERS {
        parts.headers.remove(HeaderName::from_static(name));
    }
    let parts = &*parts;
    if let Err(refused) = config
        .host_origin
        .check(&parts.headers, parts.uri.authority())
    {
        return Err(Box::new(match refused {
            OriginRefusal::Host => refusal(StatusCode::FORBIDDEN, "host_not_allowed"),
            OriginRefusal::Origin => refusal(StatusCode::FORBIDDEN, "origin_not_allowed"),
        }));
    }
    if let Some(version) = parts.headers.get(PROTOCOL_VERSION_HEADER) {
        let served = version
            .to_str()
            .ok()
            .is_some_and(|version| config.protocol.serves(version));
        if !served {
            return Err(Box::new(refusal(
                StatusCode::BAD_REQUEST,
                "unsupported_protocol_version",
            )));
        }
    }
    let Some(peer) = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
    else {
        tracing::error!("mcp_peer_address_missing");
        return Err(Box::new(refusal(
            StatusCode::INTERNAL_SERVER_ERROR,
            "peer_unavailable",
        )));
    };
    let creds = credentials_for(&parts.headers, CredentialMode::OAuthDelegate)
        .map_err(|error| Box::new(auth_refusal(config, parts, &error)))?;
    let ctx = request_context(
        parts,
        peer,
        &config.trusted_proxies,
        MCP_PATH,
        &config.identity_header_names,
        &config.webhook_header_names,
    );
    let principal = st
        .flows
        .authenticate(creds, &ctx, scope, &parts.headers)
        .await
        .map_err(|error| Box::new(access_refusal(config, parts, &error)))?;
    Ok((
        Authenticated {
            principal,
            scope: scope.clone(),
            client_ip: ctx.client_ip,
        },
        ctx.client_ip,
    ))
}

fn challenge(config: &McpHttpConfig, parts: &Parts) -> HeaderValue {
    let value = match &config.public_base_url {
        Some(base) => format!(
            "Bearer resource_metadata=\"{}/.well-known/oauth-protected-resource{}\"",
            base.trim_end_matches('/'),
            parts.uri.path().trim_end_matches('/')
        ),
        None => "Bearer".to_owned(),
    };
    HeaderValue::from_str(&value).unwrap_or_else(|_| HeaderValue::from_static("Bearer"))
}

fn auth_refusal(config: &McpHttpConfig, parts: &Parts, error: &AuthError) -> Response {
    match error {
        AuthError::Unauthenticated => {
            let mut response = refusal(StatusCode::UNAUTHORIZED, "unauthenticated");
            response
                .headers_mut()
                .insert(WWW_AUTHENTICATE, challenge(config, parts));
            response
        }
        AuthError::Throttled { retry_after } => {
            let mut response = refusal(StatusCode::TOO_MANY_REQUESTS, "throttled");
            if let Ok(value) = HeaderValue::from_str(&retry_after.secs.max(1).to_string()) {
                response.headers_mut().insert(RETRY_AFTER, value);
            }
            response
        }
        AuthError::Forbidden | AuthError::CsrfFailed | AuthError::LicenseRequired { .. } => {
            refusal(StatusCode::FORBIDDEN, "forbidden")
        }
        AuthError::NotReady | AuthError::Unavailable | AuthError::Persistence(_) => {
            refusal(StatusCode::SERVICE_UNAVAILABLE, "unavailable")
        }
        AuthError::Conflict | AuthError::Validation(_) => {
            refusal(StatusCode::INTERNAL_SERVER_ERROR, "internal")
        }
    }
}

fn access_refusal(config: &McpHttpConfig, parts: &Parts, error: &McpAccessError) -> Response {
    match error {
        McpAccessError::Auth(error) => auth_refusal(config, parts, error),
        McpAccessError::Denied(McpDenied::UnknownScope) => {
            refusal(StatusCode::NOT_FOUND, "not_found")
        }
        McpAccessError::Denied(McpDenied::Client(_) | McpDenied::UnknownAgent) => {
            refusal(StatusCode::FORBIDDEN, "forbidden")
        }
        McpAccessError::Denied(McpDenied::Unavailable) => {
            refusal(StatusCode::SERVICE_UNAVAILABLE, "unavailable")
        }
    }
}

/// Whether every version the request speaks is valid on the transport it takes (the table of
/// `ProtocolPolicy::transport_allows`, plan P7 OD-9): the `MCP-Protocol-Version` header, and for an
/// `initialize` the version it announces. `2024-11-05` has no streamable HTTP, `2026-07-28` has no
/// session and no `initialize`; neither is served nor silently downgraded.
pub(crate) fn version_fits_transport(
    protocol: &super::policy::ProtocolPolicy,
    headers: &http::HeaderMap,
    body: &[u8],
    kind: BodyKind,
    mode: SessionMode,
) -> bool {
    let transport = match mode {
        SessionMode::Stateful => DownstreamTransport::StatefulStreamable,
        SessionMode::Stateless => DownstreamTransport::StatelessStreamable,
    };
    let header = headers
        .get(PROTOCOL_VERSION_HEADER)
        .and_then(|value| value.to_str().ok());
    let announced = match kind {
        BodyKind::Initialize | BodyKind::BatchWithInitialize => initialize_versions(body),
        BodyKind::Other => Vec::new(),
    };
    header
        .into_iter()
        .map(str::to_owned)
        .chain(announced)
        .all(|version| protocol.transport_allows(&version, transport))
}

async fn serve<F: McpFlows>(
    st: &McpHttp<F>,
    scope: RouteScope,
    request: Request<Body>,
) -> Response {
    let (mut parts, body) = request.into_parts();
    let (authenticated, client_ip) = match admit(st, &mut parts, &scope).await {
        Ok(admitted) => admitted,
        Err(response) => return *response,
    };
    let limit = st.config.limits.max_message_bytes;
    let body = match Limited::new(body, limit).collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(error) if error.downcast_ref::<LengthLimitError>().is_some() => {
            return refusal(StatusCode::PAYLOAD_TOO_LARGE, "message_too_large");
        }
        Err(_) => return refusal(StatusCode::BAD_REQUEST, "unreadable_body"),
    };
    let kind = if parts.method == Method::POST {
        body_kind(&body)
    } else {
        BodyKind::Other
    };
    if kind == BodyKind::Initialize {
        parts.headers.remove(SESSION_HEADER);
    }
    let x_mcp_servers = parts
        .headers
        .get(X_MCP_SERVERS)
        .and_then(|value| value.to_str().ok());
    let Some(origin) = session_origin(
        &authenticated.principal,
        &authenticated.scope,
        client_ip,
        x_mcp_servers,
    ) else {
        tracing::error!("mcp_session_owner_unavailable");
        return refusal(StatusCode::INTERNAL_SERVER_ERROR, "internal");
    };
    let mode = select(&parts.headers, kind);
    if !version_fits_transport(&st.config.protocol, &parts.headers, &body, kind, mode) {
        return refusal(StatusCode::BAD_REQUEST, "unsupported_protocol_transport");
    }
    // A resume without a session has no stateless meaning (no stateless response is stored): the
    // ownership layer of the stateful path refuses it as a foreign session (design E-P7T16-1)
    // where the stateless service would answer 405.
    let resumes_without_session =
        parts.method == Method::GET && parts.headers.contains_key(LAST_EVENT_ID_HEADER);
    parts.extensions.insert(origin);
    parts.extensions.insert(authenticated);
    let backend = match mode {
        SessionMode::Stateless if !resumes_without_session => &st.stateless,
        SessionMode::Stateful | SessionMode::Stateless => &st.stateful,
    };
    let response = backend
        .call(Request::from_parts(parts, Full::new(body)))
        .await;
    response.map(Body::new)
}
