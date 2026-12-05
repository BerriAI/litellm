//! The hosted admin MCP server at `/admin/v1/mcp` (design §8.17.4, ruling 53; Python
//! `admin_mcp.py`): the management API as MCP tools, one tool per operation of the management
//! document. It lives outside `admin/` because it reads the credential header itself.
//!
//! The route adds no authority of its own: a tool call is an in-process request to the same
//! management router, carrying only the caller's credential (normalized to `Authorization:
//! Bearer`) and the headers a tool names, so the route the call reaches authenticates, authorizes,
//! checks `If-Match` and writes its audit row exactly as for a direct request. The session cookie
//! is never accepted, so a browser session cannot be driven across sites.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use bytes::Bytes;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, COOKIE, HeaderName};
use http::request::Parts;
use http::{HeaderValue, Method, Request, StatusCode};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_domain::license::feature::FeatureId;
use rmcp::ErrorData;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ErrorCode, ListToolsResult,
    PaginatedRequestParams, ProtocolVersion, ServerCapabilities, ServerConfig,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::transport::StreamableHttpService;
use rmcp::transport::streamable_http_server::session::never::NeverSessionManager;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

use crate::admin::extract::AdminAuthority;
use crate::admin::openapi::admin_document;
use crate::auth::credentials;
use crate::mcp::base_service_config;
use crate::mcp::policy::{HostOriginPolicy, OriginRefusal, ProtocolPolicy};
use crate::mcp::routes::{refusal, version_fits_transport};
use crate::mcp::stateless::{Backend, SESSION_HEADER, ServiceBackend, SessionMode, body_kind};

/// The path of the hosted server.
pub const PATH: &str = "/admin/v1/mcp";
/// Operations that never become tools: the server itself and the document it is built from.
const EXCLUDED_PATHS: [&str; 2] = [PATH, "/admin/v1/openapi.json"];
const PROTOCOL_VERSION_HEADER: &str = "mcp-protocol-version";
/// Copied from the outer request so the inner one derives the same client address.
const X_FORWARDED_FOR: HeaderName = HeaderName::from_static("x-forwarded-for");
/// The members a tool call's arguments may have.
const ARGUMENTS: [&str; 5] = ["path", "query", "body", "if_match", "idempotency_key"];
/// The longest tool name MCP allows.
const MAX_TOOL_NAME: usize = 128;
/// The operations that become tools: the management API, not the console routes under `/ui/v1`.
const TOOL_PATH_PREFIX: &str = "/admin/v1/";

/// What the hosted server takes from the bootstrap configuration (`[admin_mcp]`, and `[mcp]` for
/// host, origin, protocol and message size).
#[derive(Debug, Clone)]
pub struct AdminMcpConfig {
    pub read_only: bool,
    pub allowed_tools: Vec<String>,
    pub max_result_bytes: usize,
    pub host_origin: HostOriginPolicy,
    pub protocol: ProtocolPolicy,
    pub max_message_bytes: usize,
    pub shutdown: CancellationToken,
}

/// One tool: an operation of the management document.
#[derive(Debug, Clone)]
struct AdminTool {
    method: Method,
    template: String,
    params: Vec<String>,
    description: String,
}

fn valid_tool_name(name: &str) -> bool {
    (1..=MAX_TOOL_NAME).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// The `{name}` placeholders of a path template, in order.
fn template_params(template: &str) -> Vec<String> {
    let mut params = Vec::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}') else {
            break;
        };
        params.push(rest[open + 1..open + close].to_owned());
        rest = &rest[open + close + 1..];
    }
    params
}

/// The tool of one operation; `None` for a member of the path item that is not one of the five
/// methods. An operation whose `operationId` cannot be a tool name is an error, never skipped.
fn operation_tool(
    path: &str,
    method: &str,
    operation: &Value,
) -> Result<Option<(String, AdminTool)>, String> {
    let Some(method) = [
        Method::GET,
        Method::POST,
        Method::PUT,
        Method::PATCH,
        Method::DELETE,
    ]
    .into_iter()
    .find(|known| known.as_str().eq_ignore_ascii_case(method)) else {
        return Ok(None);
    };
    let name = operation
        .get("operationId")
        .and_then(Value::as_str)
        .filter(|name| valid_tool_name(name))
        .ok_or_else(|| format!("{method} {path} has no operationId that can name a tool"))?;
    let summary = operation
        .get("summary")
        .or_else(|| operation.get("description"))
        .and_then(Value::as_str)
        .and_then(|text| text.lines().next())
        .unwrap_or_default();
    let description = format!("{summary} ({method} {path})").trim().to_owned();
    Ok(Some((
        name.to_owned(),
        AdminTool {
            method,
            template: path.to_owned(),
            params: template_params(path),
            description,
        },
    )))
}

/// The tools of the management document, filtered by `read_only` and `allowed_tools`. A name in
/// `allowed_tools` that the document lacks is an error: the configuration is refused, never
/// silently narrowed.
fn catalog(config: &AdminMcpConfig) -> Result<BTreeMap<String, AdminTool>, String> {
    let document = admin_document().map_err(|error| error.to_string())?;
    let document: Value = serde_json::from_str(&document).map_err(|error| error.to_string())?;
    let paths = document
        .get("paths")
        .and_then(Value::as_object)
        .ok_or("the management document has no paths")?;
    let mut tools = BTreeMap::new();
    for (path, item) in paths {
        if !path.starts_with(TOOL_PATH_PREFIX) || EXCLUDED_PATHS.contains(&path.as_str()) {
            continue;
        }
        for (method, operation) in item.as_object().into_iter().flatten() {
            if let Some((name, tool)) = operation_tool(path, method, operation)?
                && tools.insert(name.clone(), tool).is_some()
            {
                return Err(format!("two operations share the tool name {name}"));
            }
        }
    }
    let unknown: Vec<&str> = config
        .allowed_tools
        .iter()
        .filter(|name| !tools.contains_key(name.as_str()))
        .map(String::as_str)
        .collect();
    if !unknown.is_empty() {
        return Err(format!(
            "admin_mcp.allowed_tools names tools the management API lacks: {}",
            unknown.join(", ")
        ));
    }
    tools.retain(|name, tool| {
        (!config.read_only || tool.method == Method::GET)
            && (config.allowed_tools.is_empty() || config.allowed_tools.contains(name))
    });
    Ok(tools)
}

fn input_schema(tool: &AdminTool) -> Value {
    let path_properties: Map<String, Value> = tool
        .params
        .iter()
        .map(|param| (param.clone(), json!({"type": "string", "minLength": 1})))
        .collect();
    let mut properties = json!({
        "path": {
            "type": "object",
            "properties": path_properties,
            "required": tool.params,
            "additionalProperties": false,
        },
        "query": {"type": "object"},
        "if_match": {"type": "string"},
        "idempotency_key": {"type": "string"},
    });
    if tool.method != Method::GET
        && tool.method != Method::DELETE
        && let Some(object) = properties.as_object_mut()
    {
        object.insert("body".to_owned(), json!({}));
    }
    let required: Vec<&str> = if tool.params.is_empty() {
        Vec::new()
    } else {
        vec!["path"]
    };
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

fn invalid_params(message: &'static str) -> ErrorData {
    ErrorData::new(ErrorCode::INVALID_PARAMS, message, None)
}

fn internal(message: &'static str) -> ErrorData {
    ErrorData::new(ErrorCode::INTERNAL_ERROR, message, None)
}

/// A path segment percent-encoded: every byte but the unreserved ones (RFC 3986).
fn encode_segment(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn concrete_path(tool: &AdminTool, path: Option<&Value>) -> Result<String, ErrorData> {
    let given = match path {
        None => Map::new(),
        Some(Value::Object(given)) => given.clone(),
        Some(_) => return Err(invalid_params("`path` is an object")),
    };
    if given.len() != tool.params.len() || given.keys().any(|key| !tool.params.contains(key)) {
        return Err(invalid_params(
            "`path` names exactly the tool's path parameters",
        ));
    }
    let mut concrete = tool.template.clone();
    for param in &tool.params {
        let value = given
            .get(param)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| invalid_params("a path parameter is a non-empty string"))?;
        concrete = concrete.replace(&format!("{{{param}}}"), &encode_segment(value));
    }
    Ok(concrete)
}

fn scalar_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(flag.to_string()),
        _ => None,
    }
}

fn query_string(query: Option<&Value>) -> Result<String, ErrorData> {
    let pairs = match query {
        None => return Ok(String::new()),
        Some(Value::Object(pairs)) => pairs,
        Some(_) => return Err(invalid_params("`query` is an object")),
    };
    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    for (key, value) in pairs {
        let values = match value {
            Value::Array(items) => items.iter().map(scalar_text).collect::<Option<Vec<_>>>(),
            other => scalar_text(other).map(|text| vec![text]),
        }
        .ok_or_else(|| {
            invalid_params("a query value is a string, number, boolean or a list of them")
        })?;
        for text in values {
            serializer.append_pair(key, &text);
        }
    }
    Ok(serializer.finish())
}

fn header_argument(
    arguments: &Map<String, Value>,
    name: &str,
) -> Result<Option<HeaderValue>, ErrorData> {
    match arguments.get(name) {
        None => Ok(None),
        Some(Value::String(text)) => HeaderValue::from_str(text)
            .map(Some)
            .map_err(|_| invalid_params("a header argument is not a valid header value")),
        Some(_) => Err(invalid_params("a header argument is a string")),
    }
}

/// The in-process request of one tool call. Only the caller's credential, the content headers,
/// the two headers a tool may name and `X-Forwarded-For` are forwarded; the TCP peer is the outer
/// request's. Trusted-proxy identity headers are never forwarded, so the route authenticates the
/// credential alone.
fn tool_request(
    tool: &AdminTool,
    arguments: &Map<String, Value>,
    outer: &Parts,
) -> Result<Request<Body>, ErrorData> {
    if arguments
        .keys()
        .any(|key| !ARGUMENTS.contains(&key.as_str()))
    {
        return Err(invalid_params(
            "the arguments are path, query, body, if_match and idempotency_key",
        ));
    }
    let path = concrete_path(tool, arguments.get("path"))?;
    let query = query_string(arguments.get("query"))?;
    let uri = if query.is_empty() {
        path
    } else {
        format!("{path}?{query}")
    };
    let takes_body = tool.method != Method::GET && tool.method != Method::DELETE;
    let body = match arguments.get("body") {
        Some(_) if !takes_body => return Err(invalid_params("this tool takes no body")),
        Some(body) => {
            Some(serde_json::to_vec(body).map_err(|_| invalid_params("the body is not JSON"))?)
        }
        None => None,
    };
    let token = credentials(&outer.headers)
        .ok()
        .flatten()
        .ok_or_else(|| internal("the request carries no credential"))?;
    let bearer = HeaderValue::from_str(&format!("Bearer {}", token.token().expose()))
        .map_err(|_| internal("the credential is not a valid header value"))?;
    let mut request = Request::builder()
        .method(tool.method.clone())
        .uri(uri)
        .body(body.clone().map_or_else(Body::empty, Body::from))
        .map_err(|_| invalid_params("the arguments do not form a request"))?;
    let headers = request.headers_mut();
    headers.insert(AUTHORIZATION, bearer);
    headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
    if body.is_some() {
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }
    if let Some(value) = header_argument(arguments, "if_match")? {
        headers.insert(http::header::IF_MATCH, value);
    }
    if let Some(value) = header_argument(arguments, "idempotency_key")? {
        headers.insert("idempotency-key", value);
    }
    // The same TCP peer and `X-Forwarded-For` as the outer request: the trusted-proxy rule then
    // derives the same client address, so lockout, throttles and CIDR rules judge it the same.
    for forwarded in outer.headers.get_all(X_FORWARDED_FOR) {
        headers.append(X_FORWARDED_FOR, forwarded.clone());
    }
    if let Some(peer) = outer.extensions.get::<ConnectInfo<SocketAddr>>() {
        request.extensions_mut().insert(*peer);
    }
    Ok(request)
}

/// The tool result of a management reply: its text, `{status, body}` as structured content, and
/// an error flag on a non-2xx status. A reply past `max_bytes` is an error result, never cut.
async fn tool_result(response: Response, max_bytes: usize) -> Result<CallToolResult, ErrorData> {
    let status = response.status();
    let (text, body, failed) = match Limited::new(response.into_body(), max_bytes)
        .collect()
        .await
    {
        Ok(collected) => {
            let bytes = collected.to_bytes();
            let body = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
            let text = String::from_utf8(bytes.to_vec())
                .unwrap_or_else(|_| "the reply is not text".to_owned());
            (text, body, !status.is_success())
        }
        Err(error) if error.downcast_ref::<LengthLimitError>().is_some() => {
            ("result_too_large".to_owned(), Value::Null, true)
        }
        Err(_) => ("the reply could not be read".to_owned(), Value::Null, true),
    };
    serde_json::from_value(json!({
        "content": [{"type": "text", "text": text}],
        "structuredContent": {"status": status.as_u16(), "body": body},
        "isError": failed,
    }))
    .map_err(|_| internal("the result could not be formed"))
}

/// The rmcp handler: tools only.
#[derive(Clone)]
struct AdminMcpHandler {
    tools: Arc<BTreeMap<String, AdminTool>>,
    management: Router,
    protocol: ProtocolPolicy,
    max_result_bytes: usize,
}

impl ServerHandler for AdminMcpHandler {
    fn get_info(&self) -> ServerConfig {
        let capabilities: ServerCapabilities =
            serde_json::from_value(json!({"tools": {}})).unwrap_or_default();
        ServerConfig::new(capabilities)
    }

    fn supported_protocol_versions(&self) -> std::borrow::Cow<'static, [ProtocolVersion]> {
        std::borrow::Cow::Owned(
            ProtocolVersion::KNOWN_VERSIONS
                .iter()
                .filter(|version| self.protocol.serves(version.as_str()))
                .cloned()
                .collect(),
        )
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        let tools: Vec<Value> = self
            .tools
            .iter()
            .map(|(name, tool)| {
                json!({
                    "name": name,
                    "description": tool.description,
                    "inputSchema": input_schema(tool),
                })
            })
            .collect();
        serde_json::from_value(json!({"tools": tools}))
            .map_err(|_| internal("the tool list could not be formed"))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let tool = self
            .tools
            .get(&*request.name)
            .ok_or_else(|| invalid_params("unknown tool"))?;
        let outer = context.extensions.get::<Parts>().ok_or_else(|| {
            tracing::error!("admin_mcp_request_without_parts");
            internal("the request is not available")
        })?;
        let call = tool_request(tool, &request.arguments.unwrap_or_default(), outer)?;
        let response = match self.management.clone().oneshot(call).await {
            Ok(response) => response,
            Err(never) => match never {},
        };
        tracing::info!(
            tool = %request.name,
            status = response.status().as_u16(),
            "admin_mcp_tool_called"
        );
        Ok(tool_result(response, self.max_result_bytes).await?.into())
    }
}

struct AdminMcpState<Au> {
    auth: Au,
    gate: Arc<dyn RuntimeGate>,
    config: AdminMcpConfig,
    backend: Arc<dyn Backend>,
}

fn license_refusal() -> Response {
    let mut response = Response::new(Body::from(
        json!({"error": "license_required", "feature_id": FeatureId::AdminMcp.id(), "mount": PATH})
            .to_string(),
    ));
    *response.status_mut() = StatusCode::FORBIDDEN;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

/// The checks before the protocol service: the license first, then host and origin, the protocol
/// version, a credential header and its authentication.
async fn admitted<Au: AdminAuthority>(
    st: &AdminMcpState<Au>,
    parts: &mut Parts,
) -> Result<(), Box<Response>> {
    if st.gate.runtime(FeatureId::AdminMcp, "platform") == RuntimeDecision::Block {
        return Err(Box::new(license_refusal()));
    }
    parts.headers.remove(COOKIE);
    parts.headers.remove(SESSION_HEADER);
    st.config
        .host_origin
        .check(&parts.headers, parts.uri.authority())
        .map_err(|refused| {
            Box::new(match refused {
                OriginRefusal::Host => refusal(StatusCode::FORBIDDEN, "host_not_allowed"),
                OriginRefusal::Origin => refusal(StatusCode::FORBIDDEN, "origin_not_allowed"),
            })
        })?;
    if let Some(version) = parts.headers.get(PROTOCOL_VERSION_HEADER)
        && !version
            .to_str()
            .is_ok_and(|version| st.config.protocol.serves(version))
    {
        return Err(Box::new(refusal(
            StatusCode::BAD_REQUEST,
            "unsupported_protocol_version",
        )));
    }
    if !matches!(credentials(&parts.headers), Ok(Some(_))) {
        return Err(Box::new(refusal(
            StatusCode::UNAUTHORIZED,
            "unauthenticated",
        )));
    }
    st.auth
        .authenticate(parts)
        .await
        .map(drop)
        .map_err(|refused| Box::new(refused.into_response()))
}

async fn serve<Au: AdminAuthority>(
    State(st): State<Arc<AdminMcpState<Au>>>,
    request: Request<Body>,
) -> Response {
    let (mut parts, body) = request.into_parts();
    if let Err(response) = admitted(&st, &mut parts).await {
        return *response;
    }
    let body: Bytes = match Limited::new(body, st.config.max_message_bytes)
        .collect()
        .await
    {
        Ok(collected) => collected.to_bytes(),
        Err(error) if error.downcast_ref::<LengthLimitError>().is_some() => {
            return refusal(StatusCode::PAYLOAD_TOO_LARGE, "message_too_large");
        }
        Err(_) => return refusal(StatusCode::BAD_REQUEST, "unreadable_body"),
    };
    let kind = body_kind(&body);
    if !version_fits_transport(
        &st.config.protocol,
        &parts.headers,
        &body,
        kind,
        SessionMode::Stateless,
    ) {
        return refusal(StatusCode::BAD_REQUEST, "unsupported_protocol_transport");
    }
    st.backend
        .call(Request::from_parts(parts, Full::new(body)))
        .await
        .map(Body::new)
}

/// `POST /admin/v1/mcp` over `management`, the router a tool call reaches. Fails when
/// `allowed_tools` names a tool the management document lacks.
pub fn router<Au: AdminAuthority>(
    auth: Au,
    gate: Arc<dyn RuntimeGate>,
    management: Router,
    config: AdminMcpConfig,
) -> Result<Router, String> {
    let handler = AdminMcpHandler {
        tools: Arc::new(catalog(&config)?),
        management,
        protocol: config.protocol.clone(),
        max_result_bytes: config.max_result_bytes,
    };
    let service = StreamableHttpService::new(
        move || Ok(handler.clone()),
        Arc::new(NeverSessionManager::default()),
        base_service_config(config.max_message_bytes, &config.shutdown)
            .with_legacy_session_mode(false)
            .with_json_response(true),
    );
    let backend: Arc<dyn Backend> = Arc::new(ServiceBackend::new(service));
    Ok(Router::new()
        .route(PATH, post(serve::<Au>))
        .with_state(Arc::new(AdminMcpState {
            auth,
            gate,
            config,
            backend,
        })))
}
