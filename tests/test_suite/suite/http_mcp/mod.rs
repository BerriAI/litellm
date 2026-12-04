//! The downstream MCP routes (plan P7 Tasks 21 and 22, design §8.10.5): the real router and the
//! real rmcp services over a recording implementation of the use-case seam. The use cases
//! themselves (catalog, authorization, call pipeline) have their own suites; what is tested here is
//! the transport: routing, checks, session mode selection, framing and error mapping.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use futures_util::future::BoxFuture;
use http::{HeaderMap, Request, StatusCode};
use http_body_util::BodyExt;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::mcp::{HostOriginPolicy, McpHttpConfig, McpLimits, ProtocolPolicy, router};
use litellm_app::auth::{ApiCredentials, AuthError, RequestContext};
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::authz::McpDenied;
use litellm_app::mcp::call::{McpCallError, ToolCallRequest};
use litellm_app::mcp::catalog::{CatalogPage, ItemPage};
use litellm_app::mcp::session::{ListedTools, McpAccessError, McpFlowError, McpFlows, ToolReply};
use litellm_domain::ids::{ApiKeyId, McpServerId, OrgId, TeamId};
use litellm_domain::mcp::permission::TriState;
use litellm_domain::mcp::session::RouteScope;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use serde_json::{Value, json};
use sha2::Digest;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;
use tower::layer::util::Identity;
use ulid::Ulid;

use crate::app::mcp::features::mcp_principal;

pub(crate) mod admin;
pub(crate) mod admin_catalog;
mod admin_me;
pub(crate) mod admin_servers;
mod downstream;
mod legacy;
mod oauth;
mod rest;
mod servers;
pub(crate) mod sessions;

pub(super) const HOST: &str = "gateway.test";
pub(super) const ALLOWED_ORIGIN: &str = "https://app.example.com";

/// What the stub saw of the requests it served.
#[derive(Default)]
pub(super) struct Seen {
    pub scopes: Mutex<Vec<RouteScope>>,
    pub headers: Mutex<Vec<HeaderMap>>,
    pub calls: AtomicUsize,
    pub sources: Mutex<Vec<String>>,
    pub metas: Mutex<Vec<Option<litellm_app::mcp::call::RequestMeta>>>,
}

/// The use-case seam with fixed answers: tokens `good-<name>` authenticate as an owner of their
/// own, the scope `Server("missing")` is unknown, and the tools `echo`, `scope`, `fail-*` answer
/// as their names say.
pub(super) struct StubFlows {
    pub seen: Seen,
    /// Releases the calls of the tool `slow`.
    pub release: tokio::sync::Notify,
    /// Calls of the tool `slow` that were released and answered (a cancelled one counts in
    /// `cancelled` instead).
    pub finished: AtomicUsize,
    /// Calls of the tool `hold` that are running, and how many of them ended by cancellation.
    pub held: AtomicUsize,
    pub cancelled: AtomicUsize,
    /// The permission generation every principal this stub authenticates carries.
    pub generation: std::sync::atomic::AtomicU64,
    /// The clients of the sessions with a call in flight; a tool may ask its client through it.
    pub registry: Arc<litellm_app::mcp::features::PeerRegistry>,
}

impl StubFlows {
    pub fn new() -> Arc<StubFlows> {
        Arc::new(StubFlows {
            seen: Seen::default(),
            release: tokio::sync::Notify::new(),
            finished: AtomicUsize::new(0),
            held: AtomicUsize::new(0),
            cancelled: AtomicUsize::new(0),
            generation: std::sync::atomic::AtomicU64::new(1),
            registry: Arc::default(),
        })
    }

    fn principal_of(&self, token: &str) -> McpPrincipal {
        // The identity depends on the token alone, so every instance agrees on who a token is.
        let digest = sha2::Sha256::digest(token.as_bytes());
        let mut bytes = [0u8; 16];
        bytes.copy_from_slice(&digest[..16]);
        let id = Ulid::from_bytes(bytes);
        let base = mcp_principal(TriState::Off);
        let mut principal = (*base.principal).clone();
        principal.key = Some(ApiKeyId::new(id));
        principal.org = OrgId::new(id);
        principal.team = TeamId::new(id);
        principal.snapshot_generation = self.generation.load(Ordering::SeqCst);
        if token.starts_with("good-admin") {
            principal
                .scopes
                .insert(litellm_domain::authz::KeyScope::AdminRead);
        }
        McpPrincipal {
            principal: Arc::new(principal),
            ..base
        }
    }
}

fn tool(name: &str) -> Value {
    json!({
        "name": name,
        "description": name,
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
    })
}

impl McpFlows for StubFlows {
    fn authenticate<'a>(
        &'a self,
        creds: ApiCredentials,
        _ctx: &'a RequestContext,
        scope: &'a RouteScope,
        headers: &'a HeaderMap,
    ) -> BoxFuture<'a, Result<McpPrincipal, McpAccessError>> {
        Box::pin(async move {
            let token = creds
                .gateway
                .as_ref()
                .map(|c| c.token().expose().to_owned())
                .ok_or(AuthError::Unauthenticated)?;
            if !token.starts_with("good-") {
                return Err(AuthError::Unauthenticated.into());
            }
            if *scope == RouteScope::Server("missing".to_owned()) {
                return Err(McpDenied::UnknownScope.into());
            }
            self.seen
                .headers
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(headers.clone());
            // The real authorizer keeps the downstream request headers on the principal
            // (`McpAuthorizer::authorize`): the session id of a stateful request is read from them.
            let mut principal = self.principal_of(&token);
            principal.headers = headers.clone();
            Ok(principal)
        })
    }

    fn list_tools<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ListedTools, McpFlowError>> {
        Box::pin(async move {
            self.seen
                .scopes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(scope.clone());
            let tools = if cursor.is_some() {
                vec![tool("second")]
            } else {
                vec![tool("echo"), tool("scope"), tool("fail-setup")]
            };
            Ok(ListedTools {
                tools,
                next_cursor: cursor.is_none().then(|| "page-2".to_owned()),
                meta: None,
            })
        })
    }

    fn list_prompts<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
        _cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>> {
        Box::pin(async {
            Ok(CatalogPage {
                items: vec![json!({"name": "greet"})],
                next_cursor: None,
                outcomes: Default::default(),
            })
        })
    }

    fn list_resources<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
        _cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>> {
        Box::pin(async {
            Ok(CatalogPage {
                items: Vec::new(),
                next_cursor: None,
                outcomes: Default::default(),
            })
        })
    }

    fn list_resource_templates<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
        _cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>> {
        Box::pin(async {
            Ok(CatalogPage {
                items: Vec::new(),
                next_cursor: None,
                outcomes: Default::default(),
            })
        })
    }

    fn call_tool<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolReply, McpFlowError>> {
        Box::pin(async move {
            self.seen
                .metas
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(request.meta);
            if let Some(resume) = &request.resume
                && resume.request_state.as_deref() != Some("sealed-by-this-gateway")
            {
                return Ok(ToolReply::InvalidContinuation);
            }
            self.seen.calls.fetch_add(1, Ordering::SeqCst);
            self.seen
                .sources
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(format!("{:?}", request.source));
            let server = McpServerId::new(Ulid::new());
            Ok(match request.name.as_str() {
                "echo" => {
                    let text = request
                        .arguments
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    ToolReply::Result(
                        json!({"content": [{"type": "text", "text": text}], "isError": false}),
                    )
                }
                "scope" => ToolReply::Result(
                    json!({"content": [{"type": "text", "text": scope.tag()}], "isError": false}),
                ),
                "fail-setup" => ToolReply::Failed(McpCallError::SetupRequired { server }),
                "fail-auth" => ToolReply::Failed(McpCallError::Unauthorized { server }),
                "slow" => {
                    tokio::select! {
                        () = self.release.notified() => {
                            self.finished.fetch_add(1, Ordering::SeqCst);
                            ToolReply::Result(
                                json!({"content": [{"type": "text", "text": "released"}], "isError": false}),
                            )
                        }
                        () = cancel.cancelled() => {
                            self.cancelled.fetch_add(1, Ordering::SeqCst);
                            ToolReply::Failed(McpCallError::Cancelled)
                        }
                    }
                }
                "ask" => {
                    // A tool that asks its client for input, through the client the handler registered for
                    // the session of this very request.
                    let session = principal.caller_scope().session.unwrap_or_default();
                    let answer = match self.registry.peer(&session) {
                        Some(peer) => {
                            peer.request(
                                litellm_app::mcp::features::ELICITATION_METHOD,
                                json!({
                                    "mode": "form",
                                    "message": "name?",
                                    "requestedSchema": {"type": "object", "properties": {}},
                                }),
                                std::time::Duration::from_secs(5),
                                &cancel,
                            )
                            .await
                        }
                        None => Err(litellm_app::mcp::features::PeerError::Disconnected),
                    };
                    let text = match answer {
                        Ok(result) => result["action"].as_str().unwrap_or("none").to_owned(),
                        Err(_) => "no client to ask".to_owned(),
                    };
                    ToolReply::Result(
                        json!({"content": [{"type": "text", "text": text}], "isError": false}),
                    )
                }
                "hold" => {
                    self.held.fetch_add(1, Ordering::SeqCst);
                    cancel.cancelled().await;
                    self.cancelled.fetch_add(1, Ordering::SeqCst);
                    self.held.fetch_sub(1, Ordering::SeqCst);
                    ToolReply::Failed(McpCallError::Cancelled)
                }
                "fail-unknown" => ToolReply::UnknownTool,
                _ => ToolReply::UnknownTool,
            })
        })
    }
}

pub(super) fn config() -> McpHttpConfig {
    McpHttpConfig {
        host_origin: HostOriginPolicy {
            allowed_hosts: vec![HOST.to_owned()],
            allowed_origins: vec![ALLOWED_ORIGIN.to_owned()],
        },
        protocol: ProtocolPolicy::default(),
        limits: McpLimits {
            max_message_bytes: 16 * 1024,
            max_sse_event_bytes: 16 * 1024,
        },
        public_base_url: Some("https://gateway.test".to_owned()),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
        sse_keep_alive: None,
        sse_retry: None,
        shutdown: CancellationToken::new(),
        session_store: None,
        legacy: Arc::new(litellm_api_http::mcp::legacy::LegacySessions::default()),
        relay: None,
        peers: None,
        sessions: None,
    }
}

pub(super) struct Rig {
    pub router: Router,
    pub flows: Arc<StubFlows>,
}

pub(super) fn rig() -> Rig {
    rig_with(config(), Identity::new())
}

pub(super) fn rig_with<L>(config: McpHttpConfig, layer: L) -> Rig
where
    L: tower::Layer<
            rmcp::transport::StreamableHttpService<
                litellm_api_http::mcp::GatewayHandler<StubFlows>,
                LocalSessionManager,
            >,
        >,
    L::Service: tower::Service<
            http::Request<http_body_util::Full<bytes::Bytes>>,
            Response = http::Response<
                http_body_util::combinators::BoxBody<bytes::Bytes, std::convert::Infallible>,
            >,
            Error = std::convert::Infallible,
        > + Clone
        + Send
        + Sync
        + 'static,
    <L::Service as tower::Service<http::Request<http_body_util::Full<bytes::Bytes>>>>::Future: Send,
{
    rig_on(config, Arc::new(LocalSessionManager::default()), layer)
}

/// The router over `manager`, the stateful service wrapped in `layer`.
pub(super) fn rig_on<M, L>(config: McpHttpConfig, manager: Arc<M>, layer: L) -> Rig
where
    M: rmcp::transport::streamable_http_server::SessionManager,
    L: tower::Layer<
            rmcp::transport::StreamableHttpService<
                litellm_api_http::mcp::GatewayHandler<StubFlows>,
                M,
            >,
        >,
    L::Service: tower::Service<
            http::Request<http_body_util::Full<bytes::Bytes>>,
            Response = http::Response<
                http_body_util::combinators::BoxBody<bytes::Bytes, std::convert::Infallible>,
            >,
            Error = std::convert::Infallible,
        > + Clone
        + Send
        + Sync
        + 'static,
    <L::Service as tower::Service<http::Request<http_body_util::Full<bytes::Bytes>>>>::Future: Send,
{
    let flows = StubFlows::new();
    let mut config = config;
    config
        .peers
        .get_or_insert_with(|| Arc::clone(&flows.registry));
    let router = router(flows.clone(), manager, layer, config);
    Rig { router, flows }
}

pub(super) fn request(
    method: &str,
    path: &str,
    token: Option<&str>,
    extra: &[(&str, &str)],
    body: Option<&Value>,
) -> Request<Body> {
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header("host", HOST)
        .header("accept", "application/json, text/event-stream");
    if let Some(token) = token {
        builder = builder.header("authorization", format!("Bearer {token}"));
    }
    for (name, value) in extra {
        builder = builder.header(*name, *value);
    }
    let body = match body {
        Some(body) => {
            builder = builder.header("content-type", "application/json");
            Body::from(body.to_string())
        }
        None => Body::empty(),
    };
    let mut request = builder.body(body).unwrap();
    request
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 40_000))));
    request
}

pub(super) struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub messages: Vec<Value>,
}

impl Reply {
    pub fn result(&self) -> &Value {
        self.messages
            .iter()
            .find_map(|m| m.get("result"))
            .unwrap_or(&Value::Null)
    }

    pub fn error_code(&self) -> Option<i64> {
        self.messages
            .iter()
            .find_map(|m| m.pointer("/error/code"))
            .and_then(Value::as_i64)
    }
}

fn data_of(frame: &str) -> Option<Value> {
    let data: Vec<&str> = frame
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim_start)
        .collect();
    serde_json::from_str(&data.join("\n")).ok()
}

fn is_response(message: &Value) -> bool {
    message.get("id").is_some()
        && (message.get("result").is_some() || message.get("error").is_some())
}

/// Reads a reply: a JSON body whole, an event stream until the first JSON-RPC response.
pub(super) async fn read(response: axum::response::Response) -> Reply {
    let (parts, mut body) = response.into_parts();
    let is_stream = parts
        .headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));
    let mut messages = Vec::new();
    let read = async {
        if is_stream {
            let mut buffer = String::new();
            while let Some(frame) = body.frame().await {
                let Ok(frame) = frame else { break };
                let Some(data) = frame.data_ref() else {
                    continue;
                };
                buffer.push_str(&String::from_utf8_lossy(data));
                while let Some(end) = buffer.find("\n\n") {
                    let frame: String = buffer.drain(..end + 2).collect();
                    if let Some(message) = data_of(&frame) {
                        let done = is_response(&message);
                        messages.push(message);
                        if done {
                            return;
                        }
                    }
                }
            }
        } else {
            let bytes = body
                .collect()
                .await
                .map(|c| c.to_bytes())
                .unwrap_or_default();
            if let Ok(value) = serde_json::from_slice::<Value>(&bytes) {
                messages.push(value);
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(10), read)
        .await
        .ok();
    Reply {
        status: parts.status,
        headers: parts.headers,
        messages,
    }
}

pub(super) async fn send(rig: &Rig, request: Request<Body>) -> Reply {
    let response = rig.router.clone().oneshot(request).await.unwrap();
    read(response).await
}

pub(super) fn initialize_body(version: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": {"name": "suite", "version": "1"},
        },
    })
}

pub(super) fn rpc_body(id: i64, method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

/// Opens a stateful session and sends `notifications/initialized`; returns the session id.
pub(super) async fn open_session(rig: &Rig, path: &str, token: &str) -> String {
    let reply = send(
        rig,
        request(
            "POST",
            path,
            Some(token),
            &[],
            Some(&initialize_body("2025-06-18")),
        ),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{:?}", reply.messages);
    let sid = reply
        .headers
        .get("mcp-session-id")
        .expect("a session id")
        .to_str()
        .unwrap()
        .to_owned();
    let initialized = send(
        rig,
        request(
            "POST",
            path,
            Some(token),
            &[
                ("mcp-session-id", &sid),
                ("mcp-protocol-version", "2025-06-18"),
            ],
            Some(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"})),
        ),
    )
    .await;
    assert_eq!(initialized.status, StatusCode::ACCEPTED);
    sid
}

/// What `tools/call` handed the use case of the request meta, and the reply body.
pub(super) struct StubFlowsMeta {
    pub debug: bool,
    pub traced: bool,
    pub body: Vec<Value>,
}
