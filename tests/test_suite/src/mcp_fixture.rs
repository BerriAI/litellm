//! Local MCP upstream servers for the upstream-client tests. `FakeMcpUpstream` is an rmcp
//! streamable HTTP server (D2: a protocol peer, never a provider business response).

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use rmcp::ErrorData as McpError;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, InitializeRequestParams,
    InitializeResult, ListToolsResult, PaginatedRequestParams, ServerCapabilities,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::{StreamableHttpServerConfig, StreamableHttpService};
use serde_json::json;
use url::Url;

use crate::SupportError;

#[derive(Debug, Clone, Default)]
pub struct FakeMcpConfig {
    pub required_authorization: Option<String>,
    pub stateful: bool,
}

#[derive(Debug, Default)]
pub struct FakeMcpState {
    initializes: AtomicUsize,
    authorizations: Mutex<Vec<Option<String>>>,
}

#[derive(Clone)]
struct FakeHandler {
    state: Arc<FakeMcpState>,
}

fn tools() -> serde_json::Value {
    json!(["echo", "whoami"].map(|name| json!({
        "name": name,
        "description": format!("fake {name}"),
        "inputSchema": {"type": "object"},
    })))
}

impl ServerHandler for FakeHandler {
    fn get_info(&self) -> InitializeResult {
        InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<InitializeResult, McpError> {
        context.peer.set_peer_info(request.clone());
        self.state.initializes.fetch_add(1, Ordering::SeqCst);
        self.negotiate_initialize(&request)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        serde_json::from_value(json!({ "tools": tools() }))
            .map_err(|e| McpError::internal_error(e.to_string(), None))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let text = match request.name.as_ref() {
            "echo" => request
                .arguments
                .as_ref()
                .and_then(|a| a.get("text"))
                .and_then(|t| t.as_str())
                .unwrap_or_default()
                .to_owned(),
            "whoami" => context
                .extensions
                .get::<axum::http::request::Parts>()
                .and_then(|p| p.headers.get(header::AUTHORIZATION))
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .to_owned(),
            other => {
                return Err(McpError::invalid_params(
                    format!("unknown tool {other}"),
                    None,
                ));
            }
        };
        Ok(CallToolResult::success(vec![ContentBlock::text(text)]).into())
    }
}

async fn record_and_authorize(
    State((state, required)): State<(Arc<FakeMcpState>, Option<String>)>,
    request: Request,
    next: Next,
) -> Response {
    let presented = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    if let Ok(mut log) = state.authorizations.lock() {
        log.push(presented.clone());
    }
    if let Some(required) = required
        && presented.as_deref() != Some(required.as_str())
    {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer realm=\"fake\"")],
        )
            .into_response();
    }
    next.run(request).await
}

pub struct FakeMcpUpstream {
    addr: SocketAddr,
    state: Arc<FakeMcpState>,
    task: tokio::task::JoinHandle<()>,
}

impl FakeMcpUpstream {
    pub async fn start(cfg: FakeMcpConfig) -> Result<FakeMcpUpstream, SupportError> {
        let listener = tokio::net::TcpListener::bind((IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).await?;
        let addr = listener.local_addr()?;
        let state = Arc::new(FakeMcpState::default());
        let handler_state = Arc::clone(&state);
        let mut config = StreamableHttpServerConfig::default();
        config.legacy_session_mode = cfg.stateful;
        config.sse_keep_alive = None;
        let service = StreamableHttpService::new(
            move || {
                Ok(FakeHandler {
                    state: Arc::clone(&handler_state),
                })
            },
            Arc::new(LocalSessionManager::default()),
            config,
        );
        let app =
            Router::new()
                .nest_service("/mcp", service)
                .layer(middleware::from_fn_with_state(
                    (Arc::clone(&state), cfg.required_authorization),
                    record_and_authorize,
                ));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("fake mcp upstream stopped: {err}");
            }
        });
        Ok(FakeMcpUpstream { addr, state, task })
    }

    pub fn url(&self) -> Result<Url, SupportError> {
        Url::parse(&format!("http://{}/mcp", self.addr))
            .map_err(|e| SupportError::Fixture(e.to_string()))
    }

    pub fn initialize_count(&self) -> usize {
        self.state.initializes.load(Ordering::SeqCst)
    }

    pub fn authorizations(&self) -> Vec<Option<String>> {
        self.state
            .authorizations
            .lock()
            .map(|log| log.clone())
            .unwrap_or_default()
    }
}

impl Drop for FakeMcpUpstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Serves `router` on a loopback port until the guard drops.
pub struct ServedRouter {
    addr: SocketAddr,
    task: tokio::task::JoinHandle<()>,
}

impl ServedRouter {
    pub async fn start(router: Router) -> Result<ServedRouter, SupportError> {
        let listener = tokio::net::TcpListener::bind((IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).await?;
        let addr = listener.local_addr()?;
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, router).await {
                eprintln!("served router stopped: {err}");
            }
        });
        Ok(ServedRouter { addr, task })
    }

    pub fn url(&self, path: &str) -> Result<Url, SupportError> {
        Url::parse(&format!("http://{}{path}", self.addr))
            .map_err(|e| SupportError::Fixture(e.to_string()))
    }
}

impl Drop for ServedRouter {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// What a [`HoldingMcpUpstream`] has seen of its tool `slow`.
#[derive(Debug, Default)]
pub struct HoldingState {
    started: AtomicUsize,
    completed: AtomicUsize,
    release: tokio::sync::Notify,
}

#[derive(Clone)]
struct HoldingHandler {
    state: Arc<HoldingState>,
}

impl ServerHandler for HoldingHandler {
    fn get_info(&self) -> InitializeResult {
        InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<InitializeResult, McpError> {
        context.peer.set_peer_info(request.clone());
        self.negotiate_initialize(&request)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        let tools = json!([{
            "name": "slow",
            "description": "holds until released",
            "inputSchema": {"type": "object"},
        }]);
        serde_json::from_value(json!({ "tools": tools }))
            .map_err(|e| McpError::internal_error(e.to_string(), None))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        if request.name.as_ref() != "slow" {
            return Err(McpError::invalid_params(
                format!("unknown tool {}", request.name),
                None,
            ));
        }
        self.state.started.fetch_add(1, Ordering::SeqCst);
        self.state.release.notified().await;
        self.state.completed.fetch_add(1, Ordering::SeqCst);
        Ok(CallToolResult::success(vec![ContentBlock::text("done")]).into())
    }
}

/// An rmcp streamable HTTP upstream with one tool, `slow`, that runs until the test releases it:
/// the in-flight tool call of the fault injection cases.
pub struct HoldingMcpUpstream {
    addr: SocketAddr,
    state: Arc<HoldingState>,
    task: tokio::task::JoinHandle<()>,
}

impl HoldingMcpUpstream {
    pub async fn start() -> Result<HoldingMcpUpstream, SupportError> {
        let listener = tokio::net::TcpListener::bind((IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).await?;
        let addr = listener.local_addr()?;
        let state = Arc::new(HoldingState::default());
        let handler_state = Arc::clone(&state);
        let mut config = StreamableHttpServerConfig::default();
        config.legacy_session_mode = true;
        config.sse_keep_alive = None;
        let service = StreamableHttpService::new(
            move || {
                Ok(HoldingHandler {
                    state: Arc::clone(&handler_state),
                })
            },
            Arc::new(LocalSessionManager::default()),
            config,
        );
        let app = Router::new().nest_service("/mcp", service);
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("holding mcp upstream stopped: {err}");
            }
        });
        Ok(HoldingMcpUpstream { addr, state, task })
    }

    pub fn url(&self) -> String {
        format!("http://{}/mcp", self.addr)
    }

    /// How many calls of `slow` have started.
    pub fn started(&self) -> usize {
        self.state.started.load(Ordering::SeqCst)
    }

    /// How many calls of `slow` ran to the end.
    pub fn completed(&self) -> usize {
        self.state.completed.load(Ordering::SeqCst)
    }

    /// Lets every waiting call of `slow` finish.
    pub fn release(&self) {
        self.state.release.notify_waiters();
    }
}

impl Drop for HoldingMcpUpstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}
