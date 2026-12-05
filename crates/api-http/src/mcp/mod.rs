//! Downstream MCP over HTTP (design §8.10.5, D13; plan P7 Tasks 21 and 22): the route set of the
//! gateway, authentication in front of every route, host and origin validation, the protocol
//! version policy and the message limits.
//!
//! This crate holds no port and no infrastructure type. The session manager is a type parameter
//! (rmcp's `SessionManager`) and so is the layer around the stateful service, which the server
//! assembly fills with the ownership layer; everything the requests need from the application
//! arrives through [`litellm_app::mcp::session::McpFlows`].

pub mod handler;
pub mod legacy;
pub mod peer;
pub mod policy;
pub mod public;
pub mod rest;
pub mod routes;
pub mod stateless;

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use bytes::Bytes;
use http_body_util::Full;
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::session::McpFlows;
use litellm_domain::mcp::session::RouteScope;
use rmcp::transport::StreamableHttpServerConfig;
use rmcp::transport::StreamableHttpService;
use rmcp::transport::streamable_http_server::SessionManager;
use rmcp::transport::streamable_http_server::session::SessionStore;
use rmcp::transport::streamable_http_server::session::never::NeverSessionManager;
use tokio_util::sync::CancellationToken;
use tower::{Layer, Service};

use crate::client_ip::TrustedProxies;
pub use handler::GatewayHandler;
pub use policy::{Capability, DownstreamTransport, HostOriginPolicy, McpLimits, ProtocolPolicy};
use routes::McpHttp;
use stateless::{Backend, ResponseBody, ServiceBackend};

/// The caller of one request and the scope of its route, placed in the request extensions for the
/// handler of the protocol service to read.
#[derive(Clone)]
pub struct Authenticated {
    pub principal: McpPrincipal,
    pub scope: RouteScope,
    /// The client address the request was authorized for, which authorization depends on for
    /// internal-only servers.
    pub client_ip: std::net::IpAddr,
}

/// Everything the MCP routes take from the bootstrap configuration.
#[derive(Debug, Clone)]
pub struct McpHttpConfig {
    pub host_origin: HostOriginPolicy,
    pub protocol: ProtocolPolicy,
    pub limits: McpLimits,
    /// The public base URL of the gateway; the `WWW-Authenticate` challenge points at the
    /// protected resource metadata below it (RFC 9728). `None` leaves the challenge bare.
    pub public_base_url: Option<String>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
    pub sse_keep_alive: Option<Duration>,
    pub sse_retry: Option<Duration>,
    /// Cancelled when the server shuts down: the streams of both services end with it.
    pub shutdown: CancellationToken,
    /// Where the `initialize` parameters of a session are kept so that any instance can restore
    /// the session; the stateful service only.
    pub session_store: Option<Arc<dyn SessionStore>>,
    /// The legacy SSE sessions this instance holds; the server keeps the same handle to deliver
    /// messages other instances forward.
    pub legacy: Arc<legacy::LegacySessions>,
    /// The cross-instance relay of legacy SSE; without one a message that lands on another
    /// instance is 404.
    pub relay: Option<Arc<dyn litellm_app::mcp::session::LegacyRelay>>,
    /// The clients of the sessions with a call in flight, which the upstream servers of those
    /// calls may ask for sampling, elicitation and roots; without one such requests find no client.
    pub peers: Option<Arc<litellm_app::mcp::features::PeerRegistry>>,
    /// Serves `resources/subscribe`, `resources/unsubscribe` and `logging/setLevel`; without it those
    /// methods are not served and their capabilities are not advertised.
    pub sessions: Option<Arc<dyn litellm_app::mcp::features::SessionFlows>>,
}

/// What every protocol service of the gateway shares: the message limit, the shutdown, and rmcp's
/// own host and origin checks switched off (the routes check them once).
pub(crate) fn base_service_config(
    max_message_bytes: usize,
    shutdown: &CancellationToken,
) -> StreamableHttpServerConfig {
    StreamableHttpServerConfig::default()
        .with_cancellation_token(shutdown.child_token())
        .with_max_request_body_bytes(max_message_bytes)
        .disable_allowed_hosts()
        .disable_allowed_origins()
}

fn service_config(config: &McpHttpConfig, legacy_session_mode: bool) -> StreamableHttpServerConfig {
    base_service_config(config.limits.max_message_bytes, &config.shutdown)
        .with_legacy_session_mode(legacy_session_mode)
        .with_json_response(!legacy_session_mode)
        .with_sse_keep_alive(config.sse_keep_alive)
        .with_sse_retry(config.sse_retry)
}

/// The MCP routes: `/mcp`, `/mcp/`, `/mcp/{server}`, `/mcp/{server}/mcp`, `/{server}/mcp`,
/// `/toolset/{name}/mcp`, `/mcp/proxy` and `/mcp/enabled`.
///
/// `manager` serves the stateful path, wrapped in `session_layer`; the stateless path serves
/// every request that carries no session and is not an `initialize`, and never touches the
/// session store. Host, origin and protocol version are checked here once; rmcp's own checks are
/// switched off so that one implementation decides.
pub fn router<F, M, L>(
    flows: Arc<F>,
    manager: Arc<M>,
    session_layer: L,
    config: McpHttpConfig,
) -> Router
where
    F: McpFlows,
    M: SessionManager,
    L: Layer<StreamableHttpService<GatewayHandler<F>, M>>,
    L::Service: Service<
            http::Request<Full<Bytes>>,
            Response = http::Response<ResponseBody>,
            Error = std::convert::Infallible,
        > + Clone
        + Send
        + Sync
        + 'static,
    <L::Service as Service<http::Request<Full<Bytes>>>>::Future: Send,
{
    let handler = {
        let flows = flows.clone();
        let protocol = config.protocol.clone();
        let peers = config.peers.clone();
        let sessions = config.sessions.clone();
        move || {
            Ok(GatewayHandler::new(flows.clone(), protocol.clone())
                .with_peers(peers.clone())
                .with_sessions(sessions.clone()))
        }
    };
    let mut stateful_config = service_config(&config, true);
    stateful_config.session_store = config.session_store.clone();
    let stateful = StreamableHttpService::new(handler.clone(), manager, stateful_config);
    let stateless = StreamableHttpService::new(
        handler,
        Arc::new(NeverSessionManager::default()),
        service_config(&config, false),
    );
    let stateful: Arc<dyn Backend> = Arc::new(ServiceBackend::new(session_layer.layer(stateful)));
    let stateless: Arc<dyn Backend> = Arc::new(ServiceBackend::new(stateless));
    routes::routes(Arc::new(McpHttp {
        flows,
        config,
        stateful,
        stateless,
    }))
}
