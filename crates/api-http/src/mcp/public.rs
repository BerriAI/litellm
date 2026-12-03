//! The public catalog routes of the data plane (design §8.10.15, OD-12): `/registry.json` in the
//! MCP registry format and `/public/mcp_hub`, the same data as a flat list. Neither needs
//! authentication; both are limited per client address and answer `404` while the catalog is off,
//! so a gateway that does not publish one is indistinguishable from one without the route. The
//! client address is the one the trusted proxy logic resolved, so a forwarding header of an
//! untrusted peer never picks the bucket.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::{FromRequestParts, State};
use axum::response::Response;
use axum::routing::get;
use http::StatusCode;
use http::request::Parts;
use litellm_app::mcp::public_registry::{PublicRegistryFlows, RegistryError};
use serde::Serialize;
use serde_json::Value;

use crate::admin::shape;
use crate::session::{PublicEdge, error_reply, json_reply, public_context};

/// A remote of a registry entry: how a client reaches the server.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpRegistryRemote {
    #[serde(rename = "type")]
    pub kind: String,
    pub url: String,
}

/// An entry of the public registry in the MCP registry `server.json` shape.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpRegistryEntry {
    #[serde(rename = "$schema")]
    pub schema: String,
    pub name: String,
    pub description: String,
    pub version: String,
    pub remotes: Vec<McpRegistryRemote>,
}

/// The public registry document, `{"servers": [...]}`. The application layer builds the document;
/// this shape names what it holds.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpRegistryDocument {
    pub servers: Vec<McpRegistryEntry>,
}

/// An entry of the flat public hub list: `url` is the first remote of the registry entry.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpHubItem {
    #[schema(value_type = Option<String>)]
    pub name: Value,
    #[schema(value_type = Option<String>)]
    pub description: Value,
    #[schema(value_type = Option<String>)]
    pub url: Value,
}

/// The public hub list, the registry's data as a flat list.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpHubReply {
    pub items: Vec<McpHubItem>,
}

/// Requests one client address may make per window.
#[derive(Debug, Clone, Copy)]
pub struct PublicRateLimit {
    pub requests: u32,
    pub window: Duration,
}

/// A fixed-window counter per client address. The table is bounded: when it is full of live
/// windows a new address is refused rather than the table grown.
pub struct IpLimiter {
    limit: PublicRateLimit,
    capacity: usize,
    windows: Mutex<HashMap<IpAddr, (Instant, u32)>>,
}

impl IpLimiter {
    pub fn new(limit: PublicRateLimit, capacity: usize) -> IpLimiter {
        IpLimiter {
            limit,
            capacity,
            windows: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn admit(&self, ip: IpAddr, now: Instant) -> bool {
        let mut windows = self.windows.lock().unwrap_or_else(PoisonError::into_inner);
        if windows.len() >= self.capacity {
            windows.retain(|_, (start, _)| now.duration_since(*start) < self.limit.window);
        }
        if !windows.contains_key(&ip) && windows.len() >= self.capacity {
            return false;
        }
        let entry = windows.entry(ip).or_insert((now, 0));
        if now.duration_since(entry.0) >= self.limit.window {
            *entry = (now, 0);
        }
        if entry.1 >= self.limit.requests {
            return false;
        }
        entry.1 += 1;
        true
    }
}

struct PublicState<S> {
    service: Arc<S>,
    limiter: Arc<IpLimiter>,
    edge: PublicEdge,
}

impl<S> Clone for PublicState<S> {
    fn clone(&self) -> Self {
        PublicState {
            service: Arc::clone(&self.service),
            limiter: Arc::clone(&self.limiter),
            edge: self.edge.clone(),
        }
    }
}

pub fn router<S: PublicRegistryFlows>(
    service: Arc<S>,
    limiter: Arc<IpLimiter>,
    edge: PublicEdge,
) -> Router {
    Router::new()
        .route("/registry.json", get(registry::<S>))
        .route("/public/mcp_hub", get(hub::<S>))
        .with_state(PublicState {
            service,
            limiter,
            edge,
        })
}

/// Admits the request of the resolved client address or answers `429`.
struct Admitted;

impl<S: Send + Sync + 'static> FromRequestParts<PublicState<S>> for Admitted {
    type Rejection = Response;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &PublicState<S>,
    ) -> Result<Admitted, Response> {
        admit_public(parts, &state.edge, &state.limiter)
            .map(|()| Admitted)
            .map_err(|refused| *refused)
    }
}

/// Counts the request against the limiter of its resolved client address: `Ok` while the address
/// is inside its window, the `429` reply (with `Retry-After`) when it is not. Every unauthenticated
/// catalog route takes its admission here.
pub(crate) fn admit_public(
    parts: &Parts,
    edge: &PublicEdge,
    limiter: &IpLimiter,
) -> Result<(), Box<Response>> {
    let ctx = public_context(parts, edge, parts.uri.path())?;
    if limiter.admit(ctx.client_ip, Instant::now()) {
        Ok(())
    } else {
        let mut reply = error_reply(StatusCode::TOO_MANY_REQUESTS, "rate_limited");
        reply.headers_mut().insert(
            http::header::RETRY_AFTER,
            http::HeaderValue::from(limiter.limit.window.as_secs().max(1)),
        );
        Err(Box::new(reply))
    }
}

async fn document<S: PublicRegistryFlows>(service: &S) -> Result<Value, Box<Response>> {
    service.registry().await.map_err(|error| {
        Box::new(match error {
            RegistryError::Disabled => error_reply(StatusCode::NOT_FOUND, "not_found"),
            RegistryError::Unavailable => {
                error_reply(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable")
            }
        })
    })
}

async fn registry<S: PublicRegistryFlows>(
    State(st): State<PublicState<S>>,
    _admitted: Admitted,
) -> Response {
    match document(st.service.as_ref()).await {
        Ok(body) => json_reply(StatusCode::OK, &body),
        Err(reply) => *reply,
    }
}

async fn hub<S: PublicRegistryFlows>(
    State(st): State<PublicState<S>>,
    _admitted: Admitted,
) -> Response {
    let body = match document(st.service.as_ref()).await {
        Ok(body) => body,
        Err(reply) => return *reply,
    };
    let field = |server: &Value, name: &str| server.get(name).cloned().unwrap_or(Value::Null);
    let items: Vec<McpHubItem> = body
        .get("servers")
        .and_then(Value::as_array)
        .map(|servers| {
            servers
                .iter()
                .map(|server| McpHubItem {
                    name: field(server, "name"),
                    description: field(server, "description"),
                    url: server
                        .pointer("/remotes/0/url")
                        .cloned()
                        .unwrap_or(Value::Null),
                })
                .collect()
        })
        .unwrap_or_default();
    json_reply(StatusCode::OK, &shape(&McpHubReply { items }))
}
