//! The A2A routes (design §8.23.7, plan Task 30): the agent card the gateway shows for an agent
//! and the JSON-RPC endpoint that forwards to it. Every route authenticates as an inference
//! caller; the agent behind a path the caller may not reach does not exist for it.

mod routes;
pub(crate) mod rpc;

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::Request;
use axum::middleware::Next;
use axum::response::Response;
use axum::routing::{get, post};
use http::HeaderValue;
use litellm_app::agents::AgentCalls;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_domain::ids::RequestId;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use ulid::Ulid;
use url::Url;

use crate::client_ip::TrustedProxies;
use crate::request_log_mw::LogEdge;

const X_REQUEST_ID: &str = "x-request-id";

pub struct A2aApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub service: Arc<S>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
    /// Where clients reach the gateway; the card of an agent names `{base}/a2a/{agent}`.
    pub public_base_url: Url,
    pub max_body_bytes: usize,
    /// How often an idle event stream gets a comment line; `None` sends none.
    pub sse_keepalive: Option<Duration>,
    /// The calls run here, so that shutdown waits for what is in flight.
    pub tasks: TaskTracker,
    /// The parent of every call's cancellation token.
    pub shutdown: CancellationToken,
    /// The request log (design §8.26): every card and call gets a record of the `a2a` surface.
    pub request_log: Option<Arc<litellm_app::request_log::RequestLogHook>>,
}

/// The route an agent call is authenticated under: a key's route allowlist, the platform's
/// admin-only routes and the harness rule are judged against it, whichever path carried the call.
pub(crate) const ROUTE: &str = "/a2a";

const CARD_PATHS: [&str; 2] = [
    "/a2a/{agent}/.well-known/agent-card.json",
    "/a2a/{agent}/.well-known/agent.json",
];
const INVOKE_PATHS: [&str; 3] = [
    "/a2a/{agent}",
    "/a2a/{agent}/message/send",
    "/v1/a2a/{agent}/message/send",
];

pub fn router<A, S>(api: A2aApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: AgentCalls,
{
    let log = api
        .request_log
        .clone()
        .map(|hook| LogEdge::new(hook, api.trusted_proxies.clone()));
    let router = CARD_PATHS.into_iter().fold(Router::new(), |router, path| {
        router.route(path, get(routes::card::<A, S>))
    });
    let router = INVOKE_PATHS
        .into_iter()
        .fold(router, |router, path| {
            router.route(path, post(routes::invoke::<A, S>))
        })
        .with_state(Arc::new(api))
        .layer(axum::middleware::from_fn(stamp_request_id));
    crate::request_log_mw::attach(router, log)
}

/// Every answer names the request that produced it, as the other data-plane routes do; the
/// request log reads the id from there.
async fn stamp_request_id(req: Request, next: Next) -> Response {
    let mut response = next.run(req).await;
    if !response.headers().contains_key(X_REQUEST_ID) {
        if let Ok(value) = HeaderValue::from_str(&RequestId::from_ulid(Ulid::new()).to_string()) {
            response.headers_mut().insert(X_REQUEST_ID, value);
        }
    }
    response
}
