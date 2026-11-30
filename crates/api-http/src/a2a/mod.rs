//! The A2A routes (design §8.23.7, plan Task 30): the agent card the gateway shows for an agent
//! and the JSON-RPC endpoint that forwards to it. Every route authenticates as an inference
//! caller; the agent behind a path the caller may not reach does not exist for it.

mod routes;
mod rpc;

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::routing::{get, post};
use litellm_app::agents::AgentCalls;
use litellm_app::identity::api_auth::ApiAuthentication;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use url::Url;

use crate::client_ip::TrustedProxies;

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
}

const CARD_PATHS: [&str; 2] = [
    "/a2a/{agent}/.well-known/agent-card.json",
    "/a2a/{agent}/.well-known/agent.json",
];
/// A chat completion request whose `model` is `a2a/<agent>`: it enters the agent path (the same
/// lookup, authorization, admission and settlement as `message/send`). The shared `/v1/chat/completions`
/// route resolves model groups only and does not carry it.
const CHAT_PATH: &str = "/a2a-chat/v1/chat/completions";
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
    let router = CARD_PATHS.into_iter().fold(Router::new(), |router, path| {
        router.route(path, get(routes::card::<A, S>))
    });
    INVOKE_PATHS
        .into_iter()
        .fold(router, |router, path| {
            router.route(path, post(routes::invoke::<A, S>))
        })
        .route(CHAT_PATH, post(routes::chat::<A, S>))
        .with_state(Arc::new(api))
}
