//! The gateway's outbound A2A client (design §8.23.7): card fetch, JSON-RPC calls and SSE streams
//! to a registered agent. Every connection passes the URL policy and is bound to the origin of
//! the registered address, so a credential never travels to an address the agent's card names.

use std::time::Duration;

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use crate::platform::NetworkScope;

/// A registered agent as the client reaches it. `url` is the registered backend address and the
/// only origin any request of this backend may go to. `headers` are already composed by the
/// gateway (static headers, credential, identity headers); the client adds nothing to them.
pub struct AgentBackend {
    pub url: Url,
    pub network: NetworkScope,
    pub headers: Vec<(String, SecretValue)>,
    pub timeout: Duration,
    pub binding: String,
}

/// One JSON-RPC 2.0 request. `method` is the wire name the agent speaks (the 0.3 slash form or
/// the 1.0 PascalCase form).
#[derive(Debug, Clone, PartialEq)]
pub struct RpcCall {
    pub id: Value,
    pub method: String,
    pub params: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Why a call produced no usable answer. No variant carries an address or a credential.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum A2aError {
    #[error("the destination is refused by the outbound policy")]
    Refused,
    #[error("the destination could not be reached")]
    Unreachable,
    #[error("the destination did not answer in time")]
    Timeout,
    #[error("the agent answered with status {status}")]
    Status { status: u16 },
    #[error("the answer is larger than the limit")]
    TooLarge,
    #[error("the answer is not a valid a2a message")]
    Malformed,
}

pub trait A2aClient: Send + Sync {
    /// The agent card, probing the standard path, the previous path and the Foundry path in
    /// that order and returning the first that answers 2xx with a JSON object.
    fn fetch_card<'a>(&'a self, backend: &'a AgentBackend) -> BoxFuture<'a, Result<Value, A2aError>>;

    /// A JSON-RPC call to `endpoint`, with the response body of the agent returned whole (a
    /// JSON-RPC error object is an answer, not an `A2aError`).
    fn send<'a>(
        &'a self,
        backend: &'a AgentBackend,
        endpoint: &'a Url,
        call: &'a RpcCall,
    ) -> BoxFuture<'a, Result<Value, A2aError>>;

    /// A JSON-RPC call whose answer is an SSE stream. An error item is the last item.
    fn stream<'a>(
        &'a self,
        backend: &'a AgentBackend,
        endpoint: &'a Url,
        call: &'a RpcCall,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<SseEvent, A2aError>>, A2aError>>;

    /// Like `send` with its own `timeout`, for the methods the gateway forwards as they are.
    fn forward<'a>(
        &'a self,
        backend: &'a AgentBackend,
        endpoint: &'a Url,
        call: &'a RpcCall,
        timeout: Duration,
    ) -> BoxFuture<'a, Result<Value, A2aError>>;
}

/// How long a call to an agent may take when the agent configures no timeout of its own.
pub const DEFAULT_AGENT_TIMEOUT: Duration = Duration::from_secs(6000);
