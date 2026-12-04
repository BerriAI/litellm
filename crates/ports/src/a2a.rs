//! The gateway's outbound A2A client (design §8.23.7): card fetch, JSON-RPC calls and SSE streams
//! to a registered agent. Every connection passes the URL policy and is bound to the origin of
//! the registered address, so a credential never travels to an address the agent's card names.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use crate::platform::NetworkScope;
use crate::provider::AwsCredentials;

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
    fn fetch_card<'a>(
        &'a self,
        backend: &'a AgentBackend,
    ) -> BoxFuture<'a, Result<Value, A2aError>>;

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

/// What a bridge sends to a backend that is not an A2A server: the text of one message and the
/// operator-configured parameters of the agent. Nothing a client sent besides the text and the
/// session id reaches the backend.
pub struct BridgeRequest<'a> {
    pub backend: &'a BridgeBackend,
    /// The operator's parameters of the agent (`limit_policy.bridge`): the assistant, flow,
    /// endpoint or runtime the agent stands for. A client cannot set or override any of them.
    pub params: &'a serde_json::Map<String, Value>,
    pub text: &'a str,
    /// The conversation id of the message, scoped to the calling key by the gateway.
    pub session: Option<&'a str>,
    /// The id of the gateway request, for the ids a backend asks a caller to supply.
    pub request_id: &'a str,
}

/// How a bridge authenticates to its backend, resolved by the gateway for the origin the bridge
/// names in [`AgentBridge::credential_origin`].
pub enum BridgeCredential {
    None,
    /// The header the credential injects. A bridge either sends it as it is or, when the
    /// backend takes the secret in a token exchange, reads the value as that secret.
    Header {
        name: String,
        value: SecretValue,
    },
    AwsSigV4(Arc<dyn AwsCredentials>),
}

/// A registered bridge agent as its bridge reaches it. `headers` are composed by the gateway
/// (static headers, allowed client headers, identity headers) and never hold the credential.
pub struct BridgeBackend {
    pub url: Option<Url>,
    pub network: NetworkScope,
    pub headers: Vec<(String, SecretValue)>,
    pub credential: BridgeCredential,
    pub timeout: Duration,
    pub binding: String,
}

/// What a backend answered: the text of its answer and, when the platform reports it, the tokens
/// it counted. A call settles from the reported usage; without it the gateway estimates from the
/// text and records the settlement as estimated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeReply {
    pub text: String,
    pub usage: Option<BridgeUsage>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BridgeUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// A configuration of a bridge agent a call cannot be served with. The text is fixed and carries
/// no value of the configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct BridgeConfigError(pub &'static str);

/// An agent platform with its own wire protocol (`backend_kind`), served as an A2A agent.
pub trait AgentBridge: Send + Sync {
    /// The `backend_kind` this bridge serves.
    fn kind(&self) -> &'static str;

    /// Whether `params` and `url` name everything a call needs; checked before a call is admitted.
    fn validate(
        &self,
        params: &serde_json::Map<String, Value>,
        url: Option<&Url>,
    ) -> Result<(), BridgeConfigError>;

    /// The origin (`scheme://host:port`) the agent's credential is resolved for and may be sent
    /// to: the host the secret is presented to, which is not always the host that runs the agent.
    fn credential_origin(
        &self,
        params: &serde_json::Map<String, Value>,
        url: Option<&Url>,
    ) -> Option<String>;

    /// Whether the gateway alone sets the header `name` of a request to this platform, so a header
    /// of that name an operator or a client lists is not sent.
    fn reserves(&self, _name: &str) -> bool {
        false
    }

    /// One call: the text in, the answer's text out.
    fn call<'a>(
        &'a self,
        request: BridgeRequest<'a>,
    ) -> BoxFuture<'a, Result<BridgeReply, A2aError>>;
}
