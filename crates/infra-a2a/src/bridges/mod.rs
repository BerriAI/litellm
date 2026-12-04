//! The agent platforms that do not speak A2A (design §8.23.7, bridge agents): LangGraph,
//! LangFlow, Databricks agents, watsonx Orchestrate and Bedrock AgentCore. A bridge turns the text
//! of one A2A message into the platform's own call and the platform's answer into text.
//!
//! What a bridge may send is fixed by the registration: the backend address, the operator's
//! parameters (`limit_policy.bridge`) and the credential. A client contributes the text of its
//! message and, scoped to its key, the conversation id, and nothing else.

mod agentcore;
mod databricks_agent;
mod langflow;
mod langgraph;
mod watsonx_orchestrate;

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use litellm_ports::a2a::{
    A2aError, AgentBridge, BridgeBackend, BridgeConfigError, BridgeCredential,
};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value};
use url::Url;

use crate::client::HttpA2aClient;

pub use agentcore::AgentCoreBridge;
pub use databricks_agent::DatabricksAgentBridge;
pub use langflow::LangflowBridge;
pub use langgraph::LanggraphBridge;
pub use watsonx_orchestrate::WatsonxOrchestrateBridge;

/// Every bridge, over one outbound client.
pub fn all(client: &Arc<HttpA2aClient>) -> Vec<Arc<dyn AgentBridge>> {
    vec![
        Arc::new(LanggraphBridge::new(Arc::clone(client))),
        Arc::new(LangflowBridge::new(Arc::clone(client))),
        Arc::new(DatabricksAgentBridge::new(Arc::clone(client))),
        Arc::new(WatsonxOrchestrateBridge::new(Arc::clone(client))),
        Arc::new(AgentCoreBridge::new(Arc::clone(client))),
    ]
}

/// Longest wait between two polls of a run, and the polls a run gets, unless a test shortens them.
pub(crate) const POLL_INTERVAL: Duration = Duration::from_secs(2);
pub(crate) const POLL_ATTEMPTS: u32 = 90;

/// A parameter that must be a non-empty string.
pub(crate) fn text_param<'a>(params: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    params
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

pub(crate) fn require_param<'a>(
    params: &'a Map<String, Value>,
    key: &str,
    problem: &'static str,
) -> Result<&'a str, BridgeConfigError> {
    text_param(params, key).ok_or(BridgeConfigError(problem))
}

pub(crate) fn require_url(url: Option<&Url>) -> Result<&Url, BridgeConfigError> {
    url.ok_or(BridgeConfigError("the agent has no backend address"))
}

/// `base` with `segments` appended to its path, each percent-encoded as one segment. The query
/// and fragment of the registered address are dropped.
pub(crate) fn with_segments(base: &Url, segments: &[&str]) -> Url {
    let mut url = base.clone();
    url.set_query(None);
    url.set_fragment(None);
    if let Ok(mut path) = url.path_segments_mut() {
        path.pop_if_empty().extend(segments);
    }
    url
}

pub(crate) fn origin_text(url: &Url) -> String {
    format!(
        "{}://{}:{}",
        url.scheme(),
        url.host_str().unwrap_or_default(),
        url.port_or_known_default().unwrap_or_default()
    )
}

pub(crate) fn json_bytes(value: &Value) -> Result<Bytes, A2aError> {
    serde_json::to_vec(value)
        .map(Bytes::from)
        .map_err(|_| A2aError::Malformed)
}

/// The JSON object a platform answered with; anything else is not an answer.
pub(crate) fn json_object(body: &[u8]) -> Result<Map<String, Value>, A2aError> {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(A2aError::Malformed),
    }
}

pub(crate) fn http_backend(backend: &BridgeBackend) -> Result<&Url, A2aError> {
    backend.url.as_ref().ok_or(A2aError::Refused)
}

/// The header a header-credentialed backend takes its credential in. A signing credential is
/// not one a backend of this kind can be given.
pub(crate) fn credential_headers(
    backend: &BridgeBackend,
) -> Result<Vec<(String, SecretValue)>, A2aError> {
    match &backend.credential {
        BridgeCredential::Header { name, value } => Ok(vec![(name.clone(), value.clone())]),
        BridgeCredential::None => Ok(Vec::new()),
        BridgeCredential::AwsSigV4(_) => Err(A2aError::Refused),
    }
}
