//! Gemini managed agents (`/v1beta/agents`): a named custom agent kept on the Gemini side
//! (Python reference `litellm/llms/gemini/agents/transformation.py`, `litellm/types/agents.py`
//! `AgentCreateRequest`). Distinct from the A2A agent registry at `/v1/agents`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Extra;

/// `POST /v1beta/agents`. The gateway names the agent upstream, so `id` and `name` are only
/// parsed to be refused; every other field the Python reference forbids is left in `extra` and
/// refused too.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CreateRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_agent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent_config: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<String>,
    /// A string or an object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_environment: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Map<String, Value>>>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// An agent as Gemini returns it: `id` is its identifier, every other field is kept.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Agent {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// One version of an agent. `version` is the last segment of the upstream resource name
/// `agents/{agent}/versions/{version}`; the gateway rebuilds `agent` and `name` from it with its
/// own id.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentVersion {
    pub version: String,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `GET /v1beta/agents/{name}/versions`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentVersions {
    pub agent_versions: Vec<AgentVersion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_page_token: Option<String>,
}

/// The paging of a version listing: `page_size` and the upstream `page_token`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VersionsPage {
    pub page_size: Option<u32>,
    pub page_token: Option<String>,
}
