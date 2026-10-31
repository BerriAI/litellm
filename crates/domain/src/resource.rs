//! Resource kinds and typed references used by limits and authorization (spec §6.4, §8.18.1).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::ids::{
    AgentId, ContainerId, GuardrailId, McpServerId, McpToolId, ModelGroupId, PassthroughEndpointId,
    SandboxProfileId, SearchToolId, VectorStoreId,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceKind {
    ModelGroup,
    McpServer,
    McpTool,
    SearchTool,
    VectorStore,
    Guardrail,
    Agent,
    Passthrough,
    Container,
    SandboxProfile,
}

impl ResourceKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ResourceKind::ModelGroup => "model_group",
            ResourceKind::McpServer => "mcp_server",
            ResourceKind::McpTool => "mcp_tool",
            ResourceKind::SearchTool => "search_tool",
            ResourceKind::VectorStore => "vector_store",
            ResourceKind::Guardrail => "guardrail",
            ResourceKind::Agent => "agent",
            ResourceKind::Passthrough => "passthrough",
            ResourceKind::Container => "container",
            ResourceKind::SandboxProfile => "sandbox_profile",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceRef {
    ModelGroup(ModelGroupId),
    McpServer(McpServerId),
    McpTool(McpToolId),
    SearchTool(SearchToolId),
    VectorStore(VectorStoreId),
    Guardrail(GuardrailId),
    Agent(AgentId),
    Passthrough(PassthroughEndpointId),
    Container(ContainerId),
    SandboxProfile(SandboxProfileId),
}

impl ResourceRef {
    pub fn kind(&self) -> ResourceKind {
        match self {
            ResourceRef::ModelGroup(_) => ResourceKind::ModelGroup,
            ResourceRef::McpServer(_) => ResourceKind::McpServer,
            ResourceRef::McpTool(_) => ResourceKind::McpTool,
            ResourceRef::SearchTool(_) => ResourceKind::SearchTool,
            ResourceRef::VectorStore(_) => ResourceKind::VectorStore,
            ResourceRef::Guardrail(_) => ResourceKind::Guardrail,
            ResourceRef::Agent(_) => ResourceKind::Agent,
            ResourceRef::Passthrough(_) => ResourceKind::Passthrough,
            ResourceRef::Container(_) => ResourceKind::Container,
            ResourceRef::SandboxProfile(_) => ResourceKind::SandboxProfile,
        }
    }
}

/// `<kind> <id>`, e.g. `model_group 01J...`.
impl fmt::Display for ResourceRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = self.kind().as_str();
        match self {
            ResourceRef::ModelGroup(id) => write!(f, "{kind} {id}"),
            ResourceRef::McpServer(id) => write!(f, "{kind} {id}"),
            ResourceRef::McpTool(id) => write!(f, "{kind} {id}"),
            ResourceRef::SearchTool(id) => write!(f, "{kind} {id}"),
            ResourceRef::VectorStore(id) => write!(f, "{kind} {id}"),
            ResourceRef::Guardrail(id) => write!(f, "{kind} {id}"),
            ResourceRef::Agent(id) => write!(f, "{kind} {id}"),
            ResourceRef::Passthrough(id) => write!(f, "{kind} {id}"),
            ResourceRef::Container(id) => write!(f, "{kind} {id}"),
            ResourceRef::SandboxProfile(id) => write!(f, "{kind} {id}"),
        }
    }
}

/// The call target of an endpoint (`CallEndpoint::target`, §8.18.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetRef {
    ModelGroup(ModelGroupId),
    SearchTool(SearchToolId),
    VectorStore(VectorStoreId),
    Passthrough(PassthroughEndpointId),
}
