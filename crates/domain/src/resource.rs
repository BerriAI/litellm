//! Resource kinds and typed references used by limits and authorization (spec §6.4, §8.18.1).

use std::fmt;

use serde::{Deserialize, Serialize};
use ulid::Ulid;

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

persisted_names!(ResourceKind, as_str, {
    ModelGroup => "model_group",
    McpServer => "mcp_server",
    McpTool => "mcp_tool",
    SearchTool => "search_tool",
    VectorStore => "vector_store",
    Guardrail => "guardrail",
    Agent => "agent",
    Passthrough => "passthrough",
    Container => "container",
    SandboxProfile => "sandbox_profile",
});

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

    /// Rebuilds a reference from its persisted `kind` and `id` columns.
    pub fn from_parts(kind: ResourceKind, id: Ulid) -> ResourceRef {
        match kind {
            ResourceKind::ModelGroup => ResourceRef::ModelGroup(ModelGroupId::new(id)),
            ResourceKind::McpServer => ResourceRef::McpServer(McpServerId::new(id)),
            ResourceKind::McpTool => ResourceRef::McpTool(McpToolId::new(id)),
            ResourceKind::SearchTool => ResourceRef::SearchTool(SearchToolId::new(id)),
            ResourceKind::VectorStore => ResourceRef::VectorStore(VectorStoreId::new(id)),
            ResourceKind::Guardrail => ResourceRef::Guardrail(GuardrailId::new(id)),
            ResourceKind::Agent => ResourceRef::Agent(AgentId::new(id)),
            ResourceKind::Passthrough => ResourceRef::Passthrough(PassthroughEndpointId::new(id)),
            ResourceKind::Container => ResourceRef::Container(ContainerId::new(id)),
            ResourceKind::SandboxProfile => ResourceRef::SandboxProfile(SandboxProfileId::new(id)),
        }
    }

    pub fn id(&self) -> Ulid {
        match self {
            ResourceRef::ModelGroup(id) => id.ulid(),
            ResourceRef::McpServer(id) => id.ulid(),
            ResourceRef::McpTool(id) => id.ulid(),
            ResourceRef::SearchTool(id) => id.ulid(),
            ResourceRef::VectorStore(id) => id.ulid(),
            ResourceRef::Guardrail(id) => id.ulid(),
            ResourceRef::Agent(id) => id.ulid(),
            ResourceRef::Passthrough(id) => id.ulid(),
            ResourceRef::Container(id) => id.ulid(),
            ResourceRef::SandboxProfile(id) => id.ulid(),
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
    Guardrail(GuardrailId),
    Agent(AgentId),
    SandboxProfile(SandboxProfileId),
}
