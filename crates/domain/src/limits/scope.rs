//! The entity a limit is attached to; carried by domain errors.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::resource::ResourceRef;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeKind {
    Key,
    Project,
    Team,
    Membership,
    Org,
    EndUser,
    Tag,
    ModelGroup,
    AgentSession,
    McpServer,
    ShadowEvalJob,
    EnqueuedTokens,
}

persisted_names!(ScopeKind, as_str, {
    Key => "key",
    Project => "project",
    Team => "team",
    Membership => "membership",
    Org => "org",
    EndUser => "end_user",
    Tag => "tag",
    ModelGroup => "model_group",
    AgentSession => "agent_session",
    McpServer => "mcp_server",
    ShadowEvalJob => "shadow_eval_job",
    EnqueuedTokens => "enqueued_tokens",
});

impl fmt::Display for ScopeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The owner a limit belongs to and, for a per-resource budget (`LimitPolicy::resource_budgets`),
/// the resource it is spent on; `resource` is `None` for the owner's own budget or rate limit.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitScope {
    pub kind: ScopeKind,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<ResourceRef>,
}

impl LimitScope {
    /// The owner's own limit.
    pub fn owner(kind: ScopeKind, id: impl Into<String>) -> LimitScope {
        LimitScope {
            kind,
            id: id.into(),
            resource: None,
        }
    }

    /// The owner's budget for one resource.
    pub fn with_resource(self, resource: ResourceRef) -> LimitScope {
        LimitScope {
            resource: Some(resource),
            ..self
        }
    }

    /// Whether this scope's account counts an operation on `resource` whose parent resource is
    /// `parent`: an owner scope counts every operation, a resource scope the operations on its
    /// own resource and the operations whose parent resource it is, so a budget on an MCP server
    /// counts the calls of the server's tools (§8.2 covers rule, §8.10.8, user ruling 35).
    pub fn covers(&self, resource: ResourceRef, parent: Option<ResourceRef>) -> bool {
        self.resource
            .is_none_or(|own| own == resource || parent == Some(own))
    }
}

impl fmt::Display for LimitScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.kind, self.id)?;
        match &self.resource {
            Some(resource) => write!(f, " on {resource}"),
            None => Ok(()),
        }
    }
}
