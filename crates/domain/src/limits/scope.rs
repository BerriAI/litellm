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
}

impl ScopeKind {
    /// The snake_case name, identical to the serde spelling.
    pub fn as_str(&self) -> &'static str {
        match self {
            ScopeKind::Key => "key",
            ScopeKind::Project => "project",
            ScopeKind::Team => "team",
            ScopeKind::Membership => "membership",
            ScopeKind::Org => "org",
            ScopeKind::EndUser => "end_user",
            ScopeKind::Tag => "tag",
            ScopeKind::ModelGroup => "model_group",
            ScopeKind::AgentSession => "agent_session",
            ScopeKind::McpServer => "mcp_server",
            ScopeKind::ShadowEvalJob => "shadow_eval_job",
        }
    }
}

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
