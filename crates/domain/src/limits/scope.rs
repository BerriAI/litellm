//! The entity a limit is attached to; carried by domain errors.

use serde::{Deserialize, Serialize};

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

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LimitScope {
    pub kind: ScopeKind,
    pub id: String,
}
