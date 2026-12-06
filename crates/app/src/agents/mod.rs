//! The agent registry (design §8.23.7).

pub mod call;
pub mod flows;
pub mod guardrails;
pub mod identity;
pub mod kill_switch;
pub mod managed_auth;
pub mod sealer;
pub mod search_tool;
pub mod service;
pub mod session;

pub use call::{
    AGENT_FORWARD_SHAPE, AGENT_MODEL_PREFIX, AGENT_SHAPE, AgentBody, AgentCallConfig, AgentCallGate,
    AgentCallParts, AgentCaller, AgentCalls, AgentChatBody, AgentChatRequest, AgentChatResponse,
    AgentModelCalls, AgentReach, AgentRequest, AgentResponse, CallerCall,
};
pub use flows::AgentFlows;
pub use guardrails::{AgentGuardrails, GuardrailAnswer, SnapshotAgentGuardrails};
pub use kill_switch::{
    AgentCredentials, CredentialOwner, CredentialsUnavailable, Fired, SnapshotAgentCredentials,
};
pub use litellm_ports::config::Grantee;
pub use litellm_ports::platform::{AgentGrant, Created};
pub use sealer::SystemTeamSealer;
pub use service::{
    AgentDeps, AgentError, AgentService, AgentTimeouts, CredentialEdit, CredentialEdits,
    DiscoverRequest, DiscoveryMode, IdempotencyRequest, ListQuery, Listed, MASK,
    SEARCH_TOP_K_DEFAULT, SEARCH_TOP_K_MAX, SearchQuery,
};
