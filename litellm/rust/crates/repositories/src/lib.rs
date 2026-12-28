//! Rust repositories for the objects the proxy reads from Postgres: the auth objects it reads when its auth cache
//! misses, the spend log sums it reseeds cold budget window counters from, and the config, model, credential, UI
//! settings and stored object rows the gateway loads its DB config from. The spend log repository also writes the
//! spend logs and their ledger deliveries, and the gateway request repository adds the daily gateway request counts. The agent session
//! repository owns the sessions agent platforms open and the lifetime of each session's key, and the service
//! repository holds the APIs those sessions may reach, with the keys people connected for them in the service
//! connection repository, and the answers people gave before a risky call in the agent approval repository.
//!
//! Each repository is a folder that owns its queries, the shaping of their rows into what their callers consume,
//! and any memory tier private to that object. Queries are private to their folder, so every read goes through a
//! repository and its `Database::run`. The shared auth cache in front of the auth objects is composed with them
//! in `auth-store`, never here. See README.md for the layout.

macro_rules_attribute::attribute_alias! {
    #[apply(db_row)] =
        #[derive(Clone, Debug, PartialEq, sqlx::FromRow)];
}

mod access_group;
mod agent_approval;
mod agent_identity;
mod agent_session;
mod audit_log;
mod budget;
mod config;
mod credential;
mod database;
mod end_user;
mod gateway_request;
mod inserted;
mod jwt_key_mapping;
mod key;
mod key_owners;
mod mcp_server;
mod model_access_group;
mod object_permission;
mod organization;
mod project;
mod proxy_model;
mod raw_json;
mod service;
mod service_connection;
mod spend_log;
mod stored_objects;
mod tag;
mod team;
mod team_membership;
#[cfg(test)]
mod test_support;
mod ui_settings;
mod user;
mod utc_timestamp;

pub use access_group::{AccessGroup, AccessGroupRepository};
pub use agent_approval::{
    AgentApproval, AgentApprovalRepository, ApprovalClaim, ApprovalDecision, ApprovalRequest,
};
pub use agent_identity::AgentIdentityRepository;
pub use agent_session::{
    AgentSession, AgentSessionLog, AgentSessionRepository, NewAgentSession, PersonRef,
    SessionParties, SessionPeriod, SessionStanding,
};
pub use audit_log::{AuditLogRepository, NewAuditLog};
pub use budget::{Budget, BudgetRepository};
pub use config::{ConfigParam, ConfigRepository};
pub use credential::{Credential, CredentialRepository};
pub use database::{Database, Side};
pub use end_user::{EndUserRecord, EndUserRepository};
pub use gateway_request::{GatewayRequestCount, GatewayRequestRepository};
pub use inserted::Inserted;
pub use jwt_key_mapping::{JwtKeyMappingRepository, MappedClaim, NewKeyMapping};
pub use key::{FetchedKey, KeyRepository, KeyView};
pub use key_owners::{KeyOwnerIds, KeyOwners, KeyOwnersRepository};
pub use mcp_server::McpServerRepository;
pub use model_access_group::{ModelAccessGroupBudget, ModelAccessGroupRepository};
pub use object_permission::{ObjectPermission, ObjectPermissionRepository};
pub use organization::{Organization, OrganizationRepository};
pub use project::{Project, ProjectRepository};
pub use proxy_model::{ProxyModel, ProxyModelRepository};
pub use raw_json::RawJson;
pub use service::{PersonServices, Service, ServiceDefinition, ServiceRepository};
pub use service_connection::{ServiceConnection, ServiceConnectionRepository};
pub use spend_log::{
    JsonText, SpendLogDelivery, SpendLogOwner, SpendLogRecord, SpendLogRepository, SpendLogWrite,
};
pub use stored_objects::{StoredObjects, StoredObjectsRepository};
pub use tag::{Tag, TagRepository};
pub use team::{InsertedTeam, NewTeam, Team, TeamRepository};
pub use team_membership::{
    AddedMember, JoinBudget, MemberAdd, MemberBudget, MemberRemove, NewCappedMemberBudget,
    NewMemberBudget, RefusedRoster, RemovedMember, RosterRole, TeamMembership,
    TeamMembershipRepository,
};
pub use ui_settings::UiSettingsRepository;
pub use user::{
    NewUserDefaults, OrganizationMembership, Resolution, SignIn, SsoLink, User, UserRepository,
};
