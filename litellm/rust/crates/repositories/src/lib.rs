//! Rust repositories for the objects the proxy reads from Postgres: the auth objects it reads when its auth cache
//! misses, the customer hierarchy rows its spend counters reseed from, the spend log sums it reseeds cold budget
//! window counters from, and the config, model, credential, UI settings and stored object rows the gateway loads its
//! DB config from. The spend log repository also writes the spend logs and their ledger deliveries, and the gateway
//! request repository adds the daily gateway request counts.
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
mod agent_identity;
mod app;
mod app_customer_member;
mod app_customer_organization;
mod audit_log;
mod budget;
mod budget_scope;
mod config;
mod credential;
mod customer_member;
mod customer_organization;
mod customer_team;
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
pub use agent_identity::AgentIdentityRepository;
pub use app::{App, AppRepository};
pub use app_customer_member::{AppCustomerMember, AppCustomerMemberRepository};
pub use app_customer_organization::{AppCustomerOrganization, AppCustomerOrganizationRepository};
pub use audit_log::{AuditLogRepository, NewAuditLog};
pub use budget::{Budget, BudgetRepository};
pub use budget_scope::{BudgetScopeRepository, NewScope, ScopeLimit, ScopeSpend, SpendFilter};
pub use config::{ConfigParam, ConfigRepository};
pub use credential::{Credential, CredentialRepository};
pub use customer_member::{CustomerMember, CustomerMemberRepository};
pub use customer_organization::{CustomerOrganization, CustomerOrganizationRepository};
pub use customer_team::{CustomerTeam, CustomerTeamRepository};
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
