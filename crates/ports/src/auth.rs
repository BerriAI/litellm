//! Virtual-key lookup and the bootstrap state (design §8.1; plan Task 19, D17, D18, D29).
//!
//! [`PrincipalRepo::by_hash`] is the only read authentication makes: one indexed lookup by the
//! key's sha256 (D18). It returns what the database says about the key and its owner; the
//! organization, team and project limits come from the configuration snapshot, not from here.

use std::collections::BTreeSet;
use std::future::Future;

use ipnet::IpNet;
use jiff::Timestamp;
use litellm_domain::admission::end_user::EndUserSource;
use litellm_domain::authz::{KeyScope, Role};
use litellm_domain::ids::{
    AgentId, ApiKeyId, MembershipId, OrgId, ProjectId, ServiceAccountId, TeamId, UserId,
};
use litellm_domain::integrations::policy::LoggingPolicy;
use litellm_domain::keys::KeyHash;
use litellm_domain::limits::LimitPolicy;
use litellm_domain::state::api_key::ApiKeyState;

use crate::tenancy::AuditEntry;

/// The key row of a presented hash.
#[derive(Debug, Clone)]
pub struct KeyRecord {
    pub id: ApiKeyId,
    /// The agent the key acts as (§8.23.7); `None` for every other key.
    pub agent: Option<AgentId>,
    /// The first key of the key's rotation lineage (itself for a key issued fresh): the owner of
    /// the key-level budget accounts and rate-limit counters, shared by every rotated successor
    /// (E-FR-1 ②).
    pub lineage_root: ApiKeyId,
    pub org: OrgId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
    /// The stored hash, compared once more in constant time after the indexed lookup (D18).
    pub hash: KeyHash,
    pub state: ApiKeyState,
    pub scopes: BTreeSet<KeyScope>,
    /// Model group names; empty = inherit (D20).
    pub allowed_models: Vec<String>,
    /// Prompt names the key may reference; empty = none (fail closed).
    pub allowed_prompts: Vec<String>,
    /// Search tool names the key lists; empty = the key lists none (§8.23.9).
    pub allowed_search_tools: Vec<String>,
    /// Policy names attached directly to the key (§8.23.2).
    pub policies: Vec<String>,
    /// The key's alias, which a policy attachment may match (§8.23.2).
    pub name: Option<String>,
    /// Tag names a request through this key may carry (design §6.1 tag trust).
    pub allowed_tags: Vec<String>,
    /// Tags attached to every request through this key.
    pub default_tags: Vec<String>,
    /// Where the end-user identity is read from; empty = the team's sources (§6.1).
    pub end_user_sources: Vec<EndUserSource>,
    /// The key's priority class (D14; the team's class wins).
    pub priority_class: Option<String>,
    /// The lineage's key limit, read from the lineage root row (E-FR-2): every key of a lineage
    /// presents the same policy and `limit_version` for the shared key-scope accounts.
    pub limit_policy: Option<LimitPolicy>,
    pub limit_version: u64,
    /// The lineage root's logging policy (§8.19.8), shared by every key of the lineage like the
    /// limit.
    pub logging_policy: Option<LoggingPolicy>,
    /// The key opts out of every `default_on` global guardrail (`api_keys.disable_global_guardrails`).
    pub disable_global_guardrails: bool,
    pub expires_at: Option<Timestamp>,
    /// Set while `rotating`: the predecessor authenticates until then (D27).
    pub grace_until: Option<Timestamp>,
    /// The key's own client allowlist; `None` is an unconfigured layer (`Some(vec![])` denies all, §8.21.9).
    pub allowed_cidrs: Option<Vec<IpNet>>,
    /// The routes the key may call (`key_route_acl`); `None` allows every route.
    pub allowed_routes: Option<Vec<String>>,
    /// The cache controls the key may set on a request (`cache_control_check`); `None` allows
    /// every cache control, an empty list none.
    pub allowed_cache_controls: Option<Vec<String>>,
    /// The key was issued with a harness session (`api_keys.kind = 'sandbox_session'`).
    pub session_key: bool,
}

/// A membership of the owner user in the key's organization.
#[derive(Debug, Clone, PartialEq)]
pub struct MembershipRecord {
    pub id: MembershipId,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
    pub role: Role,
    pub limit_policy: Option<LimitPolicy>,
    pub version: u64,
}

/// The key's owner as its row says now.
#[derive(Debug, Clone, PartialEq)]
pub enum OwnerRecord {
    User {
        id: UserId,
        active: bool,
        platform_role: Option<Role>,
        /// Every membership of the user in the key's organization.
        memberships: Vec<MembershipRecord>,
        /// Policy names attached directly to the user (§8.23.2).
        policies: Vec<String>,
        /// Search tool names the user lists; empty = the user lists none (§8.23.9).
        allowed_search_tools: Vec<String>,
    },
    ServiceAccount {
        id: ServiceAccountId,
        active: bool,
        /// The role bound to the key at issue (`api_keys.bound_role`).
        role: Role,
    },
}

/// Everything authentication reads about one key.
#[derive(Debug, Clone)]
pub struct PrincipalRecord {
    pub key: KeyRecord,
    /// The key's organization, team and project (if any) are not deleted.
    pub scope_live: bool,
    pub team_blocked: bool,
    pub owner: OwnerRecord,
}

/// A user selected by an external authentication method (webhook, trusted header), as its row
/// says now. `memberships` span every organization of the user.
#[derive(Debug, Clone, PartialEq)]
pub struct ExternalUser {
    pub id: UserId,
    pub email: String,
    pub active: bool,
    pub platform_role: Option<Role>,
    /// Policy names attached directly to the user (§8.23.2).
    pub policies: Vec<String>,
    /// Search tool names the user lists (§8.23.9).
    pub allowed_search_tools: Vec<String>,
    pub memberships: Vec<(OrgId, MembershipRecord)>,
}

/// A ServiceAccount selected by an external authentication method, as its row says now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalServiceAccount {
    pub id: ServiceAccountId,
    pub org: OrgId,
    pub team: TeamId,
    pub active: bool,
    pub role: Role,
}

/// D29: the `bootstrap_state` row exists or not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootstrapState {
    Uninitialized,
    Initialized,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthRepoError {
    /// The gateway is already bootstrapped (or a concurrent bootstrap won).
    #[error("already initialized")]
    Conflict,
    #[error("invalid input: {0}")]
    Validation(String),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// Authentication reads (auth pool) and the bootstrap writes.
pub trait PrincipalRepo: Send + Sync {
    /// The key whose `key_hash` equals `h`, with its owner; `None` if no key has that hash.
    fn by_hash(
        &self,
        h: &KeyHash,
    ) -> impl Future<Output = Result<Option<PrincipalRecord>, AuthRepoError>> + Send;

    /// The key with this id and its owner, for an external method that selected a key by id;
    /// `None` if no live key has it.
    fn by_key_id(
        &self,
        id: ApiKeyId,
    ) -> impl Future<Output = Result<Option<PrincipalRecord>, AuthRepoError>> + Send;

    /// The live user with this id and all of its memberships; `None` if there is none.
    fn external_user(
        &self,
        id: UserId,
    ) -> impl Future<Output = Result<Option<ExternalUser>, AuthRepoError>> + Send;

    /// The live ServiceAccount with this id; `None` if there is none.
    fn external_service_account(
        &self,
        id: ServiceAccountId,
    ) -> impl Future<Output = Result<Option<ExternalServiceAccount>, AuthRepoError>> + Send;

    fn bootstrap_state(&self)
    -> impl Future<Output = Result<BootstrapState, AuthRepoError>> + Send;

    /// One transaction (D29, D30): the first `platform_admin` user, the `platform-system`
    /// organization and its system team, and the `bootstrap_state` row, audited under `audit`. The
    /// user's `password_hash` is the PHC string of its initial password.
    /// `Conflict` (nothing written) when the row already exists.
    fn bootstrap(
        &self,
        audit: &AuditEntry,
        user: UserId,
        email: &str,
        password_hash: &str,
        platform_org: OrgId,
        platform_team: TeamId,
    ) -> impl Future<Output = Result<(), AuthRepoError>> + Send;

    /// A break-glass use of the master key: when initialized, writes the `audit_log` row and
    /// its `admin_audit` event under `audit` in one transaction; returns the state it saw
    /// (nothing is written while uninitialized).
    fn record_break_glass(
        &self,
        audit: &AuditEntry,
    ) -> impl Future<Output = Result<BootstrapState, AuthRepoError>> + Send;
}
