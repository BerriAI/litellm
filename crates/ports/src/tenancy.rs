//! Tenancy writes (design §6.1, §6.3, §8.11.2 P2 subset; plan Task 14, D5, D17, D30).
//!
//! Every write method is one transaction that writes the entity, bumps the configuration
//! revision of the affected organization (D17), and records one `audit_log` row plus one
//! `admin_audit` outbox event. Authorization happens in the application layer against a
//! [`Target`] built from database rows by [`TenancyRepo::load_target`] (roadmap P10 carry (1)).

use std::collections::BTreeSet;
use std::future::Future;

use litellm_domain::admin::settings::OrgBounds;
use litellm_domain::authz::{Role, RoleGrant, Subject, Target};
use litellm_domain::ids::{
    AccessGroupId, ApiKeyId, CredentialId, EndUserId, EventId, GrantId, LimitTemplateId,
    MembershipId, ModelGroupId, OrgId, ProjectId, ServiceAccountId, TagId, TeamId, UserId,
};
use litellm_domain::license::limits::Limits;
use litellm_domain::limits::LimitPolicy;

use crate::config::Grantee;
use crate::idempotency::IdempotencyKey;
use crate::license::{LimitContext, LimitRejected};

/// The caller of a tenancy use case: its authorization subject and the identity recorded in
/// the audit log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Actor {
    pub subject: Subject,
    pub audit_id: String,
}

/// Who performed an audited write (`audit_log.actor_kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditActorKind {
    User,
    Key,
    /// The master key: bootstrap, and break-glass administration afterwards (D29).
    MasterKey,
    /// A caller without a user or key of its own (an external ServiceAccount identity, D2).
    System,
}

impl AuditActorKind {
    pub fn name(&self) -> &'static str {
        match self {
            AuditActorKind::User => "user",
            AuditActorKind::Key => "key",
            AuditActorKind::MasterKey => "master_key",
            AuditActorKind::System => "system",
        }
    }
}

/// The audit record of one write: `id` is both the `audit_log` row id and the event id of
/// its `admin_audit` outbox event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditEntry {
    pub id: EventId,
    pub actor_kind: AuditActorKind,
    pub actor_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewOrg {
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewTeam {
    pub org: OrgId,
    pub name: String,
    /// Stated by the creator; `None` takes the tenant default (`tenant-defaults.team`).
    pub limit_policy: Option<LimitPolicy>,
    /// Stated by the creator; `None` takes the tenant default, an empty list inherits.
    pub allowed_models: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewProject {
    pub team: TeamId,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewUser {
    pub email: String,
    /// One of the platform roles (`PlatformAdmin`, `PlatformViewer`, `BillingAdmin`).
    pub platform_role: Option<Role>,
}

/// A role of `user` at the deepest of `org`, `team`, `project`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NewMembership {
    pub user: UserId,
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
    pub role: Role,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewServiceAccount {
    pub team: TeamId,
    pub name: String,
    pub role: Role,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewTag {
    pub org: OrgId,
    pub name: String,
    pub policy: Option<LimitPolicy>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NewGrant {
    pub model_group: ModelGroupId,
    pub grantee: Grantee,
}

/// An entity carrying a `LimitPolicy`; also names the entity whose authorization [`Target`] is
/// read from its rows ([`TenancyRepo::load_target`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitTarget {
    Org(OrgId),
    Team(TeamId),
    Project(ProjectId),
    Key(ApiKeyId),
    Membership(MembershipId),
    Tag(TagId),
    EndUser(EndUserId),
}

impl From<Grantee> for LimitTarget {
    fn from(g: Grantee) -> LimitTarget {
        match g {
            Grantee::Org(id) => LimitTarget::Org(id),
            Grantee::Team(id) => LimitTarget::Team(id),
            Grantee::Project(id) => LimitTarget::Project(id),
        }
    }
}

/// A stored grant: its model group's owner (`None` = global) and the grantee.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrantInfo {
    pub group_owner: Option<OrgId>,
    pub grantee: Grantee,
}

/// How deleting a team treats its live keys (§6.1): `Reject` refuses while any key is live,
/// `Revoke` revokes them in the same transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CascadeMode {
    Reject,
    Revoke,
}

/// The dependents that block a deletion (§6.1, D26).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictKind {
    /// Live keys (every state but `expired` and `revoked`) of the team.
    ActiveKeys,
    /// `reserved`, `dispatched`, `async_pending` or `uncertain` billing operations.
    PendingOperations,
    /// Live teams other than the organization's system team.
    Teams,
    /// Grants of a global model group.
    Grants,
    /// Deployments that use the credential.
    Deployments,
    /// The only active platform administrator (it cannot be disabled, deleted or demoted).
    LastPlatformAdmin,
    /// Teams, keys or end users that still reference a limit policy template.
    TemplateReferenced,
}

/// A follow-up of a cascade that a later phase performs (D26): P2 lists it, it does not run it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeferredEffect {
    /// Stored Responses of the deleted scope become inaccessible and are cleaned up (P4).
    ResponsesInaccessible,
    /// The L2 cache namespace of the deleted scope is retired (P3).
    L2NamespaceRetired,
    /// Team DEKs and private credentials are crypto-shredded once obligations settle (P4).
    DekCryptoShred,
    /// The user's authorization-server grants (CLI, MCP clients) are revoked (P6).
    OauthGrantsRevoked,
}

/// What one cascade did, in its transaction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CascadeEffects {
    /// Keys moved to `revoked` from `active`, `rotating` or `blocked`.
    pub revoked_keys: u64,
    /// Keys that are `blocked` afterwards.
    pub blocked_keys: u64,
    /// `pending_claim` records revoked.
    pub revoked_pending: u64,
    pub disabled_service_accounts: u64,
    /// Organizations whose configuration revision was bumped.
    pub bumped_orgs: BTreeSet<OrgId>,
    /// Follow-ups of later phases; filled by the use case, empty from the repository.
    pub deferred: Vec<DeferredEffect>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TenancyError {
    #[error("not permitted")]
    Forbidden,
    /// The granted or touched role is above the actor's role ceiling (§6.1).
    #[error("role is above the actor's role")]
    RoleAboveActor,
    #[error("not found")]
    NotFound,
    /// A uniqueness or version conflict; carries the constraint or a description.
    #[error("conflict: {0}")]
    Conflict(String),
    /// A deletion blocked by `count` dependents of `kind` (§6.1; the api layer maps it to
    /// `DomainError::CascadeConflict`, 409).
    #[error("cascade conflict: {count} blocking {kind:?}")]
    CascadeConflict { kind: ConflictKind, count: u64 },
    /// Deleting an organization while `count` provider copies of managed resources (bindings
    /// that are `creating`, `active` or `deleting` on a resource that is not `deleted`, or pending
    /// lost copies) sit on
    /// the private deployments the deletion would remove; `kinds` names their resource kinds
    /// (§8.18.6.7, user ruling 79 of 2026-12-06; 409).
    #[error("cascade conflict: {count} provider copies of {kinds:?} remain")]
    ResourceBindings { count: u64, kinds: Vec<String> },
    #[error("invalid input: {0}")]
    Validation(String),
    /// The write uses a feature the license does not grant (403 `license_required`).
    #[error("feature `{}` requires a license", feature.id())]
    LicenseRequired {
        feature: litellm_domain::license::feature::FeatureId,
    },
    /// A hard-limit write that would exceed a license limit (§8.17.9); nothing was written.
    #[error("license limit exceeded: {} would be {}, the limit is {}", .0.counter, .0.value, .0.limit)]
    LicenseLimit(LimitRejected),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// Tenancy persistence. Ids come from the caller; each write method is one transaction.
pub trait TenancyRepo: Send + Sync {
    /// The organization and, in the same transaction, its `org-system` team (D30). Its
    /// revision row comes from the `organizations` insert trigger and is bumped once.
    /// The creating transactions of organizations, teams and users also count `limit.point`'s
    /// usage counters (§8.17.9): a hard point past its limit is `LicenseLimit`, a core point past
    /// it succeeds and sets `over_limit_since`. System organizations and teams are not counted.
    fn create_org(
        &self,
        audit: &AuditEntry,
        o: &NewOrg,
        id: OrgId,
        system_team: TeamId,
        limit: &LimitContext,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn create_team(
        &self,
        audit: &AuditEntry,
        t: &NewTeam,
        id: TeamId,
        limit: &LimitContext,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn create_project(
        &self,
        audit: &AuditEntry,
        p: &NewProject,
        id: ProjectId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    /// A new user has no key or membership yet, so no organization revision changes (D17).
    fn create_user(
        &self,
        audit: &AuditEntry,
        u: &NewUser,
        id: UserId,
        limit: &LimitContext,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn add_membership(
        &self,
        audit: &AuditEntry,
        m: &NewMembership,
        id: MembershipId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn create_service_account(
        &self,
        audit: &AuditEntry,
        s: &NewServiceAccount,
        id: ServiceAccountId,
        created_by: UserId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn create_tag(
        &self,
        audit: &AuditEntry,
        t: &NewTag,
        id: TagId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn grant(
        &self,
        audit: &AuditEntry,
        g: &NewGrant,
        id: GrantId,
        created_by: UserId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn revoke_grant(
        &self,
        audit: &AuditEntry,
        id: GrantId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    /// Replaces the policy if the entity is still at `expected_version` (else `Conflict`) and
    /// returns the new version. A key's policy is its lineage's: it is written on the lineage
    /// root row, versioned by the root's `limit_version` (E-FR-2).
    fn set_limit_policy(
        &self,
        audit: &AuditEntry,
        target: LimitTarget,
        policy: Option<&LimitPolicy>,
        expected_version: u64,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    /// The stored value of `namespace` (`tenant-defaults.team` or `.user`) for the organization
    /// (its own override) or, with `None`, the platform row.
    fn tenant_defaults(
        &self,
        namespace: &str,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Option<serde_json::Value>, TenancyError>> + Send;

    /// The ceilings of a live organization (its limit policy and model allowlist); `NotFound` if
    /// it is missing or deleted.
    fn org_bounds(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<OrgBounds, TenancyError>> + Send;

    /// The ancestry of a live entity, read from its rows (`NotFound` if missing or deleted).
    fn load_target(
        &self,
        r: LimitTarget,
    ) -> impl Future<Output = Result<Target, TenancyError>> + Send;

    /// The roles `user` holds that could reach into `org`: its platform role and its
    /// memberships in `org` (`NotFound` if the user is missing or deleted).
    fn member_grants(
        &self,
        user: UserId,
        org: OrgId,
    ) -> impl Future<Output = Result<Vec<RoleGrant>, TenancyError>> + Send;

    /// The user of a membership.
    fn membership_user(
        &self,
        id: MembershipId,
    ) -> impl Future<Output = Result<UserId, TenancyError>> + Send;

    /// The owner of a live model group (`None` = global).
    fn model_group_owner(
        &self,
        id: ModelGroupId,
    ) -> impl Future<Output = Result<Option<OrgId>, TenancyError>> + Send;

    fn load_grant(
        &self,
        id: GrantId,
    ) -> impl Future<Output = Result<GrantInfo, TenancyError>> + Send;

    // Lifecycle cascades (§6.1, D26). Each takes `FOR UPDATE` on the deleted or disabled
    // parent row as its first statement and scans the children only afterwards; child inserts
    // check that their parent is live with `FOR KEY SHARE`, which waits for that lock and then
    // re-checks the parent, so no child is ever left attached to a deleted parent (C2). Every
    // write locks in one global order, organization → team → project → model group → keys, so
    // cascades and child writes never deadlock. Key
    // states move by `domain::state::api_key::transition`. The cascade writes, the revision
    // bumps, the audit row and its outbox event share one transaction.
    // A deleted team or organization and a disabled active user release their usage counters in
    // that transaction (§8.17.9); `limits` (the effective license's, `None` in community) lets it
    // clear `over_limit_since` once every core counter is within them.

    /// Refuses (`PendingOperations`) while the team has unfinished billing operations, and in
    /// `Reject` mode while it has live keys (`ActiveKeys`). Otherwise revokes its keys,
    /// disables its ServiceAccounts, soft-deletes its projects, deletes its memberships and the
    /// grants to it or its projects, and soft-deletes it. A system team goes only with its
    /// organization (`Validation`).
    fn delete_team(
        &self,
        audit: &AuditEntry,
        team: TeamId,
        mode: CascadeMode,
        limits: Option<&Limits>,
    ) -> impl Future<Output = Result<CascadeEffects, TenancyError>> + Send;

    /// Soft-deletes a project: refused (`ActiveKeys`) while it has live keys, otherwise deletes the
    /// grants to it and its memberships (project administrators), bumps the organization revision
    /// and audits. The team and organization are untouched.
    fn delete_project(
        &self,
        audit: &AuditEntry,
        project: ProjectId,
    ) -> impl Future<Output = Result<CascadeEffects, TenancyError>> + Send;

    /// Refuses while the organization has unfinished billing operations (`PendingOperations`)
    /// or live non-system teams (`Teams`). Otherwise retires its system team as
    /// [`TenancyRepo::delete_team`] with `Revoke` does, soft-deletes its private model groups
    /// and deployments, deletes every grant to or of it and its memberships, and soft-deletes
    /// it. Ledger, audit and credential rows stay. The system organization is refused
    /// (`Validation`).
    fn delete_org(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        limits: Option<&Limits>,
    ) -> impl Future<Output = Result<CascadeEffects, TenancyError>> + Send;

    /// Deletes the membership (after `FOR KEY SHARE` on its live team, or organization for an
    /// organization membership) and revokes the user's live keys in its scope (organization,
    /// team or project) that no other membership of the user still covers (ruling S1).
    fn remove_member(
        &self,
        audit: &AuditEntry,
        membership: MembershipId,
    ) -> impl Future<Output = Result<CascadeEffects, TenancyError>> + Send;

    /// Marks the user `disabled` and increments its `session_epoch`; its keys get
    /// `block(owner_disabled)` (a rotating key is revoked) and its pending claims are revoked.
    /// Bumps every live organization of its memberships and changed keys. `authorized_orgs` is
    /// the organization set the caller authorized against (`None` for a platform-wide actor);
    /// if the user's live organizations ([`TenancyRepo::user_orgs`]) differ once the user row
    /// is locked, nothing is written (`Forbidden`). An already-disabled user is left untouched
    /// (`None`: no epoch, revision or audit change).
    fn disable_user(
        &self,
        audit: &AuditEntry,
        user: UserId,
        authorized_orgs: Option<&BTreeSet<OrgId>>,
        limits: Option<&Limits>,
    ) -> impl Future<Output = Result<Option<CascadeEffects>, TenancyError>> + Send;

    /// A global group with grants is refused (`Grants`); a private group's grants are deleted.
    /// Its deployments are soft-deleted with it.
    fn delete_model_group(
        &self,
        audit: &AuditEntry,
        id: ModelGroupId,
    ) -> impl Future<Output = Result<CascadeEffects, TenancyError>> + Send;

    /// Refused while any deployment row, soft-deleted ones included, uses the credential
    /// (`Deployments`); otherwise the row is deleted.
    fn delete_credential(
        &self,
        audit: &AuditEntry,
        id: CredentialId,
    ) -> impl Future<Output = Result<CascadeEffects, TenancyError>> + Send;

    /// The live organizations where `user` holds a membership or owns a live key (`NotFound`
    /// if the user is missing or deleted).
    fn user_orgs(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<BTreeSet<OrgId>, TenancyError>> + Send;

    /// The owner of a credential (`None` = global).
    fn credential_owner(
        &self,
        id: CredentialId,
    ) -> impl Future<Output = Result<Option<OrgId>, TenancyError>> + Send;
}

/// Fields of an organization an administrator may change; `None` leaves a field as it is, and
/// `end_user_default_policy` is `Some(None)` to clear the policy.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OrgPatch {
    pub name: Option<String>,
    pub allowed_models: Option<Vec<String>>,
    pub end_user_auto_create: Option<bool>,
    pub end_user_cap: Option<i32>,
    pub end_user_default_policy: Option<Option<LimitPolicy>>,
    /// Replaces the external end-user ids admission treats as blocked (design §8.20.11).
    pub blocked_end_users: Option<Vec<String>>,
}

/// Fields of a team an administrator may change; `priority_class` is `Some(None)` to clear it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TeamPatch {
    pub name: Option<String>,
    pub allowed_models: Option<Vec<String>>,
    pub model_aliases: Option<std::collections::BTreeMap<String, String>>,
    pub blocked: Option<bool>,
    pub allowed_tags: Option<Vec<String>>,
    pub default_tags: Option<Vec<String>>,
    pub end_user_sources: Option<Vec<String>>,
    pub priority_class: Option<Option<String>>,
    /// `Some(None)` clears the share; a share is above 0 and at most 1.
    pub ptu_share: Option<Option<rust_decimal::Decimal>>,
    /// `Some(None)` clears the policy (the default: honor with 30 days).
    pub store_policy: Option<Option<litellm_domain::responses::StorePolicy>>,
    pub joinable: Option<bool>,
    /// The object-permission lists; an empty list of prompts means none may be referenced.
    pub policies: Option<Vec<String>>,
    pub allowed_prompts: Option<Vec<String>>,
    pub allowed_plugins: Option<Vec<String>>,
    pub allowed_search_tools: Option<Vec<String>>,
    pub allowed_harnesses: Option<Vec<String>>,
    /// Whether a request of the team may carry `guardrails`, `policies` and the opt-out fields.
    pub allow_request_modification: Option<bool>,
    /// Opts the team out of every `default_on` global guardrail.
    pub disable_global_guardrails: Option<bool>,
    /// The global guardrails the team opts out of; replaces the whole list.
    pub opted_out_global_guardrails: Option<Vec<litellm_domain::ids::GuardrailId>>,

    /// The agents the team's keys may reach: the outer `Option` says whether to change the list, the
    /// inner `None` lifts the restriction. An empty list reaches none.
    pub allowed_agents: Option<Option<Vec<litellm_domain::ids::AgentId>>>,
}

/// Fields of a project an administrator may change.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProjectPatch {
    pub name: Option<String>,
    pub allowed_models: Option<Vec<String>>,
    pub priority_class: Option<Option<String>>,
    pub policies: Option<Vec<String>>,
    pub allowed_prompts: Option<Vec<String>>,
    pub allowed_plugins: Option<Vec<String>>,
    pub allowed_search_tools: Option<Vec<String>>,
    pub allowed_harnesses: Option<Vec<String>>,
}

/// One member of a bulk addition, with the audit record and id of its own.
#[derive(Debug, Clone)]
pub struct BulkNewMember {
    pub audit: AuditEntry,
    pub membership: NewMembership,
    pub id: MembershipId,
}

/// What a bulk addition of members came to.
#[derive(Debug, Clone, PartialEq)]
pub enum BulkMembersOutcome {
    /// Every member was added and the reply stored under the idempotency key.
    Applied,
    /// The same request already ran: its stored reply.
    Replayed(serde_json::Value),
    /// The key was used with a different request.
    Mismatch,
}

/// Updates of tenancy rows by version, in the shape the management API needs (plan P10 Task 8).
/// Each is one transaction: version check, update, audit row and the organization revision bump;
/// a stale `expected_version` is `Conflict`, a missing or deleted row `NotFound`. Returns the new
/// version.
pub trait TenancyAdminRepo: Send + Sync {
    /// Adds every member in one transaction that also takes the idempotency slot and stores `reply`
    /// under it: the first member that cannot be added (`BulkFailure.index`) rolls everything back,
    /// the slot included, so nothing is written and the key can be retried.
    fn add_members_bulk(
        &self,
        idem: &IdempotencyKey,
        items: &[BulkNewMember],
        reply: &serde_json::Value,
    ) -> impl Future<Output = Result<BulkMembersOutcome, BulkFailure>> + Send;

    fn update_org(
        &self,
        audit: &AuditEntry,
        id: OrgId,
        expected_version: u64,
        patch: &OrgPatch,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    fn update_team(
        &self,
        audit: &AuditEntry,
        id: TeamId,
        expected_version: u64,
        patch: &TeamPatch,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    fn update_project(
        &self,
        audit: &AuditEntry,
        id: ProjectId,
        expected_version: u64,
        patch: &ProjectPatch,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    fn update_membership_role(
        &self,
        audit: &AuditEntry,
        id: MembershipId,
        expected_version: u64,
        role: Role,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    /// The model groups an organization may name in a team alias: global ones and its own
    /// private ones, by name.
    fn visible_model_group_names(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<BTreeSet<String>, TenancyError>> + Send;

    /// The live teams (`deleted = false`) or the soft-deleted ones (`deleted = true`) the scope
    /// can see, ordered by `(name, id)`, the page after `after`; the visibility predicate is part
    /// of the query.
    fn list_teams(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        deleted: bool,
        q: Option<&str>,
        org: Option<litellm_domain::ids::OrgId>,
        after: Option<(String, TeamId)>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<TeamRow>, TenancyError>> + Send;
}

/// A team as the list shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamRow {
    pub id: TeamId,
    pub org: OrgId,
    pub name: String,
    pub version: u64,
    pub blocked: bool,
    pub deleted: bool,
}

/// An organization as the API reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrgRow {
    pub id: OrgId,
    pub name: String,
    pub version: u64,
    pub allowed_models: Vec<String>,
    pub end_user_auto_create: bool,
    pub end_user_cap: i32,
    pub blocked_end_users: Vec<String>,
}

/// A team in full, as `GET /teams/{id}` shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct TeamDetail {
    pub row: TeamRow,
    pub allowed_models: Vec<String>,
    pub model_aliases: serde_json::Value,
    pub allowed_tags: Vec<String>,
    pub default_tags: Vec<String>,
    pub end_user_sources: Vec<String>,
    pub priority_class: Option<String>,
    pub ptu_share: Option<String>,
    pub store_policy: Option<serde_json::Value>,
    pub joinable: bool,
    pub policies: Vec<String>,
    pub allowed_prompts: Vec<String>,
    pub allowed_plugins: Vec<String>,
    pub allowed_search_tools: Vec<String>,
    pub allowed_harnesses: Vec<String>,
    pub allow_request_modification: bool,
    pub disable_global_guardrails: bool,
    pub opted_out_global_guardrails: Vec<litellm_domain::ids::GuardrailId>,

    /// The agents the team's keys may reach; `None` is unrestricted.
    pub allowed_agents: Option<Vec<litellm_domain::ids::AgentId>>,
}

/// A project as the API reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectRow {
    pub id: ProjectId,
    pub org: OrgId,
    pub team: TeamId,
    pub name: String,
    pub version: u64,
    pub allowed_models: Vec<String>,
    pub priority_class: Option<String>,
    pub policies: Vec<String>,
    pub allowed_prompts: Vec<String>,
    pub allowed_plugins: Vec<String>,
    pub allowed_search_tools: Vec<String>,
    pub allowed_harnesses: Vec<String>,
}

/// A membership as the API lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberRow {
    pub id: MembershipId,
    pub user: UserId,
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
    pub role: Role,
    pub version: u64,
}

/// Reads of single tenancy rows and scoped lists beyond teams.
pub trait TenancyReadRepo: Send + Sync {
    fn get_org(&self, id: OrgId) -> impl Future<Output = Result<OrgRow, TenancyError>> + Send;
    fn get_team(&self, id: TeamId)
    -> impl Future<Output = Result<TeamDetail, TenancyError>> + Send;
    fn get_project(
        &self,
        id: ProjectId,
    ) -> impl Future<Output = Result<ProjectRow, TenancyError>> + Send;

    /// The live projects the scope can see, by id after `after`.
    fn list_projects(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        after: Option<ProjectId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<ProjectRow>, TenancyError>> + Send;

    /// The live organizations the scope can see, by id after `after`.
    fn list_orgs(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        after: Option<OrgId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<OrgRow>, TenancyError>> + Send;

    /// The memberships the scope can see (`org` and `team` narrow to one organization or team), by
    /// id after `after`.
    fn list_members(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        org: Option<OrgId>,
        team: Option<TeamId>,
        after: Option<MembershipId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<MemberRow>, TenancyError>> + Send;
}

/// Joining a team that opted in (design §8.11.2 `?joinable=true`, `join`).
pub trait TeamJoinRepo: Send + Sync {
    /// The live, non-system teams marked joinable, in organizations where `user` already holds a
    /// membership and that `user` is not yet in, ordered by `(name, id)` after `after`. Teams of
    /// other organizations are never listed.
    fn list_joinable_teams(
        &self,
        user: UserId,
        after: Option<(String, TeamId)>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<TeamRow>, TenancyError>> + Send;

    /// Makes `user` a `member` of `team`, in one transaction that re-checks that the team is live,
    /// joinable and not a system team and that `user` holds a membership in its organization.
    /// Anything else is `Forbidden`, a missing team too (D3). Joining twice returns the existing
    /// membership.
    fn join_team(
        &self,
        audit: &AuditEntry,
        team: TeamId,
        user: UserId,
        id: MembershipId,
    ) -> impl Future<Output = Result<MembershipId, TenancyError>> + Send;
}

// ---- Users, service accounts, tags and end users for the management API (plan P10 Task 9).

/// A user as the API reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserRow {
    pub id: UserId,
    pub email: String,
    /// `active`, `disabled` or `scim_deactivated`.
    pub status: String,
    pub platform_role: Option<Role>,
    pub display_name: Option<String>,
    pub version: u64,
}

/// Fields of a user an administrator may change. `platform_role` is `Some(None)` to clear it, the
/// display name likewise.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserPatch {
    pub email: Option<String>,
    pub display_name: Option<Option<String>>,
    pub platform_role: Option<Option<Role>>,
}

/// The filters of a user list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserFilter {
    /// A substring of the email, case-insensitive.
    pub q: Option<String>,
    /// A platform role or a membership role the user holds.
    pub role: Option<Role>,
    /// Users with a membership in this organization.
    pub org: Option<OrgId>,
}

/// One item of an atomic bulk write that failed; nothing was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BulkFailure {
    pub index: usize,
    pub error: TenancyError,
}

/// One user of a bulk creation, with the audit record and license context of its own.
#[derive(Debug, Clone)]
pub struct BulkNewUser {
    pub audit: AuditEntry,
    pub user: NewUser,
    pub id: UserId,
    pub limit: LimitContext,
}

/// One user of a bulk update.
#[derive(Debug, Clone)]
pub struct BulkUserUpdate {
    pub audit: AuditEntry,
    pub id: UserId,
    pub expected_version: u64,
    pub patch: UserPatch,
    /// The organizations the use case authorized against (`None` for a platform-wide actor).
    pub authorized_orgs: Option<BTreeSet<OrgId>>,
}

/// Writes and reads of users beyond creation. Every write is one transaction with its audit row
/// and the revision bumps of the user's organizations.
pub trait UserAdminRepo: Send + Sync {
    /// One live user the scope can see (a user outside it is `NotFound`).
    fn get_user(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        id: UserId,
    ) -> impl Future<Output = Result<UserRow, TenancyError>> + Send;

    /// The live users the scope can see (a platform scope every user, an organization scope the
    /// users with a membership or home in its organizations), by id after `after`.
    fn list_users(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        filter: &UserFilter,
        after: Option<UserId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<UserRow>, TenancyError>> + Send;

    /// Changes the user at `expected_version`. The user's live organizations must still be
    /// `authorized_orgs` once its row is locked (`Forbidden` otherwise), and demoting the only
    /// active platform administrator is `CascadeConflict(LastPlatformAdmin)`.
    fn update_user(
        &self,
        audit: &AuditEntry,
        id: UserId,
        expected_version: u64,
        patch: &UserPatch,
        authorized_orgs: Option<&BTreeSet<OrgId>>,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    /// Soft-deletes an already disabled user (the disable cascade ran first). Deleting the only
    /// active platform administrator is `CascadeConflict(LastPlatformAdmin)`.
    fn soft_delete_user(
        &self,
        audit: &AuditEntry,
        id: UserId,
        authorized_orgs: Option<&BTreeSet<OrgId>>,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    /// Re-enables a `disabled` user and lifts the `owner_disabled` block of its keys (a key also
    /// blocked by an administrator stays blocked). `false`: the user was not disabled and nothing
    /// changed. The re-activation counts the user against the license again (`limit`).
    fn unblock_user(
        &self,
        audit: &AuditEntry,
        id: UserId,
        authorized_orgs: Option<&BTreeSet<OrgId>>,
        limit: &LimitContext,
    ) -> impl Future<Output = Result<bool, TenancyError>> + Send;

    /// Creates every user in one transaction; one failure writes nothing.
    fn create_users_bulk(
        &self,
        items: &[BulkNewUser],
    ) -> impl Future<Output = Result<(), BulkFailure>> + Send;

    /// Updates every user in one transaction; one failure writes nothing. Returns the new
    /// versions in item order.
    fn update_users_bulk(
        &self,
        items: &[BulkUserUpdate],
    ) -> impl Future<Output = Result<Vec<u64>, BulkFailure>> + Send;
}

/// A ServiceAccount as the API reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceAccountRow {
    pub id: ServiceAccountId,
    pub org: OrgId,
    pub team: TeamId,
    pub name: String,
    pub role: Role,
    /// `active` or `disabled`.
    pub status: String,
    pub version: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServiceAccountPatch {
    pub name: Option<String>,
    pub role: Option<Role>,
    pub disabled: Option<bool>,
}

/// A tag as the API reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagRow {
    pub id: TagId,
    pub org: OrgId,
    pub name: String,
    pub version: u64,
}

/// What deleting a tag cleaned up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TagCleanup {
    pub keys: u64,
    pub teams: u64,
}

/// ServiceAccounts and tags for the management API. Lists apply the scope in the query.
pub trait ServiceAccountTagRepo: Send + Sync {
    fn get_service_account(
        &self,
        id: ServiceAccountId,
    ) -> impl Future<Output = Result<ServiceAccountRow, TenancyError>> + Send;

    fn list_service_accounts(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        after: Option<ServiceAccountId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<ServiceAccountRow>, TenancyError>> + Send;

    fn update_service_account(
        &self,
        audit: &AuditEntry,
        id: ServiceAccountId,
        expected_version: u64,
        patch: &ServiceAccountPatch,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    /// Soft-deletes the ServiceAccount and revokes its live keys in the same transaction.
    fn delete_service_account(
        &self,
        audit: &AuditEntry,
        id: ServiceAccountId,
    ) -> impl Future<Output = Result<CascadeEffects, TenancyError>> + Send;

    fn get_tag(&self, id: TagId) -> impl Future<Output = Result<TagRow, TenancyError>> + Send;

    fn list_tags(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        after: Option<TagId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<TagRow>, TenancyError>> + Send;

    fn rename_tag(
        &self,
        audit: &AuditEntry,
        id: TagId,
        expected_version: u64,
        name: &str,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    /// In one transaction: removes the tag's name from the `allowed_tags` and `default_tags` of
    /// the organization's keys and teams, soft-deletes the tag, bumps the organization revision
    /// and audits the counts (a key whose default tag was deleted would otherwise fail every
    /// request with `tag_not_allowed`).
    fn delete_tag(
        &self,
        audit: &AuditEntry,
        id: TagId,
    ) -> impl Future<Output = Result<TagCleanup, TenancyError>> + Send;
}

/// An end user as the management API reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct EndUserAdminRow {
    pub id: EndUserId,
    pub org: OrgId,
    pub external_id: String,
    pub blocked: bool,
    pub policy: Option<LimitPolicy>,
    pub template: Option<LimitTemplateId>,
    pub version: u64,
}

/// End users for the management API.
pub trait EndUserAdminRepo: Send + Sync {
    fn get_end_user(
        &self,
        id: EndUserId,
    ) -> impl Future<Output = Result<EndUserAdminRow, TenancyError>> + Send;

    fn list_end_users(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        org: Option<OrgId>,
        after: Option<EndUserId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<EndUserAdminRow>, TenancyError>> + Send;

    /// Creates the end user and counts it against the organization's cap (`Conflict` when it
    /// exists or the organization is at its cap).
    fn create_end_user(
        &self,
        audit: &AuditEntry,
        id: EndUserId,
        org: OrgId,
        external_id: &str,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    /// Deletes the end user and gives its place back to the organization's quota in the same
    /// transaction.
    fn delete_end_user(
        &self,
        audit: &AuditEntry,
        id: EndUserId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;
}

// ---- Limit policy templates (plan P10 Task 9b, D19).

/// What an entity's limits come from: its own policy or a shared template.
#[derive(Debug, Clone, PartialEq)]
pub enum LimitSource {
    Inline(LimitPolicy),
    Template(LimitTemplateId),
}

/// A template as the API reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct TemplateRow {
    pub id: LimitTemplateId,
    /// `None`: a global template, usable by every organization.
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub policy: LimitPolicy,
    pub version: u64,
}

/// The live teams, key lineages and end users that refer to a template, as far as the reader's
/// scope sees them. Each list holds at most the requested number; `truncated` says one had more.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TemplateReferrers {
    pub teams: Vec<(TeamId, OrgId, String)>,
    pub keys: Vec<(ApiKeyId, OrgId, Option<String>)>,
    pub end_users: Vec<(EndUserId, OrgId, String)>,
    pub truncated: bool,
}

/// Persistence of limit policy templates. A change of a template bumps the revision of every
/// organization with a referring entity, in the same transaction.
pub trait LimitTemplateRepo: Send + Sync {
    fn create_template(
        &self,
        audit: &AuditEntry,
        id: LimitTemplateId,
        owner_org: Option<OrgId>,
        name: &str,
        policy: &LimitPolicy,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn get_template(
        &self,
        id: LimitTemplateId,
    ) -> impl Future<Output = Result<TemplateRow, TenancyError>> + Send;

    /// The live templates the scope can see: a platform scope every template, an organization
    /// scope its own and the global ones.
    fn list_templates(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        after: Option<LimitTemplateId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<TemplateRow>, TenancyError>> + Send;

    fn update_template(
        &self,
        audit: &AuditEntry,
        id: LimitTemplateId,
        expected_version: u64,
        name: Option<&str>,
        policy: Option<&LimitPolicy>,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    /// The live entities of `scope` that refer to the template, at most `per_kind` of each kind.
    /// A scope that sees no entity gets empty lists.
    fn template_referrers(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        id: LimitTemplateId,
        per_kind: u32,
    ) -> impl Future<Output = Result<TemplateReferrers, TenancyError>> + Send;

    /// `CascadeConflict(TemplateReferenced)` while any live entity refers to it.
    fn delete_template(
        &self,
        audit: &AuditEntry,
        id: LimitTemplateId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    /// Points the entity at `template`, or back at no limits (`None`), at `expected_version`
    /// (a key's is its lineage's `limit_version`). Only teams, end users and key lineages take a
    /// template. The template must be global or owned by the entity's organization.
    fn assign_template(
        &self,
        audit: &AuditEntry,
        target: LimitTarget,
        template: Option<LimitTemplateId>,
        expected_version: u64,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;
}

// ---- Grants and access groups (plan P10 Task 10, §8.11.2).

/// The filters of a grant list; each narrows by the grantee or the granted resource kind.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GrantFilter {
    pub grantee_org: Option<OrgId>,
    pub grantee_team: Option<TeamId>,
    pub grantee_project: Option<ProjectId>,
    /// `model_group` or `access_group`.
    pub resource_kind: Option<String>,
}

/// A grant as the API lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrantRow {
    pub id: GrantId,
    pub resource_kind: String,
    pub resource_id: String,
    pub grantee: Grantee,
    pub created_by: UserId,
}

/// An access group as the API reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessGroupRow {
    pub id: AccessGroupId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub description: Option<String>,
    pub version: u64,
}

/// One member of an access group; exactly one of the four ids is set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessGroupMember {
    pub model_group: Option<ModelGroupId>,
    pub mcp_server: Option<litellm_domain::ids::McpServerId>,
    pub agent: Option<litellm_domain::ids::AgentId>,
    pub claude_code_plugin: Option<litellm_domain::ids::ClaudeCodePluginId>,
}

/// The members an access group write replaces: a kind that is `None` is left as it is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemberSet {
    pub model_groups: Option<Vec<ModelGroupId>>,
    pub mcp_servers: Option<Vec<litellm_domain::ids::McpServerId>>,
    pub claude_code_plugins: Option<Vec<litellm_domain::ids::ClaudeCodePluginId>>,
}

/// Grants (reads) and access groups with their members.
pub trait GrantAdminRepo: Send + Sync {
    /// The grants whose grantee the scope can see, by id after `after`; the visibility predicate
    /// is part of the query.
    fn list_grants(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        filter: &GrantFilter,
        after: Option<GrantId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<GrantRow>, TenancyError>> + Send;

    fn get_grant(&self, id: GrantId)
    -> impl Future<Output = Result<GrantRow, TenancyError>> + Send;

    fn create_access_group(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
        owner_org: Option<OrgId>,
        name: &str,
        description: Option<&str>,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn get_access_group(
        &self,
        id: AccessGroupId,
    ) -> impl Future<Output = Result<AccessGroupRow, TenancyError>> + Send;

    fn list_access_groups(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        after: Option<AccessGroupId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<AccessGroupRow>, TenancyError>> + Send;

    fn update_access_group(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
        expected_version: u64,
        name: Option<&str>,
        description: Option<Option<&str>>,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    /// Refused (`CascadeConflict(Grants)`) while grants reference the group.
    fn delete_access_group(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn access_group_members(
        &self,
        id: AccessGroupId,
    ) -> impl Future<Output = Result<Vec<AccessGroupMember>, TenancyError>> + Send;

    /// Replaces, at `expected_version` and in one transaction, the members of each kind `members`
    /// names; members of the other kinds, and the agents, stay.
    fn set_members(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
        expected_version: u64,
        members: &MemberSet,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

    /// The owner of each live, approved MCP server in `ids` (`None` = global); a server that is
    /// missing, deleted or not approved is absent from the answer.
    fn mcp_server_owners(
        &self,
        ids: &[litellm_domain::ids::McpServerId],
    ) -> impl Future<
        Output = Result<Vec<(litellm_domain::ids::McpServerId, Option<OrgId>)>, TenancyError>,
    > + Send;

    /// The owner of each live model group in `ids` (`None` = global); a missing one is
    /// `NotFound`.
    fn model_group_owners(
        &self,
        ids: &[ModelGroupId],
    ) -> impl Future<Output = Result<Vec<(ModelGroupId, Option<OrgId>)>, TenancyError>> + Send;

    /// The owner of each live Claude Code plugin in `ids` (`None` = global); a plugin that is
    /// missing or deleted is absent from the answer.
    fn claude_code_plugin_owners(
        &self,
        ids: &[litellm_domain::ids::ClaudeCodePluginId],
    ) -> impl Future<
        Output = Result<
            Vec<(litellm_domain::ids::ClaudeCodePluginId, Option<OrgId>)>,
            TenancyError,
        >,
    > + Send;
}
