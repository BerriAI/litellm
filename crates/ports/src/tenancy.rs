//! Tenancy writes (design §6.1, §6.3, §8.11.2 P2 subset; plan Task 14, D5, D17, D30).
//!
//! Every write method is one transaction that writes the entity, bumps the configuration
//! revision of the affected organization (D17), and records one `audit_log` row plus one
//! `admin_audit` outbox event. Authorization happens in the application layer against a
//! [`Target`] built from database rows by [`TenancyRepo::load_target`] (roadmap P10 carry (1)).

use std::future::Future;

use litellm_domain::authz::{Role, RoleGrant, Subject, Target};
use litellm_domain::ids::{
    ApiKeyId, EndUserId, EventId, GrantId, MembershipId, ModelGroupId, OrgId, ProjectId,
    ServiceAccountId, TagId, TeamId, UserId,
};
use litellm_domain::limits::LimitPolicy;

use crate::config::Grantee;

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
}

impl AuditActorKind {
    pub fn name(&self) -> &'static str {
        match self {
            AuditActorKind::User => "user",
            AuditActorKind::Key => "key",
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
    #[error("invalid input: {0}")]
    Validation(String),
    #[error("persistence failed: {0}")]
    Persistence(String),
}

/// Tenancy persistence. Ids come from the caller; each write method is one transaction.
pub trait TenancyRepo: Send + Sync {
    /// The organization and, in the same transaction, its `org-system` team (D30). Its
    /// revision row comes from the `organizations` insert trigger and is bumped once.
    fn create_org(
        &self,
        audit: &AuditEntry,
        o: &NewOrg,
        id: OrgId,
        system_team: TeamId,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    fn create_team(
        &self,
        audit: &AuditEntry,
        t: &NewTeam,
        id: TeamId,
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
    /// returns the new version.
    fn set_limit_policy(
        &self,
        audit: &AuditEntry,
        target: LimitTarget,
        policy: Option<&LimitPolicy>,
        expected_version: u64,
    ) -> impl Future<Output = Result<u64, TenancyError>> + Send;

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
}
