//! Role-based authorization decision (spec §6.2): a pure function, default deny.

use std::collections::BTreeSet;

use crate::ids::{ApiKeyId, OrgId, ProjectId, TeamId, UserId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    PlatformAdmin,
    PlatformViewer,
    OrgAdmin,
    TeamAdmin,
    ProjectAdmin,
    Member,
    Viewer,
    BillingAdmin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoleScope {
    Platform,
    Org(OrgId),
    Team(TeamId),
    Project(ProjectId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RoleGrant {
    pub role: Role,
    pub scope: RoleScope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyScope {
    Inference,
    Mcp,
    AdminRead,
    AdminWrite,
    GuardrailsApply,
    WorkflowsWrite,
    KeyClaimSelf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Caller {
    Session {
        user: UserId,
    },
    Key {
        key: ApiKeyId,
        owner_user: Option<UserId>,
        scopes: BTreeSet<KeyScope>,
    },
}

/// `grants` are the owner user's current roles, or the roles bound to a ServiceAccount at creation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Subject {
    pub caller: Caller,
    pub grants: Vec<RoleGrant>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdminResource {
    Organizations,
    Teams,
    Users,
    Memberships,
    Keys,
    Tags,
    Limits,
    ModelGroups,
    Deployments,
    Credentials,
    McpServers,
    Plugins,
    Spend,
    BillingOperations,
    AuditLogs,
    RequestLogs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Action {
    Inference,
    Mcp,
    Read(AdminResource),
    Write(AdminResource),
    RotateKey,
    ClaimKey,
    ResolveBilling,
    ReadRequestLogBody,
}

/// `org = None` denotes a global resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Target {
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
    pub owner_user: Option<UserId>,
    pub key: Option<ApiKeyId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenyReason {
    MissingKeyScope(KeyScope),
    NotPermitted,
    ClaimNotSelf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Deny(DenyReason),
}

/// Spec §6.2. Key scopes gate first; then any allowing role grant wins; everything else is denied.
pub fn authorize(subject: &Subject, action: &Action, target: &Target) -> Decision {
    if let Caller::Key { key, scopes, .. } = &subject.caller
        && let Some(decision) = key_gate(*key, scopes, action, target)
    {
        return decision;
    }
    let me = caller_user(&subject.caller);
    if subject
        .grants
        .iter()
        .any(|grant| grant_allows(grant, me, action, target))
    {
        Decision::Allow
    } else {
        Decision::Deny(DenyReason::NotPermitted)
    }
}

fn caller_user(caller: &Caller) -> Option<UserId> {
    match caller {
        Caller::Session { user } => Some(*user),
        Caller::Key { owner_user, .. } => *owner_user,
    }
}

/// The scope an API key must carry for `action` (`ClaimKey` is handled before this by `key_gate`).
fn required_scope(action: &Action) -> KeyScope {
    match action {
        Action::Inference => KeyScope::Inference,
        Action::Mcp => KeyScope::Mcp,
        Action::Read(_) => KeyScope::AdminRead,
        Action::Write(_)
        | Action::RotateKey
        | Action::ClaimKey
        | Action::ResolveBilling
        | Action::ReadRequestLogBody => KeyScope::AdminWrite,
    }
}

/// `Some(decision)` is final; `None` continues to the role check.
fn key_gate(
    key: ApiKeyId,
    scopes: &BTreeSet<KeyScope>,
    action: &Action,
    target: &Target,
) -> Option<Decision> {
    if matches!(action, Action::ClaimKey) && scopes.contains(&KeyScope::KeyClaimSelf) {
        return Some(if target.key == Some(key) {
            Decision::Allow
        } else {
            Decision::Deny(DenyReason::ClaimNotSelf)
        });
    }
    let needed = required_scope(action);
    if !scopes.contains(&needed) {
        return Some(Decision::Deny(DenyReason::MissingKeyScope(needed)));
    }
    // Inference and MCP are authorised by the scope itself; no role grants them.
    matches!(action, Action::Inference | Action::Mcp).then_some(Decision::Allow)
}

fn grant_allows(grant: &RoleGrant, me: Option<UserId>, action: &Action, target: &Target) -> bool {
    match (grant.role, grant.scope) {
        (Role::PlatformAdmin, RoleScope::Platform) => {
            !matches!(action, Action::Inference | Action::Mcp)
        }
        (Role::PlatformViewer, RoleScope::Platform) => matches!(action, Action::Read(_)),
        (Role::BillingAdmin, RoleScope::Platform) => matches!(
            action,
            Action::ResolveBilling
                | Action::Read(AdminResource::BillingOperations | AdminResource::Spend)
        ),
        (Role::OrgAdmin, RoleScope::Org(o)) => target.org == Some(o) && org_admin_allows(action),
        (Role::TeamAdmin, RoleScope::Team(t)) => {
            target.team == Some(t) && team_admin_allows(action)
        }
        (Role::ProjectAdmin, RoleScope::Project(p)) => {
            target.project == Some(p) && project_admin_allows(action)
        }
        (Role::Member, RoleScope::Team(t)) => {
            target.team == Some(t)
                && matches!((me, target.owner_user), (Some(a), Some(b)) if a == b)
                && member_allows(action)
        }
        (Role::Viewer, RoleScope::Team(t)) => target.team == Some(t) && viewer_allows(action),
        (
            Role::PlatformAdmin
            | Role::PlatformViewer
            | Role::BillingAdmin
            | Role::OrgAdmin
            | Role::TeamAdmin
            | Role::ProjectAdmin
            | Role::Member
            | Role::Viewer,
            RoleScope::Platform | RoleScope::Org(_) | RoleScope::Team(_) | RoleScope::Project(_),
        ) => false,
    }
}

fn org_manages(resource: AdminResource) -> bool {
    match resource {
        AdminResource::Teams
        | AdminResource::Users
        | AdminResource::Memberships
        | AdminResource::Keys
        | AdminResource::Tags
        | AdminResource::Limits
        | AdminResource::ModelGroups
        | AdminResource::Deployments
        | AdminResource::Credentials
        | AdminResource::McpServers
        | AdminResource::Plugins => true,
        AdminResource::Organizations
        | AdminResource::Spend
        | AdminResource::BillingOperations
        | AdminResource::AuditLogs
        | AdminResource::RequestLogs => false,
    }
}

fn org_admin_allows(action: &Action) -> bool {
    match action {
        Action::Read(r) => {
            org_manages(*r)
                || matches!(
                    r,
                    AdminResource::Spend
                        | AdminResource::AuditLogs
                        | AdminResource::RequestLogs
                        | AdminResource::Organizations
                )
        }
        Action::Write(r) => org_manages(*r),
        Action::RotateKey => true,
        Action::Inference
        | Action::Mcp
        | Action::ClaimKey
        | Action::ResolveBilling
        | Action::ReadRequestLogBody => false,
    }
}

fn team_admin_allows(action: &Action) -> bool {
    match action {
        Action::Read(r) => matches!(
            r,
            AdminResource::Memberships
                | AdminResource::Keys
                | AdminResource::Teams
                | AdminResource::Spend
                | AdminResource::Limits
        ),
        Action::Write(r) => matches!(r, AdminResource::Memberships | AdminResource::Keys),
        Action::RotateKey | Action::ClaimKey => true,
        Action::Inference | Action::Mcp | Action::ResolveBilling | Action::ReadRequestLogBody => {
            false
        }
    }
}

fn project_admin_allows(action: &Action) -> bool {
    match action {
        Action::Read(r) | Action::Write(r) => {
            matches!(r, AdminResource::Keys | AdminResource::Limits)
        }
        Action::RotateKey => true,
        Action::Inference
        | Action::Mcp
        | Action::ClaimKey
        | Action::ResolveBilling
        | Action::ReadRequestLogBody => false,
    }
}

fn member_allows(action: &Action) -> bool {
    match action {
        Action::Read(r) => matches!(r, AdminResource::Keys | AdminResource::Spend),
        Action::Write(r) => matches!(r, AdminResource::Keys),
        Action::RotateKey => true,
        Action::Inference
        | Action::Mcp
        | Action::ClaimKey
        | Action::ResolveBilling
        | Action::ReadRequestLogBody => false,
    }
}

fn viewer_allows(action: &Action) -> bool {
    match action {
        Action::Read(r) => matches!(
            r,
            AdminResource::Teams
                | AdminResource::Memberships
                | AdminResource::Keys
                | AdminResource::Spend
                | AdminResource::Limits
        ),
        Action::Inference
        | Action::Mcp
        | Action::Write(_)
        | Action::RotateKey
        | Action::ClaimKey
        | Action::ResolveBilling
        | Action::ReadRequestLogBody => false,
    }
}
