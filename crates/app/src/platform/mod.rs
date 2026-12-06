//! Platform features of design §8.23 and §8.24 (P9).

pub mod beta_headers;
pub mod claude_code_marketplace;
pub mod compliance;
pub mod compression;
pub mod decisions;
pub mod error;
pub mod memory;
pub mod skills;
pub mod subscription_accounts;
pub mod traces;
pub mod ui_plugins;
pub mod workflows;

use litellm_domain::authz::{
    Action, Caller, Decision, Role, RoleScope, Subject, Target, authorize,
};
use litellm_domain::ids::{OrgId, UserId};
use litellm_ports::tenancy::Actor;

use crate::auth::Principal;

/// The identity text a platform resource records as its owner: the user, else the service
/// account, else the key.
pub(crate) fn principal_id(principal: &Principal) -> Option<String> {
    principal
        .user
        .map(|user| format!("user:{user}"))
        .or_else(|| {
            principal
                .service_account
                .map(|account| format!("service_account:{account}"))
        })
        .or_else(|| principal.key.map(|key| format!("key:{key}")))
}

pub(crate) fn holds_role(subject: &Subject, role: Role, scope: RoleScope) -> bool {
    subject
        .grants
        .iter()
        .any(|grant| grant.role == role && grant.scope == scope)
}

/// Whether `actor` may do `action` to a resource owned by `owner` (`None` is a global one).
pub(crate) fn allowed(actor: &Actor, action: Action, owner: Option<OrgId>) -> bool {
    let target = Target {
        org: owner,
        ..Target::default()
    };
    matches!(authorize(&actor.subject, &action, &target), Decision::Allow)
}

/// The user behind `actor`, when there is one.
pub fn acting_user(actor: &Actor) -> Option<UserId> {
    match actor.subject.caller {
        Caller::Session { user }
        | Caller::Key {
            owner_user: Some(user),
            ..
        }
        | Caller::External {
            user: Some(user), ..
        } => Some(user),
        Caller::Key {
            owner_user: None, ..
        }
        | Caller::External { user: None, .. }
        | Caller::MasterKey => None,
    }
}

/// The organizations of the visible scope of `resource` (`admin_reach`) for a caller that is not
/// a platform reader: the organizations whose rows `actor` may read. Empty for a platform reader,
/// who needs no organization list, and for a caller with no such reach.
pub(crate) fn reached_orgs(
    actor: &Actor,
    resource: litellm_domain::authz::AdminResource,
) -> Vec<OrgId> {
    match admin_reach(actor, resource) {
        Some(litellm_ports::platform::AdminReach::Orgs(orgs)) => orgs,
        Some(litellm_ports::platform::AdminReach::All) | None => Vec::new(),
    }
}

/// The part of the visible scope of `resource` that a platform repository can honour: every row
/// for a platform role, the rows of these organizations for organization roles. A mixed scope (an
/// organization admin who is also a team member elsewhere) reaches the union of what each grant
/// reaches, so its organizations' rows stay listed exactly as `authorize` lets it get them
/// (ruling 139); the team, project and own-object parts add no organization-owned row. A scope
/// with no organization at all (a team, a project, own objects, nothing) is `None`, so the caller
/// is refused.
pub(crate) fn admin_reach(
    actor: &Actor,
    resource: litellm_domain::authz::AdminResource,
) -> Option<litellm_ports::platform::AdminReach> {
    use litellm_domain::admin::{VisibleScope, visible_scope};
    use litellm_ports::platform::AdminReach;
    match visible_scope(&actor.subject, resource) {
        VisibleScope::Platform => Some(AdminReach::All),
        VisibleScope::Orgs(orgs) | VisibleScope::Scoped { orgs, .. } if !orgs.is_empty() => {
            Some(AdminReach::Orgs(orgs.into_iter().collect()))
        }
        VisibleScope::Orgs(_)
        | VisibleScope::Scoped { .. }
        | VisibleScope::Teams(_)
        | VisibleScope::Projects(_)
        | VisibleScope::Own { .. }
        | VisibleScope::Nothing => None,
    }
}
