//! Management-API rules that are pure functions of who is asking (design §8.11; plan P10 Task 8).

pub mod audit_action;
pub mod fallback_graph;
pub mod settings;

pub use audit_action::AuditAction;

use std::collections::BTreeSet;

use crate::authz::grant_allows;
use crate::authz::{
    Action, AdminResource, Caller, ProviderScope, RoleGrant, RoleScope, Subject, Target,
};
use crate::ids::{OrgId, ProjectId, TeamId, UserId};

/// Which rows of a resource a caller may list; every list query applies it in SQL, never after
/// the fact, so a tampered cursor can move the position but never widen what is visible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisibleScope {
    /// Every row.
    Platform,
    /// The rows of these organizations.
    Orgs(BTreeSet<OrgId>),
    /// The rows of these teams.
    Teams(BTreeSet<TeamId>),
    /// The rows of these projects (a project administrator).
    Projects(BTreeSet<ProjectId>),
    /// Only the caller's own objects, and only in the teams whose grants allow it: the rows with
    /// `owner_user = user AND team_id IN teams`.
    Own {
        user: UserId,
        teams: BTreeSet<TeamId>,
    },
    /// A mix of the above (an organization admin who is also a plain member elsewhere).
    Scoped {
        orgs: BTreeSet<OrgId>,
        teams: BTreeSet<TeamId>,
        projects: BTreeSet<ProjectId>,
        own: Option<(UserId, BTreeSet<TeamId>)>,
    },
    /// Nothing: the caller holds no role that reads this resource.
    Nothing,
}

/// The rows `subject` may read of `resource`, decided grant by grant with the same rules
/// [`authorize`](crate::authz::authorize) uses, so the two cannot disagree. A key or external
/// caller that lacks the admin-read scope sees nothing.
pub fn visible_scope(subject: &Subject, resource: AdminResource) -> VisibleScope {
    let action = Action::Read(resource);
    let me = match &subject.caller {
        Caller::Session { user } => Some(*user),
        Caller::Key {
            owner_user, scopes, ..
        } => {
            if !scopes.contains(&crate::authz::KeyScope::AdminRead) {
                return VisibleScope::Nothing;
            }
            *owner_user
        }
        Caller::External { user, scopes, .. } => {
            if !scopes.contains(&crate::authz::KeyScope::AdminRead) {
                return VisibleScope::Nothing;
            }
            *user
        }
        Caller::MasterKey => None,
    };
    let mut orgs = BTreeSet::new();
    let mut teams = BTreeSet::new();
    let mut projects = BTreeSet::new();
    let mut own_teams = BTreeSet::new();
    for grant in &subject.grants {
        let RoleGrant { scope, .. } = *grant;
        match scope {
            RoleScope::Platform => {
                if grant_allows(grant, me, &action, &Target::default()) {
                    return VisibleScope::Platform;
                }
            }
            RoleScope::Org(org) => {
                // A provider-bound resource (identity providers, role mappings, SCIM, jwt-key
                // mappings) is reached through a provider of the same organization, the target
                // `authorize` is given for such a row; other resources ignore the provider scope.
                let at = Target {
                    org: Some(org),
                    provider_scope: Some(ProviderScope::Org(org)),
                    ..Target::default()
                };
                if grant_allows(grant, me, &action, &at) {
                    orgs.insert(org);
                }
            }
            RoleScope::Team(team) => {
                let at = Target {
                    team: Some(team),
                    ..Target::default()
                };
                if grant_allows(grant, me, &action, &at) {
                    teams.insert(team);
                } else if let Some(user) = me {
                    let own_at = Target {
                        owner_user: Some(user),
                        ..at
                    };
                    if grant_allows(grant, me, &action, &own_at) {
                        own_teams.insert(team);
                    }
                }
            }
            RoleScope::Project(project) => {
                let at = Target {
                    project: Some(project),
                    ..Target::default()
                };
                if grant_allows(grant, me, &action, &at) {
                    projects.insert(project);
                }
            }
        }
    }
    let own = me
        .filter(|_| !own_teams.is_empty())
        .map(|user| (user, own_teams));
    match (orgs.is_empty(), teams.is_empty(), projects.is_empty(), own) {
        (true, true, true, None) => VisibleScope::Nothing,
        (false, true, true, None) => VisibleScope::Orgs(orgs),
        (true, false, true, None) => VisibleScope::Teams(teams),
        (true, true, false, None) => VisibleScope::Projects(projects),
        (true, true, true, Some((user, teams))) => VisibleScope::Own { user, teams },
        (_, _, _, own) => VisibleScope::Scoped {
            orgs,
            teams,
            projects,
            own,
        },
    }
}
