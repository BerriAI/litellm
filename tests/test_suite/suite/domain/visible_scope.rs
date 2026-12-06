//! Which rows a caller may list (plan P10 Task 8; design §8.11): `visible_scope` follows the same
//! grant rules as `authorize`.

use std::collections::BTreeSet;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{AdminResource, Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ApiKeyId, OrgId, TeamId, UserId};
use ulid::Ulid;

fn u(n: u128) -> Ulid {
    Ulid::from_parts(1_793_491_200_000, n)
}

fn session(grants: Vec<RoleGrant>) -> Subject {
    Subject {
        caller: Caller::Session {
            user: UserId::new(u(100)),
        },
        grants,
    }
}

fn grant(role: Role, scope: RoleScope) -> RoleGrant {
    RoleGrant { role, scope }
}

#[test]
fn platform_roles_see_everything_they_may_read() {
    let admin = session(vec![grant(Role::PlatformAdmin, RoleScope::Platform)]);
    assert_eq!(
        visible_scope(&admin, AdminResource::Teams),
        VisibleScope::Platform
    );
    let viewer = session(vec![grant(Role::PlatformViewer, RoleScope::Platform)]);
    assert_eq!(
        visible_scope(&viewer, AdminResource::Spend),
        VisibleScope::Platform
    );
    assert_eq!(
        visible_scope(&viewer, AdminResource::Sessions),
        VisibleScope::Nothing,
        "a platform viewer does not read sessions"
    );
    let billing = session(vec![grant(Role::BillingAdmin, RoleScope::Platform)]);
    assert_eq!(
        visible_scope(&billing, AdminResource::Spend),
        VisibleScope::Platform
    );
    assert_eq!(
        visible_scope(&billing, AdminResource::Teams),
        VisibleScope::Nothing
    );
}

#[test]
fn org_admin_sees_its_own_organization_only() {
    let org = OrgId::new(u(1));
    let subject = session(vec![grant(Role::OrgAdmin, RoleScope::Org(org))]);
    assert_eq!(
        visible_scope(&subject, AdminResource::Teams),
        VisibleScope::Orgs(BTreeSet::from([org]))
    );
    assert_eq!(
        visible_scope(&subject, AdminResource::Catalog),
        VisibleScope::Nothing
    );
}

#[test]
fn org_admin_sees_the_identity_providers_of_its_own_organization_as_authorize_reads_them() {
    let org = OrgId::new(u(1));
    let subject = session(vec![grant(Role::OrgAdmin, RoleScope::Org(org))]);
    assert_eq!(
        visible_scope(&subject, AdminResource::IdentityProviders),
        VisibleScope::Orgs(BTreeSet::from([org]))
    );
    let viewer = session(vec![grant(Role::PlatformViewer, RoleScope::Platform)]);
    assert_eq!(
        visible_scope(&viewer, AdminResource::IdentityProviders),
        VisibleScope::Platform
    );
    assert_eq!(
        visible_scope(&subject, AdminResource::UserIdentities),
        VisibleScope::Nothing,
        "a user-level record still needs the owner's reach, which no list target carries"
    );
}

#[test]
fn team_roles_see_their_teams_and_a_member_only_its_own_objects() {
    let team = TeamId::new(u(5));
    let admin = session(vec![grant(Role::TeamAdmin, RoleScope::Team(team))]);
    assert_eq!(
        visible_scope(&admin, AdminResource::Keys),
        VisibleScope::Teams(BTreeSet::from([team]))
    );
    let member = session(vec![grant(Role::Member, RoleScope::Team(team))]);
    assert_eq!(
        visible_scope(&member, AdminResource::Keys),
        VisibleScope::Own {
            user: UserId::new(u(100)),
            teams: BTreeSet::from([team]),
        }
    );
    assert_eq!(
        visible_scope(&member, AdminResource::Teams),
        VisibleScope::Nothing
    );
}

#[test]
fn mixed_grants_are_scoped_and_no_grants_see_nothing() {
    let (org, team) = (OrgId::new(u(1)), TeamId::new(u(5)));
    let subject = session(vec![
        grant(Role::OrgAdmin, RoleScope::Org(org)),
        grant(Role::Member, RoleScope::Team(team)),
    ]);
    assert_eq!(
        visible_scope(&subject, AdminResource::Keys),
        VisibleScope::Scoped {
            orgs: BTreeSet::from([org]),
            teams: BTreeSet::new(),
            projects: BTreeSet::new(),
            own: Some((UserId::new(u(100)), BTreeSet::from([team]))),
        }
    );
    assert_eq!(
        visible_scope(&session(Vec::new()), AdminResource::Keys),
        VisibleScope::Nothing
    );
}

#[test]
fn a_key_without_admin_read_scope_sees_nothing() {
    let subject = Subject {
        caller: Caller::Key {
            key: ApiKeyId::new(u(7)),
            scopes: BTreeSet::from([KeyScope::Inference]),
            owner_user: None,
        },
        grants: vec![grant(Role::PlatformAdmin, RoleScope::Platform)],
    };
    assert_eq!(
        visible_scope(&subject, AdminResource::Teams),
        VisibleScope::Nothing
    );
}

#[test]
fn own_object_scope_is_limited_to_the_teams_whose_grants_allow_it() {
    let (team_a, team_b) = (TeamId::new(u(5)), TeamId::new(u(6)));
    // Member in team A (own objects) and viewer in team B (read of the whole team, not own-only):
    // the own-object rows of team B must not be reached through the own-object grant of team A.
    let subject = session(vec![
        grant(Role::Member, RoleScope::Team(team_a)),
        grant(Role::Viewer, RoleScope::Team(team_b)),
    ]);
    assert_eq!(
        visible_scope(&subject, AdminResource::Keys),
        VisibleScope::Scoped {
            orgs: BTreeSet::new(),
            teams: BTreeSet::from([team_b]),
            projects: BTreeSet::new(),
            own: Some((UserId::new(u(100)), BTreeSet::from([team_a]))),
        }
    );
    // A member in A alone sees own objects of A only, never those of any other team.
    let only_a = session(vec![grant(Role::Member, RoleScope::Team(team_a))]);
    match visible_scope(&only_a, AdminResource::Keys) {
        VisibleScope::Own { teams, .. } => {
            assert!(teams.contains(&team_a));
            assert!(!teams.contains(&team_b));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_project_admin_sees_its_own_project_for_keys_and_projects_only() {
    use litellm_domain::ids::ProjectId;
    let project = ProjectId::new(u(9));
    let subject = session(vec![grant(Role::ProjectAdmin, RoleScope::Project(project))]);
    assert_eq!(
        visible_scope(&subject, AdminResource::Keys),
        VisibleScope::Projects(BTreeSet::from([project]))
    );
    assert_eq!(
        visible_scope(&subject, AdminResource::Projects),
        VisibleScope::Projects(BTreeSet::from([project]))
    );
    assert_eq!(
        visible_scope(&subject, AdminResource::Teams),
        VisibleScope::Nothing
    );
    assert_eq!(
        visible_scope(&subject, AdminResource::Memberships),
        VisibleScope::Nothing
    );
}
