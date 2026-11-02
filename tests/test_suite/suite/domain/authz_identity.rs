use std::collections::BTreeSet;

use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, DenyReason, KeyScope, ProviderScope, Role, RoleGrant,
    RoleScope, Subject, Target, authorize,
};
use litellm_domain::ids::{ApiKeyId, OrgId, ProjectId, TeamId, UserId};
use ulid::Ulid;

use AdminResource as R;

fn u(n: u128) -> Ulid {
    Ulid::from_parts(1_793_491_200_000, n)
}
fn org(n: u128) -> OrgId {
    OrgId::new(u(n))
}
fn team(n: u128) -> TeamId {
    TeamId::new(u(n))
}
fn project(n: u128) -> ProjectId {
    ProjectId::new(u(n))
}
fn user(n: u128) -> UserId {
    UserId::new(u(n))
}

const ME: u128 = 100;
const OTHER: u128 = 200;
const ORG_A: u128 = 1;
const ORG_B: u128 = 2;
const TEAM_A: u128 = 11;
const TEAM_B: u128 = 12;
const PROJECT_A: u128 = 21;
const PROJECT_B: u128 = 22;

const ALLOW: Decision = Decision::Allow;
const NOT_PERMITTED: Decision = Decision::Deny(DenyReason::NotPermitted);

fn missing(s: KeyScope) -> Decision {
    Decision::Deny(DenyReason::MissingKeyScope(s))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Who {
    PlatformAdmin,
    PlatformViewer,
    OrgAdmin,
    TeamAdmin,
    ProjectAdmin,
    Member,
    Viewer,
    BillingAdmin,
}

const EVERYONE: [Who; 8] = [
    Who::PlatformAdmin,
    Who::PlatformViewer,
    Who::OrgAdmin,
    Who::TeamAdmin,
    Who::ProjectAdmin,
    Who::Member,
    Who::Viewer,
    Who::BillingAdmin,
];

fn grant_of(who: Who) -> RoleGrant {
    let (role, scope) = match who {
        Who::PlatformAdmin => (Role::PlatformAdmin, RoleScope::Platform),
        Who::PlatformViewer => (Role::PlatformViewer, RoleScope::Platform),
        Who::BillingAdmin => (Role::BillingAdmin, RoleScope::Platform),
        Who::OrgAdmin => (Role::OrgAdmin, RoleScope::Org(org(ORG_A))),
        Who::TeamAdmin => (Role::TeamAdmin, RoleScope::Team(team(TEAM_A))),
        Who::Member => (Role::Member, RoleScope::Team(team(TEAM_A))),
        Who::Viewer => (Role::Viewer, RoleScope::Team(team(TEAM_A))),
        Who::ProjectAdmin => (Role::ProjectAdmin, RoleScope::Project(project(PROJECT_A))),
    };
    RoleGrant { role, scope }
}

fn session(grants: Vec<RoleGrant>) -> Subject {
    Subject {
        caller: Caller::Session { user: user(ME) },
        grants,
    }
}
fn as_role(who: Who) -> Subject {
    session(vec![grant_of(who)])
}
fn api_key(scopes: &[KeyScope], owner: Option<UserId>, grants: Vec<RoleGrant>) -> Subject {
    Subject {
        caller: Caller::Key {
            key: ApiKeyId::new(u(7)),
            owner_user: owner,
            scopes: scopes.iter().copied().collect::<BTreeSet<_>>(),
        },
        grants,
    }
}

/// Where the target sits. Org-level targets of ORG_A carry no team, team-level ones carry
/// TEAM_A and PROJECT_A so that every role held in ORG_A reaches them and only the role rule
/// decides. Every target is owned by OTHER, so self-service never applies in the table.
#[derive(Debug, Clone, Copy)]
enum At {
    Platform,
    OwnOrg,
    OwnTeam,
    OtherOrg,
}

const EVERYWHERE: [At; 4] = [At::Platform, At::OwnOrg, At::OwnTeam, At::OtherOrg];

fn target(at: At, provider_bound: bool) -> Target {
    let scoped = |o: u128| provider_bound.then_some(ProviderScope::Org(org(o)));
    let base = Target {
        owner_user: Some(user(OTHER)),
        ..Target::default()
    };
    match at {
        At::Platform => Target {
            provider_scope: provider_bound.then_some(ProviderScope::Platform),
            ..base
        },
        At::OwnOrg => Target {
            org: Some(org(ORG_A)),
            provider_scope: scoped(ORG_A),
            ..base
        },
        At::OwnTeam => Target {
            org: Some(org(ORG_A)),
            team: Some(team(TEAM_A)),
            project: Some(project(PROJECT_A)),
            provider_scope: scoped(ORG_A),
            ..base
        },
        At::OtherOrg => Target {
            org: Some(org(ORG_B)),
            team: Some(team(TEAM_B)),
            project: Some(project(PROJECT_B)),
            provider_scope: scoped(ORG_B),
            ..base
        },
    }
}

const PROVIDER_BOUND: [R; 6] = [
    R::IdentityProviders,
    R::RoleMappings,
    R::ScimTokens,
    R::ScimGuard,
    R::JwtKeyMappings,
    R::UserIdentities,
];

/// The roles §8.21.12 (and the license rows of §8.17.15) allow for `action` at `at`;
/// a "—" cell is a role missing from the returned set.
fn expected(action: Action, at: At) -> BTreeSet<Who> {
    use Who::{OrgAdmin as OA, PlatformAdmin as PA, PlatformViewer as PV, TeamAdmin as TA};
    let own = matches!(at, At::OwnOrg | At::OwnTeam);
    let cells: &[Who] = match action {
        Action::Read(r) if PROVIDER_BOUND.contains(&r) => {
            if own {
                &[PA, PV, OA]
            } else {
                &[PA, PV]
            }
        }
        Action::Write(r) if PROVIDER_BOUND.contains(&r) => {
            if own {
                &[PA, OA]
            } else {
                &[PA]
            }
        }
        Action::ApproveScimGuard => {
            if own {
                &[PA, OA]
            } else {
                &[PA]
            }
        }
        Action::Read(R::EmailDomains | R::AuthPolicy) => {
            if own {
                &[PA, PV, OA]
            } else {
                &[PA, PV]
            }
        }
        Action::Write(R::EmailDomains | R::AuthPolicy) => {
            if own {
                &[PA, OA]
            } else {
                &[PA]
            }
        }
        Action::Read(R::AuthSettings | R::License) => &[PA, PV],
        Action::Write(R::AuthSettings | R::License)
        | Action::Read(R::DeploymentIdentity)
        | Action::Write(R::DeploymentIdentity)
        | Action::ApproveEmailDomain
        | Action::ConfirmPlatformRoleMapping => &[PA],
        Action::Read(R::Sessions) | Action::Write(R::Sessions) | Action::MergeUsers => {
            if own {
                &[PA, OA]
            } else {
                &[PA]
            }
        }
        Action::Read(R::Invitations) => match at {
            At::OwnTeam => &[PA, PV, OA, TA],
            At::OwnOrg => &[PA, PV, OA],
            At::Platform | At::OtherOrg => &[PA, PV],
        },
        Action::Write(R::Invitations) => match at {
            At::OwnTeam => &[PA, OA, TA],
            At::OwnOrg => &[PA, OA],
            At::Platform | At::OtherOrg => &[PA],
        },
        _ => &[],
    };
    cells.iter().copied().collect()
}

fn table_actions() -> Vec<(Action, bool)> {
    let provider: Vec<(Action, bool)> = PROVIDER_BOUND
        .iter()
        .flat_map(|r| [(Action::Read(*r), true), (Action::Write(*r), true)])
        .collect();
    let plain: Vec<(Action, bool)> = [
        R::EmailDomains,
        R::AuthSettings,
        R::AuthPolicy,
        R::Sessions,
        R::Invitations,
        R::License,
        R::DeploymentIdentity,
    ]
    .iter()
    .flat_map(|r| [(Action::Read(*r), false), (Action::Write(*r), false)])
    .collect();
    let privileged = [
        (Action::ApproveScimGuard, true),
        (Action::ConfirmPlatformRoleMapping, true),
        (Action::ApproveEmailDomain, false),
        (Action::MergeUsers, false),
    ];
    provider
        .into_iter()
        .chain(plain)
        .chain(privileged)
        .collect()
}

#[test]
fn table_8_21_12_cell_by_cell() {
    let wrong: Vec<String> = table_actions()
        .into_iter()
        .flat_map(|(action, bound)| {
            EVERYWHERE.into_iter().flat_map(move |at| {
                let allowed = expected(action, at);
                EVERYONE.into_iter().filter_map(move |who| {
                    let want = if allowed.contains(&who) {
                        ALLOW
                    } else {
                        NOT_PERMITTED
                    };
                    let got = authorize(&as_role(who), &action, &target(at, bound));
                    (got != want)
                        .then(|| format!("{who:?} {action:?} at {at:?}: {got:?}, want {want:?}"))
                })
            })
        })
        .collect();
    assert!(wrong.is_empty(), "wrong cells:\n{}", wrong.join("\n"));
}

#[test]
fn org_admin_cannot_touch_other_org_provider() {
    let oa = as_role(Who::OrgAdmin);
    let mismatched = |scope: Option<ProviderScope>| Target {
        org: Some(org(ORG_A)),
        provider_scope: scope,
        ..Target::default()
    };
    for r in PROVIDER_BOUND {
        for action in [Action::Read(r), Action::Write(r)] {
            assert_eq!(
                authorize(
                    &oa,
                    &action,
                    &mismatched(Some(ProviderScope::Org(org(ORG_B))))
                ),
                NOT_PERMITTED,
                "{action:?} on another org's provider inside own org"
            );
            assert_eq!(
                authorize(&oa, &action, &mismatched(Some(ProviderScope::Platform))),
                NOT_PERMITTED,
                "{action:?} on a platform provider bound to own org"
            );
            assert_eq!(
                authorize(&oa, &action, &mismatched(None)),
                NOT_PERMITTED,
                "{action:?} without a provider scope"
            );
            assert_eq!(
                authorize(
                    &oa,
                    &action,
                    &mismatched(Some(ProviderScope::Org(org(ORG_A))))
                ),
                ALLOW,
                "{action:?} on own provider"
            );
        }
    }
    let foreign = mismatched(Some(ProviderScope::Org(org(ORG_B))));
    assert_eq!(
        authorize(&oa, &Action::ApproveScimGuard, &foreign),
        NOT_PERMITTED
    );
    assert_eq!(
        authorize(
            &oa,
            &Action::ConfirmPlatformRoleMapping,
            &target(At::OwnOrg, true)
        ),
        NOT_PERMITTED
    );
}

#[test]
fn viewer_never_reads_deployment_identity() {
    let pv = as_role(Who::PlatformViewer);
    for at in EVERYWHERE {
        assert_eq!(
            authorize(
                &pv,
                &Action::Read(R::DeploymentIdentity),
                &target(at, false)
            ),
            NOT_PERMITTED
        );
        assert_eq!(
            authorize(&pv, &Action::Read(R::Sessions), &target(at, false)),
            NOT_PERMITTED
        );
    }
    let viewer_key = api_key(
        &[KeyScope::AdminRead],
        None,
        vec![grant_of(Who::PlatformViewer)],
    );
    assert_eq!(
        authorize(
            &viewer_key,
            &Action::Read(R::DeploymentIdentity),
            &Target::default()
        ),
        NOT_PERMITTED
    );
    assert_eq!(
        authorize(&viewer_key, &Action::Read(R::License), &Target::default()),
        ALLOW
    );
}

#[test]
fn entitlements_readable_by_any_admin_caller() {
    let read = Action::ReadEntitlements;
    let anywhere = Target::default();
    assert_eq!(authorize(&session(vec![]), &read, &anywhere), ALLOW);
    for who in EVERYONE {
        assert_eq!(authorize(&as_role(who), &read, &anywhere), ALLOW, "{who:?}");
    }
    assert_eq!(
        authorize(
            &api_key(&[KeyScope::AdminRead], Some(user(ME)), vec![]),
            &read,
            &anywhere
        ),
        ALLOW
    );
    assert_eq!(
        authorize(
            &api_key(&[KeyScope::AdminWrite], None, vec![]),
            &read,
            &anywhere
        ),
        ALLOW
    );
    assert_eq!(
        authorize(
            &api_key(
                &[KeyScope::Inference],
                Some(user(ME)),
                vec![grant_of(Who::PlatformAdmin)]
            ),
            &read,
            &anywhere
        ),
        missing(KeyScope::AdminRead)
    );
    let master = |grants| Subject {
        caller: Caller::MasterKey,
        grants,
    };
    assert_eq!(
        authorize(
            &master(vec![grant_of(Who::PlatformAdmin)]),
            &read,
            &anywhere
        ),
        ALLOW
    );
    assert_eq!(authorize(&master(vec![]), &read, &anywhere), NOT_PERMITTED);
    assert_eq!(
        authorize(&session(vec![]), &Action::Read(R::License), &anywhere),
        NOT_PERMITTED
    );
}

#[test]
fn users_see_their_own_identities_and_sessions() {
    let mine = Target {
        org: Some(org(ORG_A)),
        owner_user: Some(user(ME)),
        provider_scope: Some(ProviderScope::Platform),
        ..Target::default()
    };
    let nobody = Target {
        owner_user: None,
        ..mine
    };
    for subject in [
        session(vec![]),
        as_role(Who::Viewer),
        as_role(Who::TeamAdmin),
    ] {
        assert_eq!(
            authorize(&subject, &Action::Read(R::UserIdentities), &mine),
            ALLOW
        );
        assert_eq!(
            authorize(&subject, &Action::Read(R::Sessions), &mine),
            ALLOW
        );
        assert_eq!(
            authorize(&subject, &Action::Write(R::Sessions), &mine),
            ALLOW
        );
        assert_eq!(
            authorize(&subject, &Action::Write(R::UserIdentities), &mine),
            NOT_PERMITTED
        );
        assert_eq!(
            authorize(&subject, &Action::Read(R::Sessions), &nobody),
            NOT_PERMITTED
        );
        assert_eq!(
            authorize(&subject, &Action::MergeUsers, &mine),
            NOT_PERMITTED
        );
    }
    let member_own_team = Target {
        team: Some(team(TEAM_A)),
        ..mine
    };
    let member = as_role(Who::Member);
    for r in [
        R::IdentityProviders,
        R::ScimTokens,
        R::JwtKeyMappings,
        R::AuthPolicy,
        R::License,
    ] {
        assert_eq!(
            authorize(&member, &Action::Read(r), &member_own_team),
            NOT_PERMITTED,
            "{r:?}"
        );
    }
    let service_account = api_key(&[KeyScope::AdminRead, KeyScope::AdminWrite], None, vec![]);
    assert_eq!(
        authorize(&service_account, &Action::Read(R::Sessions), &nobody),
        NOT_PERMITTED
    );
    assert_eq!(
        authorize(
            &api_key(&[KeyScope::AdminRead], Some(user(ME)), vec![]),
            &Action::Read(R::Sessions),
            &mine
        ),
        ALLOW
    );
    assert_eq!(
        authorize(
            &api_key(&[KeyScope::Inference], Some(user(ME)), vec![]),
            &Action::Read(R::Sessions),
            &mine
        ),
        missing(KeyScope::AdminRead)
    );
}

#[test]
fn keys_need_admin_write_scope_for_identity_writes_and_approvals() {
    let own = target(At::OwnOrg, true);
    let read_only = api_key(
        &[KeyScope::AdminRead],
        None,
        vec![grant_of(Who::PlatformAdmin)],
    );
    for action in [
        Action::Write(R::IdentityProviders),
        Action::ApproveEmailDomain,
        Action::ApproveScimGuard,
        Action::MergeUsers,
        Action::ConfirmPlatformRoleMapping,
    ] {
        assert_eq!(
            authorize(&read_only, &action, &own),
            missing(KeyScope::AdminWrite),
            "{action:?}"
        );
    }
    let org_service_account = api_key(&[KeyScope::AdminWrite], None, vec![grant_of(Who::OrgAdmin)]);
    assert_eq!(
        authorize(
            &org_service_account,
            &Action::Write(R::IdentityProviders),
            &own
        ),
        ALLOW
    );
    assert_eq!(
        authorize(
            &org_service_account,
            &Action::ApproveEmailDomain,
            &target(At::OwnOrg, false)
        ),
        NOT_PERMITTED
    );
    let platform_writer = api_key(
        &[KeyScope::AdminWrite],
        None,
        vec![grant_of(Who::PlatformAdmin)],
    );
    assert_eq!(
        authorize(
            &platform_writer,
            &Action::ConfirmPlatformRoleMapping,
            &target(At::Platform, true)
        ),
        ALLOW
    );
    let master = Subject {
        caller: Caller::MasterKey,
        grants: vec![grant_of(Who::PlatformAdmin)],
    };
    assert_eq!(
        authorize(
            &master,
            &Action::Read(R::DeploymentIdentity),
            &Target::default()
        ),
        ALLOW
    );
    let keyless_master = Subject {
        caller: Caller::MasterKey,
        grants: vec![],
    };
    assert_eq!(
        authorize(
            &keyless_master,
            &Action::Read(R::DeploymentIdentity),
            &Target::default()
        ),
        NOT_PERMITTED
    );
}
