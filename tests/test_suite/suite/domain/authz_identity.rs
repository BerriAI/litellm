use std::collections::BTreeSet;

use litellm_domain::authz::{
    Action, AdminResource, AuthMethod, Caller, Decision, DenyReason, KeyScope, OwnerReach,
    ProviderScope, Role, RoleGrant, RoleScope, Subject, Target, authorize, authorize_merge,
    gateway_token_key_scopes, owner_reach,
};
use litellm_domain::ids::{
    ApiKeyId, IdentityProviderId, OAuthGrantId, OrgId, ProjectId, TeamId, UserId,
};
use litellm_domain::oauth::scope::OAuthScope;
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
        owner_reach: Some(OwnerReach::OrgOnly),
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
        Action::Read(R::GatedConfigs) => {
            if own {
                &[PA, PV, OA]
            } else {
                &[PA, PV]
            }
        }
        Action::MergeUsers | Action::DebugLogin => &[PA],
        Action::Read(R::Sessions) | Action::Write(R::Sessions) => {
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
        R::GatedConfigs,
    ]
    .iter()
    .flat_map(|r| [(Action::Read(*r), false), (Action::Write(*r), false)])
    .collect();
    let privileged = [
        (Action::ApproveScimGuard, true),
        (Action::ConfirmPlatformRoleMapping, true),
        (Action::ApproveEmailDomain, false),
        (Action::MergeUsers, false),
        (Action::DebugLogin, true),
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
        owner_reach: Some(OwnerReach::OrgOnly),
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

fn reach(r: Option<OwnerReach>) -> Target {
    Target {
        org: Some(org(ORG_A)),
        owner_user: Some(user(OTHER)),
        provider_scope: Some(ProviderScope::Org(org(ORG_A))),
        owner_reach: r,
        ..Target::default()
    }
}

const ORG_ADMIN_WRITE: [(Option<OwnerReach>, Decision); 5] = [
    (Some(OwnerReach::OrgOnly), ALLOW),
    (Some(OwnerReach::AlsoOtherOrgs), NOT_PERMITTED),
    (Some(OwnerReach::Platform), NOT_PERMITTED),
    (Some(OwnerReach::NotInOrg), NOT_PERMITTED),
    (None, NOT_PERMITTED),
];

#[test]
fn org_admin_cannot_act_on_users_beyond_its_org() {
    let oa = as_role(Who::OrgAdmin);
    let pa = as_role(Who::PlatformAdmin);
    let writes = [
        Action::Write(R::Sessions),
        Action::Write(R::UserIdentities),
        Action::Write(R::JwtKeyMappings),
    ];
    for action in writes {
        for (r, want) in ORG_ADMIN_WRITE {
            assert_eq!(authorize(&oa, &action, &reach(r)), want, "{action:?} {r:?}");
            assert_eq!(
                authorize(&pa, &action, &reach(r)),
                ALLOW,
                "platform admin {action:?} {r:?}"
            );
        }
    }
    let platform_admin_self = Target {
        owner_user: Some(user(ME)),
        ..reach(Some(OwnerReach::Platform))
    };
    for action in [
        Action::Read(R::Sessions),
        Action::Write(R::Sessions),
        Action::Read(R::UserIdentities),
    ] {
        assert_eq!(
            authorize(&pa, &action, &platform_admin_self),
            ALLOW,
            "{action:?}"
        );
        assert_eq!(
            authorize(
                &session(vec![]),
                &action,
                &Target {
                    owner_reach: None,
                    ..platform_admin_self
                }
            ),
            ALLOW
        );
    }
}

#[test]
fn org_admin_cannot_map_claim_to_platform_admin_key() {
    let platform_owned_key = reach(Some(OwnerReach::Platform));
    let oa = as_role(Who::OrgAdmin);
    assert_eq!(
        authorize(&oa, &Action::Write(R::JwtKeyMappings), &platform_owned_key),
        NOT_PERMITTED
    );
    let oa_key = api_key(
        &[KeyScope::AdminWrite],
        Some(user(ME)),
        vec![grant_of(Who::OrgAdmin)],
    );
    assert_eq!(
        authorize(
            &oa_key,
            &Action::Write(R::JwtKeyMappings),
            &platform_owned_key
        ),
        NOT_PERMITTED
    );
    assert_eq!(
        authorize(
            &oa_key,
            &Action::Write(R::JwtKeyMappings),
            &reach(Some(OwnerReach::OrgOnly))
        ),
        ALLOW
    );
}

fn merge_party(n: u128, o: u128, r: Option<OwnerReach>) -> Target {
    Target {
        org: Some(org(o)),
        owner_user: Some(user(n)),
        owner_reach: r,
        ..Target::default()
    }
}

#[test]
fn merge_requires_both_users_wholly_in_org() {
    let oa = as_role(Who::OrgAdmin);
    let inside = Some(OwnerReach::OrgOnly);
    let ok = |n: u128| merge_party(n, ORG_A, inside);
    assert_eq!(authorize_merge(&oa, &ok(1), &ok(2)), ALLOW);
    assert_eq!(authorize(&oa, &Action::MergeUsers, &ok(1)), NOT_PERMITTED);
    for bad in [
        Some(OwnerReach::Platform),
        Some(OwnerReach::AlsoOtherOrgs),
        Some(OwnerReach::NotInOrg),
        None,
    ] {
        let other = merge_party(2, ORG_A, bad);
        assert_eq!(
            authorize_merge(&oa, &other, &ok(1)),
            NOT_PERMITTED,
            "source {bad:?}"
        );
        assert_eq!(
            authorize_merge(&oa, &ok(1), &other),
            NOT_PERMITTED,
            "destination {bad:?}"
        );
    }
    let in_b = merge_party(2, ORG_B, inside);
    assert_eq!(authorize_merge(&oa, &ok(1), &in_b), NOT_PERMITTED);
    assert_eq!(authorize_merge(&oa, &in_b, &ok(1)), NOT_PERMITTED);
    assert_eq!(authorize_merge(&oa, &ok(1), &ok(1)), NOT_PERMITTED);
    let pa = as_role(Who::PlatformAdmin);
    let platform = |n: u128| merge_party(n, ORG_A, Some(OwnerReach::Platform));
    assert_eq!(authorize_merge(&pa, &platform(1), &platform(2)), ALLOW);
    assert_eq!(authorize_merge(&pa, &ok(1), &in_b), ALLOW);
    assert_eq!(authorize_merge(&pa, &ok(1), &ok(1)), NOT_PERMITTED);
    for who in [
        Who::PlatformViewer,
        Who::TeamAdmin,
        Who::Member,
        Who::BillingAdmin,
    ] {
        assert_eq!(
            authorize_merge(&as_role(who), &ok(1), &ok(2)),
            NOT_PERMITTED,
            "{who:?}"
        );
    }
    let read_only = api_key(
        &[KeyScope::AdminRead],
        None,
        vec![grant_of(Who::PlatformAdmin)],
    );
    assert_eq!(
        authorize_merge(&read_only, &ok(1), &ok(2)),
        missing(KeyScope::AdminWrite)
    );
}

#[test]
fn owner_reach_from_grants() {
    let a = org(ORG_A);
    let platform = (
        RoleGrant {
            role: Role::PlatformViewer,
            scope: RoleScope::Platform,
        },
        None,
    );
    let org_a = (grant_of(Who::OrgAdmin), Some(a));
    let team_a = (grant_of(Who::Member), Some(a));
    let team_b = (
        RoleGrant {
            role: Role::Member,
            scope: RoleScope::Team(team(TEAM_B)),
        },
        Some(org(ORG_B)),
    );
    let org_b = (
        RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(org(ORG_B)),
        },
        None,
    );
    assert_eq!(owner_reach(&[org_a, platform], a), OwnerReach::Platform);
    assert_eq!(owner_reach(&[platform], a), OwnerReach::Platform);
    assert_eq!(owner_reach(&[team_a, team_b], a), OwnerReach::AlsoOtherOrgs);
    assert_eq!(owner_reach(&[org_a, org_b], a), OwnerReach::AlsoOtherOrgs);
    assert_eq!(owner_reach(&[team_b], a), OwnerReach::NotInOrg);
    assert_eq!(owner_reach(&[], a), OwnerReach::NotInOrg);
    assert_eq!(owner_reach(&[org_a, team_a], a), OwnerReach::OrgOnly);
    let service_account = (
        RoleGrant {
            role: Role::TeamAdmin,
            scope: RoleScope::Team(team(TEAM_A)),
        },
        Some(a),
    );
    assert_eq!(owner_reach(&[service_account], a), OwnerReach::OrgOnly);
    let malformed_platform = (
        RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Team(team(TEAM_A)),
        },
        Some(a),
    );
    assert_eq!(owner_reach(&[malformed_platform], a), OwnerReach::Platform);
}

#[test]
fn email_domain_revoke_of_a_verified_claim_is_platform_admin_only() {
    let claim = target(At::OwnOrg, false);
    assert_eq!(
        authorize(
            &as_role(Who::OrgAdmin),
            &Action::Write(R::EmailDomains),
            &claim
        ),
        ALLOW
    );
    assert_eq!(
        authorize(&as_role(Who::OrgAdmin), &Action::ApproveEmailDomain, &claim),
        NOT_PERMITTED
    );
    assert_eq!(
        authorize(
            &as_role(Who::PlatformAdmin),
            &Action::ApproveEmailDomain,
            &claim
        ),
        ALLOW
    );
}

#[test]
fn org_admin_reads_of_other_users_respect_the_ceiling() {
    let expected = [
        (Some(OwnerReach::OrgOnly), ALLOW),
        (Some(OwnerReach::AlsoOtherOrgs), ALLOW),
        (Some(OwnerReach::Platform), NOT_PERMITTED),
        (Some(OwnerReach::NotInOrg), NOT_PERMITTED),
        (None, NOT_PERMITTED),
    ];
    let oa = as_role(Who::OrgAdmin);
    let reads = [
        Action::Read(R::Sessions),
        Action::Read(R::UserIdentities),
        Action::Read(R::JwtKeyMappings),
    ];
    for action in reads {
        for (r, want) in expected {
            assert_eq!(authorize(&oa, &action, &reach(r)), want, "{action:?} {r:?}");
            for who in [Who::PlatformAdmin, Who::PlatformViewer] {
                let got = authorize(&as_role(who), &action, &reach(r));
                let platform_want =
                    if who == Who::PlatformViewer && action == Action::Read(R::Sessions) {
                        NOT_PERMITTED
                    } else {
                        ALLOW
                    };
                assert_eq!(got, platform_want, "{who:?} {action:?} {r:?}");
            }
        }
    }
    for (r, want) in [
        (None, NOT_PERMITTED),
        (Some(OwnerReach::OrgOnly), ALLOW),
        (Some(OwnerReach::Platform), NOT_PERMITTED),
    ] {
        let service_account_key_mapping = Target {
            owner_user: None,
            ..reach(r)
        };
        assert_eq!(
            authorize(
                &oa,
                &Action::Read(R::JwtKeyMappings),
                &service_account_key_mapping
            ),
            want,
            "{r:?}"
        );
    }
    let own = Target {
        owner_user: Some(user(ME)),
        ..reach(None)
    };
    for subject in [session(vec![]), oa] {
        assert_eq!(authorize(&subject, &Action::Read(R::Sessions), &own), ALLOW);
        assert_eq!(
            authorize(&subject, &Action::Read(R::UserIdentities), &own),
            ALLOW
        );
    }
}

fn external(scopes: &[KeyScope], grants: Vec<RoleGrant>) -> Subject {
    Subject {
        caller: Caller::External {
            user: Some(user(ME)),
            method: AuthMethod::Jwt {
                provider: IdentityProviderId::new(u(31)),
            },
            scopes: scopes.iter().copied().collect::<BTreeSet<_>>(),
        },
        grants,
    }
}

#[test]
fn external_caller_needs_admin_scope_for_admin_actions() {
    let own = target(At::OwnOrg, true);
    let inference_only = external(&[KeyScope::Inference], vec![grant_of(Who::PlatformAdmin)]);
    assert_eq!(authorize(&inference_only, &Action::Inference, &own), ALLOW);
    for (action, needed) in [
        (Action::Read(R::Users), KeyScope::AdminRead),
        (Action::ReadEntitlements, KeyScope::AdminRead),
        (Action::Write(R::IdentityProviders), KeyScope::AdminWrite),
        (Action::ApproveEmailDomain, KeyScope::AdminWrite),
        (Action::Mcp, KeyScope::Mcp),
    ] {
        assert_eq!(
            authorize(&inference_only, &action, &own),
            missing(needed),
            "{action:?}"
        );
    }

    let platform_writer = external(&[KeyScope::AdminWrite], vec![grant_of(Who::PlatformAdmin)]);
    assert_eq!(
        authorize(&platform_writer, &Action::Write(R::IdentityProviders), &own),
        ALLOW
    );
    assert_eq!(
        authorize(&platform_writer, &Action::ReadEntitlements, &own),
        ALLOW
    );
    let org_writer = external(&[KeyScope::AdminWrite], vec![grant_of(Who::OrgAdmin)]);
    assert_eq!(
        authorize(&org_writer, &Action::Write(R::IdentityProviders), &own),
        ALLOW
    );
    assert_eq!(
        authorize(
            &org_writer,
            &Action::ApproveEmailDomain,
            &target(At::OwnOrg, false)
        ),
        NOT_PERMITTED
    );
    assert_eq!(
        authorize(
            &org_writer,
            &Action::Write(R::IdentityProviders),
            &target(At::OtherOrg, true)
        ),
        NOT_PERMITTED
    );
    let scoped_without_roles = external(&[KeyScope::AdminRead, KeyScope::AdminWrite], vec![]);
    assert_eq!(
        authorize(&scoped_without_roles, &Action::Read(R::Users), &own),
        NOT_PERMITTED
    );
    // Self-service reads still follow the external caller's user.
    let mine = Target {
        owner_user: Some(user(ME)),
        ..Target::default()
    };
    assert_eq!(
        authorize(&scoped_without_roles, &Action::Read(R::Sessions), &mine),
        ALLOW
    );
    // Without a key of its own an external caller can never claim one as itself.
    let claimer = external(&[KeyScope::KeyClaimSelf], vec![]);
    let any_key = Target {
        key: Some(ApiKeyId::new(u(7))),
        ..Target::default()
    };
    assert_eq!(
        authorize(&claimer, &Action::ClaimKey, &any_key),
        Decision::Deny(DenyReason::ClaimNotSelf)
    );
}

fn allowed_roles(action: Action, at: At, owner_reach: Option<OwnerReach>, owner: u128) -> Vec<Who> {
    let t = Target {
        owner_user: Some(user(owner)),
        owner_reach,
        ..target(at, false)
    };
    EVERYONE
        .into_iter()
        .filter(|who| authorize(&as_role(*who), &action, &t) == ALLOW)
        .collect()
}

fn roles_at(action: Action, at: At) -> Vec<Who> {
    allowed_roles(action, at, Some(OwnerReach::OrgOnly), OTHER)
}

#[test]
fn mcp_stdio_manage_is_platform_admin_only() {
    for at in EVERYWHERE {
        assert_eq!(
            roles_at(Action::Write(R::McpStdioSpecs), at),
            vec![Who::PlatformAdmin],
            "{at:?}"
        );
        assert_eq!(
            roles_at(Action::Read(R::McpStdioSpecs), at),
            vec![Who::PlatformAdmin, Who::PlatformViewer],
            "{at:?}"
        );
    }
    for r in [R::McpCatalog, R::OauthClients, R::SandboxInstances] {
        for at in EVERYWHERE {
            assert_eq!(
                roles_at(Action::Write(r), at),
                vec![Who::PlatformAdmin],
                "{r:?} {at:?}"
            );
        }
    }
}

#[test]
fn mcp_settings_override_is_read_and_written_by_its_own_org_admin_only() {
    for at in [At::OwnOrg, At::OwnTeam] {
        assert_eq!(
            roles_at(Action::Write(R::McpSettings), at),
            vec![Who::PlatformAdmin, Who::OrgAdmin],
            "{at:?}"
        );
        assert_eq!(
            roles_at(Action::Read(R::McpSettings), at),
            vec![Who::PlatformAdmin, Who::PlatformViewer, Who::OrgAdmin],
            "{at:?}"
        );
    }
    for at in [At::Platform, At::OtherOrg] {
        assert_eq!(
            roles_at(Action::Write(R::McpSettings), at),
            vec![Who::PlatformAdmin],
            "{at:?}"
        );
        assert_eq!(
            roles_at(Action::Read(R::McpSettings), at),
            vec![Who::PlatformAdmin, Who::PlatformViewer],
            "{at:?}"
        );
    }
}

#[test]
fn mcp_catalog_is_read_by_an_org_admin_in_its_own_organization_only() {
    for at in [At::OwnOrg, At::OwnTeam] {
        assert_eq!(
            roles_at(Action::Read(R::McpCatalog), at),
            vec![Who::PlatformAdmin, Who::PlatformViewer, Who::OrgAdmin],
            "{at:?}"
        );
    }
    for at in [At::Platform, At::OtherOrg] {
        assert_eq!(
            roles_at(Action::Read(R::McpCatalog), at),
            vec![Who::PlatformAdmin, Who::PlatformViewer],
            "{at:?}"
        );
    }
}

#[test]
fn tools_are_written_by_the_owning_org_admin_and_by_a_team_admin_at_its_own_team_only() {
    let w = Action::Write(R::Tools);
    assert_eq!(roles_at(w, At::Platform), vec![Who::PlatformAdmin]);
    assert_eq!(
        roles_at(w, At::OwnOrg),
        vec![Who::PlatformAdmin, Who::OrgAdmin]
    );
    assert_eq!(
        roles_at(w, At::OwnTeam),
        vec![Who::PlatformAdmin, Who::OrgAdmin, Who::TeamAdmin]
    );
    assert_eq!(roles_at(w, At::OtherOrg), vec![Who::PlatformAdmin]);
    assert_eq!(
        roles_at(Action::Read(R::Tools), At::OwnTeam),
        vec![
            Who::PlatformAdmin,
            Who::PlatformViewer,
            Who::OrgAdmin,
            Who::TeamAdmin
        ]
    );
    assert_eq!(
        roles_at(Action::Read(R::Tools), At::OtherOrg),
        vec![Who::PlatformAdmin, Who::PlatformViewer]
    );
}

#[test]
fn openapi_spec_manage_follows_server_ownership() {
    let w = Action::Write(R::McpOpenapiSpecs);
    assert_eq!(roles_at(w, At::Platform), vec![Who::PlatformAdmin]);
    assert_eq!(
        roles_at(w, At::OwnOrg),
        vec![Who::PlatformAdmin, Who::OrgAdmin]
    );
    assert_eq!(roles_at(w, At::OtherOrg), vec![Who::PlatformAdmin]);
    for r in [
        R::McpToolsets,
        R::McpGrants,
        R::McpPermissions,
        R::McpToolPrices,
    ] {
        assert_eq!(
            roles_at(Action::Write(r), At::OwnOrg),
            vec![Who::PlatformAdmin, Who::OrgAdmin],
            "{r:?}"
        );
        assert_eq!(
            roles_at(Action::Write(r), At::Platform),
            vec![Who::PlatformAdmin],
            "{r:?}"
        );
        assert_eq!(
            roles_at(Action::Write(r), At::OtherOrg),
            vec![Who::PlatformAdmin],
            "{r:?}"
        );
    }
}

#[test]
fn org_admin_cannot_manage_global_server_or_other_org_private_server() {
    let w = Action::Write(R::McpServers);
    assert_eq!(roles_at(w, At::Platform), vec![Who::PlatformAdmin]);
    assert_eq!(roles_at(w, At::OtherOrg), vec![Who::PlatformAdmin]);
    assert_eq!(
        roles_at(w, At::OwnOrg),
        vec![Who::PlatformAdmin, Who::OrgAdmin]
    );
}

#[test]
fn member_may_submit_but_not_review_and_platform_admin_creates_directly() {
    let own = |a| allowed_roles(a, At::OwnTeam, Some(OwnerReach::OrgOnly), ME);
    assert_eq!(
        own(Action::McpSubmit),
        vec![Who::PlatformAdmin, Who::TeamAdmin, Who::Member]
    );
    assert_eq!(
        allowed_roles(
            Action::McpSubmit,
            At::OwnTeam,
            Some(OwnerReach::OrgOnly),
            OTHER
        ),
        vec![Who::PlatformAdmin, Who::TeamAdmin],
        "a member only submits on their own behalf"
    );
    assert_eq!(
        allowed_roles(
            Action::McpSubmit,
            At::OtherOrg,
            Some(OwnerReach::OrgOnly),
            ME
        ),
        vec![Who::PlatformAdmin]
    );
    assert_eq!(
        roles_at(Action::Write(R::McpServers), At::Platform),
        vec![Who::PlatformAdmin]
    );
    for who in [Who::Member, Who::TeamAdmin] {
        assert_eq!(
            authorize(
                &as_role(who),
                &Action::McpReviewSubmission,
                &target(At::OwnTeam, false)
            ),
            NOT_PERMITTED
        );
    }
}

#[test]
fn submission_review_follows_global_vs_org_ownership() {
    let a = Action::McpReviewSubmission;
    assert_eq!(roles_at(a, At::Platform), vec![Who::PlatformAdmin]);
    assert_eq!(
        roles_at(a, At::OwnOrg),
        vec![Who::PlatformAdmin, Who::OrgAdmin]
    );
    assert_eq!(roles_at(a, At::OtherOrg), vec![Who::PlatformAdmin]);
}

#[test]
fn make_public_only_for_global_servers() {
    let make = Action::McpMakePublic;
    assert_eq!(roles_at(make, At::Platform), vec![Who::PlatformAdmin]);
    for at in [At::OwnOrg, At::OwnTeam, At::OtherOrg] {
        assert_eq!(roles_at(make, at), Vec::<Who>::new(), "{at:?}");
    }
    let pin = Action::McpPin;
    assert_eq!(roles_at(pin, At::Platform), vec![Who::PlatformAdmin]);
    assert_eq!(
        roles_at(pin, At::OwnOrg),
        vec![Who::PlatformAdmin, Who::OrgAdmin]
    );
    assert_eq!(roles_at(pin, At::OtherOrg), vec![Who::PlatformAdmin]);
}

#[test]
fn session_terminate_org_admin_is_confined_to_own_org() {
    let term = Action::McpTerminateSession;
    let with = |reach| allowed_roles(term, At::OwnOrg, reach, OTHER);
    assert_eq!(
        with(Some(OwnerReach::OrgOnly)),
        vec![Who::PlatformAdmin, Who::OrgAdmin]
    );
    for reach in [
        Some(OwnerReach::AlsoOtherOrgs),
        Some(OwnerReach::NotInOrg),
        Some(OwnerReach::Platform),
        None,
    ] {
        assert_eq!(with(reach), vec![Who::PlatformAdmin], "{reach:?}");
    }
    assert_eq!(roles_at(term, At::OtherOrg), vec![Who::PlatformAdmin]);

    let view = Action::Read(R::McpSessions);
    let seen = |reach| allowed_roles(view, At::OwnOrg, reach, OTHER);
    assert_eq!(
        seen(Some(OwnerReach::AlsoOtherOrgs)),
        vec![Who::PlatformAdmin, Who::PlatformViewer, Who::OrgAdmin]
    );
    assert_eq!(
        seen(Some(OwnerReach::NotInOrg)),
        vec![Who::PlatformAdmin, Who::PlatformViewer]
    );
    assert_eq!(seen(None), vec![Who::PlatformAdmin, Who::PlatformViewer]);
}

#[test]
fn user_credential_revoke_any_confined_to_own_org_users_and_servers() {
    let revoke = Action::McpRevokeUserCredential;
    let with = |at, reach| allowed_roles(revoke, at, reach, OTHER);
    assert_eq!(
        with(At::OwnOrg, Some(OwnerReach::OrgOnly)),
        vec![Who::PlatformAdmin, Who::OrgAdmin]
    );
    for reach in [
        Some(OwnerReach::AlsoOtherOrgs),
        Some(OwnerReach::NotInOrg),
        Some(OwnerReach::Platform),
        None,
    ] {
        assert_eq!(
            with(At::OwnOrg, reach),
            vec![Who::PlatformAdmin],
            "{reach:?}"
        );
    }
    assert_eq!(
        with(At::OtherOrg, Some(OwnerReach::OrgOnly)),
        vec![Who::PlatformAdmin]
    );
    assert_eq!(
        with(At::Platform, Some(OwnerReach::OrgOnly)),
        vec![Who::PlatformAdmin]
    );
    assert_eq!(
        roles_at(Action::Write(R::McpUserCredentials), At::OwnOrg),
        vec![Who::PlatformAdmin],
        "other users' credentials are only ever revoked, never written, by an org admin"
    );
    assert_eq!(
        roles_at(Action::Read(R::McpUserCredentials), At::OwnOrg),
        vec![Who::PlatformAdmin, Who::OrgAdmin]
    );
    assert_eq!(
        roles_at(Action::Read(R::OauthClients), At::OwnOrg),
        vec![Who::PlatformAdmin]
    );
}

#[test]
fn every_authenticated_user_manages_their_own_mcp_credentials() {
    let a = Action::ManageOwnMcpCredential;
    let mine = Target {
        owner_user: Some(user(ME)),
        ..Target::default()
    };
    let theirs = Target {
        owner_user: Some(user(OTHER)),
        ..Target::default()
    };
    assert_eq!(authorize(&session(vec![]), &a, &mine), ALLOW);
    assert_eq!(authorize(&session(vec![]), &a, &theirs), NOT_PERMITTED);
    assert_eq!(
        authorize(&session(vec![grant_of(Who::PlatformAdmin)]), &a, &theirs),
        ALLOW,
        "a platform admin passes the role rule"
    );
    let key = |scopes: &[KeyScope]| api_key(scopes, Some(user(ME)), vec![]);
    assert_eq!(authorize(&key(&[KeyScope::AdminWrite]), &a, &mine), ALLOW);
    assert_eq!(
        authorize(&key(&[KeyScope::AdminWrite]), &a, &theirs),
        NOT_PERMITTED
    );
    for scope in [KeyScope::Mcp, KeyScope::Inference] {
        assert_eq!(
            authorize(&key(&[scope]), &a, &mine),
            missing(KeyScope::AdminWrite),
            "{scope:?}"
        );
    }
    let master = Subject {
        caller: Caller::MasterKey,
        grants: vec![],
    };
    assert_eq!(authorize(&master, &a, &mine), NOT_PERMITTED);
}

#[test]
fn every_user_lists_and_revokes_its_own_oauth_grants_and_only_a_platform_admin_anothers() {
    let mine = Target {
        owner_user: Some(user(ME)),
        ..Target::default()
    };
    let theirs = Target {
        owner_user: Some(user(OTHER)),
        ..Target::default()
    };
    for a in [Action::Read(R::OauthClients), Action::Write(R::OauthClients)] {
        assert_eq!(authorize(&session(vec![]), &a, &mine), ALLOW, "{a:?}");
        assert_eq!(
            authorize(&session(vec![]), &a, &theirs),
            NOT_PERMITTED,
            "{a:?}"
        );
        let theirs_allowed: Vec<Who> = EVERYONE
            .into_iter()
            .filter(|who| authorize(&as_role(*who), &a, &theirs) == ALLOW)
            .collect();
        assert_eq!(theirs_allowed, vec![Who::PlatformAdmin], "{a:?}");
        let key = api_key(&[KeyScope::AdminRead], Some(user(ME)), vec![]);
        let expected = match a {
            Action::Read(_) => ALLOW,
            _ => missing(KeyScope::AdminWrite),
        };
        assert_eq!(authorize(&key, &a, &mine), expected, "{a:?}");
    }
}

fn gateway_token(scopes: &BTreeSet<OAuthScope>) -> Subject {
    Subject {
        caller: Caller::External {
            user: Some(user(ME)),
            method: AuthMethod::GatewayOAuth {
                grant: OAuthGrantId::new(u(77)),
            },
            scopes: gateway_token_key_scopes(scopes),
        },
        grants: vec![],
    }
}

#[test]
fn oauth_gateway_token_has_mcp_scope_and_never_inference() {
    let server = litellm_domain::ids::McpServerId::new(u(5));
    let mcp_only: BTreeSet<OAuthScope> = [
        OAuthScope::Mcp,
        OAuthScope::LitellmMcp,
        OAuthScope::McpByok(server),
        OAuthScope::UpstreamIncremental(server, "files".to_owned()),
    ]
    .into();
    assert_eq!(
        gateway_token_key_scopes(&mcp_only),
        BTreeSet::from([KeyScope::Mcp])
    );
    let token = gateway_token(&mcp_only);
    assert_eq!(authorize(&token, &Action::Mcp, &Target::default()), ALLOW);
    assert_eq!(
        authorize(&token, &Action::Inference, &Target::default()),
        missing(KeyScope::Inference)
    );
    assert_eq!(
        authorize(&token, &Action::Read(R::Users), &Target::default()),
        missing(KeyScope::AdminRead)
    );

    let llm: BTreeSet<OAuthScope> = [OAuthScope::LitellmLlm].into();
    assert_eq!(
        gateway_token_key_scopes(&llm),
        BTreeSet::from([KeyScope::Inference])
    );
    assert_eq!(
        authorize(&gateway_token(&llm), &Action::Mcp, &Target::default()),
        missing(KeyScope::Mcp)
    );
    let admin: BTreeSet<OAuthScope> = [OAuthScope::AdminRead, OAuthScope::AdminWrite].into();
    assert_eq!(
        gateway_token_key_scopes(&admin),
        BTreeSet::from([KeyScope::AdminRead, KeyScope::AdminWrite])
    );
    assert!(gateway_token_key_scopes(&BTreeSet::new()).is_empty());
    let upstream_only: BTreeSet<OAuthScope> =
        [OAuthScope::UpstreamIncremental(server, "files".to_owned())].into();
    assert!(gateway_token_key_scopes(&upstream_only).is_empty());
}

#[test]
fn gateway_oauth_method_is_exhaustively_handled() {
    fn label(method: AuthMethod) -> &'static str {
        match method {
            AuthMethod::VirtualKey => "virtual_key",
            AuthMethod::Jwt { .. } => "jwt",
            AuthMethod::Introspection { .. } => "introspection",
            AuthMethod::Webhook { .. } => "webhook",
            AuthMethod::TrustedHeader { .. } => "trusted_header",
            AuthMethod::GatewayOAuth { .. } => "gateway_oauth",
            AuthMethod::BridgeEnvelope { .. } => "bridge_envelope",
            AuthMethod::System => "system",
        }
    }
    let a = AuthMethod::GatewayOAuth {
        grant: OAuthGrantId::new(u(1)),
    };
    let b = AuthMethod::GatewayOAuth {
        grant: OAuthGrantId::new(u(2)),
    };
    assert_eq!(label(a), "gateway_oauth");
    assert_ne!(a, b);
    assert_eq!(a, a);
}

#[test]
fn mcp_only_gateway_token_cannot_manage_own_credentials() {
    let server = litellm_domain::ids::McpServerId::new(u(5));
    let mine = Target {
        owner_user: Some(user(ME)),
        ..Target::default()
    };
    let a = Action::ManageOwnMcpCredential;
    let mcp_only: BTreeSet<OAuthScope> = [
        OAuthScope::Mcp,
        OAuthScope::LitellmMcp,
        OAuthScope::McpByok(server),
    ]
    .into();
    assert_eq!(
        authorize(&gateway_token(&mcp_only), &a, &mine),
        missing(KeyScope::AdminWrite)
    );
    let admin: BTreeSet<OAuthScope> = [OAuthScope::AdminWrite].into();
    assert_eq!(authorize(&gateway_token(&admin), &a, &mine), ALLOW);
}
