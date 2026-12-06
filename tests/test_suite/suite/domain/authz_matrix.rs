//! The authorization matrix of the management API (plan P10 Task 3; design §8.11, §6.2): every
//! row of `fixtures/admin/authz_matrix.toml` is built into a `Subject` and a `Target` and checked
//! against `authorize`.

use std::collections::BTreeSet;

use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, DenyReason, KeyScope, OwnerReach, ProviderScope, Role,
    RoleGrant, RoleScope, Subject, Target, authorize,
};
use litellm_domain::ids::{ApiKeyId, OrgId, ProjectId, TeamId, UserId};
use litellm_test_suite::workspace_root;
use ulid::Ulid;

fn u(n: u128) -> Ulid {
    Ulid::from_parts(1_793_491_200_000, n)
}

const ME: u128 = 100;

fn role_of(name: &str) -> Role {
    name.parse()
        .unwrap_or_else(|_| panic!("unknown role {name}"))
}

/// The subject of a role holding it at the scope of organization 1, team 1 and project 1.
fn subject_of(role: Role) -> Subject {
    let scope = match role {
        Role::PlatformAdmin | Role::PlatformViewer | Role::BillingAdmin => RoleScope::Platform,
        Role::OrgAdmin => RoleScope::Org(OrgId::new(u(1))),
        Role::TeamAdmin | Role::Member | Role::Viewer => RoleScope::Team(TeamId::new(u(1))),
        Role::ProjectAdmin => RoleScope::Project(ProjectId::new(u(1))),
    };
    Subject {
        caller: Caller::Session {
            user: UserId::new(u(ME)),
        },
        grants: vec![RoleGrant { role, scope }],
    }
}

fn target_of(relation: &str) -> Target {
    let org = |n| Some(OrgId::new(u(n)));
    let team = |n| Some(TeamId::new(u(n)));
    let project = |n| Some(ProjectId::new(u(n)));
    let base = Target {
        org: org(1),
        team: team(1),
        ..Target::default()
    };
    match relation {
        "platform" => Target::default(),
        "own_org" => Target {
            org: org(1),
            ..Target::default()
        },
        "other_org" => Target {
            org: org(2),
            team: team(2),
            ..Target::default()
        },
        "own_team" => base,
        "other_team_same_org" => Target {
            team: team(2),
            ..base
        },
        "own_project" => Target {
            project: project(1),
            ..base
        },
        "other_project_same_team" => Target {
            project: project(2),
            ..base
        },
        "own_object" => Target {
            owner_user: Some(UserId::new(u(ME))),
            ..base
        },
        "other_object" => Target {
            owner_user: Some(UserId::new(u(999))),
            ..base
        },
        // Identity resources: the owning provider row decides (`ProviderScope`), and the
        // organization is that provider's.
        "own_org_provider" => Target {
            org: org(1),
            provider_scope: Some(ProviderScope::Org(OrgId::new(u(1)))),
            ..Target::default()
        },
        "other_org_provider" => Target {
            org: org(2),
            provider_scope: Some(ProviderScope::Org(OrgId::new(u(2)))),
            ..Target::default()
        },
        "platform_provider" => Target {
            provider_scope: Some(ProviderScope::Platform),
            ..Target::default()
        },
        // Another user's records in organization 1, by where that user holds roles (`owner_reach`).
        "own_org_owner_org_only" => owned_in_org_1(OwnerReach::OrgOnly, None),
        "own_org_owner_other_orgs_too" => owned_in_org_1(OwnerReach::AlsoOtherOrgs, None),
        "own_org_owner_platform" => owned_in_org_1(OwnerReach::Platform, None),
        "own_org_provider_owner_org_only" => owned_in_org_1(
            OwnerReach::OrgOnly,
            Some(ProviderScope::Org(OrgId::new(u(1)))),
        ),
        "own_org_provider_owner_other_orgs_too" => owned_in_org_1(
            OwnerReach::AlsoOtherOrgs,
            Some(ProviderScope::Org(OrgId::new(u(1)))),
        ),
        other => panic!("unknown relation {other}"),
    }
}

/// A record of user 999 (not the caller) in organization 1, whose owner holds roles as `reach`
/// says, reached through `provider` when the record is an identity resource.
fn owned_in_org_1(reach: OwnerReach, provider: Option<ProviderScope>) -> Target {
    Target {
        org: Some(OrgId::new(u(1))),
        owner_user: Some(UserId::new(u(999))),
        provider_scope: provider,
        owner_reach: Some(reach),
        ..Target::default()
    }
}

fn resource_named(name: &str) -> AdminResource {
    AdminResource::ALL
        .iter()
        .copied()
        .find(|resource| format!("{resource:?}") == name)
        .unwrap_or_else(|| panic!("unknown resource {name}"))
}

fn action_of(subject_or_action: &str, action: &str) -> Action {
    match (subject_or_action, action) {
        ("rotate_key", _) => Action::RotateKey,
        ("resolve_billing", _) => Action::ResolveBilling,
        ("read_request_log_body", _) => Action::ReadRequestLogBody,
        ("adjust_budget", _) => Action::AdjustBudget,
        ("import_billing", _) => Action::ImportBilling,
        ("ingest_external_logs", _) => Action::IngestExternalLogs,
        ("erase_request_logs", _) => Action::EraseRequestLogs,
        ("run_health_check", _) => Action::RunHealthCheck,
        ("update_org_profile", _) => Action::UpdateOrgProfile,
        ("review_guardrail", _) => Action::ReviewGuardrail,
        (resource, "read") => Action::Read(resource_named(resource)),
        (resource, "write") => Action::Write(resource_named(resource)),
        (resource, "test") => Action::Test(resource_named(resource)),
        other => panic!("unknown action {other:?}"),
    }
}

fn rows() -> Vec<[String; 5]> {
    let path = workspace_root().join("tests/test_suite/fixtures/admin/authz_matrix.toml");
    let table: toml::Table = toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    table["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let cells: Vec<String> = row
                .as_array()
                .unwrap()
                .iter()
                .map(|cell| cell.as_str().unwrap().to_owned())
                .collect();
            <[String; 5]>::try_from(cells).unwrap()
        })
        .collect()
}

#[test]
fn every_role_scope_resource_action_cell_matches_the_table() {
    let rows = rows();
    let roles: BTreeSet<&str> = rows.iter().map(|row| row[0].as_str()).collect();
    for needed in [
        "platform_admin",
        "platform_viewer",
        "org_admin",
        "team_admin",
        "project_admin",
        "member",
        "viewer",
        "billing_admin",
    ] {
        assert!(roles.contains(needed), "the matrix has no row for {needed}");
    }
    for [role, relation, resource, action, expected] in &rows {
        let decision = authorize(
            &subject_of(role_of(role)),
            &action_of(resource, action),
            &target_of(relation),
        );
        let allowed = decision == Decision::Allow;
        assert_eq!(
            allowed,
            expected == "allow",
            "{role} at {relation} on {resource} {action}: {decision:?}, expected {expected}"
        );
    }
}

#[test]
fn org_admin_cannot_reach_platform_or_other_orgs() {
    let subject = subject_of(Role::OrgAdmin);
    let outside = [
        Target::default(),
        target_of("other_org"),
        Target {
            org: None,
            owner_reach: None,
            ..Target::default()
        },
    ];
    for resource in AdminResource::ALL {
        for target in &outside {
            for action in [Action::Read(*resource), Action::Write(*resource)] {
                assert_eq!(
                    authorize(&subject, &action, target),
                    Decision::Deny(DenyReason::NotPermitted),
                    "{action:?} at {target:?}"
                );
            }
        }
    }
}

#[test]
fn platform_viewer_never_reads_request_log_bodies() {
    assert_eq!(
        authorize(
            &subject_of(Role::PlatformViewer),
            &Action::ReadRequestLogBody,
            &Target::default()
        ),
        Decision::Deny(DenyReason::NotPermitted)
    );
}

#[test]
fn billing_admin_lists_request_logs_but_has_no_body_or_tenant_write() {
    let subject = subject_of(Role::BillingAdmin);
    let at = target_of("own_team");
    assert_eq!(
        authorize(&subject, &Action::Read(AdminResource::RequestLogs), &at),
        Decision::Allow
    );
    assert_eq!(
        authorize(&subject, &Action::ReadRequestLogBody, &at),
        Decision::Deny(DenyReason::NotPermitted)
    );
    for resource in AdminResource::ALL {
        assert_eq!(
            authorize(&subject, &Action::Write(*resource), &at),
            Decision::Deny(DenyReason::NotPermitted),
            "{resource:?}"
        );
    }
}

#[test]
fn project_admin_is_limited_to_own_project_and_viewer_is_read_only() {
    let admin = subject_of(Role::ProjectAdmin);
    let allowed: Vec<AdminResource> = AdminResource::ALL
        .iter()
        .copied()
        .filter(|resource| {
            authorize(&admin, &Action::Write(*resource), &target_of("own_project"))
                == Decision::Allow
        })
        .collect();
    assert_eq!(allowed, [AdminResource::Keys, AdminResource::Limits]);
    for resource in AdminResource::ALL {
        assert_eq!(
            authorize(
                &admin,
                &Action::Read(*resource),
                &target_of("other_project_same_team")
            ),
            Decision::Deny(DenyReason::NotPermitted),
            "{resource:?}"
        );
    }
    let viewer = subject_of(Role::Viewer);
    for resource in AdminResource::ALL {
        assert_eq!(
            authorize(&viewer, &Action::Write(*resource), &target_of("own_team")),
            Decision::Deny(DenyReason::NotPermitted),
            "{resource:?}"
        );
    }
}

#[test]
fn team_admin_writes_projects_of_own_team_only() {
    let subject = subject_of(Role::TeamAdmin);
    let projects = Action::Write(AdminResource::Projects);
    assert_eq!(
        authorize(&subject, &projects, &target_of("own_project")),
        Decision::Allow
    );
    for relation in ["other_team_same_org", "own_org", "other_org", "platform"] {
        assert_eq!(
            authorize(&subject, &projects, &target_of(relation)),
            Decision::Deny(DenyReason::NotPermitted),
            "{relation}"
        );
    }
}

#[test]
fn key_caller_needs_admin_scope_before_grants_apply() {
    let caller = Caller::Key {
        key: ApiKeyId::new(u(7)),
        scopes: BTreeSet::from([KeyScope::Inference]),
        owner_user: None,
    };
    let subject = Subject {
        caller,
        grants: vec![RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Platform,
        }],
    };
    for resource in AdminResource::ALL {
        assert_eq!(
            authorize(&subject, &Action::Read(*resource), &Target::default()),
            Decision::Deny(DenyReason::MissingKeyScope(KeyScope::AdminRead))
        );
        assert_eq!(
            authorize(&subject, &Action::Write(*resource), &Target::default()),
            Decision::Deny(DenyReason::MissingKeyScope(KeyScope::AdminWrite))
        );
    }
}

#[test]
fn team_admin_creates_service_accounts_only_inside_own_team_and_not_above_its_own_role() {
    use litellm_domain::authz::authorize_service_account_write;
    let subject = subject_of(Role::TeamAdmin);
    let own_team = target_of("own_team");
    for granted in [Role::TeamAdmin, Role::Member, Role::Viewer] {
        assert_eq!(
            authorize_service_account_write(&subject, granted, &own_team),
            Decision::Allow,
            "{granted:?}"
        );
    }
    // A role above the team admin, or one that does not belong to a team, is refused.
    for granted in [
        Role::OrgAdmin,
        Role::PlatformAdmin,
        Role::PlatformViewer,
        Role::BillingAdmin,
        Role::ProjectAdmin,
    ] {
        assert_eq!(
            authorize_service_account_write(&subject, granted, &own_team),
            Decision::Deny(DenyReason::NotPermitted),
            "{granted:?}"
        );
    }
    // Another team, the organization level, the platform level and a project are not its own team.
    for relation in [
        "other_team_same_org",
        "own_org",
        "other_org",
        "platform",
        "own_project",
    ] {
        assert_eq!(
            authorize_service_account_write(&subject, Role::Member, &target_of(relation)),
            Decision::Deny(DenyReason::NotPermitted),
            "{relation}"
        );
    }
    // Plain authorization never lets a team admin write a service account.
    assert_eq!(
        authorize(
            &subject,
            &Action::Write(AdminResource::ServiceAccounts),
            &own_team
        ),
        Decision::Deny(DenyReason::NotPermitted)
    );
    // An org admin passes the same gate at its own organization, within its own ceiling.
    let org_admin = subject_of(Role::OrgAdmin);
    assert_eq!(
        authorize_service_account_write(&org_admin, Role::TeamAdmin, &own_team),
        Decision::Allow
    );
    assert_eq!(
        authorize_service_account_write(&org_admin, Role::OrgAdmin, &target_of("own_org")),
        Decision::Allow
    );
    assert_eq!(
        authorize_service_account_write(&org_admin, Role::TeamAdmin, &target_of("other_org")),
        Decision::Deny(DenyReason::NotPermitted)
    );
    // A member never writes one.
    assert_eq!(
        authorize_service_account_write(
            &subject_of(Role::Member),
            Role::Member,
            &target_of("own_object")
        ),
        Decision::Deny(DenyReason::NotPermitted)
    );
}

#[test]
fn provider_connections_are_every_console_sessions_own_and_nobody_elses() {
    use litellm_domain::authz::KeyScope;
    let mine = target_of("own_object");
    let theirs = target_of("other_object");
    let roleless = Subject {
        caller: Caller::Session {
            user: UserId::new(u(ME)),
        },
        grants: Vec::new(),
    };
    for action in [
        Action::Read(AdminResource::ProviderConnections),
        Action::Write(AdminResource::ProviderConnections),
    ] {
        assert_eq!(authorize(&roleless, &action, &mine), Decision::Allow);
        assert_eq!(
            authorize(&roleless, &action, &theirs),
            Decision::Deny(DenyReason::NotPermitted)
        );
        for role in [
            Role::PlatformAdmin,
            Role::PlatformViewer,
            Role::BillingAdmin,
            Role::OrgAdmin,
            Role::TeamAdmin,
            Role::ProjectAdmin,
            Role::Member,
            Role::Viewer,
        ] {
            assert_eq!(
                authorize(&subject_of(role), &action, &mine),
                Decision::Allow,
                "{role:?}"
            );
            assert_eq!(
                authorize(&subject_of(role), &action, &theirs),
                Decision::Deny(DenyReason::NotPermitted),
                "{role:?}"
            );
        }
        // An API key or a gateway-issued token is not a console session, whatever it carries.
        let key = Subject {
            caller: Caller::Key {
                key: litellm_domain::ids::ApiKeyId::new(u(5)),
                owner_user: Some(UserId::new(u(ME))),
                scopes: [KeyScope::AdminRead, KeyScope::AdminWrite].into(),
            },
            grants: Vec::new(),
        };
        assert_eq!(
            authorize(&key, &action, &mine),
            Decision::Deny(DenyReason::NotPermitted)
        );
    }
}

/// Design §8.11 P10 write-back: personal provider connections are a self-service resource, never
/// a platform role's permission, so the role summaries of the platform roles never list them.
#[test]
fn platform_roles_list_no_provider_connection_permission() {
    use litellm_domain::permissions::role_permissions;
    for role in [Role::PlatformAdmin, Role::PlatformViewer] {
        let held = role_permissions(role);
        assert!(!held.contains("provider_connections:read"), "{role:?}");
        assert!(!held.contains("provider_connections:write"), "{role:?}");
    }
    // The exclusion is that resource only: a platform admin still writes the rest.
    assert!(role_permissions(Role::PlatformAdmin).contains("settings:write"));
    assert!(role_permissions(Role::PlatformViewer).contains("settings:read"));
}
