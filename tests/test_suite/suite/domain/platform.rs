use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, DenyReason, KeyScope, Role, RoleGrant, RoleScope,
    Subject, Target, authorize,
};
use litellm_domain::billing::roles::UsageOrigin;
use litellm_domain::ids::{
    AgentId, HarnessSessionId, MemoryId, OrgId, PolicyId, PromptId, RouterProfileId,
    SandboxProfileId, SearchToolId, ShadowEvalJobId, SkillId, UserId, WorkflowRunId,
};
use litellm_domain::platform::scope::{Visibility, visible_to, writable_by};
use litellm_domain::platform::similarity::{cosine, normalize, top_k};
use ulid::Ulid;

fn org(n: u128) -> OrgId {
    OrgId::new(Ulid::from_parts(1_793_491_200_000, n))
}

fn user() -> UserId {
    UserId::new(Ulid::from_parts(1_793_491_200_000, 100))
}

const ALL_ROLES: [Role; 8] = [
    Role::PlatformAdmin,
    Role::PlatformViewer,
    Role::BillingAdmin,
    Role::OrgAdmin,
    Role::TeamAdmin,
    Role::ProjectAdmin,
    Role::Member,
    Role::Viewer,
];

const NEW_RESOURCES: [AdminResource; 15] = [
    AdminResource::Agents,
    AdminResource::ClaudeCodePlugins,
    AdminResource::Memories,
    AdminResource::PolicyAttachments,
    AdminResource::Policies,
    AdminResource::Prompts,
    AdminResource::ProviderBudgets,
    AdminResource::RouterProfiles,
    AdminResource::SandboxProfiles,
    AdminResource::SandboxTools,
    AdminResource::SearchTools,
    AdminResource::ShadowEvals,
    AdminResource::Skills,
    AdminResource::SubscriptionAccounts,
    AdminResource::UiPlugins,
];

fn scope_of(role: Role) -> RoleScope {
    match role {
        Role::PlatformAdmin | Role::PlatformViewer | Role::BillingAdmin => RoleScope::Platform,
        Role::OrgAdmin => RoleScope::Org(org(1)),
        Role::TeamAdmin | Role::Member | Role::Viewer => RoleScope::Team(
            litellm_domain::ids::TeamId::new(Ulid::from_parts(1_793_491_200_000, 7)),
        ),
        Role::ProjectAdmin => RoleScope::Project(litellm_domain::ids::ProjectId::new(
            Ulid::from_parts(1_793_491_200_000, 9),
        )),
    }
}

fn subject(role: Role) -> Subject {
    Subject {
        caller: Caller::Session { user: user() },
        grants: vec![RoleGrant {
            role,
            scope: scope_of(role),
        }],
    }
}

fn in_org(n: u128) -> Target {
    Target {
        org: Some(org(n)),
        team: Some(litellm_domain::ids::TeamId::new(Ulid::from_parts(
            1_793_491_200_000,
            7,
        ))),
        project: Some(litellm_domain::ids::ProjectId::new(Ulid::from_parts(
            1_793_491_200_000,
            9,
        ))),
        ..Target::default()
    }
}

fn allowed(decision: Decision) -> bool {
    decision == Decision::Allow
}

#[test]
fn global_resource_is_writable_only_by_platform_admin() {
    for role in ALL_ROLES {
        assert_eq!(
            writable_by(None, &role, org(1)),
            role == Role::PlatformAdmin,
            "{role:?}"
        );
    }
}

#[test]
fn org_private_resource_is_writable_only_by_its_own_org_admin() {
    for role in ALL_ROLES {
        assert_eq!(
            writable_by(Some(org(1)), &role, org(1)),
            role == Role::OrgAdmin,
            "{role:?}"
        );
    }
    assert!(!writable_by(Some(org(1)), &Role::OrgAdmin, org(2)));
}

#[test]
fn org_private_resource_is_invisible_to_other_orgs() {
    assert!(visible_to(Some(org(1)), org(1), false));
    assert!(!visible_to(Some(org(1)), org(2), false));
    assert!(!visible_to(Some(org(1)), org(2), true));
}

#[test]
fn global_resource_needs_grant_to_be_visible_to_an_org() {
    assert!(!visible_to(None, org(1), false));
    assert!(visible_to(None, org(1), true));
    assert_eq!(Visibility::of(None), Visibility::Global);
    assert_eq!(Visibility::of(Some(org(3))), Visibility::Org(org(3)));
}

#[test]
fn similarity_rejects_mismatched_length_zero_vector_and_non_finite() {
    let good = [1.0_f32, 2.0, 3.0];
    assert_eq!(cosine(&good, &[1.0, 2.0]), None);
    assert_eq!(cosine(&good, &[0.0, 0.0, 0.0]), None);
    assert_eq!(cosine(&[0.0, 0.0, 0.0], &good), None);
    assert_eq!(cosine(&good, &[1.0, f32::NAN, 3.0]), None);
    assert_eq!(cosine(&good, &[1.0, f32::INFINITY, 3.0]), None);
    assert_eq!(cosine(&[], &[]), None);
    assert_eq!(normalize(&[]), None);
    assert_eq!(normalize(&[0.0, 0.0]), None);
    assert_eq!(normalize(&[f32::NEG_INFINITY, 1.0]), None);
    assert!(cosine(&good, &good).is_some());
}

#[test]
fn cosine_equals_dot_of_normalized_vectors() {
    let cases: [(&[f32], &[f32]); 5] = [
        (&[1.0, 0.0], &[1.0, 0.0]),
        (&[1.0, 0.0], &[0.0, 1.0]),
        (&[1.0, 2.0, 3.0], &[-3.0, 5.0, 0.5]),
        (&[0.001, 0.002], &[1000.0, -2000.0]),
        (&[3.0, 4.0], &[-3.0, -4.0]),
    ];
    for (a, b) in cases {
        let (na, nb) = (normalize(a).unwrap(), normalize(b).unwrap());
        let dot: f32 = na.iter().zip(&nb).map(|(x, y)| x * y).sum();
        let got = cosine(a, b).unwrap();
        assert!((got - dot).abs() < 1e-6, "{a:?} {b:?}: {got} vs {dot}");
        assert!((-1.0..=1.0).contains(&got));
    }
    assert!((cosine(&[3.0, 4.0], &[-3.0, -4.0]).unwrap() + 1.0).abs() < 1e-6);
}

#[test]
fn top_k_orders_by_score_and_truncates() {
    let items = vec![
        ("far".to_owned(), vec![0.0_f32, 1.0]),
        ("near".to_owned(), vec![1.0, 0.1]),
        ("exact".to_owned(), vec![1.0, 0.0]),
        ("wrong-length".to_owned(), vec![1.0]),
        ("zero".to_owned(), vec![0.0, 0.0]),
    ];
    let got = top_k(&[2.0, 0.0], &items, 2);
    assert_eq!(
        got.iter().map(|(key, _)| key.as_str()).collect::<Vec<_>>(),
        ["exact", "near"]
    );
    assert!(got[0].1 > got[1].1);
    assert!(top_k(&[0.0, 0.0], &items, 2).is_empty());
    assert!(top_k(&[1.0, 0.0], &items, 0).is_empty());
    assert_eq!(top_k(&[1.0, 0.0], &items, 10).len(), 3);
}

#[test]
fn top_k_is_deterministic_on_ties() {
    let items = vec![
        ("b".to_owned(), vec![1.0_f32, 0.0]),
        ("c".to_owned(), vec![2.0, 0.0]),
        ("a".to_owned(), vec![3.0, 0.0]),
    ];
    let reversed: Vec<_> = items.iter().rev().cloned().collect();
    let first = top_k(&[1.0, 0.0], &items, 3);
    assert_eq!(first, top_k(&[1.0, 0.0], &reversed, 3));
    assert_eq!(
        first
            .iter()
            .map(|(key, _)| key.as_str())
            .collect::<Vec<_>>(),
        ["a", "b", "c"]
    );
}

#[test]
fn policy_test_action_requires_org_admin_or_above() {
    let test = Action::Test(AdminResource::Policies);
    assert!(allowed(authorize(
        &subject(Role::PlatformAdmin),
        &test,
        &Target::default()
    )));
    assert!(allowed(authorize(
        &subject(Role::OrgAdmin),
        &test,
        &in_org(1)
    )));
    assert!(!allowed(authorize(
        &subject(Role::OrgAdmin),
        &test,
        &in_org(2)
    )));
    assert!(!allowed(authorize(
        &subject(Role::OrgAdmin),
        &test,
        &Target::default()
    )));
    for role in [
        Role::PlatformViewer,
        Role::BillingAdmin,
        Role::TeamAdmin,
        Role::ProjectAdmin,
        Role::Member,
        Role::Viewer,
    ] {
        assert_eq!(
            allowed(authorize(&subject(role), &test, &in_org(1))),
            role == Role::PlatformAdmin,
            "{role:?}: Test is a platform_admin action on prompts, nobody else gains it"
        );
    }
    let reader = Subject {
        caller: Caller::Key {
            key: litellm_domain::ids::ApiKeyId::new(Ulid::from_parts(1_793_491_200_000, 1)),
            owner_user: Some(user()),
            scopes: [KeyScope::AdminRead].into_iter().collect(),
        },
        grants: vec![RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(org(1)),
        }],
    };
    assert_eq!(
        authorize(&reader, &test, &in_org(1)),
        Decision::Deny(DenyReason::MissingKeyScope(KeyScope::AdminWrite))
    );
}

#[test]
fn test_action_is_defined_for_policies_and_router_profiles_only() {
    // A routing test is a dry run of a router profile (user ruling 2026-12-03); every other
    // resource still has no Test action.
    for resource in NEW_RESOURCES
        .into_iter()
        .filter(|r| !matches!(r, AdminResource::Policies | AdminResource::RouterProfiles))
    {
        assert!(
            !allowed(authorize(
                &subject(Role::OrgAdmin),
                &Action::Test(resource),
                &in_org(1)
            )),
            "{resource:?}"
        );
    }
}

#[test]
fn make_public_is_platform_admin_on_a_global_resource_only() {
    let make_public = Action::MakePublic(AdminResource::Agents);
    assert!(allowed(authorize(
        &subject(Role::PlatformAdmin),
        &make_public,
        &Target::default()
    )));
    assert!(!allowed(authorize(
        &subject(Role::PlatformAdmin),
        &make_public,
        &in_org(1)
    )));
    for role in ALL_ROLES.into_iter().filter(|r| *r != Role::PlatformAdmin) {
        assert!(
            !allowed(authorize(&subject(role), &make_public, &in_org(1))),
            "{role:?}"
        );
        assert!(
            !allowed(authorize(&subject(role), &make_public, &Target::default())),
            "{role:?}"
        );
    }
}

#[test]
fn admin_resource_variants_do_not_widen_any_existing_role_mapping() {
    for resource in NEW_RESOURCES {
        for role in [
            Role::BillingAdmin,
            Role::TeamAdmin,
            Role::ProjectAdmin,
            Role::Member,
            Role::Viewer,
        ] {
            for action in [Action::Read(resource), Action::Write(resource)] {
                let prompts_read = resource == AdminResource::Prompts
                    && matches!(
                        role,
                        Role::Member | Role::Viewer | Role::TeamAdmin | Role::ProjectAdmin
                    )
                    && action == Action::Read(resource);
                // [用户裁定 2026-12-05] §8.23.7.1: a team admin reads and writes its own team's
                // stored agent definitions (the target carries the team).
                let team_agents = resource == AdminResource::Agents && role == Role::TeamAdmin;
                // [用户裁定 2026-12-06：ruling 86] a team admin and a member read the search tools
                // their team can see (callable fields only); writing them stays with the org.
                let search_tools_read = resource == AdminResource::SearchTools
                    && matches!(role, Role::TeamAdmin | Role::Member)
                    && action == Action::Read(resource);
                assert_eq!(
                    allowed(authorize(&subject(role), &action, &in_org(1))),
                    prompts_read || team_agents || search_tools_read,
                    "{role:?} {action:?}"
                );
            }
        }
        assert!(
            allowed(authorize(
                &subject(Role::PlatformViewer),
                &Action::Read(resource),
                &Target::default()
            )),
            "{resource:?}"
        );
        assert!(
            !allowed(authorize(
                &subject(Role::PlatformViewer),
                &Action::Write(resource),
                &Target::default()
            )),
            "{resource:?}"
        );
        assert!(
            allowed(authorize(
                &subject(Role::PlatformAdmin),
                &Action::Write(resource),
                &Target::default()
            )),
            "{resource:?}"
        );
        assert!(
            !allowed(authorize(
                &subject(Role::OrgAdmin),
                &Action::Write(resource),
                &Target::default()
            )),
            "an org_admin never writes a global {resource:?}"
        );
        assert!(
            !allowed(authorize(
                &subject(Role::OrgAdmin),
                &Action::Write(resource),
                &in_org(2)
            )),
            "{resource:?}"
        );
        let own = authorize(
            &subject(Role::OrgAdmin),
            &Action::Write(resource),
            &in_org(1),
        );
        assert_eq!(
            allowed(own),
            resource != AdminResource::UiPlugins,
            "{resource:?}"
        );
    }
    let team_admin = subject(Role::TeamAdmin);
    let teams_read = authorize(&team_admin, &Action::Read(AdminResource::Teams), &in_org(1));
    assert!(allowed(teams_read));
    let credentials = authorize(
        &team_admin,
        &Action::Write(AdminResource::Credentials),
        &in_org(1),
    );
    assert!(!allowed(credentials));
    assert!(allowed(authorize(
        &subject(Role::OrgAdmin),
        &Action::Write(AdminResource::Credentials),
        &in_org(1)
    )));
}

#[test]
fn prompts_are_read_by_team_roles_through_their_own_scope_and_written_by_none_of_them() {
    let read = Action::Read(AdminResource::Prompts);
    let write = Action::Write(AdminResource::Prompts);
    let test = Action::Test(AdminResource::Prompts);
    let other_team = Target {
        team: Some(litellm_domain::ids::TeamId::new(Ulid::from_parts(
            1_793_491_200_000,
            8,
        ))),
        ..in_org(1)
    };
    let org_only = Target {
        org: Some(org(1)),
        ..Target::default()
    };
    for role in ALL_ROLES {
        let reads = matches!(
            role,
            Role::PlatformAdmin
                | Role::PlatformViewer
                | Role::OrgAdmin
                | Role::Member
                | Role::Viewer
                | Role::TeamAdmin
                | Role::ProjectAdmin
        );
        assert_eq!(
            allowed(authorize(&subject(role), &read, &in_org(1))),
            reads,
            "{role:?}"
        );
        let writes = matches!(role, Role::PlatformAdmin | Role::OrgAdmin);
        assert_eq!(
            allowed(authorize(&subject(role), &write, &in_org(1))),
            writes,
            "{role:?}"
        );
        assert_eq!(
            allowed(authorize(&subject(role), &test, &in_org(1))),
            role == Role::PlatformAdmin,
            "{role:?}: only the platform admin holds Test on prompts, nobody gains it"
        );
    }
    for role in [Role::Member, Role::Viewer, Role::TeamAdmin] {
        assert!(
            !allowed(authorize(&subject(role), &read, &other_team)),
            "{role:?}: a role held through one team never reaches another team's target"
        );
        assert!(
            !allowed(authorize(&subject(role), &read, &org_only)),
            "{role:?}: a target without a team is not reached by a team role"
        );
        assert!(
            !allowed(authorize(&subject(role), &read, &Target::default())),
            "{role:?}: a global prompt is not reached by a team role"
        );
    }
    // A project administrator reaches its own project only: not another project of the same
    // team, not the team-level or organization-level target, not a global one.
    let project_admin = subject(Role::ProjectAdmin);
    let other_project = Target {
        project: Some(litellm_domain::ids::ProjectId::new(Ulid::from_parts(
            1_793_491_200_000,
            10,
        ))),
        ..in_org(1)
    };
    for target in [other_project, org_only, Target::default()] {
        assert!(
            !allowed(authorize(&project_admin, &read, &target)),
            "a project role never reaches {target:?}"
        );
    }
    assert!(allowed(authorize(&project_admin, &read, &in_org(1))));
}

#[test]
fn usage_origin_policy_template_assist_roundtrips_its_persisted_name() {
    let origin = UsageOrigin::PolicyTemplateAssist;
    assert_eq!(origin.name(), "policy_template_assist");
    assert_eq!("policy_template_assist".parse::<UsageOrigin>(), Ok(origin));
    assert!(!origin.counts_as_request());
    assert_eq!(
        serde_json::to_string(&origin).unwrap(),
        "\"policy_template_assist\""
    );
}

#[test]
fn new_ids_are_copy() {
    fn copy<T: Copy + std::fmt::Display + std::str::FromStr>() {}
    copy::<PromptId>();
    copy::<PolicyId>();
    copy::<SkillId>();
    copy::<MemoryId>();
    copy::<AgentId>();
    copy::<SandboxProfileId>();
    copy::<HarnessSessionId>();
    copy::<RouterProfileId>();
    copy::<SearchToolId>();
    copy::<WorkflowRunId>();
    copy::<ShadowEvalJobId>();
    let ulid = Ulid::from_parts(1_793_491_200_000, 5);
    let id = PromptId::new(ulid);
    assert_eq!(id.to_string().parse::<PromptId>(), Ok(id));
}
