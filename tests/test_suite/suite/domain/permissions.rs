//! Permission names and the capability union (plan P10 Task 3; design §8.11).

use std::collections::BTreeSet;

use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, Role, RoleGrant, RoleScope, Subject, Target, authorize,
};
use litellm_domain::controls::rules::Capability;
use litellm_domain::ids::{OrgId, TeamId, UserId};
use litellm_domain::permissions::{
    effective_capabilities, grantable_capabilities, permission_name, permissions_of,
};
use ulid::Ulid;

fn u(n: u128) -> Ulid {
    Ulid::from_parts(1_793_491_200_000, n)
}

fn is_permission_form(name: &str) -> bool {
    let valid =
        |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_lowercase() || b == b'_');
    name.split_once(':')
        .is_some_and(|(left, right)| valid(left) && valid(right) && !right.contains(':'))
}

fn privileged_actions() -> Vec<Action> {
    vec![
        Action::Inference,
        Action::Mcp,
        Action::RotateKey,
        Action::ClaimKey,
        Action::ResolveBilling,
        Action::ReadRequestLogBody,
        Action::ApproveEmailDomain,
        Action::ApproveScimGuard,
        Action::MergeUsers,
        Action::ConfirmPlatformRoleMapping,
        Action::ReadEntitlements,
        Action::DebugLogin,
        Action::ReviewGuardrail,
        Action::McpPin,
        Action::McpMakePublic,
        Action::McpSubmit,
        Action::McpReviewSubmission,
        Action::McpTerminateSession,
        Action::McpRevokeUserCredential,
        Action::ManageOwnMcpCredential,
        Action::ImportBilling,
        Action::AdjustBudget,
        Action::EraseRequestLogs,
        Action::RunHealthCheck,
        Action::UpdateOrgProfile,
        Action::IngestExternalLogs,
    ]
}

#[test]
fn permission_names_follow_resource_action_form() {
    let mut names = BTreeSet::new();
    for resource in AdminResource::ALL {
        for action in [
            Action::Read(*resource),
            Action::Write(*resource),
            Action::Test(*resource),
            Action::MakePublic(*resource),
        ] {
            let name = permission_name(&action);
            assert!(is_permission_form(name), "{name}");
            names.insert(name);
        }
    }
    for action in privileged_actions() {
        let name = permission_name(&action);
        assert!(is_permission_form(name), "{name}");
        names.insert(name);
    }
    for needed in [
        "organizations:read",
        "teams:write",
        "projects:write",
        "users:read",
        "service_accounts:write",
        "memberships:write",
        "end_users:write",
        "tags:write",
        "access_groups:write",
        "grants:write",
        "settings:write",
        "limits:write",
        "keys:write",
        "keys:rotate",
        "billing:read",
        "billing:adjust",
        "billing:resolve",
        "billing:import",
        "models:write",
        "health:read",
        "health:run",
        "credentials:write",
        "pricing:write",
        "catalog:write",
        "routing:write",
        "passthrough:write",
        "spend:read",
        "request_logs:read",
        "request_logs:read_body",
        "request_logs:erase",
        "analytics:read",
        "audit:read",
        "system:read",
        "ui_settings:write",
        "tools:read",
    ] {
        assert!(names.contains(needed), "{needed} is not a permission name");
    }
    assert_eq!(
        permission_name(&Action::Read(AdminResource::ModelGroups)),
        permission_name(&Action::Read(AdminResource::Deployments))
    );
    assert_eq!(
        permission_name(&Action::Read(AdminResource::BillingOperations)),
        "billing:read"
    );
    assert_eq!(
        permission_name(&Action::Read(AdminResource::AuditLogs)),
        "audit:read"
    );
}

fn subjects() -> Vec<(Subject, Target)> {
    let org = OrgId::new(u(1));
    let team = TeamId::new(u(1));
    let me = UserId::new(u(100));
    let at = Target {
        org: Some(org),
        team: Some(team),
        owner_user: Some(me),
        ..Target::default()
    };
    let session = |role, scope| Subject {
        caller: Caller::Session { user: me },
        grants: vec![RoleGrant { role, scope }],
    };
    vec![
        (
            session(Role::PlatformAdmin, RoleScope::Platform),
            Target::default(),
        ),
        (
            session(Role::PlatformViewer, RoleScope::Platform),
            Target::default(),
        ),
        (
            session(Role::BillingAdmin, RoleScope::Platform),
            Target::default(),
        ),
        (session(Role::OrgAdmin, RoleScope::Org(org)), at),
        (session(Role::TeamAdmin, RoleScope::Team(team)), at),
        (session(Role::Member, RoleScope::Team(team)), at),
        (session(Role::Viewer, RoleScope::Team(team)), at),
        (
            Subject {
                caller: Caller::Session { user: me },
                grants: Vec::new(),
            },
            at,
        ),
    ]
}

#[test]
fn permissions_of_matches_authorize_for_every_name() {
    for (subject, at) in subjects() {
        let held = permissions_of(&subject, &at);
        for resource in AdminResource::ALL {
            for action in [Action::Read(*resource), Action::Write(*resource)] {
                let allowed = authorize(&subject, &action, &at) == Decision::Allow;
                let name = permission_name(&action);
                // Two resources share a name (`models`): the name is held if either is allowed.
                if allowed {
                    assert!(held.contains(name), "{name} is allowed but not listed");
                }
            }
        }
        for action in privileged_actions() {
            if matches!(action, Action::Inference | Action::Mcp) {
                continue;
            }
            let allowed = authorize(&subject, &action, &at) == Decision::Allow;
            assert_eq!(
                held.contains(permission_name(&action)),
                allowed,
                "{action:?}"
            );
        }
        for name in &held {
            let backed = AdminResource::ALL
                .iter()
                .flat_map(|r| [Action::Read(*r), Action::Write(*r)])
                .chain(privileged_actions())
                .any(|a| {
                    permission_name(&a) == *name && authorize(&subject, &a, &at) == Decision::Allow
                });
            assert!(backed, "{name} is listed but no action allows it");
        }
    }
}

#[test]
fn capabilities_are_the_union_of_key_and_team_and_unknown_names_are_ignored() {
    let key = vec!["mock".to_owned(), "no_such_capability".to_owned()];
    let team = vec!["byok_request".to_owned(), "mock".to_owned()];
    assert_eq!(
        effective_capabilities(&key, &team),
        BTreeSet::from([Capability::Mock, Capability::ByokRequest])
    );
    assert!(effective_capabilities(&[], &[]).is_empty());
}

#[test]
fn cannot_grant_a_capability_the_actor_lacks() {
    let actor = BTreeSet::from([Capability::Mock]);
    assert_eq!(grantable_capabilities(&actor, &[Capability::Mock]), Ok(()));
    assert_eq!(
        grantable_capabilities(
            &actor,
            &[
                Capability::Mock,
                Capability::DeploymentPin,
                Capability::ByokRequest
            ]
        ),
        Err(Capability::DeploymentPin)
    );
    assert_eq!(grantable_capabilities(&BTreeSet::new(), &[]), Ok(()));
}
