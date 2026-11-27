use std::collections::BTreeSet;

use litellm_domain::authz::{
    Action, AdminResource, Caller, Coverage, Decision, DenyReason, KeyScope, Role, RoleGrant,
    RoleScope, Subject, Target, authorize, membership_coverage,
};
use litellm_domain::error::DomainError;
use litellm_domain::ids::{ApiKeyId, ModelGroupId, OrgId, ProjectId, TeamId, UserId};
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::ratelimit::RetryAfter;
use litellm_domain::resource::ResourceRef;
use rstest::rstest;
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
fn key(n: u128) -> ApiKeyId {
    ApiKeyId::new(u(n))
}

const ME: u128 = 100;

fn grant(role: Role, scope: RoleScope) -> RoleGrant {
    RoleGrant { role, scope }
}
fn session(grants: Vec<RoleGrant>) -> Subject {
    Subject {
        caller: Caller::Session { user: user(ME) },
        grants,
    }
}
fn api_key(scopes: &[KeyScope], owner: Option<UserId>, grants: Vec<RoleGrant>) -> Subject {
    Subject {
        caller: Caller::Key {
            key: key(1),
            owner_user: owner,
            scopes: scopes.iter().copied().collect::<BTreeSet<_>>(),
        },
        grants,
    }
}
fn platform(role: Role) -> Subject {
    session(vec![grant(role, RoleScope::Platform)])
}
fn org_admin(o: u128) -> Subject {
    session(vec![grant(Role::OrgAdmin, RoleScope::Org(org(o)))])
}
fn team_role(role: Role, t: u128) -> Subject {
    session(vec![grant(role, RoleScope::Team(team(t)))])
}
fn global() -> Target {
    Target::default()
}
fn in_org(o: u128) -> Target {
    Target {
        org: Some(org(o)),
        ..Target::default()
    }
}
fn in_team(o: u128, t: u128) -> Target {
    Target {
        org: Some(org(o)),
        team: Some(team(t)),
        ..Target::default()
    }
}
fn owned(o: u128, t: u128, owner: u128) -> Target {
    Target {
        owner_user: Some(user(owner)),
        ..in_team(o, t)
    }
}
fn in_project(o: u128, p: u128) -> Target {
    Target {
        project: Some(project(p)),
        ..in_org(o)
    }
}
fn key_target(k: u128) -> Target {
    Target {
        key: Some(key(k)),
        ..global()
    }
}

const ALLOW: Decision = Decision::Allow;
const NOT_PERMITTED: Decision = Decision::Deny(DenyReason::NotPermitted);

fn missing(s: KeyScope) -> Decision {
    Decision::Deny(DenyReason::MissingKeyScope(s))
}

#[rstest]
// platform_admin: everything except inference/mcp as a session
#[case::pa_write_global(
    platform(Role::PlatformAdmin),
    Action::Write(R::ModelGroups),
    global(),
    ALLOW
)]
#[case::pa_resolve(platform(Role::PlatformAdmin), Action::ResolveBilling, global(), ALLOW)]
#[case::pa_body(
    platform(Role::PlatformAdmin),
    Action::ReadRequestLogBody,
    global(),
    ALLOW
)]
#[case::pa_session_inference(
    platform(Role::PlatformAdmin),
    Action::Inference,
    global(),
    NOT_PERMITTED
)]
#[case::pa_session_mcp(platform(Role::PlatformAdmin), Action::Mcp, global(), NOT_PERMITTED)]
#[case::pa_wrong_scope(session(vec![grant(Role::PlatformAdmin, RoleScope::Org(org(1)))]), Action::Read(R::Teams), in_org(1), NOT_PERMITTED)]
// platform_viewer
#[case::pv_read_any(
    platform(Role::PlatformViewer),
    Action::Read(R::AuditLogs),
    in_org(9),
    ALLOW
)]
#[case::pv_read_global(platform(Role::PlatformViewer), Action::Read(R::Keys), global(), ALLOW)]
#[case::pv_write(
    platform(Role::PlatformViewer),
    Action::Write(R::Teams),
    in_org(1),
    NOT_PERMITTED
)]
#[case::pv_body(
    platform(Role::PlatformViewer),
    Action::ReadRequestLogBody,
    in_org(1),
    NOT_PERMITTED
)]
#[case::pv_rotate(
    platform(Role::PlatformViewer),
    Action::RotateKey,
    in_org(1),
    NOT_PERMITTED
)]
// org_admin
#[case::oa_write_team(org_admin(1), Action::Write(R::Teams), in_team(1, 5), ALLOW)]
#[case::oa_write_other_org(org_admin(1), Action::Write(R::Teams), in_team(2, 5), NOT_PERMITTED)]
#[case::oa_write_global_model_group(
    org_admin(1),
    Action::Write(R::ModelGroups),
    global(),
    NOT_PERMITTED
)]
#[case::oa_write_private_credential(org_admin(1), Action::Write(R::Credentials), in_org(1), ALLOW)]
#[case::oa_read_global(org_admin(1), Action::Read(R::ModelGroups), global(), NOT_PERMITTED)]
#[case::oa_rotate(org_admin(1), Action::RotateKey, in_org(1), ALLOW)]
#[case::oa_read_spend(org_admin(1), Action::Read(R::Spend), in_org(1), ALLOW)]
#[case::oa_read_audit(org_admin(1), Action::Read(R::AuditLogs), in_org(1), ALLOW)]
#[case::oa_read_request_logs(org_admin(1), Action::Read(R::RequestLogs), in_org(1), ALLOW)]
#[case::oa_read_org(org_admin(1), Action::Read(R::Organizations), in_org(1), ALLOW)]
#[case::oa_write_org(
    org_admin(1),
    Action::Write(R::Organizations),
    in_org(1),
    NOT_PERMITTED
)]
#[case::oa_write_spend(org_admin(1), Action::Write(R::Spend), in_org(1), NOT_PERMITTED)]
#[case::oa_read_billing_ops(
    org_admin(1),
    Action::Read(R::BillingOperations),
    in_org(1),
    NOT_PERMITTED
)]
#[case::oa_resolve(org_admin(1), Action::ResolveBilling, in_org(1), NOT_PERMITTED)]
#[case::oa_body(org_admin(1), Action::ReadRequestLogBody, in_org(1), NOT_PERMITTED)]
#[case::oa_claim(org_admin(1), Action::ClaimKey, in_team(1, 5), ALLOW)]
#[case::oa_claim_other_org(org_admin(1), Action::ClaimKey, in_team(2, 5), NOT_PERMITTED)]
#[case::oa_wrong_scope(session(vec![grant(Role::OrgAdmin, RoleScope::Team(team(1)))]), Action::Read(R::Teams), in_org(1), NOT_PERMITTED)]
// org_admin manages every listed resource (read + write)
#[case::oa_users(org_admin(1), Action::Write(R::Users), in_org(1), ALLOW)]
#[case::oa_memberships(org_admin(1), Action::Write(R::Memberships), in_org(1), ALLOW)]
#[case::oa_keys(org_admin(1), Action::Write(R::Keys), in_org(1), ALLOW)]
#[case::oa_tags(org_admin(1), Action::Write(R::Tags), in_org(1), ALLOW)]
#[case::oa_limits(org_admin(1), Action::Write(R::Limits), in_org(1), ALLOW)]
#[case::oa_model_groups(org_admin(1), Action::Write(R::ModelGroups), in_org(1), ALLOW)]
#[case::oa_deployments(org_admin(1), Action::Read(R::Deployments), in_org(1), ALLOW)]
#[case::oa_mcp(org_admin(1), Action::Write(R::McpServers), in_org(1), ALLOW)]
#[case::oa_plugins(org_admin(1), Action::Write(R::Plugins), in_org(1), ALLOW)]
// team_admin
#[case::ta_write_key(
    team_role(Role::TeamAdmin, 5),
    Action::Write(R::Keys),
    in_team(1, 5),
    ALLOW
)]
#[case::ta_write_membership(
    team_role(Role::TeamAdmin, 5),
    Action::Write(R::Memberships),
    in_team(1, 5),
    ALLOW
)]
#[case::ta_write_team(
    team_role(Role::TeamAdmin, 5),
    Action::Write(R::Teams),
    in_team(1, 5),
    NOT_PERMITTED
)]
#[case::ta_read_team(
    team_role(Role::TeamAdmin, 5),
    Action::Read(R::Teams),
    in_team(1, 5),
    ALLOW
)]
#[case::ta_read_spend(
    team_role(Role::TeamAdmin, 5),
    Action::Read(R::Spend),
    in_team(1, 5),
    ALLOW
)]
#[case::ta_read_limits(
    team_role(Role::TeamAdmin, 5),
    Action::Read(R::Limits),
    in_team(1, 5),
    ALLOW
)]
#[case::ta_write_limits(
    team_role(Role::TeamAdmin, 5),
    Action::Write(R::Limits),
    in_team(1, 5),
    NOT_PERMITTED
)]
#[case::ta_read_audit(
    team_role(Role::TeamAdmin, 5),
    Action::Read(R::AuditLogs),
    in_team(1, 5),
    NOT_PERMITTED
)]
#[case::ta_rotate(team_role(Role::TeamAdmin, 5), Action::RotateKey, in_team(1, 5), ALLOW)]
#[case::ta_claim(team_role(Role::TeamAdmin, 5), Action::ClaimKey, in_team(1, 5), ALLOW)]
#[case::ta_other_team(
    team_role(Role::TeamAdmin, 5),
    Action::Write(R::Keys),
    in_team(1, 6),
    NOT_PERMITTED
)]
#[case::ta_no_team_target(
    team_role(Role::TeamAdmin, 5),
    Action::Write(R::Keys),
    in_org(1),
    NOT_PERMITTED
)]
#[case::ta_resolve(
    team_role(Role::TeamAdmin, 5),
    Action::ResolveBilling,
    in_team(1, 5),
    NOT_PERMITTED
)]
// project_admin
#[case::pja_limits(session(vec![grant(Role::ProjectAdmin, RoleScope::Project(project(7)))]), Action::Write(R::Limits), in_project(1, 7), ALLOW)]
#[case::pja_keys_read(session(vec![grant(Role::ProjectAdmin, RoleScope::Project(project(7)))]), Action::Read(R::Keys), in_project(1, 7), ALLOW)]
#[case::pja_rotate(session(vec![grant(Role::ProjectAdmin, RoleScope::Project(project(7)))]), Action::RotateKey, in_project(1, 7), ALLOW)]
#[case::pja_teams(session(vec![grant(Role::ProjectAdmin, RoleScope::Project(project(7)))]), Action::Write(R::Teams), in_project(1, 7), NOT_PERMITTED)]
#[case::pja_other_project(session(vec![grant(Role::ProjectAdmin, RoleScope::Project(project(7)))]), Action::Write(R::Limits), in_project(1, 8), NOT_PERMITTED)]
#[case::pja_claim(session(vec![grant(Role::ProjectAdmin, RoleScope::Project(project(7)))]), Action::ClaimKey, in_project(1, 7), ALLOW)]
#[case::pja_resolve_billing(session(vec![grant(Role::ProjectAdmin, RoleScope::Project(project(7)))]), Action::ResolveBilling, in_project(1, 7), NOT_PERMITTED)]
// member
#[case::m_resolve_billing_own(
    team_role(Role::Member, 5),
    Action::ResolveBilling,
    owned(1, 5, ME),
    NOT_PERMITTED
)]
#[case::m_write_own_key(
    team_role(Role::Member, 5),
    Action::Write(R::Keys),
    owned(1, 5, ME),
    ALLOW
)]
#[case::m_read_own_key(
    team_role(Role::Member, 5),
    Action::Read(R::Keys),
    owned(1, 5, ME),
    ALLOW
)]
#[case::m_rotate_own(team_role(Role::Member, 5), Action::RotateKey, owned(1, 5, ME), ALLOW)]
#[case::m_write_other_key(
    team_role(Role::Member, 5),
    Action::Write(R::Keys),
    owned(1, 5, 999),
    NOT_PERMITTED
)]
#[case::m_read_own_spend(
    team_role(Role::Member, 5),
    Action::Read(R::Spend),
    owned(1, 5, ME),
    ALLOW
)]
#[case::m_read_other_spend(
    team_role(Role::Member, 5),
    Action::Read(R::Spend),
    owned(1, 5, 999),
    NOT_PERMITTED
)]
#[case::m_read_teams(
    team_role(Role::Member, 5),
    Action::Read(R::Teams),
    owned(1, 5, ME),
    NOT_PERMITTED
)]
#[case::m_write_spend(
    team_role(Role::Member, 5),
    Action::Write(R::Spend),
    owned(1, 5, ME),
    NOT_PERMITTED
)]
#[case::m_other_team(
    team_role(Role::Member, 5),
    Action::Write(R::Keys),
    owned(1, 6, ME),
    NOT_PERMITTED
)]
#[case::m_no_owner(
    team_role(Role::Member, 5),
    Action::Write(R::Keys),
    in_team(1, 5),
    NOT_PERMITTED
)]
#[case::m_claim_own(team_role(Role::Member, 5), Action::ClaimKey, owned(1, 5, ME), ALLOW)]
#[case::m_claim_other(
    team_role(Role::Member, 5),
    Action::ClaimKey,
    owned(1, 5, 999),
    NOT_PERMITTED
)]
// viewer
#[case::v_write(
    team_role(Role::Viewer, 5),
    Action::Write(R::Keys),
    in_team(1, 5),
    NOT_PERMITTED
)]
#[case::v_read_keys(
    team_role(Role::Viewer, 5),
    Action::Read(R::Keys),
    in_team(1, 5),
    ALLOW
)]
#[case::v_read_teams(
    team_role(Role::Viewer, 5),
    Action::Read(R::Teams),
    in_team(1, 5),
    ALLOW
)]
#[case::v_read_memberships(
    team_role(Role::Viewer, 5),
    Action::Read(R::Memberships),
    in_team(1, 5),
    ALLOW
)]
#[case::v_read_spend(
    team_role(Role::Viewer, 5),
    Action::Read(R::Spend),
    in_team(1, 5),
    ALLOW
)]
#[case::v_read_limits(
    team_role(Role::Viewer, 5),
    Action::Read(R::Limits),
    in_team(1, 5),
    ALLOW
)]
#[case::v_read_audit(
    team_role(Role::Viewer, 5),
    Action::Read(R::AuditLogs),
    in_team(1, 5),
    NOT_PERMITTED
)]
#[case::v_other_team(
    team_role(Role::Viewer, 5),
    Action::Read(R::Keys),
    in_team(1, 6),
    NOT_PERMITTED
)]
#[case::v_rotate(
    team_role(Role::Viewer, 5),
    Action::RotateKey,
    in_team(1, 5),
    NOT_PERMITTED
)]
// billing_admin
#[case::b_resolve(platform(Role::BillingAdmin), Action::ResolveBilling, global(), ALLOW)]
#[case::b_read_ops(
    platform(Role::BillingAdmin),
    Action::Read(R::BillingOperations),
    global(),
    ALLOW
)]
#[case::b_read_spend(platform(Role::BillingAdmin), Action::Read(R::Spend), in_org(3), ALLOW)]
#[case::b_write_teams(
    platform(Role::BillingAdmin),
    Action::Write(R::Teams),
    in_org(1),
    NOT_PERMITTED
)]
#[case::b_read_teams(
    platform(Role::BillingAdmin),
    Action::Read(R::Teams),
    in_org(1),
    NOT_PERMITTED
)]
#[case::b_rotate(
    platform(Role::BillingAdmin),
    Action::RotateKey,
    in_org(1),
    NOT_PERMITTED
)]
// default deny: no grants
#[case::no_grants(session(vec![]), Action::Read(R::Teams), in_org(1), NOT_PERMITTED)]
// any one allowing grant is enough
#[case::second_grant_allows(
    session(vec![grant(Role::Viewer, RoleScope::Team(team(5))), grant(Role::TeamAdmin, RoleScope::Team(team(5)))]),
    Action::Write(R::Keys), in_team(1, 5), ALLOW)]
// keys: scope gate first
#[case::key_inference_only_reads_admin(
    api_key(&[KeyScope::Inference], Some(user(ME)), vec![grant(Role::PlatformAdmin, RoleScope::Platform)]),
    Action::Read(R::Teams), in_org(1), missing(KeyScope::AdminRead))]
#[case::key_inference_only_writes_admin(
    api_key(&[KeyScope::Inference], Some(user(ME)), vec![grant(Role::PlatformAdmin, RoleScope::Platform)]),
    Action::Write(R::Teams), in_org(1), missing(KeyScope::AdminWrite))]
#[case::key_read_scope_org_admin_reads(
    api_key(&[KeyScope::AdminRead], Some(user(ME)), vec![grant(Role::OrgAdmin, RoleScope::Org(org(1)))]),
    Action::Read(R::Teams), in_team(1, 5), ALLOW)]
#[case::key_read_scope_org_admin_writes(
    api_key(&[KeyScope::AdminRead], Some(user(ME)), vec![grant(Role::OrgAdmin, RoleScope::Org(org(1)))]),
    Action::Write(R::Teams), in_team(1, 5), missing(KeyScope::AdminWrite))]
#[case::key_read_scope_cannot_rotate(
    api_key(&[KeyScope::AdminRead], Some(user(ME)), vec![grant(Role::PlatformAdmin, RoleScope::Platform)]),
    Action::RotateKey, global(), missing(KeyScope::AdminWrite))]
#[case::key_read_scope_cannot_resolve(
    api_key(&[KeyScope::AdminRead], Some(user(ME)), vec![grant(Role::PlatformAdmin, RoleScope::Platform)]),
    Action::ResolveBilling, global(), missing(KeyScope::AdminWrite))]
#[case::key_read_scope_cannot_read_body(
    api_key(&[KeyScope::AdminRead], Some(user(ME)), vec![grant(Role::PlatformAdmin, RoleScope::Platform)]),
    Action::ReadRequestLogBody, global(), missing(KeyScope::AdminWrite))]
#[case::key_write_scope_org_admin_writes(
    api_key(&[KeyScope::AdminWrite], Some(user(ME)), vec![grant(Role::OrgAdmin, RoleScope::Org(org(1)))]),
    Action::Write(R::Teams), in_team(1, 5), ALLOW)]
#[case::key_write_scope_still_role_bound(
    api_key(&[KeyScope::AdminWrite], Some(user(ME)), vec![grant(Role::OrgAdmin, RoleScope::Org(org(1)))]),
    Action::Write(R::Teams), in_team(2, 5), NOT_PERMITTED)]
#[case::key_write_scope_team_admin_claims(
    api_key(&[KeyScope::AdminWrite], Some(user(ME)), vec![grant(Role::TeamAdmin, RoleScope::Team(team(5)))]),
    Action::ClaimKey, in_team(1, 5), ALLOW)]
#[case::key_claim_without_scopes(
    api_key(&[KeyScope::Inference], Some(user(ME)), vec![grant(Role::TeamAdmin, RoleScope::Team(team(5)))]),
    Action::ClaimKey, in_team(1, 5), missing(KeyScope::AdminWrite))]
#[case::key_member_owner_writes_own_key(
    api_key(&[KeyScope::AdminWrite], Some(user(ME)), vec![grant(Role::Member, RoleScope::Team(team(5)))]),
    Action::Write(R::Keys), owned(1, 5, ME), ALLOW)]
#[case::key_member_without_owner_user(
    api_key(&[KeyScope::AdminWrite], None, vec![grant(Role::Member, RoleScope::Team(team(5)))]),
    Action::Write(R::Keys), owned(1, 5, ME), NOT_PERMITTED)]
#[case::key_service_account_role_binding(
    api_key(&[KeyScope::AdminRead], None, vec![grant(Role::Viewer, RoleScope::Team(team(5)))]),
    Action::Read(R::Keys), in_team(1, 5), ALLOW)]
// keys: inference / mcp are scope-gated
#[case::key_inference_allowed(api_key(&[KeyScope::Inference], None, vec![]), Action::Inference, global(), ALLOW)]
#[case::key_inference_missing(api_key(&[KeyScope::Mcp], None, vec![]), Action::Inference, global(), missing(KeyScope::Inference))]
#[case::key_mcp_allowed(api_key(&[KeyScope::Mcp], None, vec![]), Action::Mcp, global(), ALLOW)]
#[case::key_mcp_missing(api_key(&[KeyScope::Inference], None, vec![]), Action::Mcp, global(), missing(KeyScope::Mcp))]
// keys: claim_self
#[case::claim_self_own(api_key(&[KeyScope::KeyClaimSelf], None, vec![]), Action::ClaimKey, key_target(1), ALLOW)]
#[case::claim_self_other(api_key(&[KeyScope::KeyClaimSelf], None, vec![]), Action::ClaimKey, key_target(2), Decision::Deny(DenyReason::ClaimNotSelf))]
#[case::claim_self_no_target_key(api_key(&[KeyScope::KeyClaimSelf], None, vec![]), Action::ClaimKey, global(), Decision::Deny(DenyReason::ClaimNotSelf))]
// KeyClaimSelf is final for ClaimKey even with AdminWrite and a team grant that could claim
#[case::claim_self_admin_write_teammate_key(
    api_key(
        &[KeyScope::KeyClaimSelf, KeyScope::AdminWrite],
        Some(user(ME)),
        vec![grant(Role::TeamAdmin, RoleScope::Team(team(1)))]
    ),
    Action::ClaimKey,
    Target { key: Some(key(2)), ..owned(1, 1, 7) },
    Decision::Deny(DenyReason::ClaimNotSelf)
)]
#[case::claim_self_read(api_key(&[KeyScope::KeyClaimSelf], None, vec![]), Action::Read(R::Teams), in_org(1), missing(KeyScope::AdminRead))]
#[case::claim_self_write(api_key(&[KeyScope::KeyClaimSelf], None, vec![]), Action::Write(R::Keys), key_target(1), missing(KeyScope::AdminWrite))]
#[case::claim_self_inference(api_key(&[KeyScope::KeyClaimSelf], None, vec![]), Action::Inference, global(), missing(KeyScope::Inference))]
// session cannot call inference
#[case::session_inference(
    platform(Role::PlatformAdmin),
    Action::Inference,
    global(),
    NOT_PERMITTED
)]
#[case::session_claim_no_grant(session(vec![]), Action::ClaimKey, key_target(1), NOT_PERMITTED)]
// integrations (§8.22.6): platform anywhere, an org admin in the org, a team admin in the team
#[case::int_pa_global(
    platform(Role::PlatformAdmin),
    Action::Write(R::Integrations),
    global(),
    ALLOW
)]
#[case::int_pv_read(
    platform(Role::PlatformViewer),
    Action::Read(R::Integrations),
    in_team(1, 1),
    ALLOW
)]
#[case::int_pv_write(
    platform(Role::PlatformViewer),
    Action::Write(R::Integrations),
    in_org(1),
    NOT_PERMITTED
)]
#[case::int_billing_read(
    platform(Role::BillingAdmin),
    Action::Read(R::Integrations),
    in_org(1),
    NOT_PERMITTED
)]
#[case::int_oa_own_org(org_admin(1), Action::Write(R::Integrations), in_org(1), ALLOW)]
#[case::int_oa_own_team(org_admin(1), Action::Write(R::Integrations), in_team(1, 1), ALLOW)]
#[case::int_oa_other_org(org_admin(1), Action::Read(R::Integrations), in_org(2), NOT_PERMITTED)]
#[case::int_oa_global(org_admin(1), Action::Read(R::Integrations), global(), NOT_PERMITTED)]
#[case::int_ta_own_team(
    team_role(Role::TeamAdmin, 1),
    Action::Write(R::Integrations),
    in_team(1, 1),
    ALLOW
)]
#[case::int_ta_org_level(
    team_role(Role::TeamAdmin, 1),
    Action::Read(R::Integrations),
    in_org(1),
    NOT_PERMITTED
)]
#[case::int_ta_other_team(
    team_role(Role::TeamAdmin, 1),
    Action::Read(R::Integrations),
    in_team(1, 2),
    NOT_PERMITTED
)]
#[case::int_member_read(
    team_role(Role::Member, 1),
    Action::Read(R::Integrations),
    in_team(1, 1),
    NOT_PERMITTED
)]
#[case::int_viewer_read(
    team_role(Role::Viewer, 1),
    Action::Read(R::Integrations),
    in_team(1, 1),
    NOT_PERMITTED
)]
#[case::int_key_scope(api_key(&[KeyScope::Inference], Some(user(ME)), vec![grant(Role::OrgAdmin, RoleScope::Org(org(1)))]), Action::Read(R::Integrations), in_org(1), missing(KeyScope::AdminRead))]
#[case::int_key_read_only(api_key(&[KeyScope::AdminRead], Some(user(ME)), vec![grant(Role::OrgAdmin, RoleScope::Org(org(1)))]), Action::Write(R::Integrations), in_org(1), missing(KeyScope::AdminWrite))]
// guardrails (§8.22.6): platform and org admins write, the platform viewer reads, nobody below
#[case::gr_pa_global(
    platform(Role::PlatformAdmin),
    Action::Write(R::Guardrails),
    global(),
    ALLOW
)]
#[case::gr_pv_read(
    platform(Role::PlatformViewer),
    Action::Read(R::Guardrails),
    global(),
    ALLOW
)]
#[case::gr_pv_write(
    platform(Role::PlatformViewer),
    Action::Write(R::Guardrails),
    in_org(1),
    NOT_PERMITTED
)]
#[case::gr_billing_read(
    platform(Role::BillingAdmin),
    Action::Read(R::Guardrails),
    in_org(1),
    NOT_PERMITTED
)]
#[case::gr_oa_own_org(org_admin(1), Action::Write(R::Guardrails), in_org(1), ALLOW)]
#[case::gr_oa_other_org(org_admin(1), Action::Read(R::Guardrails), in_org(2), NOT_PERMITTED)]
#[case::gr_oa_global_write(org_admin(1), Action::Write(R::Guardrails), global(), NOT_PERMITTED)]
#[case::gr_ta_read(
    team_role(Role::TeamAdmin, 1),
    Action::Read(R::Guardrails),
    in_team(1, 1),
    NOT_PERMITTED
)]
#[case::gr_member_read(
    team_role(Role::Member, 1),
    Action::Read(R::Guardrails),
    in_team(1, 1),
    NOT_PERMITTED
)]
#[case::gr_key_scope(api_key(&[KeyScope::GuardrailsApply], Some(user(ME)), vec![grant(Role::OrgAdmin, RoleScope::Org(org(1)))]), Action::Read(R::Guardrails), in_org(1), missing(KeyScope::AdminRead))]
#[case::gr_review_platform_admin(
    platform(Role::PlatformAdmin),
    Action::ReviewGuardrail,
    in_org(1),
    ALLOW
)]
#[case::gr_review_org_admin(org_admin(1), Action::ReviewGuardrail, in_org(1), NOT_PERMITTED)]
#[case::gr_review_key_needs_its_own_scope(api_key(&[KeyScope::AdminWrite], Some(user(ME)), vec![grant(Role::PlatformAdmin, RoleScope::Platform)]), Action::ReviewGuardrail, in_org(1), missing(KeyScope::GuardrailsReview))]
#[case::gr_review_key_with_scope_and_role(api_key(&[KeyScope::GuardrailsReview], Some(user(ME)), vec![grant(Role::PlatformAdmin, RoleScope::Platform)]), Action::ReviewGuardrail, in_org(1), ALLOW)]
#[case::gr_review_key_scope_without_role(api_key(&[KeyScope::GuardrailsReview], Some(user(ME)), vec![grant(Role::OrgAdmin, RoleScope::Org(org(1)))]), Action::ReviewGuardrail, in_org(1), NOT_PERMITTED)]
fn authorize_table(
    #[case] subject: Subject,
    #[case] action: Action,
    #[case] target: Target,
    #[case] expected: Decision,
) {
    assert_eq!(authorize(&subject, &action, &target), expected);
}

#[test]
fn rate_limited_error_carries_whole_second_retry_after() {
    let e = DomainError::RateLimited {
        scope: LimitScope::owner(ScopeKind::Key, "01JBX0000000000000000000AA"),
        retry_after: RetryAfter::from_millis_ceil(1_001),
    };
    assert!(matches!(
        e,
        DomainError::RateLimited {
            retry_after: RetryAfter { secs: 2 },
            ..
        }
    ));
}

#[test]
fn every_domain_error_variant_has_a_distinct_message() {
    let scope = LimitScope::owner(ScopeKind::Team, "t");
    let all = vec![
        DomainError::Unauthenticated,
        DomainError::Forbidden,
        DomainError::BudgetExceeded {
            scope: scope.clone(),
        },
        DomainError::RateLimited {
            scope,
            retry_after: RetryAfter { secs: 3 },
        },
        DomainError::ModelNotFound,
        DomainError::ModelNotAllowed,
        DomainError::ContextWindowExceeded,
        DomainError::ContentPolicy,
        DomainError::InvalidRequest {
            reason: "bad".into(),
        },
        DomainError::EndUserCapacityExceeded,
        DomainError::PreviousResponseNotCompleted,
        DomainError::PinnedTargetUnavailable,
        DomainError::SecretAlreadyIssued { key: key(1) },
        DomainError::CascadeConflict { blocking: 4 },
        DomainError::IdempotencyMismatch,
        DomainError::Unboundable,
        DomainError::ResourceNotReady,
        DomainError::JobNotCancellable,
        DomainError::BackgroundRequiresStore,
        DomainError::SessionLimitReached,
        DomainError::UnsupportedMediaType,
    ];
    let msgs: BTreeSet<String> = all.iter().map(ToString::to_string).collect();
    assert_eq!(msgs.len(), all.len());
    assert!(msgs.iter().all(|m| !m.is_empty()));
    assert_eq!(all[0], DomainError::Unauthenticated);
    assert_ne!(all[0], all[1]);
}

#[test]
fn scoped_errors_display_the_scope_without_debug_formatting() {
    let team = LimitScope::owner(ScopeKind::Team, "t");
    assert_eq!(
        DomainError::BudgetExceeded {
            scope: team.clone()
        }
        .to_string(),
        "budget exceeded for team t"
    );
    assert_eq!(
        DomainError::RateLimited {
            scope: team.clone(),
            retry_after: RetryAfter { secs: 3 },
        }
        .to_string(),
        "rate limited for team t, retry after 3 s"
    );
    let mg = ModelGroupId::new(u(1));
    let resource = DomainError::BudgetExceeded {
        scope: team.with_resource(ResourceRef::ModelGroup(mg)),
    };
    assert_eq!(
        resource.to_string(),
        format!("budget exceeded for team t on model_group {mg}")
    );
}

/// Key scopes persist under the names of design §6.2 (`api_keys.scopes`).
#[test]
fn key_scopes_round_trip_their_persisted_names() {
    let names = [
        (KeyScope::Inference, "inference"),
        (KeyScope::Mcp, "mcp"),
        (KeyScope::AdminRead, "admin:read"),
        (KeyScope::AdminWrite, "admin:write"),
        (KeyScope::GuardrailsApply, "guardrails:apply"),
        (KeyScope::GuardrailsReview, "guardrails:review"),
        (KeyScope::WorkflowsWrite, "workflows:write"),
        (KeyScope::KeyClaimSelf, "key:claim_self"),
    ];
    for (scope, name) in names {
        assert_eq!(scope.name(), name);
        assert_eq!(name.parse::<KeyScope>(), Ok(scope));
    }
    assert!("admin".parse::<KeyScope>().is_err());
}

/// E-FR-1 ⑧: the one rule of which membership covers a key, and how specifically.
#[test]
fn membership_coverage_levels() {
    let (team, other) = (TeamId::new(Ulid::new()), TeamId::new(Ulid::new()));
    let (p1, p2) = (ProjectId::new(Ulid::new()), ProjectId::new(Ulid::new()));
    assert_eq!(
        membership_coverage(None, None, team, Some(p1)),
        Some(Coverage::Org)
    );
    assert_eq!(
        membership_coverage(Some(team), None, team, None),
        Some(Coverage::Team)
    );
    assert_eq!(
        membership_coverage(Some(team), None, team, Some(p1)),
        Some(Coverage::Team)
    );
    assert_eq!(membership_coverage(Some(other), None, team, None), None);
    assert_eq!(
        membership_coverage(Some(team), Some(p1), team, Some(p1)),
        Some(Coverage::Project)
    );
    assert_eq!(membership_coverage(Some(team), Some(p1), team, None), None);
    assert_eq!(
        membership_coverage(Some(team), Some(p2), team, Some(p1)),
        None
    );
    assert_eq!(
        membership_coverage(Some(other), Some(p1), team, Some(p1)),
        None
    );
    assert!(Coverage::Org < Coverage::Team && Coverage::Team < Coverage::Project);
}
