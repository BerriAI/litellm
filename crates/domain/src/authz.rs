//! Role-based authorization decision (spec §6.2): a pure function, default deny.

use std::collections::BTreeSet;

use crate::ids::{
    ApiKeyId, IdentityProviderId, McpServerId, OAuthGrantId, OrgId, ProjectId, TeamId, UserId,
};
use crate::oauth::scope::OAuthScope;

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

persisted_names!(Role, name, {
    PlatformAdmin => "platform_admin",
    PlatformViewer => "platform_viewer",
    OrgAdmin => "org_admin",
    TeamAdmin => "team_admin",
    ProjectAdmin => "project_admin",
    Member => "member",
    Viewer => "viewer",
    BillingAdmin => "billing_admin",
});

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
    GuardrailsReview,
    WorkflowsWrite,
    KeyClaimSelf,
}

persisted_names!(KeyScope, name, {
    Inference => "inference",
    Mcp => "mcp",
    AdminRead => "admin:read",
    AdminWrite => "admin:write",
    GuardrailsApply => "guardrails:apply",
    GuardrailsReview => "guardrails:review",
    WorkflowsWrite => "workflows:write",
    KeyClaimSelf => "key:claim_self",
});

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
    /// The master key in break-glass use (D29): no user and no key scopes; its grants decide.
    MasterKey,
    /// A caller authenticated without a virtual key of its own (§8.21.8, D2): its `scopes` gate
    /// like a key's, then its grants decide.
    External {
        user: Option<UserId>,
        method: AuthMethod,
        scopes: BTreeSet<KeyScope>,
    },
}

/// How an API caller authenticated (§8.21.8, D2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AuthMethod {
    VirtualKey,
    Jwt {
        provider: IdentityProviderId,
    },
    Introspection {
        provider: IdentityProviderId,
    },
    Webhook {
        provider: IdentityProviderId,
    },
    TrustedHeader {
        provider: IdentityProviderId,
    },
    /// A gateway-issued OAuth access token (§8.10.12): no provider, the grant is its identity.
    GatewayOAuth {
        grant: OAuthGrantId,
    },
    /// A bridge envelope of one `OAuthDelegate` server (§8.10.12): the envelope proves which user
    /// authorized the upstream, and it is only good for that server.
    BridgeEnvelope {
        server: McpServerId,
    },
    /// The gateway acting for itself (§8.23: a classifier, an embedding, a maintenance call). It
    /// is built only by gateway code and is never read from a credential, a header, a token or the
    /// configuration; the external authentication paths refuse a selection that names it.
    System,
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
    IdentityProviders,
    RoleMappings,
    ScimTokens,
    ScimGuard,
    EmailDomains,
    JwtKeyMappings,
    UserIdentities,
    /// The authentication part of `platform_settings`.
    AuthSettings,
    /// `organizations.auth_policy`.
    AuthPolicy,
    Sessions,
    Invitations,
    /// Licenses and the signed revocation list.
    License,
    DeploymentIdentity,
    /// Configurations that use an unlicensed feature (§8.17.15); read-only.
    GatedConfigs,
    McpOpenapiSpecs,
    McpStdioSpecs,
    McpToolsets,
    McpGrants,
    McpSessions,
    McpUserCredentials,
    McpPermissions,
    McpToolPrices,
    McpSettings,
    McpCatalog,
    Tools,
    OauthClients,
    SandboxInstances,
    /// Integrations, their exports, the logging policy and the plugin consents (§8.22.6).
    Integrations,
    /// Alert channels, routes and silences (§8.22.6).
    Alerts,
    /// Guardrail instances, their mounts and content-filter lists (§8.22.6).
    Guardrails,
    /// Platform resources of §8.23 and §8.24 (P9). Global rows are platform_admin only, an
    /// organization's private rows are its org_admin's; `UiPlugins` are global only.
    Agents,
    ClaudeCodePlugins,
    Memories,
    PolicyAttachments,
    Policies,
    Prompts,
    ProviderBudgets,
    RouterProfiles,
    SandboxProfiles,
    SandboxTools,
    SearchTools,
    ShadowEvals,
    Skills,
    SubscriptionAccounts,
    UiPlugins,
    /// Managed vector stores (§8.11.7: P, O, T). Metadata and deletion only; the registry of
    /// external indexes is not part of the gateway (design gap recorded in §8.11.7).
    VectorStores,
    /// Management resources of P10 (§8.11). Organization admins reach the tenancy ones in their
    /// own organization; the platform-wide ones (settings of the console, catalog, routing,
    /// pricing, passthrough, health, system, cache, job runs, provider specs) stay platform-only.
    Projects,
    Analytics,
    Settings,
    UiSettings,
    Health,
    System,
    Catalog,
    Routing,
    Pricing,
    Passthrough,
    EndUsers,
    ServiceAccounts,
    AccessGroups,
    Grants,
    TenantDefaults,
    ProviderSpecs,
    Cache,
    JobRuns,
    /// A user's own connections to upstream providers; self-service only.
    ProviderConnections,
    /// Workflow runs with their events and messages (§8.23.14). Organization admins read and
    /// write their organization's runs, platform viewers read all, a team administrator reads its
    /// teams' runs, a member its own; the management API only reads.
    Workflows,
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
    ApproveEmailDomain,
    ApproveScimGuard,
    MergeUsers,
    ConfirmPlatformRoleMapping,
    ReadEntitlements,
    /// `identity-providers/{id}/debug-login` (§8.21.14).
    DebugLogin,
    /// Approving or rejecting a guardrail instance that awaits review (§8.22.6).
    ReviewGuardrail,
    McpPin,
    McpMakePublic,
    McpSubmit,
    McpReviewSubmission,
    McpTerminateSession,
    McpRevokeUserCredential,
    ManageOwnMcpCredential,
    /// Dry-run of a resource before it is applied (`policy:test`, §8.23.2): org_admin and above.
    Test(AdminResource),
    /// Publishes a global resource (an agent's `make-public`, §8.23.7): platform_admin only.
    MakePublic(AdminResource),
    /// Imports billing records (`billing:import`): platform_admin only (design §8.11.8).
    ImportBilling,
    /// Replays outside log records into the integration events (`POST /v1/rust_control_plane/logs`,
    /// design §8.19.5): platform_admin only, the same rule as [`Action::ImportBilling`].
    IngestExternalLogs,
    /// Credits a budget account (`billing:adjust`).
    AdjustBudget,
    /// Erases request logs (`request_logs:erase`): P and O, design §8.11.8.
    EraseRequestLogs,
    /// Runs a health check on demand (`health:run`): P and O, design §8.11.4.
    RunHealthCheck,
    /// Updates the profile of the actor's own organization (its name; design §8.11.2 gives O the
    /// update of its own organization): org_admin of that organization and platform_admin. Every
    /// other field of an organization is a platform setting and stays on `Write(Organizations)`.
    UpdateOrgProfile,
}

/// `org = None` denotes a global resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Target {
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
    pub owner_user: Option<UserId>,
    pub key: Option<ApiKeyId>,
    /// Set only for identity resources, from the owning provider row (P10 carry (1)).
    pub provider_scope: Option<ProviderScope>,
    /// Where the user the action touches (the session or identity owner, the owner of a mapped
    /// key, a merge party) holds roles, from `owner_reach`; `None` fails closed.
    pub owner_reach: Option<OwnerReach>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderScope {
    Platform,
    Org(OrgId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OwnerReach {
    OrgOnly,
    AlsoOtherOrgs,
    NotInOrg,
    Platform,
}

/// Where a user holds roles relative to `org`. `held` is every grant row of the user (for a
/// ServiceAccount key, its bound grants) with the organization of its membership row, `None` for
/// a platform grant, loaded from the DB, never from the request.
///
/// Target construction for identity resources (Tasks 16, 18, 22, 27, 29):
/// - provider sub-resources: `provider_scope` and `org` from the provider row's `owner_org`;
///   `scim-group-links` authorize as `RoleMappings`
/// - `JwtKeyMappings`: `org` = the mapped key's org, `owner_user` = its owner user (None for a
///   ServiceAccount key), `owner_reach` = `owner_reach(owner grants, org)`; a ServiceAccount key
///   passes its bound role row `(RoleGrant { role, Team(key.team) | Project(..) }, Some(key.org))`
/// - `UserIdentities`: `owner_user` = linked user, `provider_scope` = linking provider,
///   `org` = that provider's org, `owner_reach` = `owner_reach(user grants, org)`
/// - `Sessions`: `owner_user` = session user, `org` = the acting org admin's org,
///   `owner_reach` = `owner_reach(user grants, org)`
/// - `McpRevokeUserCredential`: `org` = the credential server's `owner_org` (`None` for a global server, so only a platform admin revokes it), `owner_user` = the credential owner, `owner_reach` = `owner_reach(owner grants, org)`; the handler also checks the credential row's `org_id` equals `org`
/// - list endpoints judge each row with its own `owner_reach` and drop denied rows; a list-level
///   Target without an owner is denied
/// - `GatedConfigs`: `org` = the row's `owner_org`, `None` for global rows (org admins cannot see
///   them)
/// - `DebugLogin`: platform_admin only, independent of the Target
/// - email-domain revoke of a verified claim uses `ApproveEmailDomain`, of a pending claim
///   `Write(EmailDomains)` (the organization's own admin may withdraw it); merges only go through
///   `authorize_merge`
/// - `OwnerReach::` literals appear only in `crates/domain` and tests; app code always calls this
///
/// A Target without `owner_reach` is denied for org admins on these resources, for reads and
/// writes. Any platform-class role yields `Platform` whatever its scope, so malformed rows fail
/// closed.
pub fn owner_reach(held: &[(RoleGrant, Option<OrgId>)], org: OrgId) -> OwnerReach {
    let org_of = |(grant, row_org): &(RoleGrant, Option<OrgId>)| match grant.scope {
        RoleScope::Org(o) => Some(o),
        RoleScope::Platform | RoleScope::Team(_) | RoleScope::Project(_) => *row_org,
    };
    let platform_class = |(grant, _): &(RoleGrant, Option<OrgId>)| {
        matches!(
            grant.role,
            Role::PlatformAdmin | Role::PlatformViewer | Role::BillingAdmin
        ) || grant.scope == RoleScope::Platform
    };
    if held.iter().any(platform_class) {
        OwnerReach::Platform
    } else if !held.iter().any(|h| org_of(h) == Some(org)) {
        OwnerReach::NotInOrg
    } else if held.iter().any(|h| org_of(h) != Some(org)) {
        OwnerReach::AlsoOtherOrgs
    } else {
        OwnerReach::OrgOnly
    }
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
    if let Some(decision) = caller_gate(&subject.caller, action, target) {
        return decision;
    }
    let me = caller_user(&subject.caller);
    if self_service_allows(&subject.caller, me, action, target)
        || subject
            .grants
            .iter()
            .any(|grant| grant_allows(grant, me, action, target))
    {
        Decision::Allow
    } else {
        Decision::Deny(DenyReason::NotPermitted)
    }
}

/// Writing a service account (design §8.11.2: `service_accounts:write`, P;O;T): `granted` is the role
/// the service account is given at `at`. The role ceiling applies to everyone, and a team admin
/// is only allowed through here, never through [`authorize`]: for a target in its own team (no
/// project level), a team-scoped role no higher than `TeamAdmin`.
pub fn authorize_service_account_write(subject: &Subject, granted: Role, at: &Target) -> Decision {
    let action = Action::Write(AdminResource::ServiceAccounts);
    if let Some(denied @ Decision::Deny(_)) = caller_gate(&subject.caller, &action, at) {
        return denied;
    }
    let me = caller_user(&subject.caller);
    let team_level = at.team.is_some() && at.project.is_none();
    let permitted = subject.grants.iter().any(|grant| {
        grant_reaches(grant, at)
            && (role_allows(grant.role, me, &action, at)
                || (grant.role == Role::TeamAdmin && team_level))
    });
    if permitted && role_ceiling_allows(&subject.grants, granted, at) {
        Decision::Allow
    } else {
        Decision::Deny(DenyReason::NotPermitted)
    }
}

/// Merging two users (§8.21.12, ruling E-T4-1 ②): platform_admin, or an org admin of the
/// organization both `from` and `into` are in when both users hold roles only there.
/// Each party is a Target with `org` = the org the merge happens in, `owner_user` = that user and
/// `owner_reach` = `owner_reach(user grants, org)`; `from` and `into` must be different users.
pub fn authorize_merge(subject: &Subject, from: &Target, into: &Target) -> Decision {
    if let Some(decision) = caller_gate(&subject.caller, &Action::MergeUsers, from) {
        return decision;
    }
    let distinct = matches!((from.owner_user, into.owner_user), (Some(a), Some(b)) if a != b);
    if distinct
        && subject
            .grants
            .iter()
            .any(|grant| grant_merges(grant, from, into))
    {
        Decision::Allow
    } else {
        Decision::Deny(DenyReason::NotPermitted)
    }
}

fn grant_merges(grant: &RoleGrant, from: &Target, into: &Target) -> bool {
    match grant.role {
        Role::PlatformAdmin => grant.scope == RoleScope::Platform,
        Role::OrgAdmin => matches!(
            grant.scope,
            RoleScope::Org(o) if [from, into]
                .iter()
                .all(|t| t.org == Some(o) && t.owner_reach == Some(OwnerReach::OrgOnly))
        ),
        Role::PlatformViewer
        | Role::TeamAdmin
        | Role::ProjectAdmin
        | Role::Member
        | Role::Viewer
        | Role::BillingAdmin => false,
    }
}

/// `Some(decision)` is final; every caller kind must be listed so none skips the key gate.
fn caller_gate(caller: &Caller, action: &Action, target: &Target) -> Option<Decision> {
    match caller {
        Caller::Key { key, scopes, .. } => key_gate(Some(*key), scopes, action, target),
        Caller::External { scopes, .. } => key_gate(None, scopes, action, target),
        Caller::Session { .. } | Caller::MasterKey => None,
    }
}

fn caller_user(caller: &Caller) -> Option<UserId> {
    match caller {
        Caller::Session { user } => Some(*user),
        Caller::Key { owner_user, .. } => *owner_user,
        Caller::External { user, .. } => *user,
        Caller::MasterKey => None,
    }
}

/// What a caller may do without any role (§8.21.12, §8.17.15): read the entitlement summary in
/// a console session, and view its own identity links and view or revoke its own sessions.
fn self_service_allows(
    caller: &Caller,
    me: Option<UserId>,
    action: &Action,
    target: &Target,
) -> bool {
    let own = matches!((me, target.owner_user), (Some(a), Some(b)) if a == b);
    match action {
        Action::ReadEntitlements => match caller {
            Caller::Session { .. } => true,
            Caller::Key { .. } | Caller::External { .. } | Caller::MasterKey => false,
        },
        Action::Read(AdminResource::UserIdentities | AdminResource::Sessions)
        | Action::Write(AdminResource::Sessions) => own,
        // Design §8.11.1: `me/provider-connections` is "已登录即可 | 自己": every console session
        // manages the connections it owns, whatever roles it holds. Keys and external callers never.
        Action::Read(AdminResource::ProviderConnections)
        | Action::Write(AdminResource::ProviderConnections) => {
            own && matches!(caller, Caller::Session { .. })
        }
        Action::ManageOwnMcpCredential => own,
        // Design §8.11.1 `oauth-clients` scope M: every user lists and revokes the grants it gave
        // the gateway's authorization server itself (ruling 137).
        Action::Read(AdminResource::OauthClients) | Action::Write(AdminResource::OauthClients) => {
            own
        }
        Action::Inference
        | Action::Mcp
        | Action::Read(_)
        | Action::Write(_)
        | Action::RotateKey
        | Action::ClaimKey
        | Action::ResolveBilling
        | Action::ReadRequestLogBody
        | Action::ApproveEmailDomain
        | Action::ApproveScimGuard
        | Action::MergeUsers
        | Action::ConfirmPlatformRoleMapping
        | Action::DebugLogin
        | Action::ReviewGuardrail
        | Action::McpPin
        | Action::McpMakePublic
        | Action::Test(_)
        | Action::MakePublic(_)
        | Action::McpSubmit
        | Action::McpReviewSubmission
        | Action::McpTerminateSession
        | Action::McpRevokeUserCredential
        | Action::ImportBilling
        | Action::IngestExternalLogs
        | Action::AdjustBudget
        | Action::EraseRequestLogs
        | Action::RunHealthCheck
        | Action::UpdateOrgProfile => false,
    }
}

/// The scope an API key must carry for `action` (`ClaimKey` is handled before this by `key_gate`).
fn required_scope(action: &Action) -> KeyScope {
    match action {
        Action::Inference => KeyScope::Inference,
        Action::Mcp => KeyScope::Mcp,
        Action::ManageOwnMcpCredential => KeyScope::AdminWrite,
        Action::Read(_) | Action::ReadEntitlements => KeyScope::AdminRead,
        Action::Write(_)
        | Action::RotateKey
        | Action::ClaimKey
        | Action::ResolveBilling
        | Action::ReadRequestLogBody
        | Action::ApproveEmailDomain
        | Action::ApproveScimGuard
        | Action::MergeUsers
        | Action::ConfirmPlatformRoleMapping
        | Action::DebugLogin
        | Action::McpPin
        | Action::McpMakePublic
        | Action::Test(_)
        | Action::MakePublic(_)
        | Action::McpSubmit
        | Action::McpReviewSubmission
        | Action::McpTerminateSession
        | Action::McpRevokeUserCredential
        | Action::ImportBilling
        | Action::IngestExternalLogs
        | Action::AdjustBudget
        | Action::EraseRequestLogs
        | Action::RunHealthCheck
        | Action::UpdateOrgProfile => KeyScope::AdminWrite,
        Action::ReviewGuardrail => KeyScope::GuardrailsReview,
    }
}

/// `Some(decision)` is final; `None` continues to the role check. `key` is the caller's own
/// key, `None` for an external caller, which therefore never claims a key as itself.
fn key_gate(
    key: Option<ApiKeyId>,
    scopes: &BTreeSet<KeyScope>,
    action: &Action,
    target: &Target,
) -> Option<Decision> {
    if matches!(action, Action::ClaimKey) && scopes.contains(&KeyScope::KeyClaimSelf) {
        return Some(if key.is_some_and(|k| target.key == Some(k)) {
            Decision::Allow
        } else {
            Decision::Deny(DenyReason::ClaimNotSelf)
        });
    }
    let needed = required_scope(action);
    let any_admin_scope =
        matches!(action, Action::ReadEntitlements) && scopes.contains(&KeyScope::AdminWrite);
    if !scopes.contains(&needed) && !any_admin_scope {
        return Some(Decision::Deny(DenyReason::MissingKeyScope(needed)));
    }
    // Inference, MCP and the entitlement summary are authorised by the scope itself.
    matches!(
        action,
        Action::Inference | Action::Mcp | Action::ReadEntitlements
    )
    .then_some(Decision::Allow)
}

pub(crate) fn grant_allows(
    grant: &RoleGrant,
    me: Option<UserId>,
    action: &Action,
    target: &Target,
) -> bool {
    grant_reaches(grant, target) && role_allows(grant.role, me, action, target)
}

/// A well-formed grant (the role's own scope kind) whose scope contains `target`.
fn grant_reaches(grant: &RoleGrant, target: &Target) -> bool {
    match (grant.role, grant.scope) {
        (Role::PlatformAdmin | Role::PlatformViewer | Role::BillingAdmin, RoleScope::Platform) => {
            true
        }
        (Role::OrgAdmin, RoleScope::Org(o)) => target.org == Some(o),
        (Role::TeamAdmin | Role::Member | Role::Viewer, RoleScope::Team(t)) => {
            target.team == Some(t)
        }
        (Role::ProjectAdmin, RoleScope::Project(p)) => target.project == Some(p),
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

fn role_allows(role: Role, me: Option<UserId>, action: &Action, target: &Target) -> bool {
    match role {
        // Personal provider connections are self-service only (design §8.11 P10 write-back, "不是
        // `member` 角色或平台角色的权限"): no platform role reaches another user's connections;
        // the owner is allowed through `self_service_allows`.
        Role::PlatformAdmin => {
            !matches!(
                action,
                Action::Inference
                    | Action::Mcp
                    | Action::Write(AdminResource::GatedConfigs)
                    | Action::Read(AdminResource::ProviderConnections)
                    | Action::Write(AdminResource::ProviderConnections)
            ) && !(matches!(action, Action::McpMakePublic | Action::MakePublic(_))
                && target.org.is_some())
        }
        Role::PlatformViewer => matches!(
            action,
            Action::Read(r) if !matches!(
                r,
                AdminResource::Sessions
                    | AdminResource::DeploymentIdentity
                    | AdminResource::McpUserCredentials
                    | AdminResource::OauthClients
                    | AdminResource::ProviderConnections
            )
        ),
        Role::BillingAdmin => matches!(
            action,
            Action::ResolveBilling
                | Action::AdjustBudget
                | Action::Read(
                    AdminResource::BillingOperations
                        | AdminResource::Spend
                        | AdminResource::Analytics
                        | AdminResource::RequestLogs
                )
        ),
        Role::OrgAdmin => {
            (org_admin_allows(action) || org_admin_provider_allows(action, target))
                && within_owner_ceiling(action, target)
        }
        Role::TeamAdmin => team_admin_allows(action),
        Role::ProjectAdmin => project_admin_allows(action),
        // A prompt and a search tool belong to an organization, not to a user: a member's read of
        // one is bounded by the target's team (the caller builds it from the team's own
        // organization), never by an owner. Every other member action stays on the member's own
        // objects.
        Role::Member => {
            (matches!((me, target.owner_user), (Some(a), Some(b)) if a == b)
                || matches!(
                    action,
                    Action::Read(AdminResource::Prompts | AdminResource::SearchTools)
                ))
                && member_allows(action)
        }
        Role::Viewer => viewer_allows(action),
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
        | AdminResource::Plugins
        | AdminResource::Alerts
        | AdminResource::Guardrails
        | AdminResource::McpOpenapiSpecs
        | AdminResource::McpToolsets
        | AdminResource::McpGrants
        | AdminResource::McpSessions
        | AdminResource::McpUserCredentials
        | AdminResource::McpPermissions
        | AdminResource::McpToolPrices
        // An organization's own MCP settings override (§8.10.23); the platform document takes the
        // platform Target, so it stays platform-only (ruling 137).
        | AdminResource::McpSettings
        // The tools of the organization's own servers and their policies (§8.11.5 scope O).
        | AdminResource::Tools
        | AdminResource::Integrations
        | AdminResource::Agents
        | AdminResource::ClaudeCodePlugins
        | AdminResource::Memories
        | AdminResource::PolicyAttachments
        | AdminResource::Policies
        | AdminResource::Prompts
        | AdminResource::ProviderBudgets
        | AdminResource::RouterProfiles
        | AdminResource::SandboxProfiles
        | AdminResource::SandboxTools
        | AdminResource::SearchTools
        | AdminResource::ShadowEvals
        | AdminResource::Skills
        | AdminResource::SubscriptionAccounts
        | AdminResource::VectorStores
        | AdminResource::Projects
        | AdminResource::Settings
        | AdminResource::EndUsers
        | AdminResource::ServiceAccounts
        | AdminResource::AccessGroups
        | AdminResource::Grants
        | AdminResource::TenantDefaults
        | AdminResource::Health
        | AdminResource::Pricing
        | AdminResource::Routing
        | AdminResource::Passthrough
        | AdminResource::Workflows => true,
        AdminResource::EmailDomains
        | AdminResource::AuthPolicy
        | AdminResource::Sessions
        | AdminResource::Invitations => true,
        AdminResource::Organizations
        | AdminResource::Spend
        | AdminResource::BillingOperations
        | AdminResource::AuditLogs
        | AdminResource::RequestLogs
        | AdminResource::AuthSettings
        | AdminResource::License
        | AdminResource::DeploymentIdentity
        | AdminResource::GatedConfigs
        | AdminResource::McpStdioSpecs
        | AdminResource::McpCatalog
        | AdminResource::OauthClients
        | AdminResource::SandboxInstances
        | AdminResource::UiPlugins
        | AdminResource::Analytics
        | AdminResource::UiSettings
        | AdminResource::System
        | AdminResource::Catalog
        | AdminResource::ProviderSpecs
        | AdminResource::Cache
        | AdminResource::JobRuns
        | AdminResource::ProviderConnections => false,
        // Provider-bound: decided by `org_admin_provider_allows`.
        AdminResource::IdentityProviders
        | AdminResource::RoleMappings
        | AdminResource::ScimTokens
        | AdminResource::ScimGuard
        | AdminResource::JwtKeyMappings
        | AdminResource::UserIdentities => false,
    }
}

/// Role ceiling on another user's sessions, identity links or mapped key (rulings E-T4-1 ①, E-T4-2):
/// reads need an owner with roles in the target org and no platform role; writes need an owner
/// with roles only in the target org, since these records are user-level and span orgs.
fn within_owner_ceiling(action: &Action, target: &Target) -> bool {
    let owner_within = matches!(
        target.owner_reach,
        Some(OwnerReach::OrgOnly | OwnerReach::AlsoOtherOrgs)
    );
    match action {
        Action::Read(
            AdminResource::Sessions
            | AdminResource::UserIdentities
            | AdminResource::JwtKeyMappings
            | AdminResource::McpSessions
            | AdminResource::McpUserCredentials,
        ) => owner_within,
        Action::Write(
            AdminResource::Sessions
            | AdminResource::UserIdentities
            | AdminResource::JwtKeyMappings
            | AdminResource::McpSessions,
        )
        | Action::McpTerminateSession
        | Action::McpRevokeUserCredential => target.owner_reach == Some(OwnerReach::OrgOnly),
        Action::Inference
        | Action::Mcp
        | Action::Read(_)
        | Action::Write(_)
        | Action::RotateKey
        | Action::ClaimKey
        | Action::ResolveBilling
        | Action::ReadRequestLogBody
        | Action::ApproveEmailDomain
        | Action::ApproveScimGuard
        | Action::MergeUsers
        | Action::ConfirmPlatformRoleMapping
        | Action::ReadEntitlements
        | Action::DebugLogin
        | Action::ReviewGuardrail
        | Action::McpPin
        | Action::McpMakePublic
        | Action::Test(_)
        | Action::MakePublic(_)
        | Action::McpSubmit
        | Action::McpReviewSubmission
        | Action::ImportBilling
        | Action::IngestExternalLogs
        | Action::AdjustBudget
        | Action::EraseRequestLogs
        | Action::RunHealthCheck
        | Action::UpdateOrgProfile
        | Action::ManageOwnMcpCredential => true,
    }
}

/// An org admin reaches a provider-bound target only through a provider of the target's own
/// organization; for a jwt-key mapping `target.org` is the mapped key's organization.
fn org_admin_provider_allows(action: &Action, target: &Target) -> bool {
    let own_provider = matches!(
        (target.provider_scope, target.org),
        (Some(ProviderScope::Org(p)), Some(o)) if p == o
    );
    own_provider
        && match action {
            Action::Read(r) | Action::Write(r) => matches!(
                r,
                AdminResource::IdentityProviders
                    | AdminResource::RoleMappings
                    | AdminResource::ScimTokens
                    | AdminResource::ScimGuard
                    | AdminResource::JwtKeyMappings
                    | AdminResource::UserIdentities
            ),
            Action::ApproveScimGuard => true,
            Action::Inference
            | Action::Mcp
            | Action::RotateKey
            | Action::ClaimKey
            | Action::ResolveBilling
            | Action::ReadRequestLogBody
            | Action::ApproveEmailDomain
            | Action::MergeUsers
            | Action::ConfirmPlatformRoleMapping
            | Action::ReadEntitlements
            | Action::DebugLogin
            | Action::ReviewGuardrail
            | Action::McpPin
            | Action::McpMakePublic
            | Action::Test(_)
            | Action::MakePublic(_)
            | Action::McpSubmit
            | Action::McpReviewSubmission
            | Action::McpTerminateSession
            | Action::McpRevokeUserCredential
            | Action::ImportBilling
            | Action::IngestExternalLogs
            | Action::AdjustBudget
            | Action::EraseRequestLogs
            | Action::RunHealthCheck
            | Action::UpdateOrgProfile
            | Action::ManageOwnMcpCredential => false,
        }
}

fn org_admin_allows(action: &Action) -> bool {
    match action {
        Action::Read(r) => {
            org_manages(*r)
                || matches!(
                    r,
                    AdminResource::Spend
                        | AdminResource::Analytics
                        | AdminResource::AuditLogs
                        | AdminResource::RequestLogs
                        | AdminResource::Organizations
                        | AdminResource::GatedConfigs
                        // The built-in MCP catalog is read-only and global; an org admin reads it
                        // through the visible scope (§8.10.23, ruling 137), never writes it.
                        | AdminResource::McpCatalog
                )
        }
        Action::Write(AdminResource::McpUserCredentials) => false,
        Action::Write(r) => org_manages(*r),
        // A routing test is a dry run billed to a named team (user ruling 2026-12-03).
        Action::Test(AdminResource::Policies | AdminResource::RouterProfiles) => true,
        // Claiming issues a key, so it follows `keys:write` (ruling D27-a).
        Action::ClaimKey => org_manages(AdminResource::Keys),
        Action::RotateKey
        | Action::AdjustBudget
        | Action::EraseRequestLogs
        | Action::RunHealthCheck
        | Action::UpdateOrgProfile
        | Action::McpPin
        | Action::McpReviewSubmission
        | Action::McpTerminateSession
        | Action::McpRevokeUserCredential => true,
        Action::Inference
        | Action::Mcp
        | Action::ResolveBilling
        | Action::ReadRequestLogBody
        | Action::ApproveEmailDomain
        | Action::ApproveScimGuard
        | Action::MergeUsers
        | Action::ConfirmPlatformRoleMapping
        | Action::ReadEntitlements
        | Action::DebugLogin
        | Action::ReviewGuardrail
        | Action::McpMakePublic
        | Action::Test(_)
        | Action::MakePublic(_)
        | Action::McpSubmit
        | Action::ImportBilling
        | Action::IngestExternalLogs
        | Action::ManageOwnMcpCredential => false,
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
                | AdminResource::Projects
                | AdminResource::ServiceAccounts
                | AdminResource::RequestLogs
                | AdminResource::Analytics
                // Its own team's prompts, content included (the user ruled this on 2026-12-01).
                | AdminResource::Prompts
                | AdminResource::Invitations
                | AdminResource::Integrations
                // Its own team's managed stores (§8.11.7 scope T).
                | AdminResource::VectorStores

                | AdminResource::Workflows
                // Its own team's stored agent definitions and those of its users (§8.23.7.1): only
                // a target with a team reaches it, so registered agents stay with the organization.
                | AdminResource::Agents
                // The search tools its team can see, callable fields only (§8.23.26,
                // [用户裁定 2026-12-06：ruling 86]); writing them stays with the organization.
                | AdminResource::SearchTools
                // The tools of its team's organization and its own team's overrides (§8.11.5
                // scope T, ruling 137): only a target with its team reaches it.
                | AdminResource::Tools
        ),
        Action::Write(r) => matches!(
            r,
            AdminResource::Projects
                | AdminResource::Memberships
                | AdminResource::Keys
                | AdminResource::Invitations
                | AdminResource::Integrations
                | AdminResource::VectorStores
                | AdminResource::Agents
                // Its own team's tool overrides (§8.11.5 scope T); a tool's own policy takes a
                // Target without a team, so it stays with the organization.
                | AdminResource::Tools
        ),
        Action::RotateKey | Action::ClaimKey | Action::McpSubmit => true,
        // Its own team's routing test: a dry run billed to the team (user ruling 2026-12-03).
        Action::Test(AdminResource::RouterProfiles) => true,
        Action::Inference
        | Action::Mcp
        | Action::ResolveBilling
        | Action::ReadRequestLogBody
        | Action::ApproveEmailDomain
        | Action::ApproveScimGuard
        | Action::MergeUsers
        | Action::ConfirmPlatformRoleMapping
        | Action::ReadEntitlements
        | Action::DebugLogin
        | Action::ReviewGuardrail
        | Action::McpPin
        | Action::McpMakePublic
        | Action::Test(_)
        | Action::MakePublic(_)
        | Action::McpReviewSubmission
        | Action::McpTerminateSession
        | Action::McpRevokeUserCredential
        | Action::ImportBilling
        | Action::IngestExternalLogs
        | Action::AdjustBudget
        | Action::EraseRequestLogs
        | Action::RunHealthCheck
        | Action::UpdateOrgProfile
        | Action::ManageOwnMcpCredential => false,
    }
}

fn project_admin_allows(action: &Action) -> bool {
    match action {
        Action::Read(r) => matches!(
            r,
            AdminResource::Keys
                | AdminResource::Limits
                | AdminResource::Projects
                // Its own project's prompts, content included (ruled 2026-12-01).
                | AdminResource::Prompts
        ),
        Action::Write(r) => matches!(r, AdminResource::Keys | AdminResource::Limits),
        Action::RotateKey | Action::ClaimKey => true,
        Action::Inference
        | Action::Mcp
        | Action::ResolveBilling
        | Action::ReadRequestLogBody
        | Action::ApproveEmailDomain
        | Action::ApproveScimGuard
        | Action::MergeUsers
        | Action::ConfirmPlatformRoleMapping
        | Action::ReadEntitlements
        | Action::DebugLogin
        | Action::ReviewGuardrail
        | Action::McpSubmit
        | Action::McpPin
        | Action::McpMakePublic
        | Action::Test(_)
        | Action::MakePublic(_)
        | Action::McpReviewSubmission
        | Action::McpTerminateSession
        | Action::McpRevokeUserCredential
        | Action::ImportBilling
        | Action::IngestExternalLogs
        | Action::AdjustBudget
        | Action::EraseRequestLogs
        | Action::RunHealthCheck
        | Action::UpdateOrgProfile
        | Action::ManageOwnMcpCredential => false,
    }
}

fn member_allows(action: &Action) -> bool {
    match action {
        Action::Read(r) => matches!(
            r,
            AdminResource::Keys
                | AdminResource::Spend
                | AdminResource::RequestLogs
                | AdminResource::ProviderConnections
                | AdminResource::Prompts
                | AdminResource::Workflows
                // The member's own stored agent definitions (§8.23.7.1).
                | AdminResource::Agents
                // The search tools its team can see, callable fields only (§8.23.26,
                // [用户裁定 2026-12-06：ruling 86]).
                | AdminResource::SearchTools
        ),
        Action::Write(r) => matches!(
            r,
            AdminResource::Keys | AdminResource::ProviderConnections | AdminResource::Agents
        ),
        // Only on the member's own keys (`role_allows` checks the owner): the owner claims (D27-a).
        Action::RotateKey | Action::ClaimKey | Action::McpSubmit => true,
        Action::Inference
        | Action::Mcp
        | Action::ResolveBilling
        | Action::ReadRequestLogBody
        | Action::ApproveEmailDomain
        | Action::ApproveScimGuard
        | Action::MergeUsers
        | Action::ConfirmPlatformRoleMapping
        | Action::ReadEntitlements
        | Action::DebugLogin
        | Action::ReviewGuardrail
        | Action::McpPin
        | Action::McpMakePublic
        | Action::Test(_)
        | Action::MakePublic(_)
        | Action::McpReviewSubmission
        | Action::McpTerminateSession
        | Action::McpRevokeUserCredential
        | Action::ImportBilling
        | Action::IngestExternalLogs
        | Action::AdjustBudget
        | Action::EraseRequestLogs
        | Action::RunHealthCheck
        | Action::UpdateOrgProfile
        | Action::ManageOwnMcpCredential => false,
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
                | AdminResource::Projects
                // Metadata only: the use case withholds the template from a viewer.
                | AdminResource::Prompts
        ),
        Action::Inference
        | Action::Mcp
        | Action::Write(_)
        | Action::RotateKey
        | Action::ClaimKey
        | Action::ResolveBilling
        | Action::ReadRequestLogBody
        | Action::ApproveEmailDomain
        | Action::ApproveScimGuard
        | Action::MergeUsers
        | Action::ConfirmPlatformRoleMapping
        | Action::ReadEntitlements
        | Action::DebugLogin
        | Action::ReviewGuardrail
        | Action::McpSubmit
        | Action::McpPin
        | Action::McpMakePublic
        | Action::Test(_)
        | Action::MakePublic(_)
        | Action::McpReviewSubmission
        | Action::McpTerminateSession
        | Action::McpRevokeUserCredential
        | Action::ImportBilling
        | Action::IngestExternalLogs
        | Action::AdjustBudget
        | Action::EraseRequestLogs
        | Action::RunHealthCheck
        | Action::UpdateOrgProfile
        | Action::ManageOwnMcpCredential => false,
    }
}

/// Privilege order used where two roles compete for one membership (account merge): a smaller
/// value is the higher role. `BillingAdmin` sits outside the hierarchy, so it is ranked below
/// `OrgAdmin` and above every team-level role to keep it from losing to a lower row.
pub fn role_rank(role: Role) -> u8 {
    match role {
        Role::PlatformAdmin => 0,
        Role::PlatformViewer => 1,
        Role::OrgAdmin => 2,
        Role::BillingAdmin => 3,
        Role::TeamAdmin => 4,
        Role::ProjectAdmin => 5,
        Role::Member => 6,
        Role::Viewer => 7,
    }
}

/// Position in `PlatformAdmin > OrgAdmin > TeamAdmin > ProjectAdmin > Member > Viewer`
/// (0 is highest); the platform-only roles sit outside the hierarchy.
fn hierarchy_rank(role: Role) -> Option<u8> {
    match role {
        Role::PlatformAdmin => Some(0),
        Role::OrgAdmin => Some(1),
        Role::TeamAdmin => Some(2),
        Role::ProjectAdmin => Some(3),
        Role::Member => Some(4),
        Role::Viewer => Some(5),
        Role::PlatformViewer | Role::BillingAdmin => None,
    }
}

/// Whether `role` can be held at the scope kind `target` denotes (its deepest set level).
fn role_fits_target(role: Role, target: &Target) -> bool {
    match (target.project, target.team, target.org) {
        (Some(_), _, _) => matches!(role, Role::ProjectAdmin),
        (None, Some(_), _) => matches!(role, Role::TeamAdmin | Role::Member | Role::Viewer),
        (None, None, Some(_)) => matches!(role, Role::OrgAdmin),
        (None, None, None) => matches!(
            role,
            Role::PlatformAdmin | Role::PlatformViewer | Role::BillingAdmin
        ),
    }
}

/// Role ceiling (§6.1): `granted` may be granted or changed at `at` only if it fits the scope
/// kind of `at` and no actor grant reaching `at` is lower. `at` is the DB-loaded `Target`
/// (same as for `authorize`); reach is exact-id matching on it, so the caller never asserts
/// ancestry. `PlatformViewer` and `BillingAdmin` sit outside the hierarchy and can be granted
/// only by `PlatformAdmin`.
pub fn role_ceiling_allows(actor: &[RoleGrant], granted: Role, at: &Target) -> bool {
    if !role_fits_target(granted, at) {
        return false;
    }
    let mut reaching = actor.iter().filter(|held| grant_reaches(held, at));
    match hierarchy_rank(granted) {
        None => reaching.any(|held| held.role == Role::PlatformAdmin),
        Some(granted_rank) => {
            reaching.any(|held| hierarchy_rank(held.role).is_some_and(|rank| rank <= granted_rank))
        }
    }
}

/// Role ceiling for touching another user's access (§6.1, roadmap P10 carry (2)): `actor` may
/// change `member`'s access at `at` only if every role the member holds that reaches `at` —
/// a platform role always does — is itself within the actor's ceiling at that role's own
/// level. So an OrgAdmin cannot change a platform admin's memberships, and a TeamAdmin cannot
/// change those of the org's admin. `member` comes from DB rows, like `at`.
pub fn may_manage_member(actor: &[RoleGrant], member: &[RoleGrant], at: &Target) -> bool {
    member
        .iter()
        .filter(|held| grant_reaches(held, at))
        .all(|held| role_ceiling_allows(actor, held.role, &level_of(held.scope, at)))
}

/// How a membership covers a key (design §6.1; ruling C2/S1, D32), from the least to the most
/// specific level: the most specific covering membership is the key's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Coverage {
    Org,
    Team,
    Project,
}

/// Whether a membership at `(membership_team, membership_project)` covers a key of `key_team`
/// (and `key_project`), and at which level: an organization-level membership covers every key
/// of its organization, a team-level one every key of its team, a project-level one only the
/// keys of its project. This is the one definition of the rule (E-FR-1 ⑧): authentication picks
/// the key's membership with it, and the SQL of key issuance (`lock_parents`) and of membership
/// removal (`remove_member`) is tested against it.
pub fn membership_coverage(
    membership_team: Option<TeamId>,
    membership_project: Option<ProjectId>,
    key_team: TeamId,
    key_project: Option<ProjectId>,
) -> Option<Coverage> {
    match (membership_team, membership_project) {
        (None, _) => Some(Coverage::Org),
        (Some(t), None) if t == key_team => Some(Coverage::Team),
        (Some(t), Some(p)) if t == key_team && Some(p) == key_project => Some(Coverage::Project),
        _ => None,
    }
}

/// The part of `at` down to the level of `scope` (a scope that reaches `at`).
fn level_of(scope: RoleScope, at: &Target) -> Target {
    match scope {
        RoleScope::Platform => Target::default(),
        RoleScope::Org(_) => Target {
            org: at.org,
            ..Target::default()
        },
        RoleScope::Team(_) => Target {
            org: at.org,
            team: at.team,
            ..Target::default()
        },
        RoleScope::Project(_) => Target {
            org: at.org,
            team: at.team,
            project: at.project,
            ..Target::default()
        },
    }
}

/// The key scopes a gateway OAuth token carries (§8.10.12): `mcp` style scopes open the MCP
/// routes, only `litellm:llm` opens inference, and an upstream-incremental scope opens nothing.
pub fn gateway_token_key_scopes(scopes: &BTreeSet<OAuthScope>) -> BTreeSet<KeyScope> {
    scopes
        .iter()
        .filter_map(|scope| match scope {
            OAuthScope::Mcp | OAuthScope::LitellmMcp | OAuthScope::McpByok(_) => {
                Some(KeyScope::Mcp)
            }
            OAuthScope::LitellmLlm => Some(KeyScope::Inference),
            OAuthScope::AdminRead => Some(KeyScope::AdminRead),
            OAuthScope::AdminWrite => Some(KeyScope::AdminWrite),
            OAuthScope::UpstreamIncremental(..) => None,
        })
        .collect()
}

impl AdminResource {
    /// Every management resource (the one table is in `permissions`).
    pub const ALL: &'static [AdminResource] = crate::permissions::ALL_RESOURCES;
}
