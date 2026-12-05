//! Permission names (`<resource>:<action>`) and the capability union (design §8.11; plan P10
//! Task 3). The names are what `GET /admin/v1/me` reports and the console reads to show or hide
//! what it already knows would be refused; the server decides every request through
//! [`authorize`](crate::authz::authorize).

use std::collections::BTreeSet;

use crate::authz::{Action, AdminResource, Decision, Subject, Target, authorize};
use crate::controls::rules::Capability;

/// One table gives, for every resource, its permission stem and the four resource-bound names.
/// A resource added to `AdminResource` and not listed here does not compile.
macro_rules! resource_names {
    ($($variant:ident => $stem:literal),+ $(,)?) => {
        /// Every management resource.
        pub const ALL_RESOURCES: &[AdminResource] = &[$(AdminResource::$variant),+];

        fn resource_name(resource: AdminResource, action: ResourceAction) -> &'static str {
            match (resource, action) {
                $(
                    (AdminResource::$variant, ResourceAction::Read) => concat!($stem, ":read"),
                    (AdminResource::$variant, ResourceAction::Write) => concat!($stem, ":write"),
                    (AdminResource::$variant, ResourceAction::Test) => concat!($stem, ":test"),
                    (AdminResource::$variant, ResourceAction::MakePublic) => {
                        concat!($stem, ":make_public")
                    }
                )+
            }
        }
    };
}

#[derive(Clone, Copy)]
enum ResourceAction {
    Read,
    Write,
    Test,
    MakePublic,
}

resource_names! {
    Organizations => "organizations",
    Teams => "teams",
    Users => "users",
    Memberships => "memberships",
    Keys => "keys",
    Tags => "tags",
    Limits => "limits",
    ModelGroups => "models",
    Deployments => "models",
    Credentials => "credentials",
    McpServers => "mcp_servers",
    Plugins => "plugins",
    Spend => "spend",
    BillingOperations => "billing",
    AuditLogs => "audit",
    RequestLogs => "request_logs",
    IdentityProviders => "identity_providers",
    RoleMappings => "role_mappings",
    ScimTokens => "scim_tokens",
    ScimGuard => "scim_guard",
    EmailDomains => "email_domains",
    JwtKeyMappings => "jwt_key_mappings",
    UserIdentities => "user_identities",
    AuthSettings => "auth_settings",
    AuthPolicy => "auth_policy",
    Sessions => "sessions",
    Invitations => "invitations",
    License => "license",
    DeploymentIdentity => "deployment_identity",
    GatedConfigs => "gated_configs",
    McpOpenapiSpecs => "mcp_openapi_specs",
    McpStdioSpecs => "mcp_stdio_specs",
    McpToolsets => "mcp_toolsets",
    McpGrants => "mcp_grants",
    McpSubmissions => "mcp_submissions",
    McpSessions => "mcp_sessions",
    McpUserCredentials => "mcp_user_credentials",
    McpPermissions => "mcp_permissions",
    McpToolPrices => "mcp_tool_prices",
    McpSettings => "mcp_settings",
    McpCatalog => "mcp_catalog",
    Tools => "tools",
    OauthClients => "oauth_clients",
    SandboxInstances => "sandbox_instances",
    Integrations => "integrations",
    Alerts => "alerts",
    Guardrails => "guardrails",
    Agents => "agents",
    ClaudeCodePlugins => "claude_code_plugins",
    Memories => "memories",
    PolicyAttachments => "policy_attachments",
    Policies => "policies",
    Prompts => "prompts",
    ProviderBudgets => "provider_budgets",
    RouterProfiles => "router_profiles",
    SandboxProfiles => "sandbox_profiles",
    SandboxTools => "sandbox_tools",
    SearchTools => "search_tools",
    ShadowEvals => "shadow_evals",
    Skills => "skills",
    SubscriptionAccounts => "subscription_accounts",
    UiPlugins => "ui_plugins",
    VectorStores => "vector_stores",
    Projects => "projects",
    Analytics => "analytics",
    Settings => "settings",
    UiSettings => "ui_settings",
    Health => "health",
    System => "system",
    Catalog => "catalog",
    Routing => "routing",
    Pricing => "pricing",
    Passthrough => "passthrough",
    EndUsers => "end_users",
    ServiceAccounts => "service_accounts",
    AccessGroups => "access_groups",
    Grants => "grants",
    TenantDefaults => "settings",
    ProviderSpecs => "provider_specs",
    Cache => "cache",
    JobRuns => "job_runs",
    ProviderConnections => "provider_connections",
    Workflows => "workflows",
}

/// The permission name of `action`: `<resource>:read` and `<resource>:write` for the resource
/// actions, the privileged actions under the name the design gives them.
pub fn permission_name(action: &Action) -> &'static str {
    match action {
        Action::Inference => "inference:call",
        Action::Mcp => "mcp:call",
        Action::Read(resource) => resource_name(*resource, ResourceAction::Read),
        Action::Write(resource) => resource_name(*resource, ResourceAction::Write),
        Action::Test(resource) => resource_name(*resource, ResourceAction::Test),
        Action::MakePublic(resource) => resource_name(*resource, ResourceAction::MakePublic),
        Action::RotateKey => "keys:rotate",
        Action::ClaimKey => "keys:claim",
        Action::ResolveBilling => "billing:resolve",
        Action::ReadRequestLogBody => "request_logs:read_body",
        Action::ApproveEmailDomain => "email_domains:approve",
        Action::ApproveScimGuard => "scim_guard:approve",
        Action::MergeUsers => "users:merge",
        Action::ConfirmPlatformRoleMapping => "role_mappings:confirm",
        Action::ReadEntitlements => "entitlements:read",
        Action::DebugLogin => "identity_providers:debug_login",
        Action::ReviewGuardrail => "guardrails:review",
        Action::McpPin => "mcp:pin",
        Action::McpMakePublic => "mcp:make_public",
        Action::McpSubmit => "mcp:submit",
        Action::McpReviewSubmission => "mcp:review_submission",
        Action::McpTerminateSession => "mcp:terminate_session",
        Action::McpRevokeUserCredential => "mcp:revoke_user_credential",
        Action::ManageOwnMcpCredential => "mcp:manage_own_credential",
        Action::ImportBilling => "billing:import",
        Action::AdjustBudget => "billing:adjust",
        Action::EraseRequestLogs => "request_logs:erase",
        Action::RunHealthCheck => "health:run",
        Action::UpdateOrgProfile => "organizations:update_profile",
        Action::IngestExternalLogs => "external_logs:ingest",
    }
}

/// The privileged actions that stand alone (not bound to a resource).
const PRIVILEGED: &[Action] = &[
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
];

/// Every permission name `subject` holds at `at`: each resource read and write and each
/// privileged action is put through [`authorize`], so the list can never say more than the server
/// would allow at that target.
pub fn permissions_of(subject: &Subject, at: &Target) -> BTreeSet<&'static str> {
    ALL_RESOURCES
        .iter()
        .flat_map(|resource| [Action::Read(*resource), Action::Write(*resource)])
        .chain(PRIVILEGED.iter().copied())
        .filter(|action| authorize(subject, action, at) == Decision::Allow)
        .map(|action| permission_name(&action))
        .collect()
}

/// The capabilities a key holds: those of the key and of its team together; a name that is not a
/// capability is ignored.
pub fn effective_capabilities(key: &[String], team: &[String]) -> BTreeSet<Capability> {
    key.iter()
        .chain(team)
        .filter_map(|name| name.parse().ok())
        .collect()
}

/// A capability may be granted only by someone who holds it: the first requested one the actor
/// lacks.
pub fn grantable_capabilities(
    actor: &BTreeSet<Capability>,
    requested: &[Capability],
) -> Result<(), Capability> {
    match requested
        .iter()
        .find(|capability| !actor.contains(capability))
    {
        Some(missing) => Err(*missing),
        None => Ok(()),
    }
}

/// The permission names a plain holder of `role` has where the role applies (design §8.11 model):
/// the platform roles platform-wide, an organization role in an organization, the team roles in a
/// team (a member for its own objects), a project administrator in a project. Placeholder ids
/// stand for the scope, since only the shape of the role matters here.
pub fn role_permissions(role: crate::authz::Role) -> BTreeSet<&'static str> {
    use crate::authz::{Caller, Role, RoleGrant, RoleScope, Subject, Target};
    use crate::ids::{OrgId, ProjectId, TeamId, UserId};
    let nil = ulid::Ulid::nil();
    let (org, team, project, user) = (
        OrgId::new(nil),
        TeamId::new(nil),
        ProjectId::new(nil),
        UserId::new(nil),
    );
    let (scope, at) = match role {
        Role::PlatformAdmin | Role::PlatformViewer | Role::BillingAdmin => {
            (RoleScope::Platform, Target::default())
        }
        Role::OrgAdmin => (
            RoleScope::Org(org),
            Target {
                org: Some(org),
                ..Target::default()
            },
        ),
        Role::TeamAdmin | Role::Member | Role::Viewer => (
            RoleScope::Team(team),
            Target {
                org: Some(org),
                team: Some(team),
                owner_user: (role == Role::Member).then_some(user),
                ..Target::default()
            },
        ),
        Role::ProjectAdmin => (
            RoleScope::Project(project),
            Target {
                org: Some(org),
                team: Some(team),
                project: Some(project),
                ..Target::default()
            },
        ),
    };
    let subject = Subject {
        caller: Caller::Session { user },
        grants: vec![RoleGrant { role, scope }],
    };
    permissions_of(&subject, &at)
}
