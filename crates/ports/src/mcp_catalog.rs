//! Contracts of the MCP access management resources (design §8.10.7, §8.10.23, §8.11.5; plan P7
//! Task 31): access groups, grants, permission rows, tool prices and the tool registry with its
//! policies. Every write bumps the revision of the owner scope and writes its audit entry in the
//! same transaction.

use std::collections::BTreeSet;
use std::future::Future;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{
    AccessGroupId, AgentId, ApiKeyId, EndUserId, GrantId, McpServerId, McpToolId, McpToolsetId,
    OrgId, ProjectId, TeamId, ToolId, UserId,
};
use litellm_domain::mcp::permission::McpPermissionSet;
use litellm_domain::money::Money;
use rust_decimal::Decimal;

use crate::config::Grantee;
use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogRepoError {
    #[error("not found")]
    NotFound,
    #[error("the name is taken in the owner scope")]
    NameTaken,
    #[error("the resource changed since it was read")]
    VersionConflict,
    #[error("a listed server does not exist or is not visible to the owner scope")]
    UnknownServer,
    #[error("a listed toolset does not exist or is not visible to the owner scope")]
    UnknownToolset,
    #[error("the resource is still referenced")]
    InUse,
    #[error("the grantee does not exist")]
    UnknownGrantee,
    #[error("the same row exists")]
    Duplicate,
    #[error("database error: {0}")]
    Db(String),
}

/// An access group of `mcp_server` members (design D5). A group may carry members of other
/// kinds (model groups, agents) that other resources manage; this view shows server members only
/// and leaves the others untouched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessGroupRow {
    pub id: AccessGroupId,
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub description: Option<String>,
    pub servers: BTreeSet<McpServerId>,
    pub version: u64,
}

pub trait AccessGroupRepo: Send + Sync {
    fn get(
        &self,
        id: AccessGroupId,
    ) -> impl Future<Output = Result<Option<AccessGroupRow>, CatalogRepoError>> + Send;

    fn list(
        &self,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<AccessGroupRow>, CatalogRepoError>> + Send;

    fn create(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
        owner: Option<OrgId>,
        name: &str,
        description: Option<&str>,
        servers: &BTreeSet<McpServerId>,
    ) -> impl Future<Output = Result<(), CatalogRepoError>> + Send;

    /// Replaces the description and the server members.
    fn replace(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
        expected_version: u64,
        description: Option<&str>,
        servers: &BTreeSet<McpServerId>,
    ) -> impl Future<Output = Result<AccessGroupRow, CatalogRepoError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
    ) -> impl Future<Output = Result<(), CatalogRepoError>> + Send;
}

/// What a grant names: exactly one of these (the `grants` resource columns).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrantResource {
    Server(McpServerId),
    Toolset(McpToolsetId),
    AccessGroup(AccessGroupId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrantRow {
    pub id: GrantId,
    pub resource: GrantResource,
    pub grantee: Grantee,
    /// The organization the grantee belongs to (the organization itself for an org grantee).
    pub grantee_org: OrgId,
    /// The owner of the granted resource; `None` for a global one.
    pub resource_owner: Option<OrgId>,
}

pub trait GrantAdminRepo: Send + Sync {
    /// The owner scope of a live resource: `None` when the resource does not exist, `Some(None)`
    /// when it is global.
    fn resource_owner(
        &self,
        resource: GrantResource,
    ) -> impl Future<Output = Result<Option<Option<OrgId>>, CatalogRepoError>> + Send;

    /// The organization a live grantee belongs to; `None` when the grantee does not exist.
    fn grantee_org(
        &self,
        grantee: Grantee,
    ) -> impl Future<Output = Result<Option<OrgId>, CatalogRepoError>> + Send;

    fn get(
        &self,
        id: GrantId,
    ) -> impl Future<Output = Result<Option<GrantRow>, CatalogRepoError>> + Send;

    /// Grants of the three MCP resource kinds, narrowed by the resource and/or the grantee org.
    fn list(
        &self,
        resource: Option<GrantResource>,
        grantee_org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<GrantRow>, CatalogRepoError>> + Send;

    fn create(
        &self,
        audit: &AuditEntry,
        id: GrantId,
        resource: GrantResource,
        grantee: Grantee,
        created_by: UserId,
    ) -> impl Future<Output = Result<(), CatalogRepoError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        id: GrantId,
    ) -> impl Future<Output = Result<(), CatalogRepoError>> + Send;
}

/// The principal a permission row belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubjectRef {
    Org(OrgId),
    Team(TeamId),
    Project(ProjectId),
    Key(ApiKeyId),
    User(UserId),
    EndUser(EndUserId),
    Agent(AgentId),
}

impl SubjectRef {
    pub fn kind(&self) -> &'static str {
        match self {
            SubjectRef::Org(_) => "org",
            SubjectRef::Team(_) => "team",
            SubjectRef::Project(_) => "project",
            SubjectRef::Key(_) => "key",
            SubjectRef::User(_) => "user",
            SubjectRef::EndUser(_) => "end_user",
            SubjectRef::Agent(_) => "agent",
        }
    }

    pub fn parse(kind: &str, id: &str) -> Option<SubjectRef> {
        Some(match kind {
            "org" => SubjectRef::Org(id.parse().ok()?),
            "team" => SubjectRef::Team(id.parse().ok()?),
            "project" => SubjectRef::Project(id.parse().ok()?),
            "key" => SubjectRef::Key(id.parse().ok()?),
            "user" => SubjectRef::User(id.parse().ok()?),
            "end_user" => SubjectRef::EndUser(id.parse().ok()?),
            "agent" => SubjectRef::Agent(id.parse().ok()?),
            _ => return None,
        })
    }

    pub fn id(&self) -> String {
        match self {
            SubjectRef::Org(id) => id.to_string(),
            SubjectRef::Team(id) => id.to_string(),
            SubjectRef::Project(id) => id.to_string(),
            SubjectRef::Key(id) => id.to_string(),
            SubjectRef::User(id) => id.to_string(),
            SubjectRef::EndUser(id) => id.to_string(),
            SubjectRef::Agent(id) => id.to_string(),
        }
    }
}

/// Where a live subject sits: the scope an authorization decision needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SubjectInfo {
    /// The owning organization; `None` for a user (who may belong to several) and for a global
    /// agent.
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
    pub owner_user: Option<UserId>,
    pub key: Option<ApiKeyId>,
}

/// The directory of the subjects management resources point at.
pub trait SubjectDirectory: Send + Sync {
    /// `None` when the subject does not exist (or is deleted).
    fn resolve(
        &self,
        subject: SubjectRef,
    ) -> impl Future<Output = Result<Option<SubjectInfo>, CatalogRepoError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredPermissions {
    pub set: McpPermissionSet,
    pub version: u64,
}

pub trait PermissionAdminRepo: Send + Sync {
    fn get(
        &self,
        subject: SubjectRef,
    ) -> impl Future<Output = Result<Option<StoredPermissions>, CatalogRepoError>> + Send;

    /// The rows of the layers above `subject` that exist (organization, team, project, whichever
    /// sit above it), outermost first, so a write can be checked against them.
    fn upper_layers(
        &self,
        subject: SubjectRef,
        info: &SubjectInfo,
    ) -> impl Future<Output = Result<Vec<McpPermissionSet>, CatalogRepoError>> + Send;

    /// Creates the row (`expected_version` is `None`; a row that exists is `Duplicate`) or
    /// replaces it at `expected_version`. Every listed server and toolset must be live and
    /// visible to `info.org`.
    fn put(
        &self,
        audit: &AuditEntry,
        subject: SubjectRef,
        info: &SubjectInfo,
        set: &McpPermissionSet,
        expected_version: Option<u64>,
    ) -> impl Future<Output = Result<StoredPermissions, CatalogRepoError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        subject: SubjectRef,
        info: &SubjectInfo,
    ) -> impl Future<Output = Result<(), CatalogRepoError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolPriceRow {
    pub server: McpServerId,
    /// A tool name, or `*` for every tool of the server without its own price.
    pub tool: String,
    pub unit_price: Money,
}

pub trait ToolPriceRepo: Send + Sync {
    /// The owner scope of a live server: `None` when it does not exist.
    fn server_owner(
        &self,
        server: McpServerId,
    ) -> impl Future<Output = Result<Option<Option<OrgId>>, CatalogRepoError>> + Send;

    fn list(
        &self,
        server: McpServerId,
    ) -> impl Future<Output = Result<Vec<ToolPriceRow>, CatalogRepoError>> + Send;

    /// Sets the price and bumps the owner scope's revision, the version a billing operation
    /// freezes (the revision vector of the configuration snapshot).
    fn put(
        &self,
        audit: &AuditEntry,
        owner: Option<OrgId>,
        row: &ToolPriceRow,
    ) -> impl Future<Output = Result<(), CatalogRepoError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        owner: Option<OrgId>,
        server: McpServerId,
        tool: &str,
    ) -> impl Future<Output = Result<(), CatalogRepoError>> + Send;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolPolicy {
    Allow,
    Deny,
    RequireApproval,
}

impl ToolPolicy {
    pub const ALL: [ToolPolicy; 3] = [
        ToolPolicy::Allow,
        ToolPolicy::Deny,
        ToolPolicy::RequireApproval,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            ToolPolicy::Allow => "allow",
            ToolPolicy::Deny => "deny",
            ToolPolicy::RequireApproval => "require_approval",
        }
    }

    pub fn parse(raw: &str) -> Option<ToolPolicy> {
        ToolPolicy::ALL.into_iter().find(|p| p.name() == raw)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolPolicyRow {
    pub policy: ToolPolicy,
    pub version: u64,
}

/// One entry of the tool registry: an MCP tool seen on a server, or a function tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolRow {
    pub id: ToolId,
    pub name: String,
    pub mcp_tool: Option<McpToolId>,
    pub server: Option<McpServerId>,
    pub owner_org: Option<OrgId>,
    pub policy: Option<ToolPolicyRow>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverrideTarget {
    Key(ApiKeyId),
    Team(TeamId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolOverrideRow {
    pub id: uuid::Uuid,
    pub target: OverrideTarget,
    pub policy: ToolPolicy,
    pub version: u64,
}

/// Spend of one tool, from the one-row-per-operation `org_team` rollups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolSpend {
    pub cost: Decimal,
    pub requests: u64,
}

/// A tool seen on a live MCP server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeenMcpTool {
    pub id: McpToolId,
    pub server: McpServerId,
    pub server_owner: Option<OrgId>,
    pub name: String,
}

pub trait ToolRegistryRepo: Send + Sync {
    /// Every tool seen on a live server, ordered by server and name.
    fn mcp_tools(&self) -> impl Future<Output = Result<Vec<SeenMcpTool>, CatalogRepoError>> + Send;

    /// Registry entries (MCP tools seen on live servers are registered first, so a tool
    /// discovered since the last call appears), optionally those named `name`.
    fn list(
        &self,
        name: Option<&str>,
    ) -> impl Future<Output = Result<Vec<ToolRow>, CatalogRepoError>> + Send;

    fn get(
        &self,
        id: ToolId,
    ) -> impl Future<Output = Result<Option<ToolRow>, CatalogRepoError>> + Send;

    fn overrides(
        &self,
        id: ToolId,
    ) -> impl Future<Output = Result<Vec<ToolOverrideRow>, CatalogRepoError>> + Send;

    fn spend(&self, id: ToolId)
    -> impl Future<Output = Result<ToolSpend, CatalogRepoError>> + Send;

    /// Sets the tool's own policy (`expected_version` is `None` to create the row).
    fn set_policy(
        &self,
        audit: &AuditEntry,
        tool: &ToolRow,
        policy: ToolPolicy,
        expected_version: Option<u64>,
        by: Option<UserId>,
    ) -> impl Future<Output = Result<ToolPolicyRow, CatalogRepoError>> + Send;

    /// Creates or replaces the override of `target` for `tool`.
    fn put_override(
        &self,
        audit: &AuditEntry,
        tool: &ToolRow,
        target: OverrideTarget,
        org: OrgId,
        policy: ToolPolicy,
    ) -> impl Future<Output = Result<ToolOverrideRow, CatalogRepoError>> + Send;

    /// The override `id` of `tool`.
    fn get_override(
        &self,
        tool: ToolId,
        id: uuid::Uuid,
    ) -> impl Future<Output = Result<Option<ToolOverrideRow>, CatalogRepoError>> + Send;

    fn delete_override(
        &self,
        audit: &AuditEntry,
        tool: &ToolRow,
        id: uuid::Uuid,
    ) -> impl Future<Output = Result<(), CatalogRepoError>> + Send;
}

/// The policy that applies to a tool call, read by the call pipeline before admission. Object
/// safe because the pipeline holds it as a trait object.
pub trait ToolPolicySource: Send + Sync {
    /// The policy of `tool` for a caller: the caller's key override, else its team's override, else
    /// the tool's own policy; `None` when the tool has no policy row at all.
    fn effective<'a>(
        &'a self,
        tool: McpToolId,
        key: Option<ApiKeyId>,
        team: TeamId,
    ) -> BoxFuture<'a, Result<Option<ToolPolicy>, CatalogRepoError>>;

    /// The tools of `servers` (server, original tool name) whose effective policy for the caller is
    /// `deny`, same precedence; the listing hides them.
    fn denied<'a>(
        &'a self,
        servers: &'a [McpServerId],
        key: Option<ApiKeyId>,
        team: TeamId,
    ) -> BoxFuture<'a, Result<BTreeSet<(McpServerId, String)>, CatalogRepoError>>;
}
