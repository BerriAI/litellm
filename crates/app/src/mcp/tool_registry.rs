//! The tool registry and its policies (design §8.10.7, §8.10.23; plan P7 Task 31): the tools
//! seen on MCP servers, the policy that applies to each (`allow`, `deny`, `require_approval`)
//! and the overrides per key and per team.
//!
//! A tool of a global server is the platform's to read and to set a policy on; one of an
//! organization's own servers is also its administrators'. An override belongs to whoever
//! manages the key, or the keys of the team, it names, so a team's administrator can override
//! for that team only.

use std::future::Future;

use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EventId, OrgId, ToolId};
use litellm_ports::clock::IdGen;
pub use litellm_ports::mcp_catalog::{
    OverrideTarget, SeenMcpTool, ToolOverrideRow, ToolPolicy, ToolPolicyRow, ToolRow, ToolSpend,
};
use litellm_ports::mcp_catalog::{SubjectDirectory, SubjectInfo, SubjectRef, ToolRegistryRepo};
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::Actor;
pub use uuid::Uuid;

pub use super::access::CatalogAdminError;
use crate::admin::tenancy::audit_entry;
use crate::platform::{acting_user, admin_reach, allowed};

/// A tool with the overrides that apply to some key or team, as the detail view shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDetail {
    pub tool: ToolRow,
    pub overrides: Vec<ToolOverrideRow>,
}

pub trait ToolRegistryFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        name: Option<String>,
    ) -> impl Future<Output = Result<Vec<ToolRow>, CatalogAdminError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: ToolId,
    ) -> impl Future<Output = Result<ToolDetail, CatalogAdminError>> + Send;

    fn spend(
        &self,
        actor: &Actor,
        id: ToolId,
    ) -> impl Future<Output = Result<ToolSpend, CatalogAdminError>> + Send;

    /// Sets the tool's own policy; `expected_version` is `None` to set it the first time.
    fn set_policy(
        &self,
        actor: &Actor,
        id: ToolId,
        policy: ToolPolicy,
        expected_version: Option<u64>,
    ) -> impl Future<Output = Result<ToolPolicyRow, CatalogAdminError>> + Send;

    fn put_override(
        &self,
        actor: &Actor,
        id: ToolId,
        target: OverrideTarget,
        policy: ToolPolicy,
    ) -> impl Future<Output = Result<ToolOverrideRow, CatalogAdminError>> + Send;

    fn delete_override(
        &self,
        actor: &Actor,
        id: ToolId,
        override_id: Uuid,
    ) -> impl Future<Output = Result<(), CatalogAdminError>> + Send;

    /// The tools of the servers the actor may read, with their servers.
    fn mcp_tools(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<SeenMcpTool>, CatalogAdminError>> + Send;
}

pub struct ToolRegistryService<R, D, G> {
    repo: R,
    directory: D,
    ids: G,
}

impl<R: ToolRegistryRepo, D: SubjectDirectory, G: IdGen> ToolRegistryService<R, D, G> {
    pub fn new(repo: R, directory: D, ids: G) -> ToolRegistryService<R, D, G> {
        ToolRegistryService {
            repo,
            directory,
            ids,
        }
    }

    async fn readable(&self, actor: &Actor, id: ToolId) -> Result<ToolRow, CatalogAdminError> {
        let tool = self
            .repo
            .get(id)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        reads(actor, tool.owner_org)
            .then_some(tool)
            .ok_or(CatalogAdminError::NotFound)
    }

    /// The scope of the key or team an override names.
    async fn override_scope(
        &self,
        target: OverrideTarget,
    ) -> Result<(SubjectInfo, OrgId), CatalogAdminError> {
        let subject = match target {
            OverrideTarget::Key(key) => SubjectRef::Key(key),
            OverrideTarget::Team(team) => SubjectRef::Team(team),
        };
        let info = self
            .directory
            .resolve(subject)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        let org = info.org.ok_or(CatalogAdminError::NotFound)?;
        Ok((info, org))
    }
}

fn reads(actor: &Actor, owner: Option<OrgId>) -> bool {
    allowed(actor, Action::Read(AdminResource::Tools), None)
        || owner
            .is_some_and(|org| allowed(actor, Action::Read(AdminResource::McpServers), Some(org)))
}

/// The registry rows `actor` lists, the same rule as [`reads`] in the query: every entry for a
/// reader of the gateway's tools, otherwise the entries owned by the organizations whose MCP
/// servers it reads (`admin_reach`, the visible-scope SSOT).
fn tool_reach(actor: &Actor) -> AdminReach {
    if allowed(actor, Action::Read(AdminResource::Tools), None) {
        return AdminReach::All;
    }
    match admin_reach(actor, AdminResource::McpServers) {
        Some(reach) => reach,
        None => AdminReach::Orgs(Vec::new()),
    }
}

fn manages(actor: &Actor, owner: Option<OrgId>) -> bool {
    allowed(actor, Action::Write(AdminResource::Tools), None)
        || owner
            .is_some_and(|org| allowed(actor, Action::Write(AdminResource::McpServers), Some(org)))
}

/// Whether `actor` may write the override of `target` (a key's or a team's) for a tool owned by
/// `tool_owner`: the platform side of the tool, or whoever manages that key or the team's keys.
fn may_override(
    actor: &Actor,
    tool_owner: Option<OrgId>,
    target: OverrideTarget,
    info: &SubjectInfo,
) -> bool {
    if manages(actor, tool_owner) {
        return true;
    }
    let scope = Target {
        org: info.org,
        team: info.team,
        project: match target {
            OverrideTarget::Key(_) => info.project,
            OverrideTarget::Team(_) => None,
        },
        owner_user: info.owner_user,
        key: info.key,
        ..Target::default()
    };
    matches!(
        authorize(&actor.subject, &Action::Write(AdminResource::Keys), &scope),
        Decision::Allow
    )
}

impl<R: ToolRegistryRepo + 'static, D: SubjectDirectory + 'static, G: IdGen + 'static>
    ToolRegistryFlows for ToolRegistryService<R, D, G>
{
    async fn list(
        &self,
        actor: &Actor,
        name: Option<String>,
    ) -> Result<Vec<ToolRow>, CatalogAdminError> {
        Ok(self.repo.list(&tool_reach(actor), name.as_deref()).await?)
    }

    async fn get(&self, actor: &Actor, id: ToolId) -> Result<ToolDetail, CatalogAdminError> {
        let tool = self.readable(actor, id).await?;
        let overrides = self.repo.overrides(id).await?;
        Ok(ToolDetail { tool, overrides })
    }

    async fn spend(&self, actor: &Actor, id: ToolId) -> Result<ToolSpend, CatalogAdminError> {
        self.readable(actor, id).await?;
        Ok(self.repo.spend(id).await?)
    }

    async fn set_policy(
        &self,
        actor: &Actor,
        id: ToolId,
        policy: ToolPolicy,
        expected_version: Option<u64>,
    ) -> Result<ToolPolicyRow, CatalogAdminError> {
        let tool = self.readable(actor, id).await?;
        if !manages(actor, tool.owner_org) {
            return Err(CatalogAdminError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .set_policy(&audit, &tool, policy, expected_version, acting_user(actor))
            .await?)
    }

    async fn put_override(
        &self,
        actor: &Actor,
        id: ToolId,
        target: OverrideTarget,
        policy: ToolPolicy,
    ) -> Result<ToolOverrideRow, CatalogAdminError> {
        let tool = self
            .repo
            .get(id)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        let (info, org) = self.override_scope(target).await?;
        if !may_override(actor, tool.owner_org, target, &info) {
            return Err(CatalogAdminError::Forbidden);
        }
        // An organization's own tool can be overridden for that organization's keys and teams.
        if tool.owner_org.is_some_and(|owner| owner != org) {
            return Err(CatalogAdminError::OutOfScope);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .put_override(&audit, &tool, target, org, policy)
            .await?)
    }

    async fn delete_override(
        &self,
        actor: &Actor,
        id: ToolId,
        override_id: Uuid,
    ) -> Result<(), CatalogAdminError> {
        let tool = self
            .repo
            .get(id)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        let row = self
            .repo
            .get_override(id, override_id)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        let (info, _) = self.override_scope(row.target).await?;
        if !may_override(actor, tool.owner_org, row.target, &info) {
            return Err(CatalogAdminError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .delete_override(&audit, &tool, override_id)
            .await?)
    }

    async fn mcp_tools(&self, actor: &Actor) -> Result<Vec<SeenMcpTool>, CatalogAdminError> {
        let Some(reach) = admin_reach(actor, AdminResource::McpServers) else {
            return Ok(Vec::new());
        };
        Ok(self.repo.mcp_tools(&reach).await?)
    }
}
