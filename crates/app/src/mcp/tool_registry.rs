//! The tool registry and its policies (design §8.10.7, §8.10.23; plan P7 Task 31): the tools
//! seen on MCP servers, the policy that applies to each (`allow`, `deny`, `require_approval`)
//! and the overrides per key and per team.
//!
//! `tools:read/write` scope P;O;T (§8.11.5, ruling 137): a tool of a global server is the
//! platform's to read and to set a policy on; one of an organization's own servers is also its
//! organization administrators'. A team administrator reads the tools of its team's organization
//! and, of their overrides, its own team's. An override belongs to the platform side of the tool,
//! the key's or team's organization administrator, or that team's administrator.

use std::future::Future;

use litellm_domain::admin::{VisibleScope, visible_scope};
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
        let info = self
            .directory
            .resolve(subject_of(target))
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        let org = info.org.ok_or(CatalogAdminError::NotFound)?;
        Ok((info, org))
    }

    /// The organizations of the teams whose tools `actor` reads through a team role (§8.11.5
    /// scope T), from the visible scope of `tools` (the SSOT) and the directory's team rows.
    async fn team_orgs(&self, actor: &Actor) -> Result<Vec<OrgId>, CatalogAdminError> {
        let teams = match visible_scope(&actor.subject, AdminResource::Tools) {
            VisibleScope::Teams(teams) | VisibleScope::Scoped { teams, .. } => teams,
            VisibleScope::Platform
            | VisibleScope::Orgs(_)
            | VisibleScope::Projects(_)
            | VisibleScope::Own { .. }
            | VisibleScope::Nothing => return Ok(Vec::new()),
        };
        let mut orgs = Vec::new();
        for team in teams {
            let info = self.directory.resolve(SubjectRef::Team(team)).await?;
            if let Some(org) = info.and_then(|info| info.org)
                && !orgs.contains(&org)
            {
                orgs.push(org);
            }
        }
        Ok(orgs)
    }

    /// Whether `actor` sees `tool`: a reader of the whole tool, or a team administrator of a team
    /// in the tool's organization. A global tool stays the platform's.
    async fn sees(&self, actor: &Actor, tool: &ToolRow) -> Result<bool, CatalogAdminError> {
        if reads(actor, tool.owner_org) {
            return Ok(true);
        }
        Ok(match tool.owner_org {
            Some(owner) => self.team_orgs(actor).await?.contains(&owner),
            None => false,
        })
    }

    /// The registry rows `actor` reads, filtered in the query: every row for a platform reader;
    /// otherwise the rows owned by the organizations the visible scope of `tools` gives it, and
    /// by its teams' organizations.
    async fn tool_reach(&self, actor: &Actor) -> Result<AdminReach, CatalogAdminError> {
        let mut orgs: Vec<OrgId> = match visible_scope(&actor.subject, AdminResource::Tools) {
            VisibleScope::Platform => return Ok(AdminReach::All),
            VisibleScope::Orgs(orgs) | VisibleScope::Scoped { orgs, .. } => {
                orgs.into_iter().collect()
            }
            VisibleScope::Teams(_)
            | VisibleScope::Projects(_)
            | VisibleScope::Own { .. }
            | VisibleScope::Nothing => Vec::new(),
        };
        for org in self.team_orgs(actor).await? {
            if !orgs.contains(&org) {
                orgs.push(org);
            }
        }
        Ok(AdminReach::Orgs(orgs))
    }

    /// The overrides of `tool` that `actor` reads: all of them for a reader of the whole tool,
    /// otherwise those whose key or team the visible scope reaches (a team administrator's own
    /// team's). An override whose key or team is gone is shown to whole-tool readers only.
    async fn readable_overrides(
        &self,
        actor: &Actor,
        tool: &ToolRow,
    ) -> Result<Vec<ToolOverrideRow>, CatalogAdminError> {
        let rows = self.repo.overrides(tool.id).await?;
        if reads(actor, tool.owner_org) {
            return Ok(rows);
        }
        let mut own = Vec::new();
        for row in rows {
            let info = self.directory.resolve(subject_of(row.target)).await?;
            if info.is_some_and(|info| {
                permitted(actor, Action::Read(AdminResource::Tools), row.target, &info)
            }) {
                own.push(row);
            }
        }
        Ok(own)
    }
}

/// Read of the whole tool, its policy, overrides and spend (§8.11.5 P;O): platform roles for every
/// tool, an organization administrator for the tools of its organization's servers.
fn reads(actor: &Actor, owner: Option<OrgId>) -> bool {
    allowed(actor, Action::Read(AdminResource::Tools), owner)
}

/// Setting the tool's own policy (§8.11.5 P;O): the platform, or the owning organization's
/// administrator. A team administrator's Target never carries a team here, so it is refused.
fn manages(actor: &Actor, owner: Option<OrgId>) -> bool {
    allowed(actor, Action::Write(AdminResource::Tools), owner)
}

fn subject_of(target: OverrideTarget) -> SubjectRef {
    match target {
        OverrideTarget::Key(key) => SubjectRef::Key(key),
        OverrideTarget::Team(team) => SubjectRef::Team(team),
    }
}

/// Whether `actor` may do `action` on the override of `target` (a key's or a team's), judged at
/// that key's or team's scope: its organization administrator, its team's administrator, or the
/// platform (§8.11.5 P;O;T).
fn permitted(actor: &Actor, action: Action, target: OverrideTarget, info: &SubjectInfo) -> bool {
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
    matches!(authorize(&actor.subject, &action, &scope), Decision::Allow)
}

/// Whether `actor` may write the override of `target` for a tool owned by `tool_owner`: the
/// manager of the tool, or whoever writes `tools` at the key's or team's scope.
fn may_override(
    actor: &Actor,
    tool_owner: Option<OrgId>,
    target: OverrideTarget,
    info: &SubjectInfo,
) -> bool {
    manages(actor, tool_owner)
        || permitted(actor, Action::Write(AdminResource::Tools), target, info)
}

impl<R: ToolRegistryRepo + 'static, D: SubjectDirectory + 'static, G: IdGen + 'static>
    ToolRegistryFlows for ToolRegistryService<R, D, G>
{
    async fn list(
        &self,
        actor: &Actor,
        name: Option<String>,
    ) -> Result<Vec<ToolRow>, CatalogAdminError> {
        let reach = self.tool_reach(actor).await?;
        Ok(self.repo.list(&reach, name.as_deref()).await?)
    }

    async fn get(&self, actor: &Actor, id: ToolId) -> Result<ToolDetail, CatalogAdminError> {
        let tool = self
            .repo
            .get(id)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        if !self.sees(actor, &tool).await? {
            return Err(CatalogAdminError::NotFound);
        }
        let overrides = self.readable_overrides(actor, &tool).await?;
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
        // An organization's tool that the caller does not see is absent; a global tool is
        // overridden for the caller's own keys and teams without reading it.
        if tool.owner_org.is_some() && !self.sees(actor, &tool).await? {
            return Err(CatalogAdminError::NotFound);
        }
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
        if tool.owner_org.is_some() && !self.sees(actor, &tool).await? {
            return Err(CatalogAdminError::NotFound);
        }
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
