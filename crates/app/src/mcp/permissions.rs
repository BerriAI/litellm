//! Management of the MCP permission rows of principals and of the per-call prices of tools
//! (design §8.10.7, §8.10.16; plan P7 Task 31).
//!
//! A permission row only narrows: what a team may reach cannot exceed its organization's row, a
//! key's cannot exceed the rows above it. A price is a server owner's: the platform administrator
//! prices a global server's tools, an organization administrator its own servers'.

use std::future::Future;

use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EventId, McpServerId};
use litellm_domain::mcp::permission::{McpPermissionSet, narrows};
use litellm_domain::mcp::price::DEFAULT_PRICE_TOOL;
use litellm_domain::money::Money;
use litellm_ports::clock::IdGen;
use litellm_ports::mcp_catalog::{
    PermissionAdminRepo, SubjectDirectory, SubjectInfo, ToolPriceRepo,
};
pub use litellm_ports::mcp_catalog::{StoredPermissions, SubjectRef, ToolPriceRow};
use litellm_ports::tenancy::Actor;
use rust_decimal::Decimal;

pub use super::access::CatalogAdminError;
use crate::admin::tenancy::audit_entry;
use crate::platform::allowed;

const MAX_LISTED: usize = 10_000;
const MAX_TOOL_NAME_LEN: usize = 256;

pub trait PermissionFlows: Send + Sync + 'static {
    fn get(
        &self,
        actor: &Actor,
        subject: SubjectRef,
    ) -> impl Future<Output = Result<Option<StoredPermissions>, CatalogAdminError>> + Send;

    /// Creates the row (`expected_version` is `None`) or replaces it at `expected_version`.
    fn put(
        &self,
        actor: &Actor,
        subject: SubjectRef,
        set: McpPermissionSet,
        expected_version: Option<u64>,
    ) -> impl Future<Output = Result<StoredPermissions, CatalogAdminError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        subject: SubjectRef,
    ) -> impl Future<Output = Result<(), CatalogAdminError>> + Send;
}

pub struct PermissionService<R, D, G> {
    repo: R,
    directory: D,
    ids: G,
}

impl<R: PermissionAdminRepo, D: SubjectDirectory, G: IdGen> PermissionService<R, D, G> {
    pub fn new(repo: R, directory: D, ids: G) -> PermissionService<R, D, G> {
        PermissionService {
            repo,
            directory,
            ids,
        }
    }

    async fn resolve(&self, subject: SubjectRef) -> Result<SubjectInfo, CatalogAdminError> {
        self.directory
            .resolve(subject)
            .await?
            .ok_or(CatalogAdminError::NotFound)
    }
}

/// Whether `actor` may read or write the permission row of `subject`. A key's row is managed by
/// whoever manages the key; a user's row spans organizations, so it is the platform's; every
/// other row is the administrators' of the organization it sits in.
fn may(actor: &Actor, write: bool, subject: SubjectRef, info: &SubjectInfo) -> bool {
    let resource = |resource: AdminResource| {
        if write {
            Action::Write(resource)
        } else {
            Action::Read(resource)
        }
    };
    let (action, target) = match subject {
        SubjectRef::Key(key) => (
            resource(AdminResource::Keys),
            Target {
                org: info.org,
                team: info.team,
                project: info.project,
                owner_user: info.owner_user,
                key: Some(key),
                ..Target::default()
            },
        ),
        SubjectRef::User(_) => (resource(AdminResource::McpPermissions), Target::default()),
        SubjectRef::Org(_)
        | SubjectRef::Team(_)
        | SubjectRef::Project(_)
        | SubjectRef::EndUser(_)
        | SubjectRef::Agent(_) => (
            resource(AdminResource::McpPermissions),
            Target {
                org: info.org,
                team: info.team,
                project: info.project,
                ..Target::default()
            },
        ),
    };
    matches!(authorize(&actor.subject, &action, &target), Decision::Allow)
}

fn check_set(set: &McpPermissionSet) -> Result<(), CatalogAdminError> {
    let allowed_tools: usize = set.tool_allow.iter().flatten().map(|(_, t)| t.len()).sum();
    let listed = set.servers.iter().flatten().count()
        + set.toolsets.iter().flatten().count()
        + allowed_tools
        + set.tool_block.len();
    let blank = set
        .tool_allow
        .iter()
        .flatten()
        .flat_map(|(_, tools)| tools)
        .chain(set.tool_block.iter().map(|(_, tool)| tool))
        .any(|tool| tool.trim().is_empty() || tool.len() > MAX_TOOL_NAME_LEN);
    if listed > MAX_LISTED || blank {
        return Err(CatalogAdminError::Invalid);
    }
    Ok(())
}

impl<R: PermissionAdminRepo + 'static, D: SubjectDirectory + 'static, G: IdGen + 'static>
    PermissionFlows for PermissionService<R, D, G>
{
    async fn get(
        &self,
        actor: &Actor,
        subject: SubjectRef,
    ) -> Result<Option<StoredPermissions>, CatalogAdminError> {
        let info = self.resolve(subject).await?;
        if !may(actor, false, subject, &info) {
            return Err(CatalogAdminError::NotFound);
        }
        Ok(self.repo.get(subject).await?)
    }

    async fn put(
        &self,
        actor: &Actor,
        subject: SubjectRef,
        set: McpPermissionSet,
        expected_version: Option<u64>,
    ) -> Result<StoredPermissions, CatalogAdminError> {
        let info = self.resolve(subject).await?;
        if !may(actor, false, subject, &info) {
            return Err(CatalogAdminError::NotFound);
        }
        if !may(actor, true, subject, &info) {
            return Err(CatalogAdminError::Forbidden);
        }
        check_set(&set)?;
        let upper = self.repo.upper_layers(subject, &info).await?;
        if !upper.iter().all(|layer| narrows(layer, &set)) {
            return Err(CatalogAdminError::WidensUpperLayer);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .put(&audit, subject, &info, &set, expected_version)
            .await?)
    }

    async fn delete(&self, actor: &Actor, subject: SubjectRef) -> Result<(), CatalogAdminError> {
        let info = self.resolve(subject).await?;
        if !may(actor, false, subject, &info) {
            return Err(CatalogAdminError::NotFound);
        }
        if !may(actor, true, subject, &info) {
            return Err(CatalogAdminError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete(&audit, subject, &info).await?)
    }
}

pub trait ToolPriceFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> impl Future<Output = Result<Vec<ToolPriceRow>, CatalogAdminError>> + Send;

    /// Prices `tool` (a tool name, or `*` for the server's other tools).
    fn put(
        &self,
        actor: &Actor,
        server: McpServerId,
        tool: String,
        unit_price: Decimal,
    ) -> impl Future<Output = Result<ToolPriceRow, CatalogAdminError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        server: McpServerId,
        tool: String,
    ) -> impl Future<Output = Result<(), CatalogAdminError>> + Send;
}

pub struct ToolPriceService<R, G> {
    repo: R,
    ids: G,
}

impl<R: ToolPriceRepo, G: IdGen> ToolPriceService<R, G> {
    pub fn new(repo: R, ids: G) -> ToolPriceService<R, G> {
        ToolPriceService { repo, ids }
    }

    /// The owner of a server the actor may read prices of; others are as absent as a missing one.
    async fn readable_owner(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<Option<litellm_domain::ids::OrgId>, CatalogAdminError> {
        let owner = self
            .repo
            .server_owner(server)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        allowed(actor, Action::Read(AdminResource::McpToolPrices), owner)
            .then_some(owner)
            .ok_or(CatalogAdminError::NotFound)
    }

    async fn writable_owner(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<Option<litellm_domain::ids::OrgId>, CatalogAdminError> {
        let owner = self.readable_owner(actor, server).await?;
        allowed(actor, Action::Write(AdminResource::McpToolPrices), owner)
            .then_some(owner)
            .ok_or(CatalogAdminError::Forbidden)
    }
}

fn check_tool(tool: &str) -> Result<(), CatalogAdminError> {
    if tool.trim().is_empty() || tool.len() > MAX_TOOL_NAME_LEN {
        return Err(CatalogAdminError::Invalid);
    }
    Ok(())
}

impl<R: ToolPriceRepo + 'static, G: IdGen + 'static> ToolPriceFlows for ToolPriceService<R, G> {
    async fn list(
        &self,
        actor: &Actor,
        server: McpServerId,
    ) -> Result<Vec<ToolPriceRow>, CatalogAdminError> {
        self.readable_owner(actor, server).await?;
        Ok(self.repo.list(server).await?)
    }

    async fn put(
        &self,
        actor: &Actor,
        server: McpServerId,
        tool: String,
        unit_price: Decimal,
    ) -> Result<ToolPriceRow, CatalogAdminError> {
        let owner = self.writable_owner(actor, server).await?;
        check_tool(&tool)?;
        if unit_price < Decimal::ZERO {
            return Err(CatalogAdminError::Invalid);
        }
        let row = ToolPriceRow {
            server,
            tool,
            unit_price: Money::new(unit_price),
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo.put(&audit, owner, &row).await?;
        Ok(row)
    }

    async fn delete(
        &self,
        actor: &Actor,
        server: McpServerId,
        tool: String,
    ) -> Result<(), CatalogAdminError> {
        let owner = self.writable_owner(actor, server).await?;
        check_tool(&tool)?;
        // Every server states a default price (user ruling 2026-12-06, ruling 108): its `*` row is
        // replaced with a PUT, never removed.
        if tool == DEFAULT_PRICE_TOOL {
            return Err(CatalogAdminError::InUse);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete(&audit, owner, server, &tool).await?)
    }
}
