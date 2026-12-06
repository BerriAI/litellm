//! Management of toolsets (design §8.10.7, plan P7 Task 31). A global toolset is a platform
//! administrator's; an organization toolset belongs to that organization's administrators and can
//! list only servers the organization can see.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, McpServerId, McpToolsetId, OrgId};
use litellm_domain::mcp::permission::ToolsetDef;
use litellm_ports::clock::IdGen;
pub use litellm_ports::config::McpToolsetRow;
use litellm_ports::mcp::{McpToolsetRepo, ToolsetRepoError};
use litellm_ports::tenancy::Actor;

use super::servers::admin_list_reach;
use crate::admin::tenancy::audit_entry;
use crate::platform::allowed;

/// The longest toolset name and the most tools one toolset may list.
const MAX_NAME_LEN: usize = 128;
const MAX_TOOLS: usize = 10_000;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ToolsetError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("the toolset is not valid")]
    Invalid,
    #[error("a toolset with this name already exists")]
    NameTaken,
    #[error("the toolset changed since it was read")]
    VersionConflict,
    #[error("a listed server does not exist or is not visible to the toolset")]
    UnknownServer,
    #[error("the toolset is still granted")]
    InUse,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<ToolsetRepoError> for ToolsetError {
    fn from(error: ToolsetRepoError) -> ToolsetError {
        match error {
            ToolsetRepoError::NotFound => ToolsetError::NotFound,
            ToolsetRepoError::NameTaken => ToolsetError::NameTaken,
            ToolsetRepoError::VersionConflict => ToolsetError::VersionConflict,
            ToolsetRepoError::UnknownServer => ToolsetError::UnknownServer,
            ToolsetRepoError::InUse => ToolsetError::InUse,
            ToolsetRepoError::Db(detail) => {
                tracing::error!(event = "mcp_toolset_store_failed", %detail);
                ToolsetError::Unavailable
            }
        }
    }
}

pub trait ToolsetFlows: Send + Sync + 'static {
    /// The toolsets of the caller's visible scope, narrowed to the organization `org` when one is
    /// named.
    fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<McpToolsetRow>, ToolsetError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: McpToolsetId,
    ) -> impl Future<Output = Result<McpToolsetRow, ToolsetError>> + Send;

    fn create(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
        name: String,
        tools: BTreeMap<McpServerId, BTreeSet<String>>,
    ) -> impl Future<Output = Result<McpToolsetId, ToolsetError>> + Send;

    fn replace_tools(
        &self,
        actor: &Actor,
        id: McpToolsetId,
        expected_version: u64,
        tools: BTreeMap<McpServerId, BTreeSet<String>>,
    ) -> impl Future<Output = Result<McpToolsetRow, ToolsetError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: McpToolsetId,
    ) -> impl Future<Output = Result<(), ToolsetError>> + Send;
}

pub struct ToolsetService<R, G> {
    repo: R,
    ids: G,
}

impl<R: McpToolsetRepo, G: IdGen> ToolsetService<R, G> {
    pub fn new(repo: R, ids: G) -> ToolsetService<R, G> {
        ToolsetService { repo, ids }
    }

    /// A toolset the actor may not read is as absent as one that does not exist.
    async fn visible(
        &self,
        actor: &Actor,
        id: McpToolsetId,
    ) -> Result<McpToolsetRow, ToolsetError> {
        let row = self.repo.get(id).await?.ok_or(ToolsetError::NotFound)?;
        allowed(
            actor,
            Action::Read(AdminResource::McpToolsets),
            row.owner_org,
        )
        .then_some(row)
        .ok_or(ToolsetError::NotFound)
    }
}

fn check_tools(tools: &BTreeMap<McpServerId, BTreeSet<String>>) -> Result<(), ToolsetError> {
    let total: usize = tools.values().map(BTreeSet::len).sum();
    let blank = tools.values().flatten().any(|name| name.trim().is_empty());
    if total > MAX_TOOLS || blank {
        return Err(ToolsetError::Invalid);
    }
    Ok(())
}

impl<R: McpToolsetRepo + 'static, G: IdGen + 'static> ToolsetFlows for ToolsetService<R, G> {
    async fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
    ) -> Result<Vec<McpToolsetRow>, ToolsetError> {
        let reach = admin_list_reach(actor, AdminResource::McpToolsets, org)
            .ok_or(ToolsetError::Forbidden)?;
        Ok(self.repo.list(&reach, org).await?)
    }

    async fn get(&self, actor: &Actor, id: McpToolsetId) -> Result<McpToolsetRow, ToolsetError> {
        self.visible(actor, id).await
    }

    async fn create(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
        name: String,
        tools: BTreeMap<McpServerId, BTreeSet<String>>,
    ) -> Result<McpToolsetId, ToolsetError> {
        if !allowed(actor, Action::Write(AdminResource::McpToolsets), owner) {
            return Err(ToolsetError::Forbidden);
        }
        if name.trim().is_empty() || name.len() > MAX_NAME_LEN {
            return Err(ToolsetError::Invalid);
        }
        check_tools(&tools)?;
        let id = McpToolsetId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .create(&audit, id, owner, &name, &ToolsetDef { tools })
            .await?;
        Ok(id)
    }

    async fn replace_tools(
        &self,
        actor: &Actor,
        id: McpToolsetId,
        expected_version: u64,
        tools: BTreeMap<McpServerId, BTreeSet<String>>,
    ) -> Result<McpToolsetRow, ToolsetError> {
        let current = self.visible(actor, id).await?;
        if !allowed(
            actor,
            Action::Write(AdminResource::McpToolsets),
            current.owner_org,
        ) {
            return Err(ToolsetError::Forbidden);
        }
        check_tools(&tools)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .replace_tools(&audit, id, expected_version, &ToolsetDef { tools })
            .await?)
    }

    async fn delete(&self, actor: &Actor, id: McpToolsetId) -> Result<(), ToolsetError> {
        let current = self.visible(actor, id).await?;
        if !allowed(
            actor,
            Action::Write(AdminResource::McpToolsets),
            current.owner_org,
        ) {
            return Err(ToolsetError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete(&audit, id).await?)
    }
}
