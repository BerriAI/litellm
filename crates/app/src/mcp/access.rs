//! Management of access groups and of the grants of MCP resources (design §8.10.7, plan P7
//! Task 31). A group collects servers so one grant covers them; a grant gives an organization,
//! team or project a server, a toolset or a group.
//!
//! A global resource is the platform administrator's to grant; an organization's own resource
//! can be granted only inside that organization, by its administrators.

use std::collections::BTreeSet;
use std::future::Future;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{AccessGroupId, EventId, GrantId, McpServerId, OrgId};
use litellm_ports::clock::IdGen;
pub use litellm_ports::config::Grantee;
use litellm_ports::mcp_catalog::{AccessGroupRepo, CatalogRepoError, GrantAdminRepo};
pub use litellm_ports::mcp_catalog::{AccessGroupRow, GrantResource, GrantRow};
use litellm_ports::tenancy::Actor;

use crate::admin::tenancy::audit_entry;
use crate::platform::{acting_user, allowed};

const MAX_NAME_LEN: usize = 128;
const MAX_DESCRIPTION_LEN: usize = 2_000;
const MAX_MEMBERS: usize = 10_000;

/// Why a management request over the access resources failed. The kinds are shared by every
/// resource of this family so the routes map them once.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogAdminError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("the request is not valid")]
    Invalid,
    #[error("the name is taken")]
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
    #[error("an organization's own resource can be granted only inside that organization")]
    OutOfScope,
    #[error("a layer may only narrow what the layer above it allows")]
    WidensUpperLayer,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<CatalogRepoError> for CatalogAdminError {
    fn from(error: CatalogRepoError) -> CatalogAdminError {
        match error {
            CatalogRepoError::NotFound => CatalogAdminError::NotFound,
            CatalogRepoError::NameTaken => CatalogAdminError::NameTaken,
            CatalogRepoError::VersionConflict => CatalogAdminError::VersionConflict,
            CatalogRepoError::UnknownServer => CatalogAdminError::UnknownServer,
            CatalogRepoError::UnknownToolset => CatalogAdminError::UnknownToolset,
            CatalogRepoError::InUse => CatalogAdminError::InUse,
            CatalogRepoError::UnknownGrantee => CatalogAdminError::UnknownGrantee,
            CatalogRepoError::Duplicate => CatalogAdminError::Duplicate,
            CatalogRepoError::Db(detail) => {
                tracing::error!(event = "mcp_catalog_store_failed", %detail);
                CatalogAdminError::Unavailable
            }
        }
    }
}

pub trait AccessGroupFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<AccessGroupRow>, CatalogAdminError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: AccessGroupId,
    ) -> impl Future<Output = Result<AccessGroupRow, CatalogAdminError>> + Send;

    fn create(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
        name: String,
        description: Option<String>,
        servers: BTreeSet<McpServerId>,
    ) -> impl Future<Output = Result<AccessGroupId, CatalogAdminError>> + Send;

    fn replace(
        &self,
        actor: &Actor,
        id: AccessGroupId,
        expected_version: u64,
        description: Option<String>,
        servers: BTreeSet<McpServerId>,
    ) -> impl Future<Output = Result<AccessGroupRow, CatalogAdminError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: AccessGroupId,
    ) -> impl Future<Output = Result<(), CatalogAdminError>> + Send;
}

pub struct AccessGroupService<R, G> {
    repo: R,
    ids: G,
}

impl<R: AccessGroupRepo, G: IdGen> AccessGroupService<R, G> {
    pub fn new(repo: R, ids: G) -> AccessGroupService<R, G> {
        AccessGroupService { repo, ids }
    }

    /// A group the actor may not read is as absent as one that does not exist.
    async fn visible(
        &self,
        actor: &Actor,
        id: AccessGroupId,
    ) -> Result<AccessGroupRow, CatalogAdminError> {
        let row = self
            .repo
            .get(id)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        allowed(
            actor,
            Action::Read(AdminResource::McpAccessGroups),
            row.owner_org,
        )
        .then_some(row)
        .ok_or(CatalogAdminError::NotFound)
    }
}

fn check_group(
    description: &Option<String>,
    servers: &BTreeSet<McpServerId>,
) -> Result<(), CatalogAdminError> {
    let too_long = description
        .as_deref()
        .is_some_and(|text| text.len() > MAX_DESCRIPTION_LEN);
    if too_long || servers.len() > MAX_MEMBERS {
        return Err(CatalogAdminError::Invalid);
    }
    Ok(())
}

impl<R: AccessGroupRepo + 'static, G: IdGen + 'static> AccessGroupFlows
    for AccessGroupService<R, G>
{
    async fn list(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> Result<Vec<AccessGroupRow>, CatalogAdminError> {
        if !allowed(actor, Action::Read(AdminResource::McpAccessGroups), owner) {
            return Err(CatalogAdminError::Forbidden);
        }
        Ok(self.repo.list(owner).await?)
    }

    async fn get(
        &self,
        actor: &Actor,
        id: AccessGroupId,
    ) -> Result<AccessGroupRow, CatalogAdminError> {
        self.visible(actor, id).await
    }

    async fn create(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
        name: String,
        description: Option<String>,
        servers: BTreeSet<McpServerId>,
    ) -> Result<AccessGroupId, CatalogAdminError> {
        if !allowed(actor, Action::Write(AdminResource::McpAccessGroups), owner) {
            return Err(CatalogAdminError::Forbidden);
        }
        if name.trim().is_empty() || name.len() > MAX_NAME_LEN {
            return Err(CatalogAdminError::Invalid);
        }
        check_group(&description, &servers)?;
        let id = AccessGroupId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .create(&audit, id, owner, &name, description.as_deref(), &servers)
            .await?;
        Ok(id)
    }

    async fn replace(
        &self,
        actor: &Actor,
        id: AccessGroupId,
        expected_version: u64,
        description: Option<String>,
        servers: BTreeSet<McpServerId>,
    ) -> Result<AccessGroupRow, CatalogAdminError> {
        let current = self.visible(actor, id).await?;
        if !allowed(
            actor,
            Action::Write(AdminResource::McpAccessGroups),
            current.owner_org,
        ) {
            return Err(CatalogAdminError::Forbidden);
        }
        check_group(&description, &servers)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .replace(
                &audit,
                id,
                expected_version,
                description.as_deref(),
                &servers,
            )
            .await?)
    }

    async fn delete(&self, actor: &Actor, id: AccessGroupId) -> Result<(), CatalogAdminError> {
        let current = self.visible(actor, id).await?;
        if !allowed(
            actor,
            Action::Write(AdminResource::McpAccessGroups),
            current.owner_org,
        ) {
            return Err(CatalogAdminError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete(&audit, id).await?)
    }
}

pub trait GrantFlows: Send + Sync + 'static {
    /// Grants narrowed by the granted resource and/or the grantee's organization; at least one
    /// narrowing is required.
    fn list(
        &self,
        actor: &Actor,
        resource: Option<GrantResource>,
        grantee_org: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<GrantRow>, CatalogAdminError>> + Send;

    fn create(
        &self,
        actor: &Actor,
        resource: GrantResource,
        grantee: Grantee,
    ) -> impl Future<Output = Result<GrantRow, CatalogAdminError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: GrantId,
    ) -> impl Future<Output = Result<(), CatalogAdminError>> + Send;
}

pub struct GrantService<R, G> {
    repo: R,
    ids: G,
}

impl<R: GrantAdminRepo, G: IdGen> GrantService<R, G> {
    pub fn new(repo: R, ids: G) -> GrantService<R, G> {
        GrantService { repo, ids }
    }
}

impl<R: GrantAdminRepo + 'static, G: IdGen + 'static> GrantFlows for GrantService<R, G> {
    async fn list(
        &self,
        actor: &Actor,
        resource: Option<GrantResource>,
        grantee_org: Option<OrgId>,
    ) -> Result<Vec<GrantRow>, CatalogAdminError> {
        if resource.is_none() && grantee_org.is_none() {
            return Err(CatalogAdminError::Invalid);
        }
        let read = Action::Read(AdminResource::McpGrants);
        let by_resource = match resource {
            Some(resource) => {
                let owner = self
                    .repo
                    .resource_owner(resource)
                    .await?
                    .ok_or(CatalogAdminError::NotFound)?;
                allowed(actor, read, owner)
            }
            None => false,
        };
        let by_org = grantee_org.is_some_and(|org| allowed(actor, read, Some(org)));
        if !by_resource && !by_org {
            return Err(CatalogAdminError::Forbidden);
        }
        // An administrator who may read only its own organization's grants of a global resource
        // passes `grantee_org`, which narrows the rows to those.
        Ok(self.repo.list(resource, grantee_org).await?)
    }

    async fn create(
        &self,
        actor: &Actor,
        resource: GrantResource,
        grantee: Grantee,
    ) -> Result<GrantRow, CatalogAdminError> {
        let owner = self
            .repo
            .resource_owner(resource)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        if !allowed(actor, Action::Write(AdminResource::McpGrants), owner) {
            return Err(CatalogAdminError::Forbidden);
        }
        let grantee_org = self
            .repo
            .grantee_org(grantee)
            .await?
            .ok_or(CatalogAdminError::UnknownGrantee)?;
        if owner.is_some_and(|org| org != grantee_org) {
            return Err(CatalogAdminError::OutOfScope);
        }
        let created_by = acting_user(actor).ok_or(CatalogAdminError::Forbidden)?;
        let id = GrantId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .create(&audit, id, resource, grantee, created_by)
            .await?;
        Ok(GrantRow {
            id,
            resource,
            grantee,
            grantee_org,
            resource_owner: owner,
        })
    }

    async fn delete(&self, actor: &Actor, id: GrantId) -> Result<(), CatalogAdminError> {
        let row = self
            .repo
            .get(id)
            .await?
            .ok_or(CatalogAdminError::NotFound)?;
        let write = Action::Write(AdminResource::McpGrants);
        if !allowed(
            actor,
            Action::Read(AdminResource::McpGrants),
            row.resource_owner,
        ) {
            return Err(CatalogAdminError::NotFound);
        }
        if !allowed(actor, write, row.resource_owner) {
            return Err(CatalogAdminError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete(&audit, id).await?)
    }
}
