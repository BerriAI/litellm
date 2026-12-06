//! Management of the grants of MCP resources (design §8.10.7, plan P7 Task 31): a grant gives an
//! organization, team or project a server, a toolset or an access group (the groups themselves are
//! managed with the tenancy objects).
//!
//! A global resource is the platform administrator's to grant; an organization's own resource
//! can be granted only inside that organization, by its administrators.

use std::future::Future;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, GrantId, OrgId};
use litellm_ports::clock::IdGen;
pub use litellm_ports::config::Grantee;
use litellm_ports::mcp_catalog::{CatalogRepoError, GrantAdminRepo};
pub use litellm_ports::mcp_catalog::{GrantResource, GrantRow};
use litellm_ports::tenancy::Actor;

use super::servers::admin_list_reach;
use crate::admin::tenancy::audit_entry;
use crate::platform::{acting_user, allowed};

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

pub trait GrantFlows: Send + Sync + 'static {
    /// The grants of the caller's visible scope, narrowed by the granted resource and/or the
    /// grantee's organization when they are named.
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
        // The visible scope of grants (`admin_reach`) bounds the rows in the query; the resource
        // and the grantee organization only narrow inside it. An organization reader of a global
        // resource sees its own organization's grants of it.
        let reach = admin_list_reach(actor, AdminResource::McpGrants, grantee_org)
            .ok_or(CatalogAdminError::Forbidden)?;
        if let Some(resource) = resource {
            let owner = self
                .repo
                .resource_owner(resource)
                .await?
                .ok_or(CatalogAdminError::NotFound)?;
            // Another organization's resource is as absent as a missing one.
            let read = Action::Read(AdminResource::McpGrants);
            if owner.is_some_and(|org| !allowed(actor, read, Some(org))) {
                return Err(CatalogAdminError::NotFound);
            }
        }
        Ok(self.repo.list(&reach, resource, grantee_org).await?)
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
