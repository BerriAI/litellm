//! The management view of managed vector stores (design §8.11.7 `vector-stores`): the stores of
//! the administrator's visible scope, one store's metadata, and deletion. The view carries the
//! gateway row only (ids, name, state, owner, placement, size, dates): never a file's contents,
//! a provider id or a credential.
//!
//! Deletion is the data plane's own use case ([`VectorStores::delete_as`]) run as the store's
//! owner: the administrator is authorized against the owner's `Target` first, then the owner's
//! identity (and nothing else, no grants) is the viewer, so the administrator never reaches more
//! than the owner would and there is one deletion implementation.

use std::future::Future;
use std::sync::Arc;

use litellm_domain::admin::visible_scope;
use litellm_domain::authz::{Action, AdminResource, Target};
use litellm_domain::ids::{EventId, ModelGroupId, OrgId, ServiceAccountId, TeamId, UserId};
use litellm_domain::managed::ManagedId;
use litellm_domain::managed::ownership::client_visible;
use litellm_domain::responses::Viewer;
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::resources::ResourceRow;
use litellm_ports::tenancy::Actor;
use serde_json::json;

use super::vector_stores::{VectorStores, VectorStoresEndpoint, store_name};
use super::{ManagedResourceService, ResourceEndpoint, store_error};
use crate::admin::failure::AdminFailure;
use crate::admin::scope::permit;
use crate::admin::tenancy::audit_entry;
use crate::error::AppError;

const MAX_PAGE: u32 = 200;

/// What the management API shows of one managed vector store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorStoreAdminView {
    pub id: String,
    pub name: Option<String>,
    pub state: &'static str,
    pub org: OrgId,
    pub team: TeamId,
    pub owner_user: Option<UserId>,
    pub owner_service_account: Option<ServiceAccountId>,
    pub placement: Vec<ModelGroupId>,
    pub bytes: Option<u64>,
    pub created_at: jiff::Timestamp,
    pub expires_at: Option<jiff::Timestamp>,
    pub version: u64,
}

/// A page of stores; `next` is the id to pass as the cursor of the following page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorStoreAdminPage {
    pub items: Vec<VectorStoreAdminView>,
    pub next: Option<String>,
}

pub trait VectorStoreAdminFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        after: Option<&str>,
        limit: u32,
    ) -> impl Future<Output = Result<VectorStoreAdminPage, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl Future<Output = Result<VectorStoreAdminView, AdminFailure>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl Future<Output = Result<(), AdminFailure>> + Send;
}

pub struct VectorStoreAdmin {
    resources: Arc<ManagedResourceService>,
    stores: Arc<VectorStores>,
    audit: Arc<dyn AuditSink>,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
}

impl VectorStoreAdmin {
    pub fn new(
        resources: Arc<ManagedResourceService>,
        stores: Arc<VectorStores>,
        audit: Arc<dyn AuditSink>,
        clock: Arc<dyn Clock>,
        ids: Arc<dyn IdGen>,
    ) -> VectorStoreAdmin {
        VectorStoreAdmin {
            resources,
            stores,
            audit,
            clock,
            ids,
        }
    }

    /// The store `raw` names, as a row: a missing id, another kind and a store that is being
    /// deleted are all `None`.
    async fn store_row(&self, raw: &str) -> Result<Option<ResourceRow>, AdminFailure> {
        let Ok(id) = ManagedId::parse(raw) else {
            return Ok(None);
        };
        let row = self
            .resources
            .repo
            .get(&id)
            .await
            .map_err(|error| failure(store_error(error)))?;
        Ok(row.filter(|row| row.kind == VectorStoresEndpoint::KIND && client_visible(row.state)))
    }

    fn live(&self, row: &ResourceRow) -> bool {
        !row.expires_at.is_some_and(|at| at <= self.clock.now())
    }

    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<&str>,
        limit: u32,
    ) -> Result<VectorStoreAdminPage, AdminFailure> {
        let limit = limit.clamp(1, MAX_PAGE);
        let after =
            after
                .map(ManagedId::parse)
                .transpose()
                .map_err(|_| AdminFailure::InvalidRequest {
                    reason: "`cursor` is not valid".to_owned(),
                })?;
        let scope = visible_scope(&actor.subject, AdminResource::VectorStores);
        let mut rows = self
            .resources
            .repo
            .list_in_scope(
                &scope,
                VectorStoresEndpoint::KIND,
                after.as_ref(),
                limit.saturating_add(1),
            )
            .await
            .map_err(|error| failure(store_error(error)))?;
        let more = rows.len() > usize::try_from(limit).unwrap_or(usize::MAX);
        rows.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        let next = more
            .then(|| rows.last().map(|row| row.id.to_string()))
            .flatten();
        let items = rows
            .iter()
            .filter(|row| self.live(row))
            .filter(|row| {
                permit(
                    actor,
                    &Action::Read(AdminResource::VectorStores),
                    &target_of(row),
                )
                .is_ok()
            })
            .map(view_of)
            .collect();
        Ok(VectorStoreAdminPage { items, next })
    }

    pub async fn get(&self, actor: &Actor, id: &str) -> Result<VectorStoreAdminView, AdminFailure> {
        let row = self
            .store_row(id)
            .await?
            .filter(|row| self.live(row))
            .ok_or(AdminFailure::NotFound)?;
        permit(
            actor,
            &Action::Read(AdminResource::VectorStores),
            &target_of(&row),
        )
        .map_err(|_| AdminFailure::NotFound)?;
        Ok(view_of(&row))
    }

    /// Deletes the store after `vector_stores:write` at its owner's scope. A store the actor
    /// cannot write, or that does not exist, is one refusal.
    pub async fn delete(&self, actor: &Actor, id: &str) -> Result<(), AdminFailure> {
        let row = self.store_row(id).await?.ok_or(AdminFailure::Forbidden)?;
        permit(
            actor,
            &Action::Write(AdminResource::VectorStores),
            &target_of(&row),
        )?;
        let owner = Viewer {
            org: row.owner.org,
            team: row.owner.team,
            user: row.owner.user,
            service_account: row.owner.service_account,
            grants: Vec::new(),
        };
        self.stores
            .delete_as(&owner, row.id.as_str())
            .await
            .map_err(failure)?;
        let who = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.audit
            .record(AuditEntry {
                id: who.id,
                actor_kind: who.actor_kind,
                actor_id: who.actor_id,
                action: "vector_store.deleted",
                target_kind: "vector_store",
                target_id: row.id.to_string(),
                org: Some(row.owner.org),
                details: json!({
                    "team_id": row.owner.team,
                    "owner_user_id": row.owner.user,
                    "owner_service_account_id": row.owner.service_account,
                }),
            })
            .await
            .map_err(|error| {
                tracing::error!(%error, "a vector store deletion audit row was not written");
                AdminFailure::Persistence
            })
    }
}

impl VectorStoreAdminFlows for VectorStoreAdmin {
    async fn list(
        &self,
        actor: &Actor,
        after: Option<&str>,
        limit: u32,
    ) -> Result<VectorStoreAdminPage, AdminFailure> {
        VectorStoreAdmin::list(self, actor, after, limit).await
    }

    async fn get(&self, actor: &Actor, id: &str) -> Result<VectorStoreAdminView, AdminFailure> {
        VectorStoreAdmin::get(self, actor, id).await
    }

    async fn delete(&self, actor: &Actor, id: &str) -> Result<(), AdminFailure> {
        VectorStoreAdmin::delete(self, actor, id).await
    }
}

/// Where the store lives, from its row: the target every permission check is made at.
fn target_of(row: &ResourceRow) -> Target {
    Target {
        org: Some(row.owner.org),
        team: Some(row.owner.team),
        owner_user: row.owner.user,
        ..Target::default()
    }
}

fn view_of(row: &ResourceRow) -> VectorStoreAdminView {
    VectorStoreAdminView {
        id: row.id.to_string(),
        name: store_name(row),
        state: match row.state {
            litellm_domain::state::managed_resource::ResourceState::Active => "active",
            _ => "creating",
        },
        org: row.owner.org,
        team: row.owner.team,
        owner_user: row.owner.user,
        owner_service_account: row.owner.service_account,
        placement: row.placement.clone(),
        bytes: row.bytes,
        created_at: row.created_at,
        expires_at: row.expires_at,
        version: row.version,
    }
}

/// A data-plane failure as the management API states it.
fn failure(error: AppError) -> AdminFailure {
    match error {
        AppError::NotFound => AdminFailure::NotFound,
        AppError::ResourceNotReady => AdminFailure::StateConflict {
            reason: "the vector store is not ready",
        },
        other => {
            tracing::error!(%other, "a vector store administration call failed");
            AdminFailure::Persistence
        }
    }
}
