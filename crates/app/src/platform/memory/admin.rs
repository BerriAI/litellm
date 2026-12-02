//! The administrator's view of memories (design §8.23.5, resource `memories` of §8.23.26): list,
//! read, edit and delete by organization, user and team. Authority is the management permission
//! `memories:read` / `memories:write` on the row's organization, so platform administrators reach
//! every row and organization administrators their own organization's; members and team
//! administrators reach their rows through the data plane (`/v1/memory`). A row the actor may not
//! read is `NotFound`, exactly like one that does not exist. The value is opened only for an actor
//! that may also write it: a read-only role sees the metadata of a row, never its text.

use std::future::Future;

use jiff::Timestamp;
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, MemoryId, OrgId, TeamId, UserId};
use litellm_ports::blob::{ChunkSealer, SealFailure};
use litellm_ports::clock::IdGen;
use litellm_ports::platform::{
    MemoryAdminFilter, MemoryAdminRepo, MemoryChange, MemoryRepoError, StoredMemory,
};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use zeroize::Zeroizing;

use super::service::{aad, within_limits};
use crate::admin::tenancy::audit_entry;
use crate::platform::{admin_reach, allowed};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MemoryAdminError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("the memory changed since it was read")]
    VersionConflict,
    #[error("an update needs a value or metadata")]
    EmptyUpdate,
    #[error("the value or metadata is larger than allowed")]
    TooLarge,
    #[error("a key rotation is in progress, retry shortly")]
    KekRotating,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<MemoryRepoError> for MemoryAdminError {
    fn from(error: MemoryRepoError) -> MemoryAdminError {
        match error {
            MemoryRepoError::NotFound => MemoryAdminError::NotFound,
            MemoryRepoError::Db(detail) => {
                tracing::error!(event = "memory_store_failed", %detail);
                MemoryAdminError::Unavailable
            }
            MemoryRepoError::DuplicateKey | MemoryRepoError::UnknownScope => {
                MemoryAdminError::Unavailable
            }
        }
    }
}

/// A memory as the administrator sees it. `value` is `None` in a listing and for a read-only role.
#[derive(Debug, Clone, PartialEq)]
pub struct AdminMemory {
    pub id: MemoryId,
    pub org: OrgId,
    pub key: String,
    pub value: Option<SecretValue>,
    pub metadata: Value,
    pub user: Option<UserId>,
    pub team: Option<TeamId>,
    pub created_by: Option<UserId>,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AdminMemoryEdit {
    pub value: Option<String>,
    /// `Some(Value::Null)` clears the metadata, `None` keeps it.
    pub metadata: Option<Value>,
}

pub trait MemoryAdminFlows: Send + Sync + 'static {
    /// The visible rows after `after`, at most `limit`, without their values.
    fn list(
        &self,
        actor: &Actor,
        filter: MemoryAdminFilter,
        after: Option<MemoryId>,
        limit: u64,
    ) -> impl Future<Output = Result<Vec<AdminMemory>, MemoryAdminError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: MemoryId,
    ) -> impl Future<Output = Result<AdminMemory, MemoryAdminError>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: MemoryId,
        version: u64,
        edit: AdminMemoryEdit,
    ) -> impl Future<Output = Result<AdminMemory, MemoryAdminError>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: MemoryId,
    ) -> impl Future<Output = Result<(), MemoryAdminError>> + Send;
}

pub struct MemoryAdmin<R, S, G> {
    repo: R,
    sealer: S,
    ids: G,
}

impl<R, S, G> MemoryAdmin<R, S, G> {
    pub fn new(repo: R, sealer: S, ids: G) -> MemoryAdmin<R, S, G> {
        MemoryAdmin { repo, sealer, ids }
    }
}

fn view(row: StoredMemory, value: Option<SecretValue>) -> AdminMemory {
    AdminMemory {
        id: row.id,
        org: row.org,
        key: row.key,
        value,
        metadata: row.metadata,
        user: row.user,
        team: row.team,
        created_by: row.created_by,
        created_at: row.created_at,
        updated_at: row.updated_at,
        version: row.version,
    }
}

fn can_read(actor: &Actor, org: OrgId) -> bool {
    allowed(actor, Action::Read(AdminResource::Memories), Some(org))
}

fn can_write(actor: &Actor, org: OrgId) -> bool {
    allowed(actor, Action::Write(AdminResource::Memories), Some(org))
}

impl<R, S, G> MemoryAdmin<R, S, G>
where
    R: MemoryAdminRepo,
    S: ChunkSealer,
    G: IdGen,
{
    /// The row when the actor may read it; otherwise it does not exist for the actor.
    async fn readable(
        &self,
        actor: &Actor,
        id: MemoryId,
    ) -> Result<StoredMemory, MemoryAdminError> {
        let row = self
            .repo
            .get_by_id(id)
            .await?
            .ok_or(MemoryAdminError::NotFound)?;
        if can_read(actor, row.org) {
            Ok(row)
        } else {
            Err(MemoryAdminError::NotFound)
        }
    }

    async fn reveal(&self, row: &StoredMemory) -> Result<SecretValue, MemoryAdminError> {
        let plain = self
            .sealer
            .open(row.dek_team, &aad(row.org, row.id), &row.value_ciphertext)
            .await
            .map(Zeroizing::new)
            .map_err(|_| {
                tracing::error!(event = "memory_open_failed", memory = %row.id);
                MemoryAdminError::Unavailable
            })?;
        let text = std::str::from_utf8(&plain).map_err(|_| {
            tracing::error!(event = "memory_value_not_text", memory = %row.id);
            MemoryAdminError::Unavailable
        })?;
        Ok(SecretValue::new(text))
    }

    async fn shown(
        &self,
        actor: &Actor,
        row: StoredMemory,
    ) -> Result<AdminMemory, MemoryAdminError> {
        let value = if can_write(actor, row.org) {
            Some(self.reveal(&row).await?)
        } else {
            None
        };
        Ok(view(row, value))
    }
}

impl<R, S, G> MemoryAdminFlows for MemoryAdmin<R, S, G>
where
    R: MemoryAdminRepo + 'static,
    S: ChunkSealer + 'static,
    G: IdGen + 'static,
{
    async fn list(
        &self,
        actor: &Actor,
        filter: MemoryAdminFilter,
        after: Option<MemoryId>,
        limit: u64,
    ) -> Result<Vec<AdminMemory>, MemoryAdminError> {
        let reach =
            admin_reach(actor, AdminResource::Memories).ok_or(MemoryAdminError::Forbidden)?;
        let rows = self.repo.list_in(&reach, &filter, after, limit).await?;
        Ok(rows.into_iter().map(|row| view(row, None)).collect())
    }

    async fn get(&self, actor: &Actor, id: MemoryId) -> Result<AdminMemory, MemoryAdminError> {
        let row = self.readable(actor, id).await?;
        self.shown(actor, row).await
    }

    async fn update(
        &self,
        actor: &Actor,
        id: MemoryId,
        version: u64,
        edit: AdminMemoryEdit,
    ) -> Result<AdminMemory, MemoryAdminError> {
        let row = self.readable(actor, id).await?;
        if !can_write(actor, row.org) {
            return Err(MemoryAdminError::Forbidden);
        }
        if edit.value.is_none() && edit.metadata.is_none() {
            return Err(MemoryAdminError::EmptyUpdate);
        }
        within_limits(edit.value.as_deref(), edit.metadata.as_ref())
            .map_err(|_| MemoryAdminError::TooLarge)?;
        let sealed = match &edit.value {
            Some(value) => Some(
                self.sealer
                    .seal(row.dek_team, &aad(row.org, row.id), value.as_bytes())
                    .await
                    .map_err(|failure| match failure {
                        SealFailure::StaleKek => MemoryAdminError::KekRotating,
                        SealFailure::Failed => {
                            tracing::error!(event = "memory_seal_failed");
                            MemoryAdminError::Unavailable
                        }
                    })?,
            ),
            None => None,
        };
        let change = MemoryChange {
            value_ciphertext: sealed.as_deref(),
            metadata: edit.metadata.as_ref(),
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let updated = self
            .repo
            .update_at_version(&audit, id, version, &change)
            .await?
            .ok_or(MemoryAdminError::VersionConflict)?;
        self.shown(actor, updated).await
    }

    async fn delete(&self, actor: &Actor, id: MemoryId) -> Result<(), MemoryAdminError> {
        let row = self.readable(actor, id).await?;
        if !can_write(actor, row.org) {
            return Err(MemoryAdminError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.delete_row(&audit, row.org, id).await?)
    }
}
