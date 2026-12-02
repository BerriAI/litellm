//! The memory use cases. A row belongs to an organization and carries a user, a team or both.
//! Its owner sees it, the members of its team see it, team admins see their team's rows and the
//! organization's admins see the organization's. For anyone else a row is `NotFound`, exactly like
//! one that does not exist. The value is sealed under a team data key and opened only here.

use std::collections::BTreeSet;
use std::future::Future;

use jiff::Timestamp;
use litellm_domain::authz::{Role, RoleScope};
use litellm_domain::ids::{EventId, MemoryId, OrgId, TeamId, UserId};
use litellm_domain::platform::limits::{
    MAX_MEMORY_KEY_CHARS, MAX_MEMORY_METADATA_BYTES, MAX_MEMORY_VALUE_BYTES,
};
use litellm_ports::blob::{ChunkSealer, SealFailure};
use litellm_ports::clock::IdGen;
use litellm_ports::platform::{
    MemoryChange, MemoryKeyFilter, MemoryQuery, MemoryReach, MemoryRepo, MemoryRepoError,
    NewMemory, StoredMemory,
};
use litellm_ports::tenancy::{Actor, AuditEntry};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use zeroize::Zeroizing;

use crate::admin::tenancy::audit_entry;
use crate::auth::Principal;
use crate::platform::{holds_role, principal_id};

pub const MEMORY_PAGE_SIZE_DEFAULT: u64 = 50;
pub const MEMORY_PAGE_SIZE_MAX: u64 = 500;
const AAD_TAG: &[u8] = b"litellm.memory.v1";

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MemoryError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("a memory with this key already exists")]
    Conflict,
    #[error("the key is empty, too long or has control characters")]
    InvalidKey,
    #[error("the user or team is not one of the organization's")]
    InvalidScope,
    #[error("the page or page size is out of range")]
    InvalidPage,
    #[error("the value or metadata is larger than allowed")]
    TooLarge,
    #[error("creating a memory needs a value")]
    MissingValue,
    #[error("an update needs a value or metadata")]
    EmptyUpdate,
    #[error("a key rotation is in progress, retry shortly")]
    KekRotating,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<MemoryRepoError> for MemoryError {
    fn from(error: MemoryRepoError) -> MemoryError {
        match error {
            MemoryRepoError::DuplicateKey => MemoryError::Conflict,
            MemoryRepoError::UnknownScope => MemoryError::InvalidScope,
            MemoryRepoError::NotFound => MemoryError::NotFound,
            MemoryRepoError::Db(detail) => {
                tracing::error!(event = "memory_store_failed", %detail);
                MemoryError::Unavailable
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Memory {
    pub id: MemoryId,
    pub key: String,
    pub value: SecretValue,
    pub metadata: Value,
    pub user: Option<UserId>,
    pub team: Option<TeamId>,
    pub created_by: Option<UserId>,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewMemoryRequest {
    pub key: String,
    pub value: String,
    pub metadata: Option<Value>,
    pub user: Option<UserId>,
    pub team: Option<TeamId>,
}

/// What a PUT changes. `metadata: Some(Value::Null)` clears the metadata, `None` keeps it. `user`
/// and `team` only count when the PUT creates the row.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryEdit {
    pub value: Option<String>,
    pub metadata: Option<Value>,
    pub user: Option<UserId>,
    pub team: Option<TeamId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryListQuery {
    pub key: Option<MemoryKeyFilter>,
    pub page: u64,
    pub page_size: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryListing {
    pub memories: Vec<Memory>,
    pub total: u64,
}

/// What the HTTP edge calls, behind one trait so that a route group holds one service type.
pub trait MemoryFlows: Send + Sync + 'static {
    fn create(
        &self,
        caller: &Principal,
        request: NewMemoryRequest,
    ) -> impl Future<Output = Result<Memory, MemoryError>> + Send;

    fn get(
        &self,
        caller: &Principal,
        key: &str,
    ) -> impl Future<Output = Result<Memory, MemoryError>> + Send;

    fn list(
        &self,
        caller: &Principal,
        query: MemoryListQuery,
    ) -> impl Future<Output = Result<MemoryListing, MemoryError>> + Send;

    fn upsert(
        &self,
        caller: &Principal,
        key: &str,
        edit: MemoryEdit,
    ) -> impl Future<Output = Result<Memory, MemoryError>> + Send;

    fn delete(
        &self,
        caller: &Principal,
        key: &str,
    ) -> impl Future<Output = Result<(), MemoryError>> + Send;
}

pub struct MemoryService<R, S, G> {
    repo: R,
    sealer: S,
    ids: G,
}

fn is_admin(caller: &Principal) -> bool {
    holds_role(&caller.subject, Role::PlatformAdmin, RoleScope::Platform)
        || holds_role(&caller.subject, Role::OrgAdmin, RoleScope::Org(caller.org))
}

fn member_teams(caller: &Principal) -> BTreeSet<TeamId> {
    let granted =
        caller
            .subject
            .grants
            .iter()
            .filter_map(|grant| match (grant.role, grant.scope) {
                (Role::TeamAdmin | Role::Member | Role::Viewer, RoleScope::Team(team)) => {
                    Some(team)
                }
                _ => None,
            });
    std::iter::once(caller.team).chain(granted).collect()
}

fn reach(caller: &Principal) -> MemoryReach {
    if is_admin(caller) {
        return MemoryReach::Org;
    }
    MemoryReach::Own {
        user: caller.user,
        teams: member_teams(caller).into_iter().collect(),
    }
}

/// Seeing a row is not authority to change it: a personal row is its user's, a team row is its
/// team admins', and an organization's admins change any row of the organization.
fn can_write(caller: &Principal, row: &StoredMemory) -> bool {
    if is_admin(caller) {
        return true;
    }
    if row.user.is_some() {
        return row.user == caller.user;
    }
    row.team
        .is_some_and(|team| holds_role(&caller.subject, Role::TeamAdmin, RoleScope::Team(team)))
}

fn valid_key(key: &str) -> bool {
    !key.is_empty()
        && key.chars().count() <= MAX_MEMORY_KEY_CHARS
        && !key.chars().any(char::is_control)
}

pub(super) fn within_limits(
    value: Option<&str>,
    metadata: Option<&Value>,
) -> Result<(), MemoryError> {
    let value_ok = value.is_none_or(|value| value.len() <= MAX_MEMORY_VALUE_BYTES);
    let metadata_ok = metadata.is_none_or(|metadata| {
        serde_json::to_vec(metadata).map_or(usize::MAX, |bytes| bytes.len())
            <= MAX_MEMORY_METADATA_BYTES
    });
    if value_ok && metadata_ok {
        Ok(())
    } else {
        Err(MemoryError::TooLarge)
    }
}

pub(super) fn aad(org: OrgId, id: MemoryId) -> Vec<u8> {
    let (org, id) = (org.ulid().to_bytes(), id.ulid().to_bytes());
    [AAD_TAG, org.as_slice(), id.as_slice()].concat()
}

impl<R, S, G> MemoryService<R, S, G>
where
    R: MemoryRepo,
    S: ChunkSealer,
    G: IdGen,
{
    pub fn new(repo: R, sealer: S, ids: G) -> MemoryService<R, S, G> {
        MemoryService { repo, sealer, ids }
    }

    fn audit(&self, caller: &Principal) -> AuditEntry {
        let actor = Actor {
            subject: caller.subject.clone(),
            audit_id: principal_id(caller).unwrap_or_default(),
        };
        audit_entry(&actor, EventId::new(self.ids.ulid()))
    }

    async fn seal(
        &self,
        (org, id): (OrgId, MemoryId),
        team: TeamId,
        value: &str,
    ) -> Result<Vec<u8>, MemoryError> {
        self.sealer
            .seal(team, &aad(org, id), value.as_bytes())
            .await
            .map_err(|error| match error {
                SealFailure::StaleKek => MemoryError::KekRotating,
                SealFailure::Failed => {
                    tracing::error!(event = "memory_seal_failed");
                    MemoryError::Unavailable
                }
            })
    }

    async fn reveal(&self, row: StoredMemory) -> Result<Memory, MemoryError> {
        let plain = self
            .sealer
            .open(row.dek_team, &aad(row.org, row.id), &row.value_ciphertext)
            .await
            .map(Zeroizing::new)
            .map_err(|_| {
                tracing::error!(event = "memory_open_failed", memory = %row.id);
                MemoryError::Unavailable
            })?;
        let value = std::str::from_utf8(&plain).map_err(|_| {
            tracing::error!(event = "memory_value_not_text", memory = %row.id);
            MemoryError::Unavailable
        })?;
        Ok(Memory {
            id: row.id,
            key: row.key,
            value: SecretValue::new(value),
            metadata: row.metadata,
            user: row.user,
            team: row.team,
            created_by: row.created_by,
            created_at: row.created_at,
            updated_at: row.updated_at,
            version: row.version,
        })
    }

    /// The user and team a new row is stamped with: the caller's own unless the caller is an
    /// administrator naming others of its organization, or names a team it belongs to.
    async fn resolve_scope(
        &self,
        caller: &Principal,
        user: Option<UserId>,
        team: Option<TeamId>,
    ) -> Result<(Option<UserId>, Option<TeamId>), MemoryError> {
        if is_admin(caller) {
            let names_scope = user.is_some() || team.is_some();
            if names_scope && !self.repo.scope_in_org(caller.org, user, team).await? {
                return Err(MemoryError::InvalidScope);
            }
            return Ok((user.or(caller.user), Some(team.unwrap_or(caller.team))));
        }
        if user.is_some_and(|user| Some(user) != caller.user) {
            return Err(MemoryError::Forbidden);
        }
        if team.is_some_and(|team| !member_teams(caller).contains(&team)) {
            return Err(MemoryError::Forbidden);
        }
        Ok((caller.user, Some(team.unwrap_or(caller.team))))
    }

    async fn insert(
        &self,
        caller: &Principal,
        key: String,
        value: &str,
        metadata: Option<Value>,
        scope: (Option<UserId>, Option<TeamId>),
    ) -> Result<Memory, MemoryError> {
        if !valid_key(&key) {
            return Err(MemoryError::InvalidKey);
        }
        within_limits(Some(value), metadata.as_ref())?;
        let (user, team) = self.resolve_scope(caller, scope.0, scope.1).await?;
        let id = MemoryId::new(self.ids.ulid());
        let dek_team = team.unwrap_or(caller.team);
        let new = NewMemory {
            id,
            org: caller.org,
            team,
            user,
            key,
            value_ciphertext: self.seal((caller.org, id), dek_team, value).await?,
            dek_team,
            metadata: metadata.unwrap_or(Value::Null),
            created_by: caller.user,
        };
        let row = self.repo.create(&self.audit(caller), &new).await?;
        self.reveal(row).await
    }

    async fn change(
        &self,
        caller: &Principal,
        row: StoredMemory,
        edit: MemoryEdit,
    ) -> Result<Memory, MemoryError> {
        if !can_write(caller, &row) {
            return Err(MemoryError::Forbidden);
        }
        let sealed = match &edit.value {
            Some(value) => Some(self.seal((row.org, row.id), row.dek_team, value).await?),
            None => None,
        };
        let change = MemoryChange {
            value_ciphertext: sealed.as_deref(),
            metadata: edit.metadata.as_ref(),
        };
        let updated = self
            .repo
            .update(&self.audit(caller), caller.org, row.id, &change)
            .await?;
        self.reveal(updated).await
    }

    async fn visible(
        &self,
        caller: &Principal,
        key: &str,
    ) -> Result<Option<StoredMemory>, MemoryError> {
        Ok(self.repo.find(caller.org, key, &reach(caller)).await?)
    }
}

impl<R, S, G> MemoryFlows for MemoryService<R, S, G>
where
    R: MemoryRepo + 'static,
    S: ChunkSealer + 'static,
    G: IdGen + 'static,
{
    async fn create(
        &self,
        caller: &Principal,
        request: NewMemoryRequest,
    ) -> Result<Memory, MemoryError> {
        self.insert(
            caller,
            request.key,
            &request.value,
            request.metadata,
            (request.user, request.team),
        )
        .await
    }

    async fn get(&self, caller: &Principal, key: &str) -> Result<Memory, MemoryError> {
        let row = self
            .visible(caller, key)
            .await?
            .ok_or(MemoryError::NotFound)?;
        self.reveal(row).await
    }

    async fn list(
        &self,
        caller: &Principal,
        query: MemoryListQuery,
    ) -> Result<MemoryListing, MemoryError> {
        let sized = (1..=MEMORY_PAGE_SIZE_MAX).contains(&query.page_size);
        let offset = query
            .page
            .checked_sub(1)
            .and_then(|before| before.checked_mul(query.page_size))
            .filter(|skipped| i64::try_from(*skipped).is_ok());
        let (true, Some(offset)) = (sized, offset) else {
            return Err(MemoryError::InvalidPage);
        };
        let page = self
            .repo
            .list(
                caller.org,
                &MemoryQuery {
                    reach: reach(caller),
                    key: query.key,
                    limit: query.page_size,
                    offset,
                },
            )
            .await?;
        let mut memories = Vec::with_capacity(page.rows.len());
        for row in page.rows {
            memories.push(self.reveal(row).await?);
        }
        Ok(MemoryListing {
            memories,
            total: page.total,
        })
    }

    async fn upsert(
        &self,
        caller: &Principal,
        key: &str,
        edit: MemoryEdit,
    ) -> Result<Memory, MemoryError> {
        if edit.value.is_none() && edit.metadata.is_none() {
            return Err(MemoryError::EmptyUpdate);
        }
        if !valid_key(key) {
            return Err(MemoryError::InvalidKey);
        }
        within_limits(edit.value.as_deref(), edit.metadata.as_ref())?;
        if let Some(row) = self.visible(caller, key).await? {
            return self.change(caller, row, edit).await;
        }
        let value = edit.value.clone().ok_or(MemoryError::MissingValue)?;
        let created = self
            .insert(
                caller,
                key.to_owned(),
                &value,
                edit.metadata.clone(),
                (edit.user, edit.team),
            )
            .await;
        match created {
            Err(MemoryError::Conflict) => {
                let row = self
                    .visible(caller, key)
                    .await?
                    .ok_or(MemoryError::Conflict)?;
                self.change(caller, row, edit).await
            }
            other => other,
        }
    }

    async fn delete(&self, caller: &Principal, key: &str) -> Result<(), MemoryError> {
        let row = self
            .visible(caller, key)
            .await?
            .ok_or(MemoryError::NotFound)?;
        if !can_write(caller, &row) {
            return Err(MemoryError::Forbidden);
        }
        Ok(self
            .repo
            .delete(&self.audit(caller), caller.org, row.id)
            .await?)
    }
}
