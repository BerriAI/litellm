//! Contracts of router profile management (design §8.24.1, §8.11.4).

use std::future::Future;

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{OrgId, RouterProfileId};
use litellm_domain::smart_routing::profile::{RouterKind, RouterProfileConfig};

use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RouterProfileStoreError {
    #[error("router profile storage failed: {0}")]
    Db(String),
    #[error("stored router profile data is unreadable: {0}")]
    Corrupt(String),
    /// The owner already has a profile of this name.
    #[error("the owner already has a profile of this name")]
    Duplicate,
    #[error("the profile changed since it was read")]
    Conflict,
    /// No profile of that id in the owner scope: missing and another owner's are one answer.
    #[error("no such profile")]
    NotFound,
    /// Live model groups still point at the profile.
    #[error("{0} model groups use the profile")]
    InUse(u64),
}

/// The fields a profile is written with. `kind` is the kind of `config` and never changes.
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileDraft {
    /// `None`: a gateway-wide profile.
    pub org: Option<OrgId>,
    pub name: String,
    pub config: RouterProfileConfig,
    pub default_target: Option<String>,
    pub tags: Vec<String>,
}

impl ProfileDraft {
    pub fn kind(&self) -> RouterKind {
        self.config.kind()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProfileRow {
    pub id: RouterProfileId,
    pub version: u64,
    pub draft: ProfileDraft,
}

/// Which profiles a read may return: every one, or only those of these organizations (a
/// gateway-wide profile is then out of reach).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileVisibility {
    All,
    Orgs(Vec<OrgId>),
}

/// Management reads and writes of the profiles. Every write records its `audit_log` row and bumps
/// the owner scope's configuration revision in the same transaction.
pub trait RouterProfileAdminRepo: Send + Sync {
    /// The live profile `id`; `NotFound` for a missing or deleted one.
    fn get(
        &self,
        id: RouterProfileId,
    ) -> impl Future<Output = Result<ProfileRow, RouterProfileStoreError>> + Send;

    /// The live profiles `visible` allows, ordered by id after `after`; the visibility is part of
    /// the query.
    fn list(
        &self,
        visible: &ProfileVisibility,
        after: Option<RouterProfileId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<ProfileRow>, RouterProfileStoreError>> + Send;

    /// The model groups a profile of `owner` may point at, by name: the owner's own groups and,
    /// for an organization, the gateway-wide groups granted to the whole organization. A
    /// gateway-wide profile sees the gateway-wide groups only.
    fn usable_groups(
        &self,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<(String, ModelGroupKind)>, RouterProfileStoreError>> + Send;

    fn create(
        &self,
        audit: &AuditEntry,
        id: RouterProfileId,
        draft: &ProfileDraft,
    ) -> impl Future<Output = Result<ProfileRow, RouterProfileStoreError>> + Send;

    /// Replaces the profile while it is at `expected_version`; the owner and the kind never
    /// change.
    fn update(
        &self,
        audit: &AuditEntry,
        id: RouterProfileId,
        expected_version: u64,
        draft: &ProfileDraft,
    ) -> impl Future<Output = Result<ProfileRow, RouterProfileStoreError>> + Send;

    /// Soft-deletes the profile of the owner scope `scope` while it is at `expected_version` and
    /// no live model group uses it.
    fn delete(
        &self,
        audit: &AuditEntry,
        id: RouterProfileId,
        scope: Option<OrgId>,
        expected_version: u64,
    ) -> impl Future<Output = Result<(), RouterProfileStoreError>> + Send;
}
