//! Destinations of issued virtual keys and the opt-in of organizations (plan Task 71).

use std::future::Future;

use litellm_domain::ids::{CredentialId, KeyStorageTargetId, OrgId};
use litellm_domain::key_storage::{BackendSettings, PathTemplate};
use url::Url;

/// A configured destination. `credential` is a platform-owned `integration_secret` credential.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetRow {
    pub id: KeyStorageTargetId,
    pub name: String,
    pub settings: BackendSettings,
    pub endpoint: Url,
    pub credential: CredentialId,
    pub path_template: PathTemplate,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeyStorageRepoError {
    #[error("not found")]
    NotFound,
    #[error("a target with that name exists")]
    Conflict,
    #[error("stored row is corrupt: {0}")]
    Corrupt(String),
    #[error("database error: {0}")]
    Db(String),
}

pub trait KeyStorageRepo: Send + Sync {
    /// The target `org` opted in to, whether or not it is enabled.
    fn target_of_org(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<Option<TargetRow>, KeyStorageRepoError>> + Send;

    /// Inserts the target or replaces the one with the same id.
    fn upsert_target(
        &self,
        row: &TargetRow,
    ) -> impl Future<Output = Result<(), KeyStorageRepoError>> + Send;

    /// Opts `org` in to `target`, replacing an earlier choice.
    fn enable_org(
        &self,
        org: OrgId,
        target: KeyStorageTargetId,
        by: &str,
    ) -> impl Future<Output = Result<(), KeyStorageRepoError>> + Send;

    /// Opts `org` out; `false` when it was not opted in.
    fn disable_org(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<bool, KeyStorageRepoError>> + Send;
}
