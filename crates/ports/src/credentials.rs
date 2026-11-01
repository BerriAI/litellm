//! Credential persistence contract (design §8.13).

use std::future::Future;

use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{CredentialId, UserId};

use crate::config::ConfigScope;
use crate::secrets::SealedRecord;

/// A credential to store, already sealed: the repository never sees plaintext.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewCredential {
    pub id: CredentialId,
    /// The owning scope; `Org(id)` is the `owner_org` column, `Global` is NULL.
    pub scope: ConfigScope,
    pub owner_user: Option<UserId>,
    pub name: String,
    pub kind: CredentialKind,
    pub allowed_provider: Option<String>,
    pub allowed_origins: Vec<String>,
    pub sealed: SealedRecord,
}

/// Why a credential write failed. `Db` carries the database error text, never payload bytes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CredentialRepoError {
    /// Another credential of the same owner already uses the name.
    #[error("a credential with this name already exists for the owner")]
    DuplicateName,
    /// No credential has the id at the expected version (it changed or does not exist).
    #[error("credential version conflict")]
    VersionConflict,
    #[error("database error: {0}")]
    Db(String),
}

/// Credential writes. Each write bumps the configuration revision of the credential's scope in
/// the same transaction, so a snapshot reload observes it.
pub trait CredentialRepo: Send + Sync {
    /// Inserts `c` and returns its version (1).
    fn insert(
        &self,
        c: &NewCredential,
    ) -> impl Future<Output = Result<u64, CredentialRepoError>> + Send;

    /// Replaces the sealed payload of `id` if it is still at `expected_version`; returns the
    /// new version.
    fn replace_sealed(
        &self,
        id: CredentialId,
        expected_version: u64,
        sealed: &SealedRecord,
    ) -> impl Future<Output = Result<u64, CredentialRepoError>> + Send;
}
