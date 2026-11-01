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

/// The owner and kind a credential write was validated against. `replace_sealed` only touches a
/// row that still has exactly this owner and kind, so a payload validated for one scope or
/// kind can never be stored under another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CredentialOwner {
    pub scope: ConfigScope,
    pub owner_user: Option<UserId>,
    pub kind: CredentialKind,
}

/// Why a credential write failed. `Db` carries the database error text, never payload bytes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CredentialRepoError {
    /// Another credential of the same owner already uses the name.
    #[error("a credential with this name already exists for the owner")]
    DuplicateName,
    /// No row matches the id, version and owner (it changed, never existed, or belongs to
    /// another owner or kind).
    #[error("credential version conflict")]
    VersionConflict,
    /// The record is not sealed under the active KEK of `kek_state` (or `kek_state` is not
    /// initialized); nothing was written (D42). The caller reloads its snapshot and retries.
    #[error("credential is not sealed under the active kek")]
    StaleKek,
    #[error("database error: {0}")]
    Db(String),
}

/// Credential writes. Each write bumps the configuration revision of the credential's scope in
/// the same transaction, so a snapshot reload observes it, and is accepted only when the record
/// is sealed under the active KEK, checked under a `FOR SHARE` lock on `kek_state` held until
/// commit (D42).
pub trait CredentialRepo: Send + Sync {
    /// Inserts `c` and returns its version (1).
    fn insert(
        &self,
        c: &NewCredential,
    ) -> impl Future<Output = Result<u64, CredentialRepoError>> + Send;

    /// Replaces the sealed payload of `id` if it is still at `expected_version` and owned by
    /// `owner` with the same kind; returns the new version.
    fn replace_sealed(
        &self,
        id: CredentialId,
        expected_version: u64,
        owner: &CredentialOwner,
        sealed: &SealedRecord,
    ) -> impl Future<Output = Result<u64, CredentialRepoError>> + Send;
}
