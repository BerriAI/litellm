//! Response cache storage contract (design §8.5; plan Task 14, D41).
//!
//! A store keeps opaque bytes. Encryption of the L2 payload lives in `app::cache`, so a store
//! never sees plaintext it must protect.

use std::future::Future;

use bytes::Bytes;
use litellm_domain::ids::TeamId;

/// Where an entry lives: the team namespace plus the digest of the canonical request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub team: TeamId,
    pub digest: [u8; 32],
}

impl CacheKey {
    /// Lowercase hex of [`CacheKey::digest`].
    pub fn digest_hex(&self) -> String {
        self.digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

/// One stored result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheEntry {
    /// Opaque bytes: plaintext in L1, ciphertext in L2.
    pub payload: Bytes,
    pub stored_at_ms: u64,
    /// Lifetime from the moment of `put`; an entry with `ttl_s == 0` is never stored.
    pub ttl_s: u32,
}

/// Why a store operation failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CacheError {
    /// The backend cannot be reached right now.
    #[error("cache backend unavailable")]
    Unavailable,
    /// The backend rejected the command.
    #[error("cache backend failed: {0}")]
    Backend(String),
    /// Stored bytes do not decode to an entry.
    #[error("cache entry is corrupt")]
    Corrupt,
}

pub trait CacheStore: Send + Sync {
    /// The live entry at `k`; an expired or absent entry is `None`.
    fn get(
        &self,
        k: &CacheKey,
    ) -> impl Future<Output = Result<Option<CacheEntry>, CacheError>> + Send;

    /// Stores `e` at `k`, replacing any previous entry, for `e.ttl_s` seconds.
    fn put(
        &self,
        k: &CacheKey,
        e: CacheEntry,
    ) -> impl Future<Output = Result<(), CacheError>> + Send;

    /// Removes the entry at `k`; absent is not an error.
    fn delete(&self, k: &CacheKey) -> impl Future<Output = Result<(), CacheError>> + Send;
}
