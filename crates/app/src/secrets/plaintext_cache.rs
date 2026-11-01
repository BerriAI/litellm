//! Decrypted credential plaintext, cached per `(credential, version)` (§8.13).

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::CredentialId;
use moka::future::Cache;
use zeroize::Zeroizing;

/// Plaintext of opened credentials. The key carries `credential.version`, so an updated
/// credential is never served from an older entry; `evict_credential` drops every version of
/// a credential when its change notification arrives. Values are zeroized when the last
/// holder drops them.
pub struct PlaintextCache {
    cache: Cache<(CredentialId, u64), Arc<Zeroizing<Vec<u8>>>>,
}

impl PlaintextCache {
    pub fn new(ttl: Duration, capacity: u64) -> Self {
        Self {
            cache: Cache::builder()
                .time_to_live(ttl)
                .max_capacity(capacity)
                .build(),
        }
    }

    pub async fn get(&self, id: CredentialId, version: u64) -> Option<Arc<Zeroizing<Vec<u8>>>> {
        self.cache.get(&(id, version)).await
    }

    pub async fn insert(&self, id: CredentialId, version: u64, plaintext: Arc<Zeroizing<Vec<u8>>>) {
        self.cache.insert((id, version), plaintext).await;
    }

    /// Invalidates every cached version of `id`.
    pub async fn evict_credential(&self, id: CredentialId) {
        let keys: Vec<Arc<(CredentialId, u64)>> = self
            .cache
            .iter()
            .filter_map(|(key, _)| (key.0 == id).then_some(key))
            .collect();
        for key in keys {
            self.cache.invalidate(&*key).await;
        }
    }
}
