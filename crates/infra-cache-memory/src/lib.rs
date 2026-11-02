#![deny(warnings)]
#![forbid(unsafe_code)]
//! In-process L1 exact-match response cache (design §8.5): a byte-weighted LRU with a per-entry
//! lifetime.

use std::mem::size_of;
use std::time::{Duration, Instant};

use litellm_ports::cache::{CacheEntry, CacheError, CacheKey, CacheStore};
use moka::Expiry;
use moka::policy::EvictionPolicy;
use moka::sync::Cache;

struct EntryTtl;

impl Expiry<CacheKey, CacheEntry> for EntryTtl {
    fn expire_after_create(
        &self,
        _key: &CacheKey,
        value: &CacheEntry,
        _created_at: Instant,
    ) -> Option<Duration> {
        Some(Duration::from_secs(u64::from(value.ttl_s)))
    }

    fn expire_after_update(
        &self,
        _key: &CacheKey,
        value: &CacheEntry,
        _updated_at: Instant,
        _duration_until_expiry: Option<Duration>,
    ) -> Option<Duration> {
        Some(Duration::from_secs(u64::from(value.ttl_s)))
    }
}

/// Bytes an entry occupies: its payload plus the key and entry structs.
fn weight(entry: &CacheEntry) -> u32 {
    let bytes = entry.payload.len() + size_of::<CacheKey>() + size_of::<CacheEntry>();
    u32::try_from(bytes).unwrap_or(u32::MAX)
}

/// [`CacheStore`] in process memory, bounded by the bytes its entries occupy.
pub struct MemoryCache {
    entries: Cache<CacheKey, CacheEntry>,
}

impl MemoryCache {
    pub fn new(capacity_bytes: u64) -> MemoryCache {
        MemoryCache {
            entries: Cache::builder()
                .max_capacity(capacity_bytes)
                .weigher(|_, entry: &CacheEntry| weight(entry))
                .eviction_policy(EvictionPolicy::lru())
                .expire_after(EntryTtl)
                .build(),
        }
    }

    /// Bytes currently held, after applying pending evictions.
    pub fn weighted_bytes(&self) -> u64 {
        self.entries.run_pending_tasks();
        self.entries.weighted_size()
    }
}

impl CacheStore for MemoryCache {
    async fn get(&self, k: &CacheKey) -> Result<Option<CacheEntry>, CacheError> {
        Ok(self.entries.get(k))
    }

    async fn put(&self, k: &CacheKey, e: CacheEntry) -> Result<(), CacheError> {
        if e.ttl_s > 0 {
            self.entries.insert(*k, e);
        }
        Ok(())
    }

    async fn delete(&self, k: &CacheKey) -> Result<(), CacheError> {
        self.entries.invalidate(k);
        Ok(())
    }
}
