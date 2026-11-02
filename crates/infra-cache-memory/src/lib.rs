#![deny(warnings)]
#![forbid(unsafe_code)]
//! In-process L1 exact-match response cache (design §8.5): a byte-weighted LRU with a per-entry
//! lifetime.

use std::mem::size_of;
use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use litellm_ports::cache::{CacheEntry, CacheError, CacheKey, CacheStore};
use moka::Expiry;
use moka::policy::EvictionPolicy;
use moka::sync::Cache;

#[derive(Clone)]
struct Stored {
    entry: CacheEntry,
    stored_at: Instant,
}

impl Stored {
    fn lifetime(&self) -> Duration {
        Duration::from_secs(u64::from(self.entry.ttl_s.get()))
    }

    /// The entry with the whole seconds of lifetime left, rounded up; `None` once none is left.
    fn remaining(self) -> Option<CacheEntry> {
        let left = self.lifetime().checked_sub(self.stored_at.elapsed())?;
        let ttl_s = NonZeroU32::new(u32::try_from(left.as_millis().div_ceil(1000)).ok()?)?;
        Some(CacheEntry {
            ttl_s,
            ..self.entry
        })
    }
}

struct EntryTtl;

impl Expiry<CacheKey, Stored> for EntryTtl {
    fn expire_after_create(
        &self,
        _key: &CacheKey,
        value: &Stored,
        _created_at: Instant,
    ) -> Option<Duration> {
        Some(value.lifetime())
    }

    fn expire_after_update(
        &self,
        _key: &CacheKey,
        value: &Stored,
        _updated_at: Instant,
        _duration_until_expiry: Option<Duration>,
    ) -> Option<Duration> {
        Some(value.lifetime())
    }
}

/// Bytes an entry occupies: its payload plus the key and entry structs.
fn weight(stored: &Stored) -> u32 {
    let bytes = stored.entry.payload.len() + size_of::<CacheKey>() + size_of::<Stored>();
    u32::try_from(bytes).unwrap_or(u32::MAX)
}

/// [`CacheStore`] in process memory, bounded by the bytes its entries occupy.
pub struct MemoryCache {
    entries: Cache<CacheKey, Stored>,
}

impl MemoryCache {
    pub fn new(capacity_bytes: u64) -> MemoryCache {
        MemoryCache {
            entries: Cache::builder()
                .max_capacity(capacity_bytes)
                .weigher(|_, stored: &Stored| weight(stored))
                .eviction_policy(EvictionPolicy::lru())
                .expire_after(EntryTtl)
                .build(),
        }
    }
}

impl CacheStore for MemoryCache {
    async fn get(&self, k: &CacheKey) -> Result<Option<CacheEntry>, CacheError> {
        Ok(self.entries.get(k).and_then(Stored::remaining))
    }

    async fn put(&self, k: &CacheKey, e: CacheEntry) -> Result<(), CacheError> {
        self.entries.insert(
            *k,
            Stored {
                entry: e,
                stored_at: Instant::now(),
            },
        );
        Ok(())
    }

    async fn delete(&self, k: &CacheKey) -> Result<(), CacheError> {
        self.entries.invalidate(k);
        Ok(())
    }
}
