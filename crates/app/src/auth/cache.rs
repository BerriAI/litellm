//! The instance cache of authenticated principals and its invalidation (design §8.1; D17).
//!
//! Entries are keyed by the key's sha256 hash, never by the plaintext. A change that affects a
//! principal bumps its organization's revision in the same transaction; the reloader then
//! publishes `InvalidationScope::Orgs`, and every entry of those organizations is dropped
//! (no key-level eviction). `All` (a full reload, a lost LISTEN) and any gap in the
//! invalidation generations drop everything.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::OrgId;
use litellm_domain::keys::KeyHash;
use moka::future::Cache;

use super::Principal;
use crate::config::{Invalidation, InvalidationScope};

#[derive(Clone)]
struct Entry {
    principal: Arc<Principal>,
    /// The earliest of the key's `expires_at` and, while rotating, `grace_until`.
    valid_until: Option<Timestamp>,
}

pub(super) struct PrincipalCache {
    cache: Cache<[u8; 32], Entry>,
    /// Incremented by every eviction before it invalidates; a lookup that raced an eviction
    /// drops the entry it inserted.
    epoch: AtomicU64,
}

impl PrincipalCache {
    pub(super) fn new(ttl: Duration, capacity: u64) -> PrincipalCache {
        PrincipalCache {
            cache: Cache::builder()
                .time_to_live(ttl)
                .max_capacity(capacity)
                .support_invalidation_closures()
                .build(),
            epoch: AtomicU64::new(0),
        }
    }

    /// The cached principal of `hash`, unless its key stopped being usable by `now`.
    pub(super) async fn get(&self, hash: &KeyHash, now: Timestamp) -> Option<Arc<Principal>> {
        let entry = self.cache.get(&hash.0).await?;
        if entry.valid_until.is_some_and(|until| until <= now) {
            self.cache.invalidate(&hash.0).await;
            return None;
        }
        Some(entry.principal)
    }

    /// Read before the database lookup whose result is passed to [`Self::insert`].
    pub(super) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Inserts first, then re-checks: `evict_orgs` and `clear` bump the epoch before they
    /// invalidate, so an eviction that raced the lookup either sees the inserted entry or is
    /// seen here, and a revoke or block never leaves a stale positive entry.
    pub(super) async fn insert(
        &self,
        hash: &KeyHash,
        principal: Arc<Principal>,
        valid_until: Option<Timestamp>,
        epoch: u64,
    ) {
        let entry = Entry {
            principal,
            valid_until,
        };
        self.cache.insert(hash.0, entry).await;
        if self.epoch() != epoch {
            self.cache.invalidate(&hash.0).await;
        }
    }

    /// Applies one published invalidation; `last` is the generation of the previous one. Only
    /// an organization set exactly one generation later is applied per organization.
    pub(super) fn apply(&self, inv: &Invalidation, last: u64) {
        match &inv.scope {
            InvalidationScope::Orgs(orgs) if inv.generation == last.saturating_add(1) => {
                self.evict_orgs(orgs);
            }
            InvalidationScope::Orgs(_) | InvalidationScope::All => self.clear(),
        }
    }

    fn evict_orgs(&self, orgs: &BTreeSet<OrgId>) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        let orgs = orgs.clone();
        if let Err(e) = self
            .cache
            .invalidate_entries_if(move |_, entry| orgs.contains(&entry.principal.org))
        {
            tracing::warn!(error = %e, "principal cache cannot evict by organization; clearing it");
            self.cache.invalidate_all();
        }
    }

    pub(super) fn clear(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.cache.invalidate_all();
    }
}
