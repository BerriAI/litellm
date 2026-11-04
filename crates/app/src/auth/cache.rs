//! The instance cache of authenticated principals and its invalidation (design §8.1; D17), and
//! the authentication-failure throttle (D35).
//!
//! Entries are keyed by the key's sha256 hash, never by the plaintext. A change that affects a
//! principal bumps its organization's revision in the same transaction; the reloader then
//! publishes `InvalidationScope::Orgs`, and every entry of those organizations is dropped
//! (no key-level eviction). `All` (a full reload, a lost LISTEN) and any gap in the
//! invalidation generations drop everything.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use jiff::Timestamp;
use litellm_domain::ids::OrgId;
use litellm_domain::keys::KeyHash;
use litellm_domain::ratelimit::{self, LimitCheck, RetryAfter, WindowSpec, WindowState};
use litellm_ports::limits::AuthFailureScope;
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

/// Scopes the per-instance counters track at once. A scope past it is refused (fail closed): a
/// flood of forged source addresses cannot grow the map without bound.
pub const LOCAL_SCOPES_CAP: usize = 100_000;

/// Authentication-failure throttling state of this instance (D35): the scopes refused by their
/// failure counter, until when, and the per-instance counters used while the shared (Redis)
/// counter is unavailable. The fallback counts with the same threshold through the domain
/// window rules (`rotate`/`check`, as the Redis script does), so an outage throttles per
/// instance instead of failing open.
pub struct FailureThrottle {
    marks: Cache<AuthFailureScope, Instant>,
    local: Mutex<LocalCounters>,
}

#[derive(Default)]
struct LocalCounters {
    windows: HashMap<AuthFailureScope, WindowState>,
    /// The minute window of the last sweep of counters `rotate` has forgotten.
    swept: u64,
}

impl FailureThrottle {
    pub fn new(window: Duration) -> FailureThrottle {
        FailureThrottle {
            marks: Cache::builder().time_to_live(window).build(),
            local: Mutex::new(LocalCounters::default()),
        }
    }

    /// How long `scope` is still refused, if it is.
    pub(super) async fn refused(&self, scope: &AuthFailureScope) -> Option<RetryAfter> {
        let now = Instant::now();
        let until = self.marks.get(scope).await.filter(|until| *until > now)?;
        let ms = u64::try_from(until.duration_since(now).as_millis()).unwrap_or(u64::MAX);
        Some(RetryAfter::from_millis_ceil(ms))
    }

    pub(super) async fn mark(&self, scope: AuthFailureScope, refused_for: Duration) {
        self.marks.insert(scope, Instant::now() + refused_for).await;
    }

    /// Counts one failure of `scope` against `limit` in this instance's one-minute window; a
    /// refused hit is not counted (the Redis script's semantics).
    pub fn hit_local(&self, scope: AuthFailureScope, limit: u64) -> LimitCheck {
        let now_ms = u64::try_from(Timestamp::now().as_millisecond()).unwrap_or(0);
        let window = now_ms / WindowSpec::MINUTE.length_ms;
        let mut local = self.local.lock().unwrap_or_else(PoisonError::into_inner);
        if local.swept != window {
            local.swept = window;
            local
                .windows
                .retain(|_, state| state.window_index.saturating_add(1) >= window);
        }
        if local.windows.len() >= LOCAL_SCOPES_CAP && !local.windows.contains_key(&scope) {
            let length = WindowSpec::MINUTE.length_ms;
            return LimitCheck::Rejected {
                retry_after_ms: Some(length - now_ms % length),
            };
        }
        let stored = local.windows.get(&scope).copied().unwrap_or(WindowState {
            window_index: window,
            current: 0,
            previous: 0,
        });
        let (state, counts) = ratelimit::rotate(WindowSpec::MINUTE, stored, now_ms);
        let check = ratelimit::check(limit, 1, WindowSpec::MINUTE, counts);
        if matches!(check, LimitCheck::Admit) {
            let counted = WindowState {
                current: state.current.saturating_add(1),
                ..state
            };
            local.windows.insert(scope, counted);
        }
        check
    }
}
