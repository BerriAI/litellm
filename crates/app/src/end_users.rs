//! End-user identification and its instance cache (design §6.1; plan D15, D16, R1, R5).
//!
//! [`EndUserCache::resolve`] turns a request's identities into the real end user before the
//! Redis step and the PG admission: a cached row, else one unlocked lookup, else the separate
//! `resolve_end_user` transaction. Changes arrive as [`EndUserInvalidation`]s from the
//! configuration [`Reloader`](crate::config::Reloader) and are applied by
//! [`EndUserCache::follow`].

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use litellm_domain::admission::end_user::{
    self, DEFAULT_SOURCES, EndUserSource, RequestIdentities, pick_end_user,
};
use litellm_domain::ids::{EndUserRef, OrgId};
use litellm_domain::limits::LimitPolicy;
use litellm_ports::config::{OrgConfig, OrgRow, TeamRow};
use litellm_ports::end_users::{EndUserError, EndUserNotification, EndUserRepo, EndUserRow};
use moka::future::Cache;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

/// What the EndUser cache must drop: one entry, or everything (the change feed was lost).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndUserInvalidation {
    Evict(EndUserNotification),
    Clear,
}

/// The end user a request is attributed to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndUserResolution {
    /// The request carries no identity from the configured sources.
    None,
    /// Shared with the cache entry.
    Known(Arc<EndUserRow>),
}

/// The policy an end user is held to and the `policy_version` of its budget-account limit copies
/// (D15-a): the end user's own policy, else the organization's default end-user policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectivePolicy<'a> {
    pub policy: Option<&'a LimitPolicy>,
    pub version: u64,
}

/// The effective policy of `row`, an end user of `org` (computed at use time, never stored).
pub fn effective_policy<'a>(row: &'a EndUserRow, org: &'a OrgRow) -> EffectivePolicy<'a> {
    EffectivePolicy {
        policy: end_user::effective_policy(
            row.policy.as_ref(),
            org.end_user_default_policy.as_ref(),
        ),
        version: end_user::policy_version(row.version, org.version),
    }
}

/// How long an organization found at its end-user cap is refused new identities without the
/// `resolve_end_user` transaction (E-T20-5). Raising the cap bumps the organization's version,
/// which ends the entry at once; a cap freed by deletions is seen within this bound.
const AT_CAPACITY_TTL: Duration = Duration::from_secs(10);
/// Organizations remembered at their cap.
const AT_CAPACITY_ENTRIES: u64 = 10_000;

/// Instance cache of end users keyed by `(org, external_id)` (D16).
pub struct EndUserCache<R: EndUserRepo> {
    repo: R,
    cache: Cache<(OrgId, EndUserRef), Arc<EndUserRow>>,
    /// Organizations (at the row version that was judged) whose last `resolve_end_user` hit the
    /// cap: further unknown identities are refused without the transaction (E-T20-5).
    at_capacity: Cache<(OrgId, u64), ()>,
    /// Incremented by every eviction before it invalidates; a lookup that raced an eviction
    /// drops the entry it inserted.
    epoch: AtomicU64,
}

impl<R: EndUserRepo> EndUserCache<R> {
    /// `ttl` bounds staleness when a notification is missed (design: 60 s).
    pub fn new(repo: R, ttl: Duration, capacity: u64) -> EndUserCache<R> {
        EndUserCache {
            repo,
            cache: Cache::builder()
                .time_to_live(ttl)
                .max_capacity(capacity)
                .build(),
            at_capacity: Cache::builder()
                .time_to_live(AT_CAPACITY_TTL)
                .max_capacity(AT_CAPACITY_ENTRIES)
                .build(),
            epoch: AtomicU64::new(0),
        }
    }

    /// `resolve_end_user` for an unknown identity, unless the organization was found at its cap
    /// at this row version within `AT_CAPACITY_TTL`.
    async fn create(&self, org: &OrgConfig, ext: &EndUserRef) -> Result<EndUserRow, EndUserError> {
        let full = (org.org.id, org.org.version);
        if self.at_capacity.contains_key(&full) {
            return Err(EndUserError::CapacityExceeded);
        }
        let created = self.repo.resolve_end_user(org.org.id, ext).await;
        if created == Err(EndUserError::CapacityExceeded) {
            self.at_capacity.insert(full, ()).await;
        }
        created
    }

    /// The end user of a request of `team` in `org`. Sources: the key's when it configures any,
    /// else the team's, else the defaults (header, body `user`). An unknown identity is created
    /// by `resolve_end_user` when the organization auto-creates end users, else
    /// `AutoCreateDisabled` (403); at the organization's cap `CapacityExceeded` (403), after
    /// which further unknown identities of that organization are refused for a short while
    /// without the transaction (E-T20-5).
    ///
    /// Precondition (plan Task 21, re-review #4): the caller has already passed every check that
    /// does not involve the end user (blocked/expired entities, model permission), so a
    /// rejected request never creates an end user. The returned row's `blocked` flag and policy
    /// are checked by the caller.
    pub async fn resolve(
        &self,
        org: &OrgConfig,
        team: &TeamRow,
        key_sources: Option<&[EndUserSource]>,
        ids: &RequestIdentities,
    ) -> Result<EndUserResolution, EndUserError> {
        let sources = key_sources
            .filter(|s| !s.is_empty())
            .or_else(|| Some(team.end_user_sources.as_slice()).filter(|s| !s.is_empty()))
            .unwrap_or(&DEFAULT_SOURCES);
        let Some(ext) = pick_end_user(sources, ids) else {
            return Ok(EndUserResolution::None);
        };
        let key = (org.org.id, ext);
        if let Some(row) = self.cache.get(&key).await {
            return Ok(EndUserResolution::Known(row));
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        let row = Arc::new(match self.repo.get(key.0, &key.1).await? {
            Some(row) => row,
            None if org.org.end_user_auto_create => self.create(org, &key.1).await?,
            None => return Err(EndUserError::AutoCreateDisabled),
        });
        // Insert first, then re-check: `evict` and `clear` bump the epoch before they invalidate,
        // so an eviction that raced this lookup either sees the inserted entry or is seen here.
        self.cache.insert(key.clone(), Arc::clone(&row)).await;
        if self.epoch.load(Ordering::Acquire) != epoch {
            self.cache.invalidate(&key).await;
        }
        Ok(EndUserResolution::Known(row))
    }

    /// Drops the entry of a changed end user.
    pub async fn evict(&self, n: &EndUserNotification) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.cache.invalidate(&(n.org, n.external_id.clone())).await;
    }

    /// Drops every entry (the change feed was lost, so any entry may be stale).
    pub fn clear(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.cache.invalidate_all();
    }

    /// Applies invalidations from the reloader until `shutdown` or until the reloader is gone.
    /// A receiver that fell behind missed evictions, so it clears everything.
    pub async fn follow(
        &self,
        mut invalidations: broadcast::Receiver<EndUserInvalidation>,
        shutdown: CancellationToken,
    ) {
        loop {
            let received = tokio::select! {
                biased;
                () = shutdown.cancelled() => return,
                r = invalidations.recv() => r,
            };
            match received {
                Ok(EndUserInvalidation::Evict(n)) => self.evict(&n).await,
                Ok(EndUserInvalidation::Clear) => self.clear(),
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    tracing::warn!(skipped, "end-user invalidations lagged; clearing the cache");
                    self.clear();
                }
                Err(broadcast::error::RecvError::Closed) => {
                    tracing::warn!("end-user invalidation feed closed; clearing the cache");
                    self.clear();
                    return;
                }
            }
        }
    }
}
