//! The authorized exact response cache (design §8.5, ADR-015): entries are shared per team and
//! canonical request, but every hit is re-authorized for the asking principal against the
//! current configuration before any content leaves the cache. L1 holds plaintext entries in
//! process memory, L2 holds ciphertext sealed under the team data key.

pub mod key;
pub mod retention;
pub mod semantic;

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use litellm_domain::cache::{RetentionLimits, cache_ttl};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OperationId};
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::billing::{BillingError, SettleItem, SettleOutcome};
use litellm_ports::cache::{CacheEntry, CacheError, CacheKey, CacheStore, RetentionSource};
use litellm_ports::clock::Clock;
use litellm_ports::provider::Protocol;
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use serde::{Deserialize, Serialize};

use crate::auth::Principal;
use crate::billing::{Pricing, settle_item_cache_hit};
use crate::config::SnapshotHandle;
use crate::router::{Origin, OriginPins, group_cache_ttl, origin_provider};
use crate::secrets::TeamSealer;
use key::cache_key;

/// Where a cached result came from: the group asked for, the group that served it, the
/// deployment that produced it, and every group the path from the first to the last needed
/// authorization for (the requested group, each fallback tried and the serving group).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheProvenance {
    pub requested_group: ModelGroupId,
    pub served_group: ModelGroupId,
    pub deployment: DeploymentId,
    pub authorized_groups: Vec<ModelGroupId>,
    /// The router group that routed the request to `requested_group`; `None` for a request
    /// that named its group.
    #[serde(default)]
    pub router_group: Option<ModelGroupId>,
}

/// A reusable inference result before output plugins: the body, the usage of the call that
/// produced it (for rate-limit token settlement) and its provenance. `complete` is true
/// only for a finished result (a stream aggregated to its end); the cache refuses to store any
/// other. `Debug` omits the body.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedResponse {
    pub provenance: CacheProvenance,
    pub usage: Usage,
    pub body: serde_json::Value,
    pub complete: bool,
}

impl fmt::Debug for CachedResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachedResponse")
            .field("provenance", &self.provenance)
            .field("usage", &self.usage)
            .field("complete", &self.complete)
            .field("body", &"<redacted>")
            .finish()
    }
}

impl CachedResponse {
    /// The settlement of a hit on a reserved operation: zero cost, `cache_hit`, with the groups
    /// and deployment the result was produced by (§8.5). The metered usage is zero; the tokens
    /// of [`CachedResponse::usage`] go to the rate limiter, not to the ledger.
    pub fn settle_item(
        &self,
        op: OperationId,
        provider: &str,
        pricing: &Pricing<'_>,
    ) -> Result<SettleItem, BillingError> {
        settle_item_cache_hit(
            op,
            UsageDetail::Llm {
                requested_group: self.provenance.requested_group,
                served_group: self.provenance.served_group,
                deployment: self.provenance.deployment,
                provider: provider.to_owned(),
                captured_model: None,
                usage: Usage::default(),
                cache_hit: true,
            },
            pricing,
        )
    }
}

/// The result-affecting request controls (`litellm.*` and header-only controls) that select
/// what answer a request gets. Each is part of the cache key. Delivery-only controls (`cache`,
/// `trace`, `metadata`, `spend_metadata`, `logging`, `end_user`, `session_id`, `timeout`,
/// `stream_timeout`, `keepalive_seconds`, `priority`, `num_retries`) and `credentials` have no
/// field here and never reach the digest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyedControls {
    pub drop_params: Option<bool>,
    pub drop: Vec<String>,
    pub upstream_headers: BTreeMap<String, String>,
    pub response: BTreeMap<String, serde_json::Value>,
    pub search_tool: Option<String>,
    /// Route to exactly this deployment; also re-checked against the origin on every hit.
    pub deployment_id: Option<DeploymentId>,
    /// Route within this region; also re-checked against the origin on every hit.
    pub region: Option<String>,
    /// Route to a deployment carrying one of these tags; also re-checked on every hit.
    pub tags: Vec<String>,
    /// Request fallback lists by control name (`fallbacks`, `context_window_fallbacks`, ...).
    pub fallbacks: BTreeMap<String, Vec<ModelGroupId>>,
    /// Header-only `semantic_filter*` controls by header name.
    pub semantic_filter: BTreeMap<String, String>,
    pub min_quality_tier: Option<String>,
    /// The smart router group the client asked for, when step 0 routed the request: the entry is
    /// keyed by the target group, so entries of different router groups never mix.
    pub router_group: Option<ModelGroupId>,
}

/// What makes a request ineligible for the cache in both directions: it carries its own upstream
/// credentials (BYOK), asks for a mock response, or injects a fault. The cache enforces it on
/// lookup and on store.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bypass {
    pub credentials: bool,
    pub mock: bool,
    pub fault_injection: bool,
}

impl Bypass {
    fn any(self) -> bool {
        self.credentials || self.mock || self.fault_injection
    }
}

/// The cache-relevant view of one request. `normalized` is the client body: `stream`,
/// `stream_options`, `user` and `litellm` are removed from the digest, and the result-affecting
/// parts of `litellm` and the headers are carried by `controls`. `plugin_influence` holds, by
/// plugin id, the value of whatever request attribute (`user`, metadata) a plugin used to shape
/// the result; a plugin that does so without declaring it disables caching for the request.
#[derive(Debug, Clone, Copy)]
pub struct CacheRequest<'a> {
    pub protocol: Protocol,
    pub group: ModelGroupId,
    pub captured: Option<&'a str>,
    pub routing_version: u64,
    pub plugin_policy_version: u64,
    pub normalized: &'a serde_json::Value,
    pub controls: &'a KeyedControls,
    pub plugin_influence: &'a BTreeMap<String, String>,
    pub bypass: Bypass,
}

/// Request-level cache controls (A.3.13.2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheControls {
    /// Do not read the cache.
    pub no_cache: bool,
    /// Do not write the cache.
    pub no_store: bool,
    /// Lifetime of the written entry; never longer than the group's.
    pub ttl: Option<NonZeroU32>,
    /// Accept only an entry written at most this many seconds ago. A request age limit of 0
    /// seconds accepts nothing and has no representation here: the caller sets `no_cache`.
    pub max_age: Option<NonZeroU32>,
}

/// Why a lookup did not produce a hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissReason {
    /// The request carries its own credentials, asks for a mock or injects a fault.
    Bypass,
    /// The request asked not to read the cache.
    NoCache,
    /// The group does not cache, or the principal may not use it.
    NotEnabled,
    NotFound,
    /// The entry is older than the request accepts.
    TooOld,
    /// The entry has no usable provenance, or it is not the one of the requested group.
    NoProvenance,
    /// The principal or the current configuration no longer authorizes the entry's origin.
    Unauthorized,
    /// The L2 value cannot be opened with the team key.
    Undecryptable,
    /// The stored bytes do not decode to a cached response.
    Corrupt,
    StoreUnavailable,
}

/// The outcome of a lookup.
#[derive(Debug)]
pub enum CacheDecision {
    Hit {
        entry: Box<CachedResponse>,
        served_group: ModelGroupId,
        deployment: DeploymentId,
        provider: String,
    },
    Miss(MissReason),
}

/// The response cache over an L1 and an L2 store.
pub struct ResponseCache<L1: CacheStore, L2: CacheStore, E: Envelope, R: TeamDekRepo> {
    l1: Arc<L1>,
    l2: Arc<L2>,
    sealer: Arc<TeamSealer<E, R>>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
    retention: Arc<dyn RetentionSource>,
}

impl<L1: CacheStore, L2: CacheStore, E: Envelope, R: TeamDekRepo> ResponseCache<L1, L2, E, R> {
    pub fn new(
        l1: Arc<L1>,
        l2: Arc<L2>,
        sealer: Arc<TeamSealer<E, R>>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
        retention: Arc<dyn RetentionSource>,
    ) -> Self {
        ResponseCache {
            l1,
            l2,
            sealer,
            snapshot,
            clock,
            retention,
        }
    }

    /// The entry for `req` if `p` may be served it: the group caches, the request does not opt
    /// out, the entry is young enough, and every group on the entry's path and its deployment
    /// are authorized for `p` by the current snapshot. Anything else is a miss that returns no
    /// content.
    pub async fn lookup(
        &self,
        p: &Principal,
        req: &CacheRequest<'_>,
        controls: &CacheControls,
    ) -> CacheDecision {
        if req.bypass.any() {
            return CacheDecision::Miss(MissReason::Bypass);
        }
        if controls.no_cache {
            return CacheDecision::Miss(MissReason::NoCache);
        }
        if group_cache_ttl(&self.snapshot.load(), p, req.group).is_none() {
            return CacheDecision::Miss(MissReason::NotEnabled);
        }
        let key = cache_key(p.team, req);
        let stored = match self.read(&key).await {
            Ok(Some(stored)) => stored,
            Ok(None) => return CacheDecision::Miss(MissReason::NotFound),
            Err(reason) => return CacheDecision::Miss(reason),
        };
        if self.older_than(&stored, controls.max_age) {
            return CacheDecision::Miss(MissReason::TooOld);
        }
        let entry: CachedResponse = match serde_json::from_slice(&stored.payload) {
            Ok(entry) => entry,
            Err(_) => {
                tracing::warn!(team = %p.team, group = %req.group, "cache entry does not decode");
                return CacheDecision::Miss(MissReason::Corrupt);
            }
        };
        self.authorize(p, req, entry)
    }

    /// Runs `commit` (the ledger settlement of the call) and, only when this call made the
    /// transition (`Applied`), writes `response` to the cache; a failed commit, a dropped commit
    /// future or an operation that was already final (`Existing`) leaves no entry. A failed cache write is logged
    /// and does not change the committed result (§8.5).
    pub async fn store_after_commit<F, Err>(
        &self,
        p: &Principal,
        req: &CacheRequest<'_>,
        controls: &CacheControls,
        response: &CachedResponse,
        commit: F,
    ) -> Result<SettleOutcome, Err>
    where
        F: Future<Output = Result<SettleOutcome, Err>>,
    {
        let outcome = commit.await?;
        if matches!(outcome, SettleOutcome::Applied { .. }) {
            self.store(p, req, controls, response).await;
        }
        Ok(outcome)
    }

    fn authorize(
        &self,
        p: &Principal,
        req: &CacheRequest<'_>,
        entry: CachedResponse,
    ) -> CacheDecision {
        authorize_entry(&self.snapshot.load(), p, req, entry)
    }

    fn older_than(&self, stored: &CacheEntry, max_age: Option<NonZeroU32>) -> bool {
        let Some(max_age) = max_age else {
            return false;
        };
        let now_ms = u64::try_from(self.clock.now().as_millisecond()).unwrap_or(0);
        now_ms.saturating_sub(stored.stored_at_ms) > u64::from(max_age.get()) * 1000
    }

    /// The plaintext entry at `key`: L1 first, then L2, whose hit is opened with the team key
    /// and copied into L1 for the lifetime it has left.
    async fn read(&self, key: &CacheKey) -> Result<Option<CacheEntry>, MissReason> {
        if let Some(entry) = self.l1.get(key).await.map_err(|e| store_miss(&e))? {
            return Ok(Some(entry));
        }
        let Some(sealed) = self.l2.get(key).await.map_err(|e| store_miss(&e))? else {
            return Ok(None);
        };
        let plain = match self
            .sealer
            .open(key.team, &key.digest, &sealed.payload)
            .await
        {
            Ok(plain) => plain,
            Err(error) => {
                tracing::warn!(team = %key.team, %error, "cache entry cannot be opened with the team key");
                return Err(MissReason::Undecryptable);
            }
        };
        let entry = CacheEntry {
            payload: Bytes::copy_from_slice(&plain),
            ..sealed
        };
        if let Err(error) = self.l1.put(key, entry.clone()).await {
            tracing::warn!(%error, "cache entry not copied to L1");
        }
        Ok(Some(entry))
    }

    async fn store(
        &self,
        p: &Principal,
        req: &CacheRequest<'_>,
        controls: &CacheControls,
        response: &CachedResponse,
    ) {
        if req.bypass.any() || controls.no_store || !response.complete {
            return;
        }
        let Some(ttl_s) = entry_ttl(
            &self.snapshot.load(),
            &*self.retention,
            p,
            req.group,
            controls,
        )
        .await
        else {
            return;
        };
        let payload = match serde_json::to_vec(response) {
            Ok(payload) => payload,
            Err(error) => {
                tracing::error!(%error, "cache entry does not encode");
                return;
            }
        };
        let key = cache_key(p.team, req);
        let entry = |payload: Vec<u8>| CacheEntry {
            payload: Bytes::from(payload),
            stored_at_ms: u64::try_from(self.clock.now().as_millisecond()).unwrap_or(0),
            ttl_s,
        };
        match self.sealer.seal(p.team, &key.digest, &payload).await {
            Ok(sealed) => {
                if let Err(error) = self.l2.put(&key, entry(sealed)).await {
                    tracing::warn!(team = %p.team, %error, "cache entry not written to L2");
                }
            }
            Err(error) => {
                tracing::warn!(team = %p.team, %error, "cache entry cannot be sealed, not written to L2");
            }
        }
        if let Err(error) = self.l1.put(&key, entry(payload)).await {
            tracing::warn!(team = %p.team, %error, "cache entry not written to L1");
        }
    }
}

/// The whole seconds an entry lives under `limits`; `None` when the retention leaves none.
fn retained_ttl(ttl: NonZeroU32, limits: &RetentionLimits) -> Option<NonZeroU32> {
    let kept = cache_ttl(Duration::from_secs(u64::from(ttl.get())), limits)?;
    NonZeroU32::new(u32::try_from(kept.as_secs()).ok()?)
}

fn store_miss(error: &CacheError) -> MissReason {
    tracing::warn!(%error, "cache store read failed");
    match error {
        CacheError::Corrupt => MissReason::Corrupt,
        CacheError::Unavailable | CacheError::Backend(_) => MissReason::StoreUnavailable,
    }
}

/// Whether `p` may be served `entry` for `req` under `snapshot`: the entry names the requested
/// group and a complete authorized path, and every group on it and its deployment are still
/// authorized for `p` and satisfy the request's pins. Anything else is a miss that returns no
/// content. Shared by the exact and the semantic layer, so both apply one rule (§8.5).
pub(crate) fn authorize_entry(
    snapshot: &crate::config::Snapshot,
    p: &Principal,
    req: &CacheRequest<'_>,
    entry: CachedResponse,
) -> CacheDecision {
    let origin = &entry.provenance;
    let complete = origin.requested_group == req.group
        && origin.authorized_groups.contains(&origin.requested_group)
        && origin.authorized_groups.contains(&origin.served_group);
    if !complete {
        return CacheDecision::Miss(MissReason::NoProvenance);
    }
    let pins = OriginPins {
        deployment: req.controls.deployment_id,
        region: req.controls.region.as_deref(),
        tags: &req.controls.tags,
    };
    let provider = origin_provider(
        snapshot,
        p,
        &Origin {
            groups: &origin.authorized_groups,
            served: origin.served_group,
            deployment: origin.deployment,
        },
        &pins,
    );
    let Some(provider) = provider else {
        tracing::info!(team = %p.team, group = %req.group, served = %origin.served_group, "cache entry is not authorized for the caller");
        return CacheDecision::Miss(MissReason::Unauthorized);
    };
    CacheDecision::Hit {
        served_group: origin.served_group,
        deployment: origin.deployment,
        provider,
        entry: Box::new(entry),
    }
}

/// The lifetime of an entry written for `p` in `group`: the request's TTL capped by the group's,
/// then the shortest of that and the retention limits (§8.5). `None` means nothing is written:
/// the group does not cache, a retention is zero, or the limits cannot be read.
pub(crate) async fn entry_ttl(
    snapshot: &crate::config::Snapshot,
    retention: &dyn RetentionSource,
    p: &Principal,
    group: ModelGroupId,
    controls: &CacheControls,
) -> Option<NonZeroU32> {
    let group_ttl = group_cache_ttl(snapshot, p, group)?;
    let requested = controls.ttl.map_or(group_ttl, |ttl| ttl.min(group_ttl));
    let limits = match retention.limits(p.org, p.team).await {
        Ok(limits) => limits,
        Err(error) => {
            tracing::warn!(team = %p.team, %error, "retention limits unavailable, cache entry not written");
            return None;
        }
    };
    retained_ttl(requested, &limits)
}
