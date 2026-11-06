//! Shared deployment health (design §8.3; plan Task 15): circuit-breaker state, the single probe
//! right, per-second batched counters, the affinity map and the upstream-pressure signal.
//!
//! The store only holds state atomically. Every transition decision is domain's
//! (`router::cooldown`, `router::health`).
//!
//! Methods return `BoxFuture` so the trait stays object safe: the router holds the store as
//! `Arc<dyn HealthStore>`.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::cooldown::{AllowedFails, FailureClass, MinuteStats};
use litellm_domain::router::health::HealthState;
use sha2::{Digest, Sha256};

/// One breaker scope as a request sees it. `captured` is the model a wildcard deployment matched
/// (§8.4.2.3), so one bad model does not cool the whole deployment. `org` attributes the traffic
/// to a tenant: its state is the deployment-wide state combined with that organization's own.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HealthKey {
    pub deployment: DeploymentId,
    pub captured: Option<String>,
    pub org: Option<OrgId>,
}

impl HealthKey {
    /// Lowercase hex sha256 of the captured model name, the form used inside store keys so that
    /// names of any length or character set stay safe there.
    pub fn captured_digest(&self) -> Option<String> {
        self.captured
            .as_deref()
            .map(|captured| hex::encode(Sha256::digest(captured.as_bytes())))
    }
}

/// One upstream failure that counts toward the failure rate, with the facts `should_cooldown`
/// needs besides the minute counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FailureSample {
    pub status: u16,
    pub class: FailureClass,
    pub single: bool,
    pub lone: bool,
    pub allowed_fails: Option<AllowedFails>,
    pub cooldown_ms: u64,
}

/// The result of the request that held the probe right.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeResult {
    Succeeded,
    Failed { cooldown_ms: u64 },
}

/// What one instance observed for one key since its previous report. `delta` counts requests
/// and the failures among them that count toward the failure rate; `failures` are the distinct
/// samples of those failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthReport {
    pub key: HealthKey,
    pub delta: MinuteStats,
    /// Tokens the reported requests used, for tpm capacity.
    pub tokens: u64,
    pub failures: Vec<FailureSample>,
    pub probe: Option<ProbeResult>,
}

/// The breaker scope a cooldown was opened on: the whole key, or one organization's share of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerScope {
    Total,
    Org(OrgId),
}

/// A `Healthy -> CoolingDown` transition that this very `report` call performed. The store gives
/// it to exactly one caller per opening, so counting these counts cooldowns once across instances.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CooldownOpened {
    pub key: HealthKey,
    pub scope: BreakerScope,
    pub until_ms: u64,
}

/// What the current UTC minute used of one deployment, summed over every instance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MinuteUsage {
    pub requests: u64,
    pub tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HealthError {
    #[error("health backend unavailable")]
    Unavailable,
    #[error("health backend timed out")]
    Timeout,
    #[error("health backend failed: {0}")]
    Backend(String),
    #[error("stored health data is corrupt")]
    Corrupt,
    #[error("report counts {0} are too large to add exactly")]
    CountOutOfRange(u64),
    #[error("health state kept changing underneath the update")]
    Contended,
}

pub trait HealthStore: Send + Sync {
    /// The state of every key, in order. A scope whose probe right lapsed without a result is
    /// moved back to cooling down first.
    fn snapshot<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<HealthState>, HealthError>>;

    /// Adds counters, applies probe results and trips breakers whose `should_cooldown` holds.
    /// Every item is attempted; the first failure is returned. The openings this call won are
    /// returned, one per breaker that went from healthy to cooling down by this call's own update.
    fn report<'a>(
        &'a self,
        batch: &'a [HealthReport],
    ) -> BoxFuture<'a, Result<Vec<CooldownOpened>, HealthError>>;

    /// The current minute's usage of every key's whole deployment (all captured models of a
    /// wildcard deployment included), in order and whatever the key's organization.
    fn usage<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<MinuteUsage>, HealthError>>;

    /// Takes the one probe right of every scope of `k` whose cooldown has ended. `true` only for
    /// the single caller that got it; the scopes are then probing.
    fn try_probe<'a>(
        &'a self,
        k: &'a HealthKey,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<bool, HealthError>>;

    fn affinity_get<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
    ) -> BoxFuture<'a, Result<Option<DeploymentId>, HealthError>>;

    fn affinity_set<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
        deployment: DeploymentId,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), HealthError>>;
}

/// Lowercase hex sha256 of an affinity key, tagged by its kind. Session ids come from clients, so
/// the store never sees them raw.
pub fn affinity_digest_hex(key: &AffinityKey) -> String {
    let hasher = match key {
        AffinityKey::Key(id) => Sha256::new()
            .chain_update(b"key:")
            .chain_update(id.to_string()),
        AffinityKey::Session(session) => Sha256::new()
            .chain_update(b"session:")
            .chain_update(session),
        AffinityKey::PromptPrefix(digest) => {
            Sha256::new().chain_update(b"prefix:").chain_update(digest)
        }
    };
    hex::encode(hasher.finalize())
}
