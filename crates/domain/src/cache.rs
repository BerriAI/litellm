//! Response caching policy of one model group (§8.5), stored as `model_groups.cache_policy`
//! JSONB (D27).

use std::num::{NonZeroU16, NonZeroU32};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::ids::ModelGroupId;

const DEFAULT_TTL_S: NonZeroU32 = match NonZeroU32::new(600) {
    Some(ttl) => ttl,
    None => NonZeroU32::MIN,
};

/// The most a similarity threshold can be: cosine similarity 1.0, in thousandths.
const MAX_THRESHOLD_MILLI: u16 = 1000;

/// A similarity threshold in thousandths, `1..=1000` (a threshold of `0` would let every
/// question hit). An integer, so that [`CachePolicy`] stays `Copy` and `Eq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "u16", into = "u16")]
pub struct ThresholdMilli(NonZeroU16);

impl ThresholdMilli {
    /// The threshold as a cosine similarity.
    pub fn score(self) -> f32 {
        f32::from(self.0.get()) / f32::from(MAX_THRESHOLD_MILLI)
    }
}

impl TryFrom<u16> for ThresholdMilli {
    type Error = String;

    fn try_from(milli: u16) -> Result<ThresholdMilli, String> {
        match NonZeroU16::new(milli) {
            Some(milli) if milli.get() <= MAX_THRESHOLD_MILLI => Ok(ThresholdMilli(milli)),
            _ => Err(format!(
                "threshold_milli must be between 1 and {MAX_THRESHOLD_MILLI}"
            )),
        }
    }
}

impl From<ThresholdMilli> for u16 {
    fn from(threshold: ThresholdMilli) -> u16 {
        threshold.0.get()
    }
}

/// The semantic layer of a group's cache (§8.5, plan OD-1): a request that is not identical to a
/// cached one but asks nearly the same final question hits when the similarity of the questions
/// reaches `threshold_milli`. There is no default: a group without this section never uses the
/// semantic layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticPolicy {
    pub threshold_milli: ThresholdMilli,
    /// The embedding model group the question is embedded with; billed to the asking team.
    pub embedding_group: ModelGroupId,
}

/// Caching is off unless the group enables it (§8.5). A zero TTL is not representable, so a
/// stored `0` fails to load instead of reaching a cache store (E-T14-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CachePolicy {
    pub enabled: bool,
    pub ttl_s: NonZeroU32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic: Option<SemanticPolicy>,
}

impl Default for CachePolicy {
    fn default() -> CachePolicy {
        CachePolicy {
            enabled: false,
            ttl_s: DEFAULT_TTL_S,
            semantic: None,
        }
    }
}

impl CachePolicy {
    /// The TTL of a stored result, `None` when the group does not cache.
    pub fn ttl(&self) -> Option<NonZeroU32> {
        self.enabled.then_some(self.ttl_s)
    }

    /// The semantic layer of a group that caches, `None` when it has none.
    pub fn semantic(&self) -> Option<SemanticPolicy> {
        self.enabled.then_some(self.semantic).flatten()
    }
}

/// How long the organization and the team allow request data to be kept; `None` is no limit.
/// The data source is P9's retention fields (plan Task 45b, E-T45-1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetentionLimits {
    pub org: Option<Duration>,
    pub team: Option<Duration>,
}

/// The lifetime of a cache entry written under `limits` (§8.5): the shortest of the configured
/// TTL and the retention limits. A zero lifetime means nothing is written, `None`.
pub fn cache_ttl(configured: Duration, limits: &RetentionLimits) -> Option<Duration> {
    let kept = [limits.org, limits.team]
        .into_iter()
        .flatten()
        .fold(configured, Duration::min);
    (!kept.is_zero()).then_some(kept)
}
