//! Response caching policy of one model group (§8.5), stored as `model_groups.cache_policy`
//! JSONB (D27).

use std::num::NonZeroU32;
use std::time::Duration;

use serde::{Deserialize, Serialize};

const DEFAULT_TTL_S: NonZeroU32 = match NonZeroU32::new(600) {
    Some(ttl) => ttl,
    None => NonZeroU32::MIN,
};

/// Caching is off unless the group enables it (§8.5). A zero TTL is not representable, so a
/// stored `0` fails to load instead of reaching a cache store (E-T14-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CachePolicy {
    pub enabled: bool,
    pub ttl_s: NonZeroU32,
}

impl Default for CachePolicy {
    fn default() -> CachePolicy {
        CachePolicy {
            enabled: false,
            ttl_s: DEFAULT_TTL_S,
        }
    }
}

impl CachePolicy {
    /// The TTL of a stored result, `None` when the group does not cache.
    pub fn ttl(&self) -> Option<NonZeroU32> {
        self.enabled.then_some(self.ttl_s)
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
