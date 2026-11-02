//! Response caching policy of one model group (§8.5), stored as `model_groups.cache_policy`
//! JSONB (D27).

use std::num::NonZeroU32;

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
