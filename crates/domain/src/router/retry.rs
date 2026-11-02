//! Retry backoff (§8.3): per-class retry counts, exponential backoff with a cap and jitter,
//! never sooner than the upstream `Retry-After`. Randomness is the caller's draw (D43).

use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::error_class::UpstreamErrorClass;

/// A class missing from `per_class` is not retried.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RetryPolicy {
    pub per_class: BTreeMap<UpstreamErrorClass, u32>,
    pub base_ms: u64,
    pub max_ms: u64,
}

/// `litellm/constants.py`: `DEFAULT_MAX_RETRIES` (2) for the transient classes and `Auth`
/// (401/403, retried on another deployment as `litellm/router.py` does), backoff from
/// `INITIAL_RETRY_DELAY` (0.5 s) capped at `MAX_RETRY_DELAY` (8 s). Errors caused by the request
/// are not retried (E-T9-1 ④).
impl Default for RetryPolicy {
    fn default() -> RetryPolicy {
        const RETRIED: [UpstreamErrorClass; 6] = [
            UpstreamErrorClass::RateLimited,
            UpstreamErrorClass::Auth,
            UpstreamErrorClass::Timeout,
            UpstreamErrorClass::Server,
            UpstreamErrorClass::Overloaded,
            UpstreamErrorClass::Connection,
        ];
        RetryPolicy {
            per_class: RETRIED.into_iter().map(|class| (class, 2)).collect(),
            base_ms: 500,
            max_ms: 8_000,
        }
    }
}

const NO_JITTER_PERMILLE: u16 = 1000;
const MAX_JITTER_PERMILLE: u16 = 2 * NO_JITTER_PERMILLE;

/// Delay before retry number `attempt + 1`, or `None` once `attempt` retries of `class` are spent.
///
/// The backoff `min(base × 2^attempt, max)` is scaled by `(1000 ± d) / 1000`, where the caller's
/// uniform draw `jitter_permille ∈ [0, 2000]` encodes `d = jitter_permille − 1000` (larger draws
/// clamp to 2000). Jitter applies after the cap, so the result ranges over `[0, 2 × max_ms]` and
/// can exceed `max_ms`. A `retry_after` from the upstream is a floor on the result.
pub fn next_delay(
    policy: &RetryPolicy,
    class: UpstreamErrorClass,
    attempt: u32,
    retry_after: Option<Duration>,
    jitter_permille: u16,
) -> Option<Duration> {
    let allowed = policy.per_class.get(&class).copied().unwrap_or(0);
    if attempt >= allowed {
        return None;
    }
    let growth = 1u64.checked_shl(attempt).unwrap_or(u64::MAX);
    let capped = policy.base_ms.saturating_mul(growth).min(policy.max_ms);
    let factor = u128::from(jitter_permille.min(MAX_JITTER_PERMILLE));
    let jittered = u128::from(capped) * factor / u128::from(NO_JITTER_PERMILLE);
    let backoff = Duration::from_millis(u64::try_from(jittered).unwrap_or(u64::MAX));
    Some(retry_after.map_or(backoff, |floor| backoff.max(floor)))
}
