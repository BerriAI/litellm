//! A group with no available candidate and no fallback left (§8.3, `litellm/router.py:17054`).

/// `retry_after_s` is the earliest recovery rounded up to whole seconds, 0 when none is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unavailable {
    pub status: u16,
    pub retry_after_s: u64,
}

/// 429 when every candidate is out for rate limiting or cooldown (E-T6-1), otherwise 503.
pub fn all_unavailable(
    earliest_recovery_ms: Option<u64>,
    all_rate_limited: bool,
    now_ms: u64,
) -> Unavailable {
    let wait_ms = earliest_recovery_ms.map_or(0, |at| at.saturating_sub(now_ms));
    Unavailable {
        status: if all_rate_limited { 429 } else { 503 },
        retry_after_s: wait_ms.div_ceil(1_000),
    }
}
