//! The retry budget of the binding compensation (design §8.18.7.2): exponential backoff, given up
//! after 24 attempts or 7 days.

use std::time::Duration;

use jiff::Timestamp;

use crate::state::managed_resource::binding_retries_exhausted;

const BASE: Duration = Duration::from_secs(30);
const CAP: Duration = Duration::from_secs(8 * 3600);

/// The wait after the `attempts`th failed attempt: 30 s doubling, at most 8 hours.
pub fn backoff(attempts: u32) -> Duration {
    let doubled = BASE.saturating_mul(1u32.checked_shl(attempts.min(31)).unwrap_or(u32::MAX));
    doubled.min(CAP)
}

/// The wait before the next attempt, `None` once the budget is spent.
pub fn compensation_backoff(
    attempts: u32,
    first_failure: Timestamp,
    now: Timestamp,
) -> Option<Duration> {
    if binding_retries_exhausted(attempts, first_failure, now) {
        None
    } else {
        Some(backoff(attempts))
    }
}
