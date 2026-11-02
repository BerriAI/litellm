//! Deadlines (§8.3): the four per-attempt timeouts and the request-wide budget that bounds
//! retries, fallbacks and continuity waits together.

use std::time::Duration;

/// `ttft` runs to the first content event, `idle` between two stream events; `total_non_stream`
/// bounds one non-streaming attempt. Streams have no total limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeouts {
    pub connect: Duration,
    pub ttft: Duration,
    pub idle: Duration,
    pub total_non_stream: Duration,
}

/// Absolute end of the request budget, on the caller's millisecond clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestBudget {
    pub deadline_ms: u64,
}

/// `ttft × (1 + max_retries)`, saturating.
pub fn request_budget(ttft_ms: u64, max_retries: u32) -> u64 {
    ttft_ms.saturating_mul(u64::from(max_retries).saturating_add(1))
}

/// Whether the next attempt, started after `next_delay`, still begins before the deadline.
pub fn budget_allows(now_ms: u64, budget: RequestBudget, next_delay: Duration) -> bool {
    let start = u128::from(now_ms) + next_delay.as_nanos().div_ceil(1_000_000);
    start < u128::from(budget.deadline_ms)
}
