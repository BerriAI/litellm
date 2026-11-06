//! Delivery error classes, batching limits and retry backoff (§8.19.3, plan D6).

use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DeliveryError {
    #[error("retryable delivery failure")]
    Retryable { retry_after: Option<Duration> },
    #[error("permanent batch failure: {reason}")]
    PermanentBatch { reason: &'static str },
    /// `index` is `None` when the driver cannot tell which event of the batch was rejected.
    #[error("permanent event failure")]
    PermanentEvent { index: Option<usize> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchPolicy {
    pub max_events: usize,
    pub max_bytes: usize,
    pub max_linger: Duration,
}

pub const BACKOFF_BASE: Duration = Duration::from_secs(1);
pub const BACKOFF_CAP: Duration = Duration::from_secs(300);
pub const RETRY_AFTER_CAP: Duration = Duration::from_secs(3600);

const MAX_JITTER_PERMILLE: u16 = 200;
const MAX_DOUBLINGS: u32 = 20;

/// `min(BACKOFF_BASE * 2^attempt, BACKOFF_CAP)` plus 0 to 20% jitter (`jitter_permille` is
/// clamped to 200). A server `Retry-After`, capped at [`RETRY_AFTER_CAP`], is a floor.
pub fn backoff(attempt: u32, retry_after: Option<Duration>, jitter_permille: u16) -> Duration {
    let exponential = BACKOFF_BASE
        .saturating_mul(1 << attempt.min(MAX_DOUBLINGS))
        .min(BACKOFF_CAP);
    let jitter = exponential.mul_f64(f64::from(jitter_permille.min(MAX_JITTER_PERMILLE)) / 1000.0);
    let computed = exponential.saturating_add(jitter);
    match retry_after {
        Some(server) => computed.max(server.min(RETRY_AFTER_CAP)),
        None => computed,
    }
}
