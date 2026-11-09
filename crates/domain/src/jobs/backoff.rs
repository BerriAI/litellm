//! The polling interval of a job (design §8.18.6.3): 30 s doubling per attempt up to a cap that
//! depends on the kind.

use std::time::Duration;

use super::JobKind;

const INITIAL: Duration = Duration::from_secs(30);
const SHORT_CAP: Duration = Duration::from_secs(120);
const LONG_CAP: Duration = Duration::from_secs(600);

/// How often a job that timed out is still polled, in case the provider reports its usage late
/// (design §8.18.6.6).
pub const TIMED_OUT_INTERVAL: Duration = Duration::from_secs(6 * 3600);

fn cap(kind: JobKind) -> Duration {
    match kind {
        JobKind::Batch | JobKind::GatewayBatch | JobKind::FineTune => LONG_CAP,
        JobKind::Video | JobKind::EvalRun | JobKind::AssistantsRun | JobKind::Interaction => {
            SHORT_CAP
        }
    }
}

/// The wait before the poll that follows the `attempt`th (counted from 0) poll that found the job
/// still running.
pub fn next(kind: JobKind, attempt: u32) -> Duration {
    let doubled = INITIAL.saturating_mul(1u32.checked_shl(attempt.min(31)).unwrap_or(u32::MAX));
    doubled.min(cap(kind))
}
