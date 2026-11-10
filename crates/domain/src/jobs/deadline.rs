//! How long a job may run before it counts as timed out (design §8.18.3 D table, §8.18.6.6).

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};

use super::JobKind;

const HOUR: u64 = 3600;
const BATCH_GRACE: Duration = Duration::from_secs(24 * HOUR);

/// The longest a job of `kind` runs after it was accepted. `completion_window` is the batch's own
/// window and matters to batches only.
pub fn max_duration(kind: JobKind, completion_window: Duration) -> Duration {
    match kind {
        JobKind::Batch | JobKind::GatewayBatch => completion_window.saturating_add(BATCH_GRACE),
        JobKind::FineTune => Duration::from_secs(7 * 24 * HOUR),
        JobKind::Video => Duration::from_secs(6 * HOUR),
        JobKind::EvalRun | JobKind::Interaction => Duration::from_secs(24 * HOUR),
        JobKind::AssistantsRun => Duration::from_secs(HOUR),
    }
}

/// The moment a job accepted at `accepted_at` times out.
pub fn at(kind: JobKind, accepted_at: Timestamp, completion_window: Duration) -> Timestamp {
    let span = SignedDuration::try_from(max_duration(kind, completion_window))
        .unwrap_or(SignedDuration::MAX);
    accepted_at.checked_add(span).unwrap_or(Timestamp::MAX)
}
