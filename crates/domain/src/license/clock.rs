//! License evaluation time and clock-rollback rules (§8.17.7) as pure functions of PG readings.

use jiff::{SignedDuration, Timestamp};

pub const ROLLBACK_TOLERANCE: SignedDuration = SignedDuration::from_mins(10);

/// Expiry never moves backwards: evaluation uses the later of PG time and the high-water mark.
pub fn t_eval(pg_now: Timestamp, high_water: Timestamp) -> Timestamp {
    pg_now.max(high_water)
}

/// `pg_now < high_water - 10 min`, written as a duration so it cannot overflow.
pub fn is_rollback(pg_now: Timestamp, high_water: Timestamp) -> bool {
    high_water.duration_since(pg_now) > ROLLBACK_TOLERANCE
}

/// The append-only tables bound the high-water mark from below, so editing the clock row
/// alone cannot move time backwards.
pub fn startup_high_water(
    stored: Timestamp,
    max_audit_at: Option<Timestamp>,
    max_spend_event_at: Option<Timestamp>,
) -> Timestamp {
    [max_audit_at, max_spend_event_at]
        .into_iter()
        .flatten()
        .fold(stored, Timestamp::max)
}
