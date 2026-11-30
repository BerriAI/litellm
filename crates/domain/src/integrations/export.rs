//! The windows of a scheduled finops export (§8.19.1 FinOps, plan Task 30). A window is one UTC
//! day of `spend_rollups`, the finest granularity rollups have. A day is closed once the rollup
//! writers had [`GRACE`] after its end, and a closed day is exported once. The current day, and a
//! day still inside the grace, is re-exported once per cadence under the same window key, so its
//! object is overwritten, never duplicated. The next window is derived from the latest done run
//! of the destination, never from a counter that could move without an export.

use jiff::{SignedDuration, Timestamp, tz::TimeZone};

use super::IntegrationKind;

/// How long after a day ended its rollups may still change.
pub const GRACE: SignedDuration = SignedDuration::from_mins(5);

/// The most windows one run exports, oldest first, so a long outage is caught up over several runs.
pub const MAX_WINDOWS_PER_RUN: usize = 31;

/// Days before today a destination without any run starts at.
pub const DEFAULT_BACKFILL_DAYS: u32 = 1;

pub const MAX_BACKFILL_DAYS: u32 = 31;

const DAY: SignedDuration = SignedDuration::from_hours(24);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cadence {
    Hourly,
    Daily,
}

impl Cadence {
    pub fn from_name(name: &str) -> Option<Cadence> {
        match name {
            "hourly" => Some(Cadence::Hourly),
            "daily" => Some(Cadence::Daily),
            _ => None,
        }
    }

    pub fn period(self) -> SignedDuration {
        match self {
            Cadence::Hourly => SignedDuration::from_hours(1),
            Cadence::Daily => DAY,
        }
    }

    /// What a destination of `kind` does when its configuration names no cadence.
    pub fn default_for(kind: IntegrationKind) -> Cadence {
        match kind {
            IntegrationKind::Focus | IntegrationKind::Vantage | IntegrationKind::Cloudzero => {
                Cadence::Hourly
            }
            _ => Cadence::Daily,
        }
    }
}

/// One UTC day, `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DayWindow {
    pub start: Timestamp,
    pub end: Timestamp,
}

/// The latest done run of a destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LastDone {
    pub window: DayWindow,
    pub finished_at: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Planned {
    pub window: DayWindow,
    pub closed: bool,
}

/// `planned` plus the open day of `now` when the plan does not hold it: a manual run always exports
/// the day in progress again.
pub fn with_open_day(now: Timestamp, mut planned: Vec<Planned>) -> Vec<Planned> {
    let start = day_start(now);
    if planned.iter().all(|p| p.window.start != start) {
        planned.push(Planned {
            window: DayWindow {
                start,
                end: plus(start, DAY),
            },
            closed: false,
        });
    }
    planned
}

fn day_start(at: Timestamp) -> Timestamp {
    at.to_zoned(TimeZone::UTC)
        .start_of_day()
        .map_or(at, |zoned| zoned.timestamp())
}

fn plus(at: Timestamp, by: SignedDuration) -> Timestamp {
    at.checked_add(by).unwrap_or(Timestamp::MAX)
}

/// The windows to export at `now`, oldest first and at most [`MAX_WINDOWS_PER_RUN`].
pub fn plan(
    now: Timestamp,
    last: Option<LastDone>,
    cadence: Cadence,
    backfill_days: u32,
) -> Vec<Planned> {
    let today = day_start(now);
    let days = i64::from(backfill_days.min(MAX_BACKFILL_DAYS));
    let first = match last {
        None => plus(today, DAY.saturating_mul(-i32::try_from(days).unwrap_or(0))),
        Some(done) if done.finished_at >= plus(done.window.end, GRACE) => done.window.end,
        Some(done) => done.window.start,
    };
    let mut planned = Vec::new();
    let mut start = first;
    while start <= today && planned.len() < MAX_WINDOWS_PER_RUN {
        let end = plus(start, DAY);
        let closed = now >= plus(end, GRACE);
        let refreshed = last
            .filter(|done| done.window.start == start)
            .is_none_or(|done| now.duration_since(done.finished_at) >= cadence.period());
        let settled = now >= plus(start, GRACE);
        if closed || (refreshed && settled) {
            planned.push(Planned {
                window: DayWindow { start, end },
                closed,
            });
        }
        start = end;
    }
    planned
}
