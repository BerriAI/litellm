//! Circuit-breaker state machine shared by delivery workers (§8.19.3) and guardrail drivers
//! (§8.20.4). Pure transitions over a snapshot; persistence and clocks belong to the caller.

use std::time::Duration;

use jiff::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakerParams {
    pub consecutive_failures: u32,
    pub window: Duration,
    pub failure_permille: u16,
    pub min_window_samples: u32,
    pub open_for: Duration,
}

/// Delivery destinations: 10 consecutive failures, or more than 50% failures over a 5 minute
/// window with at least 20 samples, open the breaker for 60 s (§8.19.3).
pub const INTEGRATION_BREAKER: BreakerParams = BreakerParams {
    consecutive_failures: 10,
    window: Duration::from_secs(300),
    failure_permille: 500,
    min_window_samples: 20,
    open_for: Duration::from_secs(60),
};

/// Guardrail vendors: 20 consecutive unreachable results open it for 30 s (§8.20.4). The
/// failure-rate arm is disabled by an unreachable sample floor.
pub const GUARDRAIL_BREAKER: BreakerParams = BreakerParams {
    consecutive_failures: 20,
    window: Duration::from_secs(300),
    failure_permille: 1000,
    min_window_samples: u32::MAX,
    open_for: Duration::from_secs(30),
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BreakerState {
    #[default]
    Closed,
    Open,
    HalfOpen,
}

/// `open_until` is the end of the open period, or of the in-flight probe's lease while
/// half-open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakerSnapshot {
    pub state: BreakerState,
    pub consecutive_failures: u32,
    pub window_start: Timestamp,
    pub window_total: u32,
    pub window_failed: u32,
    pub open_until: Option<Timestamp>,
}

impl Default for BreakerSnapshot {
    fn default() -> BreakerSnapshot {
        BreakerSnapshot {
            state: BreakerState::Closed,
            consecutive_failures: 0,
            window_start: Timestamp::UNIX_EPOCH,
            window_total: 0,
            window_failed: 0,
            open_until: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admit {
    Yes,
    Probe,
    No { retry_after: Duration },
}

fn elapsed(from: Timestamp, to: Timestamp) -> Duration {
    Duration::try_from(from.duration_until(to)).unwrap_or(Duration::ZERO)
}

fn after(t: Timestamp, d: Duration) -> Timestamp {
    t.checked_add(d).unwrap_or(Timestamp::MAX)
}

pub fn admit(s: &BreakerSnapshot, now: Timestamp, p: &BreakerParams) -> Admit {
    match (s.state, s.open_until) {
        (BreakerState::Closed, _) => Admit::Yes,
        (BreakerState::Open, None) => Admit::No {
            retry_after: p.open_for,
        },
        (_, Some(until)) if now < until => Admit::No {
            retry_after: elapsed(now, until),
        },
        _ => Admit::Probe,
    }
}

/// Claims the probe slot after `admit` returned `Probe`; until the probe is recorded (or its
/// lease of `open_for` lapses) every other `admit` is refused.
pub fn begin_probe(s: BreakerSnapshot, now: Timestamp, p: &BreakerParams) -> BreakerSnapshot {
    if s.state == BreakerState::Closed {
        return s;
    }
    BreakerSnapshot {
        state: BreakerState::HalfOpen,
        open_until: Some(after(now, p.open_for)),
        ..s
    }
}

fn opened(s: BreakerSnapshot, now: Timestamp, p: &BreakerParams) -> BreakerSnapshot {
    BreakerSnapshot {
        state: BreakerState::Open,
        window_start: now,
        window_total: 0,
        window_failed: 0,
        open_until: Some(after(now, p.open_for)),
        ..s
    }
}

fn trips(s: &BreakerSnapshot, p: &BreakerParams) -> bool {
    let rate_exceeded = u64::from(s.window_failed) * 1000
        > u64::from(p.failure_permille) * u64::from(s.window_total);
    s.consecutive_failures >= p.consecutive_failures
        || (s.window_total >= p.min_window_samples && rate_exceeded)
}

fn record_probe(
    s: BreakerSnapshot,
    now: Timestamp,
    ok: bool,
    p: &BreakerParams,
) -> BreakerSnapshot {
    if ok {
        return BreakerSnapshot {
            window_start: now,
            ..BreakerSnapshot::default()
        };
    }
    opened(
        BreakerSnapshot {
            consecutive_failures: s.consecutive_failures.saturating_add(1),
            ..s
        },
        now,
        p,
    )
}

pub fn record(s: BreakerSnapshot, now: Timestamp, ok: bool, p: &BreakerParams) -> BreakerSnapshot {
    match (s.state, s.open_until) {
        (BreakerState::HalfOpen, _) => record_probe(s, now, ok, p),
        (BreakerState::Open, Some(until)) if now >= until => record_probe(s, now, ok, p),
        (BreakerState::Open, _) => s,
        (BreakerState::Closed, _) => record_closed(s, now, ok, p),
    }
}

fn record_closed(
    s: BreakerSnapshot,
    now: Timestamp,
    ok: bool,
    p: &BreakerParams,
) -> BreakerSnapshot {
    let fresh_window = s.window_total == 0 || elapsed(s.window_start, now) >= p.window;
    let (window_start, window_total, window_failed) = if fresh_window {
        (now, 0, 0)
    } else {
        (s.window_start, s.window_total, s.window_failed)
    };
    let next = BreakerSnapshot {
        consecutive_failures: if ok {
            0
        } else {
            s.consecutive_failures.saturating_add(1)
        },
        window_start,
        window_total: window_total.saturating_add(1),
        window_failed: window_failed.saturating_add(u32::from(!ok)),
        ..s
    };
    if trips(&next, p) {
        opened(next, now, p)
    } else {
        next
    }
}
