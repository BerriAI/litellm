//! The limits that end a realtime session (design §8.18.3 B table, §8.18.5.4 last row, plan
//! OD-6): total duration, idle time and the number of turns, judged in that order.

use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionLimits {
    pub max_total: Duration,
    pub idle: Duration,
    /// `None` is no limit.
    pub max_turns: Option<u32>,
    /// The longest window one turn operation covers.
    pub max_turn_window: Duration,
}

impl Default for SessionLimits {
    fn default() -> SessionLimits {
        SessionLimits {
            max_total: Duration::from_secs(60 * 60),
            idle: Duration::from_secs(10 * 60),
            max_turns: Some(1000),
            max_turn_window: Duration::from_secs(5 * 60),
        }
    }
}

/// Which limit a session reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitHit {
    MaxDuration,
    Idle,
    MaxTurns,
}

impl LimitHit {
    pub fn name(&self) -> &'static str {
        match self {
            LimitHit::MaxDuration => "max_duration",
            LimitHit::Idle => "idle",
            LimitHit::MaxTurns => "max_turns",
        }
    }

    /// The text of the `error` event the client receives before the session closes.
    pub fn message(&self) -> &'static str {
        match self {
            LimitHit::MaxDuration => "the session reached its maximum duration",
            LimitHit::Idle => "the session was idle for too long",
            LimitHit::MaxTurns => "the session reached its maximum number of turns",
        }
    }
}

/// What a session has used so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionProgress {
    pub elapsed: Duration,
    pub idle: Duration,
    /// Turns already settled.
    pub turns: u32,
}

/// The first limit reached, in the order total duration, idle time, turns; reaching a limit
/// exactly counts as hitting it.
pub fn check(limits: &SessionLimits, progress: &SessionProgress) -> Option<LimitHit> {
    if progress.elapsed >= limits.max_total {
        return Some(LimitHit::MaxDuration);
    }
    if progress.idle >= limits.idle {
        return Some(LimitHit::Idle);
    }
    match limits.max_turns {
        Some(max) if progress.turns >= max => Some(LimitHit::MaxTurns),
        _ => None,
    }
}

/// Whether the window that opened `age` ago must close and be settled (§8.18.5.2 window limit).
pub fn window_expired(limits: &SessionLimits, age: Duration) -> bool {
    age >= limits.max_turn_window
}
