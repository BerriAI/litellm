//! Sliding-window rate-limit arithmetic and settlement rules (§8.2, appendix A.3.3.1).
//!
//! Everything here is pure integer math. Intermediate values use `u128`; any
//! overflow on an admission path is reported as a rejection, never an admission.

use crate::limits::TpmBasis;

/// Window length in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowSpec {
    pub length_ms: u64,
}

impl WindowSpec {
    pub const MINUTE: WindowSpec = WindowSpec { length_ms: 60_000 };
}

/// The shape stored in Redis for one counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowState {
    pub window_index: u64,
    pub current: u64,
    pub previous: u64,
}

/// Counts seen from `now`: the two windows plus the position inside the current one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlidingCounts {
    pub previous: u64,
    pub current: u64,
    pub elapsed_in_current_ms: u64,
}

/// Advances `state` to the window containing `now_ms`.
///
/// Same window: unchanged. Next window: `previous = current`, `current = 0`.
/// Two or more windows later: both counts are forgotten. A `now_ms` before the
/// stored window (clock skew) keeps the stored counts, the conservative choice.
/// A zero-length window cannot be divided; the state is kept and `check` rejects it.
pub fn rotate(spec: WindowSpec, state: WindowState, now_ms: u64) -> (WindowState, SlidingCounts) {
    let (Some(index), Some(elapsed)) = (
        now_ms.checked_div(spec.length_ms),
        now_ms.checked_rem(spec.length_ms),
    ) else {
        return (state, counts_of(state, 0));
    };
    let rotated = match index.checked_sub(state.window_index) {
        Some(0) | None => state,
        Some(1) => WindowState {
            window_index: index,
            current: 0,
            previous: state.current,
        },
        Some(_) => WindowState {
            window_index: index,
            current: 0,
            previous: 0,
        },
    };
    (rotated, counts_of(rotated, elapsed))
}

fn counts_of(state: WindowState, elapsed_in_current_ms: u64) -> SlidingCounts {
    SlidingCounts {
        previous: state.previous,
        current: state.current,
        elapsed_in_current_ms,
    }
}

/// `previous x (L - t) + (current + extra) x L`, `None` on `u128` overflow.
fn scaled_with(spec: WindowSpec, c: SlidingCounts, extra: u64) -> Option<u128> {
    let length = u128::from(spec.length_ms);
    let remaining = length.saturating_sub(u128::from(c.elapsed_in_current_ms));
    let weighted_previous = u128::from(c.previous).checked_mul(remaining)?;
    let current = u128::from(c.current) + u128::from(extra);
    weighted_previous.checked_add(current.checked_mul(length)?)
}

/// Sliding estimate scaled by the window length (count x ms, no fractions).
/// Saturates to `u128::MAX` on overflow so a caller comparing against a limit rejects.
pub fn estimate_scaled(spec: WindowSpec, c: SlidingCounts) -> u128 {
    scaled_with(spec, c, 0).unwrap_or(u128::MAX)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitCheck {
    Admit,
    LimitIsZero,
    /// `None`: the request can never pass (oversized, malformed window, or overflow).
    Rejected {
        retry_after_ms: Option<u64>,
    },
}

const NEVER: LimitCheck = LimitCheck::Rejected {
    retry_after_ms: None,
};

/// Admission check for `cost` units against `limit` in a sliding window.
pub fn check(limit: u64, cost: u64, spec: WindowSpec, c: SlidingCounts) -> LimitCheck {
    if limit == 0 {
        return LimitCheck::LimitIsZero;
    }
    if cost > limit || c.elapsed_in_current_ms >= spec.length_ms {
        return NEVER;
    }
    let length = u128::from(spec.length_ms);
    let Some(scaled) = scaled_with(spec, c, cost) else {
        return NEVER;
    };
    if scaled <= u128::from(limit) * length {
        return LimitCheck::Admit;
    }
    LimitCheck::Rejected {
        retry_after_ms: u64::try_from(retry_after_ms(limit, cost, spec, c)).ok(),
    }
}

/// Earliest wait (ms) that admits `cost`, assuming no other request arrives.
/// Precondition: the request was not admissible now and `elapsed < length`.
fn retry_after_ms(limit: u64, cost: u64, spec: WindowSpec, c: SlidingCounts) -> u128 {
    let length = u128::from(spec.length_ms);
    let elapsed = u128::from(c.elapsed_in_current_ms);
    let previous = u128::from(c.previous);
    let current = u128::from(c.current);
    let (limit, cost) = (u128::from(limit), u128::from(cost));
    let remaining = length - elapsed;
    if previous > 0 && current + cost <= limit {
        let room = limit - current - cost;
        let wait = (previous * remaining)
            .saturating_sub(room * length)
            .div_ceil(previous);
        if elapsed + wait < length {
            return wait;
        }
    }
    let spill = if current == 0 {
        0
    } else {
        (length * current.saturating_sub(limit - cost)).div_ceil(current)
    };
    remaining + spill
}

/// Whole-second `Retry-After` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryAfter {
    pub secs: u64,
}

impl RetryAfter {
    pub fn from_millis_ceil(ms: u64) -> RetryAfter {
        RetryAfter {
            secs: ms.div_ceil(1_000),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettleTarget {
    /// Apply the signed difference to the window that was reserved into.
    ReservationWindow {
        delta: i64,
    },
    /// The reservation window has slid out; only an under-estimate is charged now.
    CurrentWindow {
        add: u64,
    },
    Dropped,
}

/// Settlement for a windowed counter: the reservation window is still inside the
/// sliding range when `now_window` is `reserved_window` or its successor.
pub fn settle_delta(
    reserved_window: u64,
    now_window: u64,
    reserved: u64,
    actual: u64,
) -> SettleTarget {
    let in_range =
        now_window == reserved_window || reserved_window.checked_add(1) == Some(now_window);
    settle(in_range, reserved, actual)
}

/// Settlement for a UTC-day counter: only the same day is still adjustable.
pub fn settle_daily(
    reserved_day: jiff::civil::Date,
    today: jiff::civil::Date,
    reserved: u64,
    actual: u64,
) -> SettleTarget {
    settle(reserved_day == today, reserved, actual)
}

fn settle(in_range: bool, reserved: u64, actual: u64) -> SettleTarget {
    if in_range {
        let diff = i128::from(actual) - i128::from(reserved);
        // Clamp to the i64 range; the counters never hold values that large.
        let delta = i64::try_from(diff).unwrap_or(if diff < 0 { i64::MIN } else { i64::MAX });
        return SettleTarget::ReservationWindow { delta };
    }
    match actual.checked_sub(reserved) {
        Some(add) if add > 0 => SettleTarget::CurrentWindow { add },
        _ => SettleTarget::Dropped,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputTokens {
    pub uncached: u64,
    pub cache_read: u64,
}

/// Tokens to reserve up front. Saturates at `u64::MAX`, which `check` always rejects.
pub fn reserved_tokens(
    basis: TpmBasis,
    count_cache_read: bool,
    input: InputTokens,
    max_output: u64,
    n: u32,
) -> u64 {
    let cache = if count_cache_read {
        input.cache_read
    } else {
        0
    };
    let input_tokens = input.uncached.saturating_add(cache);
    let output_tokens = max_output.saturating_mul(u64::from(n));
    match basis {
        TpmBasis::Input => input_tokens,
        TpmBasis::Output => output_tokens,
        TpmBasis::Total => input_tokens.saturating_add(output_tokens),
    }
}
