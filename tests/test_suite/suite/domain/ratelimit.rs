use litellm_domain::limits::TpmBasis;
use litellm_domain::ratelimit::*;

const L: WindowSpec = WindowSpec::MINUTE;

fn counts(previous: u64, current: u64, elapsed_in_current_ms: u64) -> SlidingCounts {
    SlidingCounts {
        previous,
        current,
        elapsed_in_current_ms,
    }
}

#[test]
fn d_w1_weighted_previous_window_rejects_at_one_second_past_the_boundary() {
    // rpm=10, previous window sent 10 at 0:59, one more at 1:01
    let c = counts(10, 0, 1_000);
    assert_eq!(estimate_scaled(L, c), Some(590_000)); // = 10 x (1 - 1/60) x 60_000
    assert_eq!(
        check(10, 1, L, c),
        LimitCheck::Rejected {
            retry_after_ms: Some(5_000)
        }
    );
    assert_eq!(RetryAfter::from_millis_ceil(5_000).secs, 5);
    let later = SlidingCounts {
        elapsed_in_current_ms: 6_000,
        ..c
    };
    assert_eq!(check(10, 1, L, later), LimitCheck::Admit);
}

#[test]
fn retry_after_rolls_into_next_window_when_current_is_full() {
    let c = counts(0, 10, 30_000);
    assert_eq!(
        check(10, 1, L, c),
        LimitCheck::Rejected {
            retry_after_ms: Some(36_000)
        }
    );
}

#[test]
fn retry_after_rolls_over_when_same_window_wait_reaches_boundary() {
    // current + cost == limit: only the next window can admit, current becomes previous
    assert_eq!(
        check(5, 1, L, counts(5, 4, 1_000)),
        LimitCheck::Rejected {
            retry_after_ms: Some(59_000)
        }
    );
    // current == 0 and cost == limit: same, no current to scale
    assert_eq!(
        check(10, 10, L, counts(10, 0, 1_000)),
        LimitCheck::Rejected {
            retry_after_ms: Some(59_000)
        }
    );
}

#[test]
fn retry_after_waiting_is_the_earliest_instant_that_admits() {
    // previous=10, current=3, limit=10, cost=2 -> R=5; weight must drop to 5/10 of previous
    let c = counts(10, 3, 10_000);
    let LimitCheck::Rejected {
        retry_after_ms: Some(wait),
    } = check(10, 2, L, c)
    else {
        panic!("expected rejection with a wait");
    };
    assert_eq!(wait, 20_000);
    let at = |w: u64| check(10, 2, L, counts(10, 3, 10_000 + w));
    assert_eq!(at(wait), LimitCheck::Admit);
    assert_ne!(at(wait - 1), LimitCheck::Admit);
}

#[test]
fn admits_at_exact_limit_and_rejects_one_over() {
    assert_eq!(check(10, 1, L, counts(0, 9, 0)), LimitCheck::Admit);
    assert_ne!(check(10, 1, L, counts(0, 10, 0)), LimitCheck::Admit);
}

#[test]
fn d_z1_zero_limit_and_d_t1_oversized_request() {
    let idle = counts(0, 0, 0);
    assert_eq!(check(0, 1, L, idle), LimitCheck::LimitIsZero);
    let need = reserved_tokens(
        TpmBasis::Total,
        false,
        InputTokens {
            uncached: 900,
            cache_read: 0,
        },
        500,
        1,
    );
    assert_eq!(need, Some(1_400));
    assert_eq!(
        check(1_000, need.unwrap(), L, idle),
        LimitCheck::Rejected {
            retry_after_ms: None
        }
    );
}

#[test]
fn malformed_window_or_counts_fail_closed() {
    let none = LimitCheck::Rejected {
        retry_after_ms: None,
    };
    // zero-length window
    assert_eq!(
        check(10, 1, WindowSpec { length_ms: 0 }, counts(0, 0, 0)),
        none
    );
    // elapsed beyond the window
    assert_eq!(check(10, 1, L, counts(0, 0, 60_000)), none);
    // u128 product overflow: (current + cost) x length
    let big = WindowSpec {
        length_ms: u64::MAX,
    };
    assert_eq!(check(u64::MAX, u64::MAX, big, counts(0, u64::MAX, 0)), none);
    // u128 sum overflow: previous x (L - t) + (current + cost) x L
    assert_eq!(
        check(u64::MAX, 1, big, counts(u64::MAX, u64::MAX - 1, 1)),
        none
    );
    // estimate reports overflow as None, and an expired previous weighs nothing
    assert_eq!(estimate_scaled(big, counts(u64::MAX, u64::MAX, 1)), None);
    assert_eq!(
        estimate_scaled(big, counts(0, u64::MAX, 0)),
        Some(u128::from(u64::MAX) * u128::from(u64::MAX))
    );
    assert_eq!(estimate_scaled(L, counts(7, 0, 90_000)), Some(0));
}

#[test]
fn retry_after_overflowing_u64_is_reported_as_never() {
    let big = WindowSpec {
        length_ms: u64::MAX,
    };
    assert_eq!(
        check(1, 1, big, counts(0, 1, 0)),
        LimitCheck::Rejected {
            retry_after_ms: None
        }
    );
}

#[test]
fn retry_after_rounds_up_to_whole_seconds() {
    assert_eq!(RetryAfter::from_millis_ceil(0).secs, 0);
    assert_eq!(RetryAfter::from_millis_ceil(1).secs, 1);
    assert_eq!(RetryAfter::from_millis_ceil(1_000).secs, 1);
    assert_eq!(RetryAfter::from_millis_ceil(1_001).secs, 2);
    assert_eq!(
        RetryAfter::from_millis_ceil(u64::MAX).secs,
        u64::MAX / 1_000 + 1
    );
}

#[test]
fn d_t2_cache_read_counting_and_n_multiplier() {
    let i = InputTokens {
        uncached: 200,
        cache_read: 800,
    };
    let t = |b, ccr, i, m, n| reserved_tokens(b, ccr, i, m, n);
    assert_eq!(t(TpmBasis::Input, false, i, 0, 1), Some(200));
    assert_eq!(t(TpmBasis::Input, true, i, 0, 1), Some(1_000));
    let i2 = InputTokens {
        uncached: 900,
        cache_read: 0,
    };
    assert_eq!(t(TpmBasis::Total, false, i2, 500, 3), Some(2_400));
    assert_eq!(t(TpmBasis::Output, false, i2, 500, 3), Some(1_500));
}

#[test]
fn reserved_tokens_overflow_is_none_so_callers_reject() {
    let max_in = InputTokens {
        uncached: u64::MAX,
        cache_read: 1,
    };
    assert_eq!(reserved_tokens(TpmBasis::Input, true, max_in, 0, 1), None);
    assert_eq!(
        reserved_tokens(TpmBasis::Input, false, max_in, 0, 1),
        Some(u64::MAX)
    );
    assert_eq!(
        reserved_tokens(TpmBasis::Output, false, max_in, u64::MAX, u32::MAX),
        None
    );
    assert_eq!(reserved_tokens(TpmBasis::Total, false, max_in, 1, 1), None);
    // Total: either dimension overflowing rejects, input first or output second
    assert_eq!(reserved_tokens(TpmBasis::Total, true, max_in, 0, 1), None);
    assert_eq!(
        reserved_tokens(TpmBasis::Total, false, max_in, u64::MAX, 2),
        None
    );
    // only the dimension the basis uses can overflow it
    assert_eq!(
        reserved_tokens(TpmBasis::Output, true, max_in, 2, 3),
        Some(6)
    );
    assert_eq!(
        reserved_tokens(TpmBasis::Input, false, max_in, u64::MAX, u32::MAX),
        Some(u64::MAX)
    );
    assert_eq!(
        reserved_tokens(
            TpmBasis::Total,
            false,
            InputTokens {
                uncached: 1,
                cache_read: 0
            },
            u64::MAX,
            2
        ),
        None
    );
    // the old saturating result (u64::MAX) must never be what an overflow turns into
    assert_ne!(
        check(u64::MAX, u64::MAX, L, counts(0, 1, 0)),
        LimitCheck::Admit
    );
}

#[test]
fn rotate_after_idle_gap_forgets_stale_counts() {
    let s = WindowState {
        window_index: 100,
        current: 7,
        previous: 3,
    };
    let (same, c) = rotate(L, s, 100 * 60_000 + 10);
    assert_eq!(same, s);
    assert_eq!(c, counts(3, 7, 10));
    let (next, c) = rotate(L, s, 101 * 60_000 + 10);
    assert_eq!(
        next,
        WindowState {
            window_index: 101,
            current: 0,
            previous: 7
        }
    );
    assert_eq!(c, counts(7, 0, 10));
    let (far, c) = rotate(L, s, 102 * 60_000 + 10);
    assert_eq!(
        far,
        WindowState {
            window_index: 102,
            current: 0,
            previous: 0
        }
    );
    assert_eq!(c, counts(0, 0, 10));
}

#[test]
fn rotate_keeps_counts_on_clock_skew_and_zero_length() {
    let s = WindowState {
        window_index: 100,
        current: 7,
        previous: 3,
    };
    // skew: stored counts kept, elapsed reported as 0 (full previous weight)
    let (kept, c) = rotate(L, s, 99 * 60_000 + 5);
    assert_eq!(kept, s);
    assert_eq!(c, counts(3, 7, 0));
    let (kept, c) = rotate(WindowSpec { length_ms: 0 }, s, 12_345);
    assert_eq!(kept, s);
    assert_eq!(c, counts(3, 7, 0));
}

#[test]
fn settlement_adjusts_reservation_window_or_only_adds_positive_diff() {
    assert_eq!(
        settle_delta(100, 100, 1_400, 1_000),
        Ok(SettleTarget::ReservationWindow { delta: -400 })
    );
    assert_eq!(
        settle_delta(100, 101, 1_400, 1_000),
        Ok(SettleTarget::ReservationWindow { delta: -400 })
    );
    assert_eq!(
        settle_delta(100, 102, 1_000, 1_400),
        Ok(SettleTarget::CurrentWindow { add: 400 })
    );
    assert_eq!(
        settle_delta(100, 102, 1_400, 1_000),
        Ok(SettleTarget::Dropped)
    );
    assert_eq!(
        settle_delta(100, 102, 1_000, 1_000),
        Ok(SettleTarget::Dropped)
    );
    let d1: jiff::civil::Date = "2026-10-31".parse().unwrap();
    let d2: jiff::civil::Date = "2026-11-01".parse().unwrap();
    assert_eq!(
        settle_daily(d1, d1, 500, 300),
        Ok(SettleTarget::ReservationWindow { delta: -200 })
    );
    assert_eq!(
        settle_daily(d1, d2, 300, 500),
        Ok(SettleTarget::CurrentWindow { add: 200 })
    );
    assert_eq!(settle_daily(d1, d2, 500, 300), Ok(SettleTarget::Dropped));
}

#[test]
fn settlement_edges_do_not_wrap() {
    // reserved window index at u64::MAX has no successor
    assert_eq!(
        settle_delta(u64::MAX, 0, 1, 2),
        Ok(SettleTarget::CurrentWindow { add: 1 })
    );
    // clock skew: now before the reservation window is outside the sliding range
    assert_eq!(
        settle_delta(100, 99, 1, 2),
        Ok(SettleTarget::CurrentWindow { add: 1 })
    );
    assert_eq!(settle_delta(100, 99, 2, 1), Ok(SettleTarget::Dropped));
}

#[test]
fn settlement_delta_beyond_i64_is_an_error() {
    assert_eq!(
        settle_delta(5, 5, 0, u64::MAX),
        Err(RateLimitError::DeltaOverflow)
    );
    assert_eq!(
        settle_delta(5, 5, u64::MAX, 0),
        Err(RateLimitError::DeltaOverflow)
    );
    let d: jiff::civil::Date = "2026-11-01".parse().unwrap();
    assert_eq!(
        settle_daily(d, d, 0, u64::MAX),
        Err(RateLimitError::DeltaOverflow)
    );
    assert_eq!(
        RateLimitError::DeltaOverflow.to_string(),
        "settlement delta exceeds the i64 range"
    );
}

#[test]
fn fixed_counters_admit_up_to_the_limit_without_retry() {
    assert_eq!(check_fixed(0, 1, 0), LimitCheck::LimitIsZero);
    assert_eq!(check_fixed(3, 1, 2), LimitCheck::Admit);
    assert_eq!(check_fixed(3, 3, 0), LimitCheck::Admit);
    let never = LimitCheck::Rejected {
        retry_after_ms: None,
    };
    assert_eq!(check_fixed(3, 1, 3), never);
    assert_eq!(check_fixed(3, 4, 0), never);
    assert_eq!(check_fixed(u64::MAX, 1, u64::MAX), never);
}

#[test]
fn daily_counters_retry_at_the_next_utc_day() {
    assert_eq!(WindowSpec::DAY.length_ms, 86_400_000);
    assert_eq!(check_daily(0, 1, 0, 0), LimitCheck::LimitIsZero);
    assert_eq!(check_daily(100, 1, 99, 5), LimitCheck::Admit);
    assert_eq!(
        check_daily(100, 1, 100, 1_000),
        LimitCheck::Rejected {
            retry_after_ms: Some(86_399_000)
        }
    );
    // more than a whole day can never pass
    assert_eq!(
        check_daily(100, 101, 0, 0),
        LimitCheck::Rejected {
            retry_after_ms: None
        }
    );
    // an elapsed time outside the day is a caller bug and fails closed
    assert_eq!(
        check_daily(100, 1, 100, 86_400_000),
        LimitCheck::Rejected {
            retry_after_ms: None
        }
    );
}

#[test]
fn remaining_is_the_limit_less_the_rounded_up_estimate() {
    assert_eq!(remaining(10, L, counts(0, 3, 0)), 7);
    assert_eq!(remaining(10, L, counts(6, 0, 30_000)), 7);
    // 10 x 59/60 = 9.83 rounds up to 10
    assert_eq!(remaining(10, L, counts(10, 0, 1_000)), 0);
    assert_eq!(remaining(10, L, counts(0, 11, 0)), 0);
    assert_eq!(
        remaining(10, WindowSpec { length_ms: 0 }, counts(0, 0, 0)),
        0
    );
    let huge = WindowSpec {
        length_ms: u64::MAX,
    };
    assert_eq!(remaining(10, huge, counts(u64::MAX, u64::MAX, 0)), 0);
}

#[test]
fn uncount_takes_back_from_the_slot_that_holds_the_window() {
    let state = WindowState {
        window_index: 10,
        current: 5,
        previous: 3,
    };
    assert_eq!(uncount(state, 10, 2).current, 3);
    assert_eq!(uncount(state, 9, 2).previous, 1);
    assert_eq!(uncount(state, 10, 9).current, 0);
    assert_eq!(uncount(state, 9, 9).previous, 0);
    // a forgotten (or future) window is left alone
    assert_eq!(uncount(state, 8, 2), state);
    assert_eq!(uncount(state, 11, 2), state);
    assert_eq!(uncount(state, u64::MAX, 2), state);
}
