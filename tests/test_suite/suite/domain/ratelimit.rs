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
    assert_eq!(estimate_scaled(L, c), 590_000); // = 10 x (1 - 1/60) x 60_000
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
    assert_eq!(need, 1_400);
    assert_eq!(
        check(1_000, need, L, idle),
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
    // estimate saturates instead of wrapping, and an expired previous weighs nothing
    assert_eq!(
        estimate_scaled(big, counts(u64::MAX, u64::MAX, 1)),
        u128::MAX
    );
    assert_eq!(estimate_scaled(L, counts(7, 0, 90_000)), 0);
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
    assert_eq!(reserved_tokens(TpmBasis::Input, false, i, 0, 1), 200);
    assert_eq!(reserved_tokens(TpmBasis::Input, true, i, 0, 1), 1_000);
    let i2 = InputTokens {
        uncached: 900,
        cache_read: 0,
    };
    assert_eq!(reserved_tokens(TpmBasis::Total, false, i2, 500, 3), 2_400);
    assert_eq!(reserved_tokens(TpmBasis::Output, false, i2, 500, 3), 1_500);
}

#[test]
fn reserved_tokens_saturate_so_overflow_is_rejected_by_check() {
    let max_in = InputTokens {
        uncached: u64::MAX,
        cache_read: 1,
    };
    assert_eq!(
        reserved_tokens(TpmBasis::Input, true, max_in, 0, 1),
        u64::MAX
    );
    assert_eq!(
        reserved_tokens(TpmBasis::Output, false, max_in, u64::MAX, u32::MAX),
        u64::MAX
    );
    assert_eq!(
        reserved_tokens(TpmBasis::Total, false, max_in, 1, 1),
        u64::MAX
    );
    assert_eq!(
        check(u64::MAX - 1, u64::MAX, L, counts(0, 0, 0)),
        LimitCheck::Rejected {
            retry_after_ms: None
        }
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
    let (kept, c) = rotate(L, s, 99 * 60_000 + 5);
    assert_eq!(kept, s);
    assert_eq!(c, counts(3, 7, 5));
    let (kept, c) = rotate(WindowSpec { length_ms: 0 }, s, 12_345);
    assert_eq!(kept, s);
    assert_eq!(c, counts(3, 7, 0));
}

#[test]
fn settlement_adjusts_reservation_window_or_only_adds_positive_diff() {
    assert_eq!(
        settle_delta(100, 100, 1_400, 1_000),
        SettleTarget::ReservationWindow { delta: -400 }
    );
    assert_eq!(
        settle_delta(100, 101, 1_400, 1_000),
        SettleTarget::ReservationWindow { delta: -400 }
    );
    assert_eq!(
        settle_delta(100, 102, 1_000, 1_400),
        SettleTarget::CurrentWindow { add: 400 }
    );
    assert_eq!(settle_delta(100, 102, 1_400, 1_000), SettleTarget::Dropped);
    assert_eq!(settle_delta(100, 102, 1_000, 1_000), SettleTarget::Dropped);
    let d1: jiff::civil::Date = "2026-10-31".parse().unwrap();
    let d2: jiff::civil::Date = "2026-11-01".parse().unwrap();
    assert_eq!(
        settle_daily(d1, d1, 500, 300),
        SettleTarget::ReservationWindow { delta: -200 }
    );
    assert_eq!(
        settle_daily(d1, d2, 300, 500),
        SettleTarget::CurrentWindow { add: 200 }
    );
    assert_eq!(settle_daily(d1, d2, 500, 300), SettleTarget::Dropped);
}

#[test]
fn settlement_edges_saturate_and_do_not_wrap() {
    // reserved window index at u64::MAX has no successor
    assert_eq!(
        settle_delta(u64::MAX, 0, 1, 2),
        SettleTarget::CurrentWindow { add: 1 }
    );
    // clock skew: now before the reservation window is outside the sliding range
    assert_eq!(
        settle_delta(100, 99, 1, 2),
        SettleTarget::CurrentWindow { add: 1 }
    );
    // i64 range is clamped, never wrapped
    assert_eq!(
        settle_delta(5, 5, 0, u64::MAX),
        SettleTarget::ReservationWindow { delta: i64::MAX }
    );
    assert_eq!(
        settle_delta(5, 5, u64::MAX, 0),
        SettleTarget::ReservationWindow { delta: i64::MIN }
    );
}
