//! Session limits (plan P4 Task 10; design §8.18.3 B table, §8.18.5.4 last row, OD-6).

use std::time::Duration;

use litellm_domain::session::limits::{
    LimitHit, SessionLimits, SessionProgress, check, window_expired,
};

fn limits(max_turns: Option<u32>) -> SessionLimits {
    SessionLimits {
        max_total: Duration::from_secs(3600),
        idle: Duration::from_secs(600),
        max_turns,
        max_turn_window: Duration::from_secs(300),
    }
}

fn progress(elapsed: u64, idle: u64, turns: u32) -> SessionProgress {
    SessionProgress {
        elapsed: Duration::from_secs(elapsed),
        idle: Duration::from_secs(idle),
        turns,
    }
}

#[test]
fn limits_hit_order_total_idle_turns() {
    let l = limits(Some(3));
    assert_eq!(check(&l, &progress(10, 10, 2)), None);
    assert_eq!(
        check(&l, &progress(3600, 600, 3)),
        Some(LimitHit::MaxDuration),
        "all three reached: the total duration is judged first"
    );
    assert_eq!(
        check(&l, &progress(100, 600, 3)),
        Some(LimitHit::Idle),
        "idle and turns reached: idle is judged before the turns"
    );
    assert_eq!(check(&l, &progress(100, 5, 3)), Some(LimitHit::MaxTurns));
    assert_eq!(
        check(&l, &progress(3599, 599, 2)),
        None,
        "one below each limit hits nothing"
    );
}

#[test]
fn no_turn_limit_never_hits_the_turns() {
    assert_eq!(check(&limits(None), &progress(1, 1, u32::MAX)), None);
}

#[test]
fn the_turn_window_closes_at_its_limit() {
    let l = limits(None);
    assert!(!window_expired(&l, Duration::from_secs(299)));
    assert!(window_expired(&l, Duration::from_secs(300)));
}

#[test]
fn default_limits_follow_the_design() {
    let d = SessionLimits::default();
    assert_eq!(d.max_total, Duration::from_secs(60 * 60));
    assert_eq!(d.idle, Duration::from_secs(10 * 60));
    assert_eq!(d.max_turn_window, Duration::from_secs(5 * 60));
    assert_eq!(d.max_turns, Some(1000));
}
