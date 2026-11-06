use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::resilience::{
    Admit, BreakerSnapshot, BreakerState, GUARDRAIL_BREAKER, INTEGRATION_BREAKER, admit,
    begin_probe, record,
};

const P: litellm_domain::resilience::BreakerParams = INTEGRATION_BREAKER;

fn t(secs: i64) -> Timestamp {
    Timestamp::from_second(1_800_000_000 + secs).unwrap()
}

fn feed(mut s: BreakerSnapshot, start: i64, outcomes: &[bool]) -> BreakerSnapshot {
    for (i, ok) in outcomes.iter().enumerate() {
        s = record(s, t(start + i as i64), *ok, &P);
    }
    s
}

#[test]
fn opens_after_ten_consecutive_failures() {
    let nine = feed(BreakerSnapshot::default(), 0, &[false; 9]);
    assert_eq!(nine.state, BreakerState::Closed);
    assert_eq!(admit(&nine, t(10), &P), Admit::Yes);

    let ten = record(nine, t(9), false, &P);
    assert_eq!(ten.state, BreakerState::Open);
    assert_eq!(
        admit(&ten, t(10), &P),
        Admit::No {
            retry_after: Duration::from_secs(59)
        }
    );
}

#[test]
fn a_success_resets_the_consecutive_run() {
    let mut outcomes = vec![false; 9];
    outcomes.push(true);
    outcomes.extend([false; 9]);
    let s = feed(BreakerSnapshot::default(), 0, &outcomes);
    assert_eq!(s.state, BreakerState::Closed);
    assert_eq!(s.consecutive_failures, 9);
}

#[test]
fn opens_on_half_failure_rate_only_with_twenty_samples() {
    let pattern: Vec<bool> = (0..20).map(|i| i % 3 == 2).collect();
    let nineteen = feed(BreakerSnapshot::default(), 0, &pattern[..19]);
    assert_eq!(nineteen.state, BreakerState::Closed);
    assert_eq!(nineteen.window_total, 19);
    assert!(nineteen.window_failed * 2 > nineteen.window_total);

    let twenty = record(nineteen, t(19), pattern[19], &P);
    assert_eq!(twenty.state, BreakerState::Open);
}

#[test]
fn exactly_half_failures_do_not_open() {
    let alternating: Vec<bool> = (0..40).map(|i| i % 2 == 0).collect();
    let s = feed(BreakerSnapshot::default(), 0, &alternating);
    assert_eq!(s.state, BreakerState::Closed);
    assert_eq!(s.window_total, 40);
    assert_eq!(s.window_failed, 20);
}

#[test]
fn open_expiry_admits_exactly_one_probe() {
    let open = feed(BreakerSnapshot::default(), 0, &[false; 10]);
    let expiry = 9 + 60;
    assert!(matches!(admit(&open, t(expiry - 1), &P), Admit::No { .. }));
    assert_eq!(admit(&open, t(expiry), &P), Admit::Probe);

    let probing = begin_probe(open, t(expiry), &P);
    assert_eq!(probing.state, BreakerState::HalfOpen);
    assert_eq!(
        admit(&probing, t(expiry + 1), &P),
        Admit::No {
            retry_after: Duration::from_secs(59)
        }
    );
}

#[test]
fn a_lost_probe_lapses_after_its_lease() {
    let open = feed(BreakerSnapshot::default(), 0, &[false; 10]);
    let probing = begin_probe(open, t(69), &P);
    assert_eq!(admit(&probing, t(69 + 60), &P), Admit::Probe);
}

#[test]
fn begin_probe_leaves_a_closed_breaker_alone() {
    let closed = BreakerSnapshot::default();
    assert_eq!(begin_probe(closed, t(0), &P), closed);
}

#[test]
fn probe_success_closes_and_failure_reopens() {
    let open = feed(BreakerSnapshot::default(), 0, &[false; 10]);
    let probing = begin_probe(open, t(69), &P);

    let closed = record(probing, t(70), true, &P);
    assert_eq!(closed.state, BreakerState::Closed);
    assert_eq!(closed.consecutive_failures, 0);
    assert_eq!(closed.window_total, 0);
    assert_eq!(admit(&closed, t(71), &P), Admit::Yes);

    let reopened = record(probing, t(70), false, &P);
    assert_eq!(reopened.state, BreakerState::Open);
    assert_eq!(
        admit(&reopened, t(71), &P),
        Admit::No {
            retry_after: Duration::from_secs(59)
        }
    );
}

#[test]
fn results_arriving_while_open_do_not_extend_the_outage() {
    let open = feed(BreakerSnapshot::default(), 0, &[false; 10]);
    assert_eq!(record(open, t(20), false, &P), open);
    assert_eq!(record(open, t(20), true, &P), open);
}

#[test]
fn window_resets_after_five_minutes() {
    let pattern = [false, false, true];
    let outcomes: Vec<bool> = pattern.iter().cycle().take(15).copied().collect();
    let s = feed(BreakerSnapshot::default(), 0, &outcomes);
    assert_eq!(s.state, BreakerState::Closed);
    assert_eq!(s.window_total, 15);

    let later = record(s, t(299), false, &P);
    assert_eq!(later.window_total, 16);

    let reset = record(s, t(300), false, &P);
    assert_eq!(reset.window_total, 1);
    assert_eq!(reset.window_failed, 1);
    assert_eq!(reset.window_start, t(300));
}

#[test]
fn guardrail_breaker_needs_twenty_consecutive_failures_and_opens_for_thirty_seconds() {
    let g = GUARDRAIL_BREAKER;
    let mut s = BreakerSnapshot::default();
    for i in 0..19 {
        s = record(s, t(i), false, &g);
    }
    assert_eq!(s.state, BreakerState::Closed);
    let s = record(s, t(19), false, &g);
    assert_eq!(s.state, BreakerState::Open);
    assert_eq!(
        admit(&s, t(20), &g),
        Admit::No {
            retry_after: Duration::from_secs(29)
        }
    );
}
