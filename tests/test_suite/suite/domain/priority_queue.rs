//! The request priority queue rules (design §8.24.8).

use std::time::Duration;

use litellm_domain::router::priority_queue::{
    ARRIVAL_BITS, PriorityError, QueueLimits, QueueModel, Refusal, parse_priority, score,
};

fn limits(max_len: usize, max_per_principal: usize) -> QueueLimits {
    QueueLimits {
        max_len,
        max_per_principal,
        member_ttl: Duration::from_secs(60),
        poll: Duration::from_millis(50),
        default_priority: 5,
    }
}

const NOW_MS: u64 = 1_793_491_200_000;

#[test]
fn score_orders_by_priority_then_arrival() {
    assert!(score(0, NOW_MS + 9_000) < score(1, NOW_MS));
    assert!(score(1, NOW_MS) < score(1, NOW_MS + 1));
    assert!(score(254, NOW_MS) < score(255, 0));
    assert_eq!(score(2, 7), (2u64 << ARRIVAL_BITS) + 7);
    // A score stays exact as a double: the largest is below 2^53.
    assert!(score(255, NOW_MS) < (1 << 53));
}

#[test]
fn invalid_priority_uses_the_default_under_drop_params_else_400() {
    assert_eq!(parse_priority(None, 5, false), Ok(5));
    assert_eq!(parse_priority(Some("0"), 5, false), Ok(0));
    assert_eq!(parse_priority(Some("255"), 5, false), Ok(255));
    for raw in ["256", "-1", "1.5", "99999999999", "", " 3"] {
        assert_eq!(parse_priority(Some(raw), 5, true), Ok(5), "{raw:?}");
        assert_eq!(
            parse_priority(Some(raw), 5, false),
            Err(PriorityError::Invalid(raw.to_owned())),
            "{raw:?}"
        );
    }
}

#[test]
fn a_class_label_is_not_a_queue_priority() {
    // The request field also carries the admission class label (design §8.24.8).
    assert_eq!(parse_priority(Some("gold"), 5, false), Ok(5));
}

#[test]
fn the_group_bound_and_the_principal_bound_refuse_without_queueing() {
    let mut queue = QueueModel::default();
    let limits = limits(3, 2);
    assert_eq!(
        queue.enqueue("a", "p1", score(1, 1), NOW_MS, &limits),
        Ok(())
    );
    assert_eq!(
        queue.enqueue("b", "p1", score(1, 2), NOW_MS, &limits),
        Ok(())
    );
    assert_eq!(
        queue.enqueue("c", "p1", score(0, 3), NOW_MS, &limits),
        Err(Refusal::PrincipalFull)
    );
    assert_eq!(
        queue.enqueue("d", "p2", score(1, 4), NOW_MS, &limits),
        Ok(())
    );
    assert_eq!(
        queue.enqueue("e", "p3", score(0, 5), NOW_MS, &limits),
        Err(Refusal::GroupFull)
    );
    assert_eq!(queue.len(NOW_MS), 3);
    assert_eq!(queue.rank("c", NOW_MS), None);
    assert_eq!(queue.rank("e", NOW_MS), None);
}

#[test]
fn one_principal_cannot_starve_others_beyond_its_cap() {
    let mut queue = QueueModel::default();
    let limits = limits(100, 3);
    let mut accepted = 0;
    for n in 0..50u64 {
        if queue
            .enqueue(&format!("hog-{n}"), "hog", score(0, n), NOW_MS, &limits)
            .is_ok()
        {
            accepted += 1;
        }
    }
    assert_eq!(accepted, 3);
    // Another tenant at a worse priority still gets a place and is at most 3 entries from the head.
    assert_eq!(
        queue.enqueue("other", "other", score(200, 99), NOW_MS, &limits),
        Ok(())
    );
    assert_eq!(queue.rank("other", NOW_MS), Some(3));
}

#[test]
fn lower_priority_number_is_ranked_first_then_earlier_arrival() {
    let mut queue = QueueModel::default();
    let limits = limits(10, 10);
    queue
        .enqueue("late-high", "p", score(0, 20), NOW_MS, &limits)
        .unwrap();
    queue
        .enqueue("early-low", "p", score(9, 1), NOW_MS, &limits)
        .unwrap();
    queue
        .enqueue("early-high", "q", score(0, 10), NOW_MS, &limits)
        .unwrap();
    assert_eq!(queue.rank("early-high", NOW_MS), Some(0));
    assert_eq!(queue.rank("late-high", NOW_MS), Some(1));
    assert_eq!(queue.rank("early-low", NOW_MS), Some(2));
    queue.remove("early-high");
    assert_eq!(queue.rank("late-high", NOW_MS), Some(0));
}

#[test]
fn crashed_instance_members_expire_by_ttl() {
    let mut queue = QueueModel::default();
    let limits = limits(2, 2);
    queue
        .enqueue("gone", "p", score(0, 1), NOW_MS, &limits)
        .unwrap();
    queue
        .enqueue("live", "p", score(1, 1), NOW_MS, &limits)
        .unwrap();
    let later = NOW_MS + 60_000;
    assert_eq!(queue.rank("gone", later), None);
    assert_eq!(queue.len(later), 0);
    // Expired entries free their places for the bounds.
    assert_eq!(
        queue.enqueue("fresh", "p", score(0, 2), later, &limits),
        Ok(())
    );
}
