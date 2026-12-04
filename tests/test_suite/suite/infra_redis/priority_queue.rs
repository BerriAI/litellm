//! The request priority queue on Redis (design §8.24.8): order, bounds, expiry and the wake-up
//! across two clients standing for two instances.

use std::time::Duration;

use futures_util::StreamExt;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::priority_queue::{QueueLimits, Refusal, score};
use litellm_infra_redis::{KeySpace, RedisPriorityQueue};
use litellm_ports::priority_queue::{PriorityQueue, QueueEntry};
use litellm_test_suite::redis::TestRedis;
use ulid::Ulid;

use super::limiter::connect;

fn limits(max_len: usize, max_per_principal: usize, ttl: Duration) -> QueueLimits {
    QueueLimits {
        max_len,
        max_per_principal,
        member_ttl: ttl,
        poll: Duration::from_millis(50),
        default_priority: 0,
    }
}

fn entry(group: ModelGroupId, member: &str, principal: &str) -> QueueEntry {
    QueueEntry {
        group,
        member: member.to_owned(),
        principal: principal.to_owned(),
    }
}

async fn instance(t: &TestRedis) -> RedisPriorityQueue {
    RedisPriorityQueue::new(connect(t).await, KeySpace::new(t.prefix()))
}

#[tokio::test]
async fn lower_priority_number_is_served_first_when_a_deployment_recovers() {
    let t = TestRedis::new("pq_order").unwrap();
    let (a, b) = (instance(&t).await, instance(&t).await);
    let group = ModelGroupId::new(Ulid::new());
    let l = limits(10, 10, Duration::from_secs(60));
    let low = entry(group, "low", "p1");
    let high = entry(group, "high", "p2");
    assert_eq!(a.enqueue(&low, score(9, 1), &l).await.unwrap(), Ok(()));
    assert_eq!(b.enqueue(&high, score(0, 2), &l).await.unwrap(), Ok(()));
    // Both instances see the same order.
    assert_eq!(a.rank(&high).await.unwrap(), Some(0));
    assert_eq!(b.rank(&low).await.unwrap(), Some(1));
    b.remove(&high).await.unwrap();
    assert_eq!(a.rank(&low).await.unwrap(), Some(0));
    assert_eq!(a.rank(&high).await.unwrap(), None);
}

#[tokio::test]
async fn group_queue_cap_and_per_principal_cap_reject_without_enqueueing() {
    let t = TestRedis::new("pq_caps").unwrap();
    let q = instance(&t).await;
    let group = ModelGroupId::new(Ulid::new());
    let l = limits(3, 2, Duration::from_secs(60));
    for (member, principal, expected) in [
        ("a", "p1", Ok(())),
        ("b", "p1", Ok(())),
        ("c", "p1", Err(Refusal::PrincipalFull)),
        ("d", "p2", Ok(())),
        ("e", "p3", Err(Refusal::GroupFull)),
    ] {
        let e = entry(group, member, principal);
        assert_eq!(
            q.enqueue(&e, score(1, 1), &l).await.unwrap(),
            expected,
            "{member}"
        );
    }
    for member in ["c", "e"] {
        assert_eq!(q.rank(&entry(group, member, "x")).await.unwrap(), None);
    }
}

#[tokio::test]
async fn one_principal_cannot_starve_others_beyond_its_cap() {
    let t = TestRedis::new("pq_starve").unwrap();
    let q = instance(&t).await;
    let group = ModelGroupId::new(Ulid::new());
    let l = limits(100, 3, Duration::from_secs(60));
    let mut accepted = 0;
    for n in 0..20 {
        let e = entry(group, &format!("hog-{n}"), "hog");
        if q.enqueue(&e, score(0, n), &l).await.unwrap().is_ok() {
            accepted += 1;
        }
    }
    assert_eq!(accepted, 3);
    let other = entry(group, "other", "other");
    assert_eq!(q.enqueue(&other, score(200, 1), &l).await.unwrap(), Ok(()));
    assert_eq!(q.rank(&other).await.unwrap(), Some(3));
}

#[tokio::test]
async fn crashed_instance_members_expire_by_ttl() {
    let t = TestRedis::new("pq_ttl").unwrap();
    let q = instance(&t).await;
    let group = ModelGroupId::new(Ulid::new());
    let l = limits(1, 1, Duration::from_millis(200));
    let gone = entry(group, "gone", "p");
    assert_eq!(q.enqueue(&gone, score(0, 1), &l).await.unwrap(), Ok(()));
    let blocked = entry(group, "next", "q");
    assert_eq!(
        q.enqueue(&blocked, score(0, 2), &l).await.unwrap(),
        Err(Refusal::GroupFull)
    );
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(q.rank(&gone).await.unwrap(), None);
    // The expired entry no longer holds the group's only place.
    assert_eq!(q.enqueue(&blocked, score(0, 2), &l).await.unwrap(), Ok(()));
}

#[tokio::test]
async fn wake_notification_is_delivered_across_instances() {
    let t = TestRedis::new("pq_wake").unwrap();
    let (waiter, notifier) = (instance(&t).await, instance(&t).await);
    let group = ModelGroupId::new(Ulid::new());
    let other = ModelGroupId::new(Ulid::new());
    let mut wakes = waiter.subscribe(group).await;
    // The subscription is live once the first publish after it is seen; publish until it is.
    let mut seen = false;
    for _ in 0..50 {
        notifier.notify(other).await;
        notifier.notify(group).await;
        if tokio::time::timeout(Duration::from_millis(100), wakes.next())
            .await
            .is_ok_and(|message| message == Some(()))
        {
            seen = true;
            break;
        }
    }
    assert!(
        seen,
        "a notification of the group reached the other instance"
    );
}
