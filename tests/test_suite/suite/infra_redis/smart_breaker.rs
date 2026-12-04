//! The classifier breaker on Redis (design §8.24.3, D9): the single recovery probe across
//! concurrent callers, the generation guard against stale completions, and per-organization,
//! per-profile, per-group state. The scenarios mirror the domain breaker's transitions.

use std::sync::Arc;

use litellm_domain::router::health::HealthState;
use litellm_domain::smart_routing::complexity::breaker::{BreakerState, Permit};
use litellm_infra_redis::{BreakerKey, KeySpace, RedisSmartBreaker};
use litellm_test_suite::redis::TestRedis;

use super::limiter::connect;

const COOL: u64 = 30_000;

async fn breaker(case: &str) -> (Arc<RedisSmartBreaker>, TestRedis) {
    let redis = TestRedis::new(case).unwrap();
    let breaker = RedisSmartBreaker::new(connect(&redis).await, KeySpace::new(redis.prefix()));
    (Arc::new(breaker), redis)
}

fn key(org: &str, profile: &str, group: &str) -> BreakerKey {
    BreakerKey {
        org: org.to_owned(),
        profile: profile.to_owned(),
        classifier_group: group.to_owned(),
    }
}

#[tokio::test]
async fn breaker_opens_after_a_timeout_cools_30s_and_half_open_lets_exactly_one_probe_through() {
    let (breaker, _redis) = breaker("smart_breaker_probe").await;
    let k = key("org-a", "profile-1", "classifier");
    // Closed: a permit of generation 0. A failure that is not a timeout leaves it closed.
    let permit = breaker.acquire(&k, 1_000).await.unwrap().unwrap();
    assert_eq!(permit, Permit { generation: 0 });
    assert!(
        !breaker
            .record_failure(&k, permit, false, 1_000, COOL)
            .await
            .unwrap()
    );
    assert!(breaker.acquire(&k, 1_001).await.unwrap().is_some());
    // A timeout opens it for the cooldown.
    assert!(
        breaker
            .record_failure(&k, permit, true, 1_000, COOL)
            .await
            .unwrap()
    );
    assert_eq!(breaker.acquire(&k, 1_000 + COOL - 1).await.unwrap(), None);
    // After the cooldown 32 concurrent callers race: exactly one gets the probe.
    let mut tasks = Vec::new();
    for _ in 0..32 {
        let breaker = Arc::clone(&breaker);
        let k = k.clone();
        tasks.push(tokio::spawn(async move {
            breaker.acquire(&k, 1_000 + COOL).await.unwrap()
        }));
    }
    let mut granted = Vec::new();
    for task in tasks {
        if let Some(permit) = task.await.unwrap() {
            granted.push(permit);
        }
    }
    assert_eq!(granted, vec![Permit { generation: 1 }]);
    // While the probe is out nobody else passes.
    assert_eq!(breaker.acquire(&k, 1_000 + COOL + 1).await.unwrap(), None);
}

#[tokio::test]
async fn probe_result_closes_or_reopens_and_stale_permits_do_nothing() {
    let (breaker, _redis) = breaker("smart_breaker_result").await;
    let k = key("org-a", "profile-1", "classifier");
    let first = breaker.acquire(&k, 0).await.unwrap().unwrap();
    breaker
        .record_failure(&k, first, true, 0, COOL)
        .await
        .unwrap();
    let probe = breaker.acquire(&k, COOL).await.unwrap().unwrap();
    assert_eq!(probe.generation, 1);
    // The permit of the generation before the trip cannot close or reopen it.
    assert!(!breaker.record_success(&k, first).await.unwrap());
    assert!(
        !breaker
            .record_failure(&k, first, true, COOL, COOL)
            .await
            .unwrap()
    );
    // The probe failing reopens it from the failure time in generation 2, timeout or not.
    assert!(
        breaker
            .record_failure(&k, probe, false, COOL + 5, COOL)
            .await
            .unwrap()
    );
    assert_eq!(
        breaker.acquire(&k, COOL + 5 + COOL - 1).await.unwrap(),
        None
    );
    let second_probe = breaker.acquire(&k, COOL + 5 + COOL).await.unwrap().unwrap();
    assert_eq!(second_probe.generation, 2);
    // The probe succeeding closes it, and a success while closed does nothing.
    assert!(breaker.record_success(&k, second_probe).await.unwrap());
    assert!(!breaker.record_success(&k, second_probe).await.unwrap());
    assert_eq!(
        breaker.acquire(&k, 0).await.unwrap(),
        Some(Permit { generation: 2 })
    );
}

#[tokio::test]
async fn breaker_state_is_per_profile_and_classifier_group_and_isolated_per_org() {
    let (breaker, _redis) = breaker("smart_breaker_scope").await;
    let tripped = key("org-a", "profile-1", "classifier");
    let permit = breaker.acquire(&tripped, 0).await.unwrap().unwrap();
    breaker
        .record_failure(&tripped, permit, true, 0, COOL)
        .await
        .unwrap();
    assert_eq!(breaker.acquire(&tripped, 1).await.unwrap(), None);
    for other in [
        key("org-b", "profile-1", "classifier"),
        key("org-a", "profile-2", "classifier"),
        key("org-a", "profile-1", "other-classifier"),
    ] {
        assert_eq!(
            breaker.acquire(&other, 1).await.unwrap(),
            Some(Permit { generation: 0 }),
            "{other:?}"
        );
    }
    // The key carries the organization in its hash tag and nothing else of the others.
    let name = breaker.key(&tripped);
    assert!(name.contains("{org:org-a}"));
    assert!(!name.contains("org-b"));
}

#[tokio::test]
async fn redis_script_and_domain_breaker_agree_on_a_scripted_sequence() {
    let (breaker, _redis) = breaker("smart_breaker_equivalence").await;
    let k = key("org-a", "profile-1", "classifier");
    let mut domain = BreakerState::default();
    // timeout, early acquire, probe, probe failure, probe, success.
    let steps: [(&str, u64); 6] = [
        ("fail_timeout", 100),
        ("acquire", 100 + COOL - 1),
        ("acquire", 100 + COOL),
        ("fail_probe", 100 + COOL + 10),
        ("acquire", 100 + COOL + 10 + COOL),
        ("success_probe", 100 + COOL + 10 + COOL),
    ];
    let mut permit: Option<Permit> = None;
    let mut redis_permit: Option<Permit> = None;
    for (action, now) in steps {
        match action {
            "fail_timeout" => {
                let (d, p) = domain.acquire(now);
                let r = breaker.acquire(&k, now).await.unwrap();
                assert_eq!(p, r);
                domain = domain.record_failure(p.unwrap(), true, now, COOL);
                breaker
                    .record_failure(&k, r.unwrap(), true, now, COOL)
                    .await
                    .unwrap();
                let _ = d;
            }
            "acquire" => {
                let (next, p) = domain.acquire(now);
                domain = next;
                let r = breaker.acquire(&k, now).await.unwrap();
                assert_eq!(p, r, "at {now}");
                permit = p.or(permit);
                redis_permit = r.or(redis_permit);
            }
            "fail_probe" => {
                domain = domain.record_failure(permit.unwrap(), false, now, COOL);
                breaker
                    .record_failure(&k, redis_permit.unwrap(), false, now, COOL)
                    .await
                    .unwrap();
            }
            _ => {
                let before = domain;
                domain = domain.record_success(permit.unwrap());
                let closed = breaker
                    .record_success(&k, redis_permit.unwrap())
                    .await
                    .unwrap();
                assert_eq!(closed, before.health != domain.health);
            }
        }
    }
    assert_eq!(domain.health, HealthState::Healthy);
    assert_eq!(
        breaker.acquire(&k, 0).await.unwrap(),
        Some(Permit {
            generation: domain.generation
        })
    );
}

#[tokio::test]
async fn a_released_probe_is_handed_to_the_next_caller_without_a_penalty() {
    let (breaker, _redis) = breaker("smart_breaker_release").await;
    let k = key("org-a", "profile-1", "classifier");
    let permit = breaker.acquire(&k, 0).await.unwrap().unwrap();
    // Closed: a release changes nothing.
    assert!(!breaker.release(&k, permit).await.unwrap());
    assert!(
        breaker
            .record_failure(&k, permit, true, 1_000, COOL)
            .await
            .unwrap()
    );
    let probe = breaker.acquire(&k, 1_000 + COOL).await.unwrap().unwrap();
    assert_eq!(breaker.acquire(&k, 1_000 + COOL).await.unwrap(), None);
    // A stale permit does not release the probe of the current generation.
    assert!(!breaker.release(&k, permit).await.unwrap());
    assert!(breaker.release(&k, probe).await.unwrap());
    let next = breaker.acquire(&k, 1_000 + COOL).await.unwrap();
    assert_eq!(
        next,
        Some(probe),
        "the next caller is the probe, in the same generation"
    );
}
