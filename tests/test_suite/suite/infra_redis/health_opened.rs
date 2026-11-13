//! `HealthStore::report` and the cooldowns it opens (plan Task 33): a `Healthy -> CoolingDown`
//! transition is returned to the one caller whose own update made it, so counting the returned
//! openings counts each cooldown once across every instance.

use std::time::Duration;

use futures_util::future::join;
use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_domain::router::cooldown::{FailureClass, MinuteStats};
use litellm_domain::router::health::HealthState;
use litellm_infra_redis::{KeySpace, RedisHealthStore};
use litellm_ports::health::{
    BreakerScope, CooldownOpened, FailureSample, HealthKey, HealthReport, HealthStore, ProbeResult,
};
use litellm_test_suite::redis::TestRedis;
use ulid::Ulid;

use super::limiter::{away_from_window_end, connect, redis_now_ms};

const COOLDOWN_MS: u64 = 300;
const PAST_COOLDOWN: Duration = Duration::from_millis(500);
const PROBE_TTL: Duration = Duration::from_secs(30);

async fn store(t: &TestRedis) -> RedisHealthStore {
    RedisHealthStore::new(connect(t).await, KeySpace::new(t.prefix()))
}

fn deployment() -> DeploymentId {
    DeploymentId::new(Ulid::new())
}

fn key(d: DeploymentId, org: Option<OrgId>) -> HealthKey {
    HealthKey {
        deployment: d,
        captured: None,
        org,
    }
}

fn failures(
    k: HealthKey,
    requests: u64,
    failures: u64,
    status: u16,
    class: FailureClass,
) -> HealthReport {
    HealthReport {
        key: k,
        delta: MinuteStats { requests, failures },
        tokens: 0,
        failures: vec![FailureSample {
            status,
            class,
            single: false,
            lone: false,
            allowed_fails: None,
            cooldown_ms: COOLDOWN_MS,
        }],
        probe: None,
    }
}

fn rate_limited(k: HealthKey) -> HealthReport {
    failures(k, 1, 1, 429, FailureClass::RateLimited)
}

fn probe(k: HealthKey, result: ProbeResult) -> HealthReport {
    HealthReport {
        key: k,
        delta: MinuteStats {
            requests: 0,
            failures: 0,
        },
        tokens: 0,
        failures: Vec::new(),
        probe: Some(result),
    }
}

async fn report(store: &RedisHealthStore, report: HealthReport) -> Vec<CooldownOpened> {
    store.report(&[report]).await.unwrap()
}

#[tokio::test]
async fn report_returns_one_opened_per_transition() {
    let t = TestRedis::new("health_opened_once").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    for _ in 0..8 {
        let d = deployment();
        let k = key(d, None);
        let before = redis_now_ms(&mut conn).await;
        let (first, second) = join(
            report(&store, rate_limited(k.clone())),
            report(&store, rate_limited(k.clone())),
        )
        .await;
        let after = redis_now_ms(&mut conn).await;

        let opened: Vec<&CooldownOpened> = first.iter().chain(&second).collect();
        assert_eq!(opened.len(), 1, "{first:?} {second:?}");
        assert_eq!(opened[0].key, k);
        assert_eq!(opened[0].scope, BreakerScope::Total);
        assert!(
            (before + COOLDOWN_MS..=after + COOLDOWN_MS).contains(&opened[0].until_ms),
            "{} not in {before}..={after} + cooldown",
            opened[0].until_ms
        );

        let again = report(&store, rate_limited(k)).await;
        assert!(
            again.is_empty(),
            "a trip while cooling down opens nothing: {again:?}"
        );
    }
}

#[tokio::test]
async fn probing_to_cooling_down_is_not_a_new_open() {
    let t = TestRedis::new("health_opened_probe").unwrap();
    let store = store(&t).await;
    let d = deployment();
    let k = key(d, None);
    assert_eq!(report(&store, rate_limited(k.clone())).await.len(), 1);

    tokio::time::sleep(PAST_COOLDOWN).await;
    assert!(store.try_probe(&k, PROBE_TTL).await.unwrap());
    let failed = report(
        &store,
        probe(
            k.clone(),
            ProbeResult::Failed {
                cooldown_ms: COOLDOWN_MS,
            },
        ),
    )
    .await;

    assert!(failed.is_empty(), "{failed:?}");
    assert!(matches!(
        store.snapshot(&[k]).await.unwrap()[0],
        HealthState::CoolingDown { .. }
    ));
}

#[tokio::test]
async fn a_recovered_deployment_that_trips_again_opens_again() {
    let t = TestRedis::new("health_opened_again").unwrap();
    let store = store(&t).await;
    let d = deployment();
    let k = key(d, None);
    assert_eq!(report(&store, rate_limited(k.clone())).await.len(), 1);

    tokio::time::sleep(PAST_COOLDOWN).await;
    assert!(store.try_probe(&k, PROBE_TTL).await.unwrap());
    let succeeded = report(&store, probe(k.clone(), ProbeResult::Succeeded)).await;
    assert!(succeeded.is_empty(), "{succeeded:?}");
    assert_eq!(
        store.snapshot(std::slice::from_ref(&k)).await.unwrap()[0],
        HealthState::Healthy
    );

    assert_eq!(report(&store, rate_limited(k)).await.len(), 1);
}

#[tokio::test]
async fn an_organization_only_cooldown_names_that_organization() {
    let t = TestRedis::new("health_opened_org").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    away_from_window_end(&mut conn).await;
    let d = deployment();
    let org_a = OrgId::new(Ulid::new());
    let org_b = OrgId::new(Ulid::new());

    let quiet = report(
        &store,
        failures(key(d, Some(org_b)), 3, 3, 500, FailureClass::Server),
    )
    .await;
    assert!(quiet.is_empty(), "{quiet:?}");
    let opened = report(
        &store,
        failures(key(d, Some(org_a)), 17, 17, 500, FailureClass::Server),
    )
    .await;

    assert_eq!(opened.len(), 1, "{opened:?}");
    assert_eq!(opened[0].scope, BreakerScope::Org(org_a));
    assert_eq!(opened[0].key, key(d, Some(org_a)));
}
