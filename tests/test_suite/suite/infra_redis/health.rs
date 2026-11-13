//! `RedisHealthStore` (plan Task 15): the stored breaker states against the domain transition
//! tables, the single probe right, tenant and wildcard scopes, the limiter's pressure counter and
//! the affinity map, on the shared Redis under the case prefix.

use std::time::{Duration, Instant};

use futures_util::future::join_all;
use litellm_domain::ids::{ApiKeyId, DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::cooldown::{
    AllowedFails, CooldownInput, FailureClass, MinuteStats, should_cooldown,
};
use litellm_domain::router::health::{HealthEvent, HealthState, transition};
use litellm_infra_redis::limiter::keys::pressure_key;
use litellm_infra_redis::{KeySpace, RedisHealthStore};
use litellm_ports::health::{
    FailureSample, HealthError, HealthKey, HealthReport, HealthStore, ProbeResult,
    affinity_digest_hex,
};
use litellm_ports::limits::RateLimiter;
use litellm_test_suite::redis::TestRedis;
use redis::aio::MultiplexedConnection;
use ulid::Ulid;

use super::limiter::{PERMIT_TTL, away_from_window_end, connect, limiter, redis_now_ms, window};

const COOLDOWN_MS: u64 = 5_000;
const PROBE_TTL: Duration = Duration::from_secs(30);

async fn store(t: &TestRedis) -> RedisHealthStore {
    RedisHealthStore::new(connect(t).await, KeySpace::new(t.prefix()))
}

fn deployment() -> DeploymentId {
    DeploymentId::new(Ulid::new())
}

fn key(d: DeploymentId) -> HealthKey {
    HealthKey {
        deployment: d,
        captured: None,
        org: None,
    }
}

fn sample(status: u16, class: FailureClass, single: bool) -> FailureSample {
    FailureSample {
        status,
        class,
        single,
        lone: single,
        allowed_fails: None,
        cooldown_ms: COOLDOWN_MS,
    }
}

fn failure_report(k: HealthKey, requests: u64, failures: u64, s: FailureSample) -> HealthReport {
    HealthReport {
        key: k,
        delta: MinuteStats { requests, failures },
        tokens: 0,
        failures: vec![s],
        probe: None,
    }
}

fn state_key(t: &TestRedis, d: DeploymentId) -> String {
    format!("{}hs:{{deployment:{d}}}:state", t.prefix())
}

fn probe_key(t: &TestRedis, d: DeploymentId) -> String {
    format!("{}probe:{{deployment:{d}}}", t.prefix())
}

async fn seed(conn: &mut MultiplexedConnection, t: &TestRedis, d: DeploymentId, s: HealthState) {
    let (code, until) = match s {
        HealthState::Healthy => return,
        HealthState::CoolingDown { until_ms } => (1, until_ms),
        HealthState::Probing => (2, 0),
    };
    redis::cmd("HSET")
        .arg(state_key(t, d))
        .arg("s")
        .arg(code)
        .arg("until")
        .arg(until)
        .arg("cd")
        .arg(COOLDOWN_MS)
        .query_async::<()>(conn)
        .await
        .unwrap();
}

async fn raw_state(
    conn: &mut MultiplexedConnection,
    t: &TestRedis,
    d: DeploymentId,
) -> HealthState {
    let fields: Vec<Option<u64>> = redis::cmd("HMGET")
        .arg(state_key(t, d))
        .arg("s")
        .arg("until")
        .query_async(conn)
        .await
        .unwrap();
    match (fields[0], fields[1]) {
        (None | Some(0), _) => HealthState::Healthy,
        (Some(1), Some(until_ms)) => HealthState::CoolingDown { until_ms },
        (Some(2), _) => HealthState::Probing,
        other => panic!("unexpected stored state {other:?}"),
    }
}

async fn exists(conn: &mut MultiplexedConnection, key: &str) -> bool {
    redis::cmd("EXISTS")
        .arg(key)
        .query_async::<u64>(conn)
        .await
        .unwrap()
        == 1
}

/// Whether `got` is what domain gives for the event built at some instant in `lo..=hi`
/// (Redis `TIME` inside the script is not known to the millisecond).
fn assert_in_bracket(
    got: HealthState,
    from: HealthState,
    event_at: impl Fn(u64) -> HealthEvent,
    lo: u64,
    hi: u64,
    what: &str,
) {
    match (
        transition(&from, &event_at(lo)),
        transition(&from, &event_at(hi)),
    ) {
        (
            Ok(HealthState::CoolingDown { until_ms: a }),
            Ok(HealthState::CoolingDown { until_ms: b }),
        ) => {
            let HealthState::CoolingDown { until_ms } = got else {
                panic!("{what}: expected a cooldown, got {got:?}");
            };
            assert!(
                (a..=b).contains(&until_ms),
                "{what}: {until_ms} not in {a}..={b}"
            );
        }
        (Ok(a), Ok(b)) => {
            assert_eq!(a, b, "{what}");
            assert_eq!(got, a, "{what}");
        }
        (Err(_), Err(_)) => assert_eq!(got, from, "{what}: an illegal event must keep the state"),
        (a, b) => panic!("{what}: the event is legal at one end only: {a:?} {b:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn row(
    status: u16,
    class: FailureClass,
    single: bool,
    requests: u64,
    failures: u64,
    allowed_fails: Option<AllowedFails>,
    lone: bool,
) -> CooldownInput {
    CooldownInput {
        status,
        class,
        single,
        lone,
        allowed_fails,
        minute: MinuteStats { requests, failures },
    }
}

/// The P0 cooldown rule table (suite `domain::router`), less the `u64::MAX` rows that Lua
/// doubles cannot hold, plus rows with an `allowed_fails` policy.
fn cooldown_rows() -> Vec<CooldownInput> {
    use FailureClass as F;
    let plain = |status, class, single, requests, failures| {
        row(status, class, single, requests, failures, None, single)
    };
    let policy = |limit, configured| {
        Some(AllowedFails {
            limit,
            configured_for_class: configured,
        })
    };
    vec![
        plain(402, F::PaymentRequired, true, 1, 1),
        plain(402, F::PaymentRequired, false, 1, 1),
        plain(429, F::RateLimited, false, 1, 1),
        plain(429, F::RateLimited, true, 3, 1),
        plain(500, F::Server, true, 1000, 1000),
        plain(500, F::Server, true, 999, 999),
        plain(500, F::Server, true, 1000, 999),
        plain(500, F::Server, false, 10, 6),
        plain(500, F::Server, false, 10, 5),
        plain(500, F::Server, false, 5, 3),
        plain(500, F::Server, false, 4, 3),
        plain(500, F::Server, true, 10, 6),
        plain(500, F::Server, false, 0, 0),
        plain(401, F::Auth, true, 1, 1),
        plain(404, F::NotFound, false, 1, 1),
        plain(400, F::BadRequest, false, 10, 10),
        plain(403, F::Other, false, 10, 10),
        plain(409, F::Other, false, 10, 10),
        plain(413, F::PayloadTooLarge, false, 10, 10),
        plain(503, F::GatewayConnection, false, 10, 10),
        plain(399, F::Other, true, 1, 1),
        plain(500, F::Server, false, 10, 10),
        plain(408, F::Timeout, true, 1, 1),
        plain(503, F::Server, true, 1, 1),
        row(500, F::Server, true, 10, 3, policy(Some(2), false), true),
        row(500, F::Server, true, 10, 3, policy(Some(2), true), true),
        row(500, F::Server, true, 10, 2, policy(Some(2), true), true),
        row(500, F::Server, false, 10, 3, policy(Some(2), false), false),
        row(500, F::Server, false, 10, 9, policy(None, true), false),
    ]
}

#[tokio::test]
async fn lua_matches_domain_table() {
    let t = TestRedis::new("health_rules").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    away_from_window_end(&mut conn).await;
    for (i, input) in cooldown_rows().into_iter().enumerate() {
        let d = deployment();
        let sample = FailureSample {
            status: input.status,
            class: input.class,
            single: input.single,
            lone: input.lone,
            allowed_fails: input.allowed_fails,
            cooldown_ms: COOLDOWN_MS,
        };
        let before = redis_now_ms(&mut conn).await;
        store
            .report(&[failure_report(
                key(d),
                input.minute.requests,
                input.minute.failures,
                sample,
            )])
            .await
            .unwrap();
        let after = redis_now_ms(&mut conn).await;
        let got = store.snapshot(&[key(d)]).await.unwrap()[0];
        let what = format!("row {i}: {input:?}");
        if should_cooldown(&input) {
            assert_in_bracket(
                got,
                HealthState::Healthy,
                |now_ms| HealthEvent::Trip {
                    now_ms,
                    cooldown_ms: COOLDOWN_MS,
                },
                before,
                after,
                &what,
            );
        } else {
            assert_eq!(got, HealthState::Healthy, "{what}");
        }
        assert_eq!(got, raw_state(&mut conn, &t, d).await, "{what}");
    }
}

#[derive(Debug, Clone, Copy)]
enum Op {
    Trip,
    Grant,
    Succeed,
    Fail,
    Expire,
}

async fn run(store: &RedisHealthStore, d: DeploymentId, op: Op) {
    let probe_report = |probe| HealthReport {
        key: key(d),
        delta: MinuteStats {
            requests: 1,
            failures: 0,
        },
        tokens: 0,
        failures: Vec::new(),
        probe: Some(probe),
    };
    match op {
        Op::Trip => drop(
            store
                .report(&[failure_report(
                    key(d),
                    1,
                    1,
                    sample(429, FailureClass::RateLimited, false),
                )])
                .await
                .unwrap(),
        ),
        Op::Grant => drop(store.try_probe(&key(d), PROBE_TTL).await.unwrap()),
        Op::Succeed => drop(
            store
                .report(&[probe_report(ProbeResult::Succeeded)])
                .await
                .unwrap(),
        ),
        Op::Fail => drop(
            store
                .report(&[probe_report(ProbeResult::Failed {
                    cooldown_ms: COOLDOWN_MS,
                })])
                .await
                .unwrap(),
        ),
        Op::Expire => drop(store.snapshot(&[key(d)]).await.unwrap()),
    }
}

#[tokio::test]
async fn lua_matches_domain_transition_table() {
    let t = TestRedis::new("health_transitions").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    for op in [Op::Trip, Op::Grant, Op::Succeed, Op::Fail, Op::Expire] {
        let t0 = redis_now_ms(&mut conn).await;
        let states = [
            HealthState::Healthy,
            HealthState::CoolingDown {
                until_ms: t0 + 3_600_000,
            },
            HealthState::CoolingDown {
                until_ms: t0 - 10_000,
            },
            HealthState::Probing,
        ];
        for from in states {
            let d = deployment();
            seed(&mut conn, &t, d, from).await;
            run(&store, d, op).await;
            let t1 = redis_now_ms(&mut conn).await;
            let event_at = |now_ms| match op {
                Op::Trip => HealthEvent::Trip {
                    now_ms,
                    cooldown_ms: COOLDOWN_MS,
                },
                Op::Grant => HealthEvent::ProbeGranted { now_ms },
                Op::Succeed => HealthEvent::ProbeSucceeded,
                Op::Fail => HealthEvent::ProbeFailed {
                    now_ms,
                    cooldown_ms: COOLDOWN_MS,
                },
                Op::Expire => HealthEvent::ProbeExpired {
                    now_ms,
                    cooldown_ms: COOLDOWN_MS,
                },
            };
            let got = raw_state(&mut conn, &t, d).await;
            assert_in_bracket(
                got,
                from,
                event_at,
                t0,
                t1,
                &format!("{op:?} from {from:?}"),
            );
        }
    }
}

#[tokio::test]
async fn only_one_probe_after_open_expires() {
    let t = TestRedis::new("health_probe").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    let d = deployment();
    let now = redis_now_ms(&mut conn).await;
    seed(
        &mut conn,
        &t,
        d,
        HealthState::CoolingDown { until_ms: now - 1 },
    )
    .await;

    let k = key(d);
    let wins = join_all((0..16).map(|_| store.try_probe(&k, PROBE_TTL)))
        .await
        .into_iter()
        .map(Result::unwrap)
        .filter(|won| *won)
        .count();
    assert_eq!(wins, 1);
    assert_eq!(raw_state(&mut conn, &t, d).await, HealthState::Probing);
    assert!(exists(&mut conn, &probe_key(&t, d)).await);
    assert!(!store.try_probe(&k, PROBE_TTL).await.unwrap());
}

#[tokio::test]
async fn probe_is_refused_before_the_cooldown_ends_and_while_healthy() {
    let t = TestRedis::new("health_probe_early").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    let cooling = deployment();
    let now = redis_now_ms(&mut conn).await;
    seed(
        &mut conn,
        &t,
        cooling,
        HealthState::CoolingDown {
            until_ms: now + 3_600_000,
        },
    )
    .await;

    assert!(!store.try_probe(&key(cooling), PROBE_TTL).await.unwrap());
    assert!(
        !store
            .try_probe(&key(deployment()), PROBE_TTL)
            .await
            .unwrap()
    );
    assert!(!exists(&mut conn, &probe_key(&t, cooling)).await);
}

#[tokio::test]
async fn a_lapsed_probe_right_returns_to_cooling_down() {
    let t = TestRedis::new("health_probe_lapse").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    let d = deployment();
    let now = redis_now_ms(&mut conn).await;
    seed(
        &mut conn,
        &t,
        d,
        HealthState::CoolingDown { until_ms: now - 1 },
    )
    .await;
    assert!(
        store
            .try_probe(&key(d), Duration::from_millis(50))
            .await
            .unwrap()
    );
    assert_eq!(
        store.snapshot(&[key(d)]).await.unwrap()[0],
        HealthState::Probing
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let state = store.snapshot(&[key(d)]).await.unwrap()[0];
        if let HealthState::CoolingDown { until_ms } = state {
            assert!(until_ms > now);
            return;
        }
        assert!(Instant::now() < deadline, "the probe right never lapsed");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn a_probe_failure_reopens_and_releases_the_right_for_the_next_cooldown() {
    let t = TestRedis::new("health_probe_fail").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    let d = deployment();
    let now = redis_now_ms(&mut conn).await;
    seed(
        &mut conn,
        &t,
        d,
        HealthState::CoolingDown { until_ms: now - 1 },
    )
    .await;
    assert!(store.try_probe(&key(d), PROBE_TTL).await.unwrap());
    run(&store, d, Op::Fail).await;

    assert!(matches!(
        raw_state(&mut conn, &t, d).await,
        HealthState::CoolingDown { .. }
    ));
    assert!(!exists(&mut conn, &probe_key(&t, d)).await);
}

#[tokio::test]
async fn tenant_attributed_failures_scope_to_org() {
    let t = TestRedis::new("health_tenant").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    away_from_window_end(&mut conn).await;
    let d = deployment();
    let org_a = OrgId::new(Ulid::new());
    let org_b = OrgId::new(Ulid::new());
    let of = |org| HealthKey {
        deployment: d,
        captured: None,
        org: Some(org),
    };
    let server = sample(500, FailureClass::Server, false);

    store
        .report(&[failure_report(of(org_b), 3, 3, server)])
        .await
        .unwrap();
    assert_eq!(
        store.snapshot(&[of(org_b)]).await.unwrap()[0],
        HealthState::Healthy
    );
    store
        .report(&[failure_report(of(org_a), 17, 17, server)])
        .await
        .unwrap();

    let states = store
        .snapshot(&[of(org_a), of(org_b), key(d)])
        .await
        .unwrap();
    assert!(
        matches!(states[0], HealthState::CoolingDown { .. }),
        "{states:?}"
    );
    assert_eq!(states[1], HealthState::Healthy);
    assert_eq!(states[2], HealthState::Healthy);
    assert_eq!(raw_state(&mut conn, &t, d).await, HealthState::Healthy);
}

#[tokio::test]
async fn failures_without_a_dominant_org_trip_the_whole_deployment() {
    let t = TestRedis::new("health_tenant_global").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    away_from_window_end(&mut conn).await;
    let d = deployment();
    let of = |org| HealthKey {
        deployment: d,
        captured: None,
        org: Some(org),
    };
    let (org_a, org_b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
    let server = sample(500, FailureClass::Server, false);

    store
        .report(&[failure_report(of(org_b), 10, 10, server)])
        .await
        .unwrap();
    store
        .report(&[failure_report(of(org_a), 10, 10, server)])
        .await
        .unwrap();

    assert!(matches!(
        raw_state(&mut conn, &t, d).await,
        HealthState::CoolingDown { .. }
    ));
    assert!(matches!(
        store
            .snapshot(&[of(OrgId::new(Ulid::new()))])
            .await
            .unwrap()[0],
        HealthState::CoolingDown { .. }
    ));
}

#[tokio::test]
async fn wildcard_key_isolated_by_captured_model() {
    let t = TestRedis::new("health_wildcard").unwrap();
    let store = store(&t).await;
    let d = deployment();
    let captured = |model: &str| HealthKey {
        deployment: d,
        captured: Some(model.to_owned()),
        org: None,
    };
    let not_found = sample(404, FailureClass::NotFound, false);

    store
        .report(&[failure_report(captured("model-a"), 1, 1, not_found)])
        .await
        .unwrap();

    let org_of_a = HealthKey {
        org: Some(OrgId::new(Ulid::new())),
        ..captured("model-a")
    };
    let states = store
        .snapshot(&[captured("model-a"), captured("model-b"), key(d), org_of_a])
        .await
        .unwrap();
    assert!(
        matches!(states[0], HealthState::CoolingDown { .. }),
        "{states:?}"
    );
    assert_eq!(states[1], HealthState::Healthy);
    assert_eq!(states[2], HealthState::Healthy);
    assert!(matches!(states[3], HealthState::CoolingDown { .. }));
}

#[tokio::test]
async fn pressure_counter_written_and_read_by_p2_limiter() {
    let t = TestRedis::new("health_pressure").unwrap();
    let store = store(&t).await;
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut conn = t.connection().await.unwrap();
    away_from_window_end(&mut conn).await;
    let d = deployment();

    store
        .report(&[HealthReport {
            key: key(d),
            delta: MinuteStats {
                requests: 5,
                failures: 0,
            },
            tokens: 0,
            failures: Vec::new(),
            probe: None,
        }])
        .await
        .unwrap();
    assert!(!limiter.upstream_pressure(d).await.unwrap());

    store
        .report(&[failure_report(
            key(d),
            3,
            2,
            sample(500, FailureClass::Server, true),
        )])
        .await
        .unwrap();
    assert!(limiter.upstream_pressure(d).await.unwrap());
    let counter = pressure_key(&KeySpace::new(t.prefix()), d);
    assert_eq!(window(&mut conn, &counter).await.1, 2);
}

#[tokio::test]
async fn oversized_counts_are_refused_before_anything_is_written() {
    let t = TestRedis::new("health_oversize").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    let d = deployment();
    let too_many = (1u64 << 40) + 1;

    let error = store
        .report(&[failure_report(
            key(d),
            too_many,
            1,
            sample(500, FailureClass::Server, true),
        )])
        .await
        .unwrap_err();

    assert_eq!(error, HealthError::CountOutOfRange(too_many));
    assert!(
        !exists(
            &mut conn,
            &format!("{}hs:{{deployment:{d}}}:stats", t.prefix())
        )
        .await
    );
}

#[tokio::test]
async fn affinity_maps_a_key_to_a_deployment_within_one_group() {
    let t = TestRedis::new("health_affinity").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    let group = ModelGroupId::new(Ulid::new());
    let other_group = ModelGroupId::new(Ulid::new());
    let d = deployment();
    let session = AffinityKey::Session("secret-session-id".to_owned());

    assert_eq!(store.affinity_get(&session, group).await.unwrap(), None);
    store
        .affinity_set(&session, group, d, Duration::from_secs(300))
        .await
        .unwrap();

    assert_eq!(store.affinity_get(&session, group).await.unwrap(), Some(d));
    assert_eq!(
        store.affinity_get(&session, other_group).await.unwrap(),
        None
    );
    assert_eq!(
        store
            .affinity_get(&AffinityKey::Key(ApiKeyId::new(Ulid::new())), group)
            .await
            .unwrap(),
        None
    );

    let stored_key = format!(
        "{}aff:{{group:{group}}}:{}",
        t.prefix(),
        affinity_digest_hex(&session)
    );
    assert!(!stored_key.contains("secret-session-id"));
    let ttl_ms: i64 = redis::cmd("PTTL")
        .arg(&stored_key)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert!((250_000..=300_000).contains(&ttl_ms), "{ttl_ms}");

    let newer = deployment();
    store
        .affinity_set(&session, group, newer, Duration::from_secs(300))
        .await
        .unwrap();
    assert_eq!(
        store.affinity_get(&session, group).await.unwrap(),
        Some(newer)
    );
}

async fn pttl(conn: &mut MultiplexedConnection, key: &str) -> i64 {
    redis::cmd("PTTL").arg(key).query_async(conn).await.unwrap()
}

#[tokio::test]
async fn state_and_stats_keys_expire() {
    let t = TestRedis::new("health_ttl").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    let d = deployment();

    store
        .report(&[failure_report(
            key(d),
            1,
            1,
            sample(429, FailureClass::RateLimited, false),
        )])
        .await
        .unwrap();

    let state = pttl(&mut conn, &state_key(&t, d)).await;
    let stats = pttl(
        &mut conn,
        &format!("{}hs:{{deployment:{d}}}:stats", t.prefix()),
    )
    .await;
    assert!(
        (1..=COOLDOWN_MS as i64 + 3_600_000).contains(&state),
        "{state}"
    );
    assert!((1..=120_000).contains(&stats), "{stats}");
}

#[tokio::test]
async fn minute_counters_restart_in_a_new_minute() {
    let t = TestRedis::new("health_minute").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    away_from_window_end(&mut conn).await;
    let d = deployment();
    let stats_key = format!("{}hs:{{deployment:{d}}}:stats", t.prefix());
    let now = redis_now_ms(&mut conn).await;
    redis::cmd("HSET")
        .arg(&stats_key)
        .arg("m")
        .arg(now / 60_000 - 1)
        .arg("req")
        .arg(5_000)
        .arg("fail")
        .arg(5_000)
        .query_async::<()>(&mut conn)
        .await
        .unwrap();

    store
        .report(&[failure_report(
            key(d),
            2,
            1,
            sample(500, FailureClass::Server, true),
        )])
        .await
        .unwrap();

    let fields: Vec<u64> = redis::cmd("HMGET")
        .arg(&stats_key)
        .arg("m")
        .arg("req")
        .arg("fail")
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(fields, vec![now / 60_000, 2, 1]);
    assert_eq!(
        store.snapshot(&[key(d)]).await.unwrap()[0],
        HealthState::Healthy
    );
}

async fn seed_raw(conn: &mut MultiplexedConnection, key: &str, until_ms: u64) {
    redis::cmd("HSET")
        .arg(key)
        .arg("s")
        .arg(1)
        .arg("until")
        .arg(until_ms)
        .arg("cd")
        .arg(COOLDOWN_MS)
        .query_async::<()>(conn)
        .await
        .unwrap();
}

#[tokio::test]
async fn probe_rights_of_deployment_and_org_scope_are_all_or_none() {
    let t = TestRedis::new("health_probe_scopes").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    let d = deployment();
    let org = OrgId::new(Ulid::new());
    let k = HealthKey {
        deployment: d,
        captured: None,
        org: Some(org),
    };
    let org_state = format!("{}:org:{org}", state_key(&t, d));
    let org_probe = format!("{}:org:{org}", probe_key(&t, d));
    let now = redis_now_ms(&mut conn).await;

    seed_raw(&mut conn, &state_key(&t, d), now - 1).await;
    seed_raw(&mut conn, &org_state, now + 3_600_000).await;
    assert!(!store.try_probe(&k, PROBE_TTL).await.unwrap());
    assert!(matches!(
        raw_state(&mut conn, &t, d).await,
        HealthState::CoolingDown { .. }
    ));
    assert!(!exists(&mut conn, &probe_key(&t, d)).await);
    assert!(!exists(&mut conn, &org_probe).await);

    seed_raw(&mut conn, &org_state, now - 1).await;
    assert!(store.try_probe(&k, PROBE_TTL).await.unwrap());
    assert_eq!(raw_state(&mut conn, &t, d).await, HealthState::Probing);
    assert!(exists(&mut conn, &probe_key(&t, d)).await);
    assert!(exists(&mut conn, &org_probe).await);
    assert!(!store.try_probe(&k, PROBE_TTL).await.unwrap());
}

#[tokio::test]
async fn usage_reads_the_whole_deployment_across_captured_models() {
    let t = TestRedis::new("health_usage").unwrap();
    let store = store(&t).await;
    let mut conn = t.connection().await.unwrap();
    away_from_window_end(&mut conn).await;
    let (busy, idle) = (deployment(), deployment());
    let report = |tokens, key| HealthReport {
        key,
        delta: MinuteStats {
            requests: 3,
            failures: 0,
        },
        tokens,
        failures: Vec::new(),
        probe: None,
    };
    let captured = HealthKey {
        captured: Some("gpt-4o".to_owned()),
        ..key(busy)
    };
    store.report(&[report(100, key(busy))]).await.unwrap();
    store.report(&[report(20, captured.clone())]).await.unwrap();

    let usage = store
        .usage(&[key(busy), key(idle), captured])
        .await
        .unwrap();

    let pairs: Vec<(u64, u64)> = usage.iter().map(|u| (u.requests, u.tokens)).collect();
    assert_eq!(pairs, vec![(6, 120), (0, 0), (6, 120)]);
}
