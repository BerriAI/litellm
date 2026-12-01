//! Redis sessions, single-use flow state, SAML replay guard and login throttle (plan Task 17) on
//! the shared Redis under the case prefix.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use jiff::Timestamp;
use litellm_domain::identity::throttle::{
    SLOW_ALERT_AT, ThrottleParams, ThrottleSource, slow_delay,
};
use litellm_domain::ids::{IdentityProviderId, UserId};
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisError, RedisFlowStore, RedisLoginThrottle, RedisSessionStore,
};
use litellm_ports::sessions::{
    FlowKind, FlowStore, LoginThrottle, ReplayGuard, SessionHash, SessionRecord, SessionStore,
    SessionStoreError, ThrottleState,
};
use litellm_test_suite::redis::{TestRedis, kill_client};
use rand::Rng;
use ulid::Ulid;

use super::limiter::connect;

fn user() -> UserId {
    UserId::new(Ulid::new())
}

fn random_hash() -> SessionHash {
    SessionHash(rand::thread_rng().r#gen())
}

fn ms(ms: i64) -> Timestamp {
    Timestamp::from_millisecond(ms).unwrap()
}

fn now_ms() -> i64 {
    Timestamp::now().as_millisecond()
}

fn record(user_id: UserId, provider: bool) -> SessionRecord {
    let now = now_ms();
    SessionRecord {
        user_id,
        provider_id: provider.then(|| IdentityProviderId::new(Ulid::new())),
        session_epoch: 7,
        created_at: ms(now),
        last_seen_at: ms(now),
        absolute_expires_at: ms(now + 3_600_000),
        csrf_sha256: rand::thread_rng().r#gen(),
        client_ip: "2001:db8::7".parse().unwrap(),
        sso_verified_email: provider.then(|| "verified@example.test".to_owned()),
    }
}

async fn sessions(t: &TestRedis) -> RedisSessionStore {
    RedisSessionStore::new(connect(t).await, KeySpace::new(t.prefix()))
}

async fn flows(t: &TestRedis) -> (RedisFlowStore, RedisClient) {
    let client = connect(t).await;
    (
        RedisFlowStore::new(client.clone(), KeySpace::new(t.prefix())),
        client,
    )
}

async fn throttle(t: &TestRedis) -> RedisLoginThrottle {
    RedisLoginThrottle::new(connect(t).await, KeySpace::new(t.prefix()))
}

fn session_key(t: &TestRedis, h: &SessionHash) -> String {
    format!("{}sess:{{sess:{}}}", t.prefix(), hex::encode(h.0))
}

fn index_key(t: &TestRedis, u: UserId) -> String {
    format!("{}sessidx:{{user:{u}}}", t.prefix())
}

async fn pttl(t: &TestRedis, key: &str) -> i64 {
    let mut conn = t.connection().await.unwrap();
    redis::cmd("PTTL")
        .arg(key)
        .query_async(&mut conn)
        .await
        .unwrap()
}

async fn exists(t: &TestRedis, key: &str) -> bool {
    let mut conn = t.connection().await.unwrap();
    let n: i64 = redis::cmd("EXISTS")
        .arg(key)
        .query_async(&mut conn)
        .await
        .unwrap();
    n == 1
}

async fn scard(t: &TestRedis, key: &str) -> i64 {
    let mut conn = t.connection().await.unwrap();
    redis::cmd("SCARD")
        .arg(key)
        .query_async(&mut conn)
        .await
        .unwrap()
}

/// Every key the case wrote, as `(key, pttl)`.
async fn case_keys(t: &TestRedis) -> Vec<(String, i64)> {
    let mut conn = t.connection().await.unwrap();
    let (_, keys): (u64, Vec<String>) = redis::cmd("SCAN")
        .arg(0)
        .arg("MATCH")
        .arg(format!("{}*", t.prefix()))
        .arg("COUNT")
        .arg(10_000)
        .query_async(&mut conn)
        .await
        .unwrap();
    let mut out = Vec::new();
    for key in keys {
        let ttl = pttl(t, &key).await;
        out.push((key, ttl));
    }
    out
}

async fn assert_every_key_expires(t: &TestRedis) {
    let keys = case_keys(t).await;
    assert!(!keys.is_empty(), "the case wrote no key");
    for (key, ttl) in keys {
        assert!(ttl > 0, "{key} has no lifetime (pttl {ttl})");
    }
}

#[tokio::test]
async fn create_get_touch_delete() {
    let t = TestRedis::new("sessions_crud").unwrap();
    let store = sessions(&t).await;
    let u = user();
    let (h, with_provider) = (random_hash(), record(u, true));
    let (h2, without_provider) = (random_hash(), record(u, false));

    store
        .create(&h, &with_provider, Duration::from_secs(30))
        .await
        .unwrap();
    store
        .create(&h2, &without_provider, Duration::from_secs(30))
        .await
        .unwrap();

    assert_eq!(store.get(&h).await.unwrap(), Some(with_provider.clone()));
    assert_eq!(store.get(&h2).await.unwrap(), Some(without_provider));
    assert_eq!(store.get(&random_hash()).await.unwrap(), None);
    let left = pttl(&t, &session_key(&t, &h)).await;
    assert!((25_000..=30_000).contains(&left), "pttl {left}");
    assert_every_key_expires(&t).await;

    let later = ms(now_ms() + 5_000);
    assert!(
        store
            .touch(&h, later, Duration::from_secs(120))
            .await
            .unwrap()
    );
    let touched = store.get(&h).await.unwrap().unwrap();
    assert_eq!(touched.last_seen_at, later);
    assert_eq!(touched.created_at, with_provider.created_at);
    assert_eq!(touched.csrf_sha256, with_provider.csrf_sha256);
    assert!(pttl(&t, &session_key(&t, &h)).await > 60_000);

    let gone = random_hash();
    assert!(
        !store
            .touch(&gone, later, Duration::from_secs(120))
            .await
            .unwrap()
    );
    assert_eq!(store.get(&gone).await.unwrap(), None);
    assert!(!exists(&t, &session_key(&t, &gone)).await);

    store.delete(&h).await.unwrap();
    assert_eq!(store.get(&h).await.unwrap(), None);
    assert!(store.get(&h2).await.unwrap().is_some());
}

#[tokio::test]
async fn session_keys_hold_only_the_hash() {
    let t = TestRedis::new("sessions_keys").unwrap();
    let store = sessions(&t).await;
    let u = user();
    let h = random_hash();
    store
        .create(&h, &record(u, false), Duration::from_secs(30))
        .await
        .unwrap();

    let keys: Vec<String> = case_keys(&t).await.into_iter().map(|(k, _)| k).collect();
    assert_eq!(keys.len(), 2);
    assert!(keys.contains(&session_key(&t, &h)));
    assert!(keys.contains(&index_key(&t, u)));
}

#[tokio::test]
async fn list_for_user_skips_expired() {
    let t = TestRedis::new("sessions_list").unwrap();
    let store = sessions(&t).await;
    let (u, other) = (user(), user());
    let (live1, live2, short) = (random_hash(), random_hash(), random_hash());
    let (r1, r2) = (record(u, false), record(u, true));
    store
        .create(&live1, &r1, Duration::from_secs(30))
        .await
        .unwrap();
    store
        .create(&live2, &r2, Duration::from_secs(30))
        .await
        .unwrap();
    store
        .create(&short, &record(u, false), Duration::from_millis(250))
        .await
        .unwrap();
    store
        .create(
            &random_hash(),
            &record(other, false),
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    assert_eq!(scard(&t, &index_key(&t, u)).await, 3);

    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut listed = store.list_for_user(u).await.unwrap();
    listed.sort_by_key(|(h, _)| h.0);
    let mut expected = vec![(live1, r1), (live2, r2)];
    expected.sort_by_key(|(h, _)| h.0);

    assert_eq!(listed, expected);
    assert_eq!(
        scard(&t, &index_key(&t, u)).await,
        2,
        "the expired member leaves the index"
    );
    assert_every_key_expires(&t).await;
}

#[tokio::test]
async fn index_outlives_a_session_renewed_beyond_its_creation_ttl() {
    let t = TestRedis::new("sessions_index_ttl").unwrap();
    let store = sessions(&t).await;
    let u = user();
    let h = random_hash();
    store
        .create(&h, &record(u, false), Duration::from_secs(2))
        .await
        .unwrap();

    assert!(pttl(&t, &index_key(&t, u)).await > 3_000_000);
    store
        .touch(&h, ms(now_ms()), Duration::from_secs(600))
        .await
        .unwrap();
    assert_eq!(store.list_for_user(u).await.unwrap().len(), 1);
}

#[tokio::test]
async fn delete_for_user_removes_all() {
    let t = TestRedis::new("sessions_delete_user").unwrap();
    let store = sessions(&t).await;
    let (u, other) = (user(), user());
    let mine: Vec<SessionHash> = (0..3).map(|_| random_hash()).collect();
    for h in &mine {
        store
            .create(h, &record(u, false), Duration::from_secs(30))
            .await
            .unwrap();
    }
    let theirs = random_hash();
    store
        .create(&theirs, &record(other, false), Duration::from_secs(30))
        .await
        .unwrap();
    store
        .create(
            &random_hash(),
            &record(u, false),
            Duration::from_millis(100),
        )
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;

    assert_eq!(store.delete_for_user(u).await.unwrap(), 3);

    for h in &mine {
        assert_eq!(store.get(h).await.unwrap(), None);
    }
    assert!(store.get(&theirs).await.unwrap().is_some());
    assert!(!exists(&t, &index_key(&t, u)).await);
    assert_eq!(store.delete_for_user(u).await.unwrap(), 0);
    assert!(store.list_for_user(u).await.unwrap().is_empty());
}

#[tokio::test]
async fn flow_state_is_single_use() {
    let t = TestRedis::new("sessions_flow").unwrap();
    let (store, _) = flows(&t).await;
    let value = [0u8, 255, 1, 0, 42];

    store
        .put(FlowKind::Oidc, "state-1", &value, Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(
        store.take(FlowKind::SamlRequest, "state-1").await.unwrap(),
        None,
        "kinds do not share ids"
    );
    assert_eq!(
        store.take(FlowKind::Oidc, "state-1").await.unwrap(),
        Some(value.to_vec())
    );
    assert_eq!(store.take(FlowKind::Oidc, "state-1").await.unwrap(), None);

    store
        .put(FlowKind::LoginCode, "code-1", b"x", Duration::from_secs(30))
        .await
        .unwrap();
    assert_every_key_expires(&t).await;
    let keys = case_keys(&t).await;
    assert!(
        keys.iter().all(|(key, _)| !key.contains("code-1")),
        "the raw id must not be part of a key: {keys:?}"
    );

    store
        .put(FlowKind::Oidc, "short", b"y", Duration::from_millis(150))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(store.take(FlowKind::Oidc, "short").await.unwrap(), None);
}

#[tokio::test]
async fn flow_take_is_atomic_under_concurrency() {
    let t = TestRedis::new("sessions_flow_race").unwrap();
    let (store, _) = flows(&t).await;
    store
        .put(
            FlowKind::SamlRequest,
            "req",
            b"payload",
            Duration::from_secs(30),
        )
        .await
        .unwrap();

    let results = join_all((0..8).map(|_| store.take(FlowKind::SamlRequest, "req"))).await;

    let winners: Vec<Vec<u8>> = results
        .into_iter()
        .filter_map(|result| result.unwrap())
        .collect();
    assert_eq!(winners, vec![b"payload".to_vec()]);
}

#[tokio::test]
async fn replay_guard_rejects_second_use_until_expiry() {
    let t = TestRedis::new("sessions_replay").unwrap();
    let (guard, client) = flows(&t).await;
    let until = ms(now_ms() + 600);

    assert!(guard.first_use("assertion-1", until).await.unwrap());
    assert!(!guard.first_use("assertion-1", until).await.unwrap());
    assert!(guard.first_use("assertion-2", until).await.unwrap());
    assert_every_key_expires(&t).await;
    assert!(
        case_keys(&t)
            .await
            .iter()
            .all(|(key, _)| !key.contains("assertion-")),
        "the raw assertion id must not be part of a key"
    );

    tokio::time::sleep(Duration::from_millis(900)).await;
    assert!(
        guard
            .first_use("assertion-1", ms(now_ms() + 600))
            .await
            .unwrap()
    );

    let id = client.connection_id().await.unwrap();
    kill_client(&t, id).await.unwrap();
    assert_eq!(
        guard.first_use("assertion-3", ms(now_ms() + 600)).await,
        Err(SessionStoreError::Unavailable)
    );
}

fn source(ip: &str) -> ThrottleSource {
    ThrottleSource::of(ip.parse().unwrap())
}

fn allowed(delay: Duration) -> ThrottleState {
    ThrottleState::Allowed { delay }
}

#[tokio::test]
async fn throttle_bans_after_ten_failures_per_source() {
    let t = TestRedis::new("sessions_throttle_ban").unwrap();
    let throttle = throttle(&t).await;
    let p = ThrottleParams::default();
    let attacker = source("2001:db8:1:2::1");
    assert_eq!(attacker, source("2001:db8:1:2:ffff::9"));

    for n in 1..=9u32 {
        let ip = format!("2001:db8:1:2::{n:x}");
        let outcome = throttle
            .record_failure(&source(&ip), &format!("user-{n}"), &p)
            .await
            .unwrap();
        assert!(
            matches!(outcome.state, ThrottleState::Allowed { .. }),
            "failure {n} must not ban"
        );
    }
    let tenth = throttle
        .record_failure(&source("2001:db8:1:2:ffff::9"), "user-10", &p)
        .await
        .unwrap();

    let ThrottleState::Banned { retry_after } = tenth.state else {
        panic!("tenth failure must ban, got {:?}", tenth.state);
    };
    assert!(
        (Duration::from_secs(295)..=Duration::from_secs(300)).contains(&retry_after),
        "{retry_after:?}"
    );
    assert!(matches!(
        throttle.check(&attacker, "someone-else").await.unwrap(),
        ThrottleState::Banned { .. }
    ));
    assert_eq!(
        throttle
            .check(&source("2001:db8:1:3::1"), "fresh")
            .await
            .unwrap(),
        allowed(Duration::ZERO)
    );
    assert_every_key_expires(&t).await;
}

#[tokio::test]
async fn throttle_failures_age_out_and_bans_end() {
    let t = TestRedis::new("sessions_throttle_age").unwrap();
    let throttle = throttle(&t).await;
    let p = ThrottleParams {
        max_failures: 3,
        window_s: 10,
        ban_s: 1,
    };
    let src = source("198.51.100.1");

    for n in 0..2 {
        throttle
            .record_failure(&src, &format!("old-{n}"), &p)
            .await
            .unwrap();
    }
    tokio::time::sleep(Duration::from_millis(10_500)).await;
    for n in 0..2 {
        let outcome = throttle
            .record_failure(&src, &format!("new-{n}"), &p)
            .await
            .unwrap();
        assert!(matches!(outcome.state, ThrottleState::Allowed { .. }));
    }
    let third = throttle.record_failure(&src, "new-2", &p).await.unwrap();
    assert!(matches!(third.state, ThrottleState::Banned { .. }));

    tokio::time::sleep(Duration::from_millis(1300)).await;
    assert!(matches!(
        throttle.check(&src, "new-2").await.unwrap(),
        ThrottleState::Allowed { .. }
    ));
}

#[tokio::test]
async fn success_keeps_the_source_count_but_ends_the_slow_down() {
    let t = TestRedis::new("sessions_throttle_success").unwrap();
    let throttle = throttle(&t).await;
    let p = ThrottleParams::default();
    let src = source("198.51.100.20");

    for n in 0..8 {
        throttle
            .record_failure(&src, &format!("guess-{n}"), &p)
            .await
            .unwrap();
    }
    throttle.record_failure(&src, "mine", &p).await.unwrap();
    assert_eq!(
        throttle.check(&src, "mine").await.unwrap(),
        allowed(slow_delay(1))
    );
    throttle.record_success(&src, "mine").await.unwrap();

    assert_eq!(
        throttle.check(&src, "mine").await.unwrap(),
        allowed(Duration::ZERO)
    );
    let next = throttle.record_failure(&src, "guess-8", &p).await.unwrap();
    assert!(
        matches!(next.state, ThrottleState::Banned { .. }),
        "a success must not reset the source's failure count"
    );
}

#[tokio::test]
async fn cross_source_failures_only_slow_down() {
    let t = TestRedis::new("sessions_throttle_cross").unwrap();
    let throttle = throttle(&t).await;
    let p = ThrottleParams::default();

    for n in 1..=SLOW_ALERT_AT {
        let src = source(&format!("198.51.100.{n}"));
        let outcome = throttle.record_failure(&src, "victim", &p).await.unwrap();
        assert_eq!(outcome.state, allowed(slow_delay(n)), "failure {n}");
        assert_eq!(outcome.slow_alert, n == SLOW_ALERT_AT, "failure {n}");
    }
    assert_eq!(slow_delay(SLOW_ALERT_AT), Duration::from_secs(5));

    let again = throttle
        .record_failure(&source("198.51.100.99"), "victim", &p)
        .await
        .unwrap();
    assert_eq!(again.state, allowed(Duration::from_secs(5)));
    assert!(!again.slow_alert, "the alert is raised once");
    assert_eq!(
        throttle
            .check(&source("192.0.2.200"), "VICTIM ")
            .await
            .unwrap(),
        allowed(Duration::from_secs(5)),
        "usernames are counted case-insensitively"
    );
    assert_every_key_expires(&t).await;
    assert!(
        case_keys(&t)
            .await
            .iter()
            .all(|(key, _)| !key.to_lowercase().contains("victim")),
        "the username must not be part of a key"
    );
}

#[tokio::test]
async fn lua_matches_domain_slow_delay() {
    let t = TestRedis::new("sessions_throttle_delay").unwrap();
    let throttle = throttle(&t).await;
    let p = ThrottleParams::default();

    assert_eq!(
        throttle
            .check(&source("203.0.113.1"), "table")
            .await
            .unwrap(),
        allowed(slow_delay(0))
    );
    for n in 1..=40u32 {
        let src = source(&format!("203.0.113.{}", n + 1));
        let outcome = throttle.record_failure(&src, "table", &p).await.unwrap();
        assert_eq!(
            outcome.state,
            allowed(slow_delay(n)),
            "record_failure at {n}"
        );
        let read = throttle.check(&source("192.0.2.1"), "table").await.unwrap();
        assert_eq!(read, allowed(slow_delay(n)), "check at {n}");
    }
}

#[tokio::test]
async fn banned_source_does_not_count_the_username() {
    let t = TestRedis::new("sessions_throttle_banned_user").unwrap();
    let throttle = throttle(&t).await;
    let p = ThrottleParams::default();
    let src = source("198.51.100.30");
    for n in 0..10 {
        throttle
            .record_failure(&src, &format!("spray-{n}"), &p)
            .await
            .unwrap();
    }

    for _ in 0..3 {
        let outcome = throttle
            .record_failure(&src, "bystander", &p)
            .await
            .unwrap();
        assert!(matches!(outcome.state, ThrottleState::Banned { .. }));
        assert!(!outcome.slow_alert);
    }

    assert_eq!(
        throttle
            .check(&source("198.51.100.31"), "bystander")
            .await
            .unwrap(),
        allowed(Duration::ZERO)
    );
}

#[tokio::test]
async fn invalid_throttle_params_are_rejected_and_write_nothing() {
    let t = TestRedis::new("sessions_throttle_params").unwrap();
    let throttle = throttle(&t).await;
    let src = source("198.51.100.40");

    for p in [
        ThrottleParams {
            window_s: 0,
            ..ThrottleParams::default()
        },
        ThrottleParams {
            ban_s: 0,
            ..ThrottleParams::default()
        },
        ThrottleParams {
            max_failures: 0,
            ..ThrottleParams::default()
        },
    ] {
        assert_eq!(
            throttle.record_failure(&src, "who", &p).await,
            Err(SessionStoreError::InvalidParams),
            "{p:?}"
        );
    }

    assert!(case_keys(&t).await.is_empty());
}

#[tokio::test]
async fn login_names_are_normalized_and_capped() {
    let t = TestRedis::new("sessions_throttle_names").unwrap();
    let throttle = throttle(&t).await;
    let p = ThrottleParams::default();
    let long = "a".repeat(400);

    throttle
        .record_failure(&source("198.51.100.50"), "Alice@Example.com", &p)
        .await
        .unwrap();
    throttle
        .record_failure(&source("198.51.100.51"), "  alice@example.COM ", &p)
        .await
        .unwrap();
    throttle
        .record_failure(&source("198.51.100.52"), &long, &p)
        .await
        .unwrap();
    throttle
        .record_failure(&source("198.51.100.53"), &format!("{long}tail"), &p)
        .await
        .unwrap();

    assert_eq!(
        throttle
            .check(&source("192.0.2.77"), "alice@example.com")
            .await
            .unwrap(),
        allowed(slow_delay(2))
    );
    assert_eq!(
        throttle.check(&source("192.0.2.77"), &long).await.unwrap(),
        allowed(slow_delay(2))
    );
}

#[tokio::test]
async fn corrupt_record_is_reported_and_skipped_in_listing() {
    let t = TestRedis::new("sessions_corrupt").unwrap();
    let store = sessions(&t).await;
    let u = user();
    let (good, bad) = (random_hash(), random_hash());
    let rec = record(u, false);
    store
        .create(&good, &rec, Duration::from_secs(30))
        .await
        .unwrap();
    let mut conn = t.connection().await.unwrap();
    redis::pipe()
        .cmd("HSET")
        .arg(session_key(&t, &bad))
        .arg("u")
        .arg("not-a-user")
        .ignore()
        .cmd("PEXPIRE")
        .arg(session_key(&t, &bad))
        .arg(30_000)
        .ignore()
        .cmd("SADD")
        .arg(index_key(&t, u))
        .arg(hex::encode(bad.0))
        .arg("not-hex")
        .ignore()
        .query_async::<()>(&mut conn)
        .await
        .unwrap();

    assert_eq!(store.get(&bad).await, Err(SessionStoreError::Corrupt));
    assert_eq!(store.list_for_user(u).await.unwrap(), vec![(good, rec)]);
}

#[test]
fn redis_failures_map_to_store_error_kinds() {
    assert_eq!(
        SessionStoreError::from(RedisError::Timeout),
        SessionStoreError::Timeout
    );
    for error in [
        RedisError::Down,
        RedisError::Command("x".to_owned()),
        RedisError::CrossSlot { keys: vec![] },
    ] {
        assert_eq!(
            SessionStoreError::from(error),
            SessionStoreError::Unavailable
        );
    }
}

#[tokio::test]
async fn delete_for_user_interrupted_midway_can_be_retried() {
    let t = TestRedis::new("sessions_delete_retry").unwrap();
    let store = Arc::new(sessions(&t).await);
    for round in 0..6u64 {
        let u = user();
        let hashes: Vec<SessionHash> = (0..150).map(|_| random_hash()).collect();
        for h in &hashes {
            store
                .create(h, &record(u, false), Duration::from_secs(60))
                .await
                .unwrap();
        }
        let worker = {
            let store = Arc::clone(&store);
            tokio::spawn(async move { store.delete_for_user(u).await })
        };
        tokio::time::sleep(Duration::from_micros(150 * round)).await;
        worker.abort();
        drop(worker.await);

        store.delete_for_user(u).await.unwrap();

        for h in &hashes {
            assert_eq!(store.get(h).await.unwrap(), None, "round {round}");
        }
        assert!(store.list_for_user(u).await.unwrap().is_empty());
    }
}

#[tokio::test]
async fn assertion_end_beyond_the_replay_window_is_refused() {
    let t = TestRedis::new("sessions_replay_cap").unwrap();
    let (guard, _) = flows(&t).await;
    let far = Timestamp::from_second(253_402_207_200).unwrap();

    assert!(matches!(
        guard.first_use("forever", far).await,
        Err(SessionStoreError::InvalidParams)
    ));
    assert!(case_keys(&t).await.is_empty());

    let edge = ms(now_ms() + 7 * 24 * 3_600_000 - 60_000);
    assert!(guard.first_use("edge", edge).await.unwrap());
    let ttl = case_keys(&t).await[0].1;
    assert!((1..=7 * 24 * 3_600_000).contains(&ttl), "pttl {ttl}");
}

#[tokio::test]
async fn peek_reads_without_consuming_and_take_still_consumes() {
    let t = TestRedis::new("sessions_flow_peek").unwrap();
    let (store, _) = flows(&t).await;
    let ttl = Duration::from_secs(30);
    assert_eq!(
        store.peek(FlowKind::OAuthFlow, "flow-1").await.unwrap(),
        None
    );

    store
        .put(FlowKind::OAuthFlow, "flow-1", b"record", ttl)
        .await
        .unwrap();
    for _ in 0..3 {
        assert_eq!(
            store.peek(FlowKind::OAuthFlow, "flow-1").await.unwrap(),
            Some(b"record".to_vec())
        );
    }
    assert_eq!(
        store.take(FlowKind::OAuthFlow, "flow-1").await.unwrap(),
        Some(b"record".to_vec())
    );
    assert_eq!(
        store.peek(FlowKind::OAuthFlow, "flow-1").await.unwrap(),
        None
    );
    assert_eq!(
        store.take(FlowKind::OAuthFlow, "flow-1").await.unwrap(),
        None
    );
}

#[tokio::test]
async fn peek_honours_expiry_and_failure_is_an_error() {
    let t = TestRedis::new("sessions_flow_peek_ttl").unwrap();
    let (store, client) = flows(&t).await;
    store
        .put(
            FlowKind::McpCache,
            "meta",
            b"doc",
            Duration::from_millis(150),
        )
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(store.peek(FlowKind::McpCache, "meta").await.unwrap(), None);

    let id = client.connection_id().await.unwrap();
    kill_client(&t, id).await.unwrap();
    assert_eq!(
        store.peek(FlowKind::McpCache, "meta").await,
        Err(SessionStoreError::Unavailable)
    );
}

#[tokio::test]
async fn every_flow_kind_has_its_own_key_space() {
    let t = TestRedis::new("sessions_flow_kinds").unwrap();
    let (store, _) = flows(&t).await;
    let kinds = [
        FlowKind::Oidc,
        FlowKind::SamlRequest,
        FlowKind::LoginCode,
        FlowKind::OidcDebug,
        FlowKind::McpUpstreamState,
        FlowKind::OAuthFlow,
        FlowKind::OAuthCode,
        FlowKind::DeviceCode,
        FlowKind::ByokCode,
        FlowKind::McpDraft,
        FlowKind::McpCache,
    ];
    for (n, kind) in kinds.iter().enumerate() {
        store
            .put(*kind, "same-id", &[n as u8], Duration::from_secs(30))
            .await
            .unwrap();
    }
    for (n, kind) in kinds.iter().enumerate() {
        assert_eq!(
            store.peek(*kind, "same-id").await.unwrap(),
            Some(vec![n as u8]),
            "{kind:?}"
        );
    }
    for (n, kind) in kinds.iter().enumerate() {
        assert_eq!(
            store.take(*kind, "same-id").await.unwrap(),
            Some(vec![n as u8]),
            "{kind:?}"
        );
    }
}
