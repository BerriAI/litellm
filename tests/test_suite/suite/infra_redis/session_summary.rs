//! `RedisSessionSummaries` (plan P8 Task 17b, design §8.26.3) on the shared Redis under the case
//! prefix: the tally and its lifetime written in one step, exact decimal cost, and keys that
//! never carry client text or cross an owner.

use std::time::Duration;

use futures_util::future::join_all;
use litellm_domain::ids::{ApiKeyId, TeamId, UserId};
use litellm_infra_redis::keys::hash_tag;
use litellm_infra_redis::{KeySpace, RedisClient, RedisConfig, RedisMode, RedisSessionSummaries};
use litellm_ports::session_summary::{
    MAX_SESSION_ID_CHARS, SESSION_SUMMARY_TTL_SECONDS, SessionDelta, SessionKey, SessionOwner,
    SessionSummaryError, SessionSummaryStore,
};
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use ulid::Ulid;

use super::limiter::connect;

async fn store(t: &TestRedis) -> RedisSessionSummaries {
    RedisSessionSummaries::new(connect(t).await, KeySpace::new(t.prefix()))
}

fn team() -> TeamId {
    TeamId::new(Ulid::new())
}

fn user() -> SessionOwner {
    SessionOwner::User(UserId::new(Ulid::new()))
}

fn session(team: TeamId, owner: SessionOwner, id: &str) -> SessionKey {
    SessionKey::new(team, owner, id).unwrap()
}

fn delta(cost: &str, model: &str) -> SessionDelta {
    SessionDelta::new(cost.parse::<Decimal>().unwrap(), model)
}

fn redis_key(t: &TestRedis, k: &SessionKey) -> String {
    KeySpace::new(t.prefix()).session_summary(&k.team().to_string(), &k.digest_hex())
}

#[tokio::test]
async fn record_increments_requests_and_keeps_last_model_and_ttl_24h() {
    let t = TestRedis::new("sess_sum_record").unwrap();
    let store = store(&t).await;
    let k = session(team(), user(), "s-1");
    for model in ["alpha", "beta", "gamma"] {
        store.record(&k, &delta("0.5", model)).await.unwrap();
    }
    let summary = store.get(&k).await.unwrap().unwrap();
    assert_eq!(summary.requests, 3);
    assert_eq!(summary.last_served_model, "gamma");
    assert_eq!(summary.session_id, "s-1");

    let mut conn = t.connection().await.unwrap();
    let ttl: i64 = redis::cmd("TTL")
        .arg(redis_key(&t, &k))
        .query_async(&mut conn)
        .await
        .unwrap();
    let full = i64::try_from(SESSION_SUMMARY_TTL_SECONDS).unwrap();
    assert!((full - 60..=full).contains(&ttl), "ttl {ttl}");
}

#[tokio::test]
async fn every_write_refreshes_the_lifetime() {
    let t = TestRedis::new("sess_sum_refresh").unwrap();
    let store = store(&t).await;
    let k = session(team(), user(), "s-1");
    store.record(&k, &delta("1", "m")).await.unwrap();
    let mut conn = t.connection().await.unwrap();
    redis::cmd("EXPIRE")
        .arg(redis_key(&t, &k))
        .arg(30)
        .query_async::<()>(&mut conn)
        .await
        .unwrap();
    store.record(&k, &delta("1", "m")).await.unwrap();
    let ttl: i64 = redis::cmd("TTL")
        .arg(redis_key(&t, &k))
        .query_async(&mut conn)
        .await
        .unwrap();
    assert!(ttl > 3600, "ttl {ttl}");
}

#[tokio::test]
async fn cost_is_accumulated_as_a_decimal_string_without_float_error() {
    let t = TestRedis::new("sess_sum_cost").unwrap();
    let store = store(&t).await;
    let k = session(team(), user(), "s-1");
    store.record(&k, &delta("0.1", "m")).await.unwrap();
    store.record(&k, &delta("0.2", "m")).await.unwrap();
    assert_eq!(store.get(&k).await.unwrap().unwrap().cost_display, "0.3");

    let tiny = session(team(), user(), "s-2");
    for _ in 0..7 {
        store
            .record(&tiny, &delta("0.000000000003", "m"))
            .await
            .unwrap();
    }
    assert_eq!(
        store.get(&tiny).await.unwrap().unwrap().cost_display,
        "0.000000000021"
    );

    let free = session(team(), user(), "s-3");
    store.record(&free, &delta("-4", "m")).await.unwrap();
    assert_eq!(store.get(&free).await.unwrap().unwrap().cost_display, "0");
}

#[tokio::test]
async fn concurrent_writes_are_all_counted() {
    let t = TestRedis::new("sess_sum_concurrent").unwrap();
    let store = store(&t).await;
    let k = session(team(), user(), "s-1");
    let one = delta("0.01", "m");
    join_all((0..40).map(|_| store.record(&k, &one)))
        .await
        .into_iter()
        .for_each(|result| result.unwrap());
    let summary = store.get(&k).await.unwrap().unwrap();
    assert_eq!(summary.requests, 40);
    assert_eq!(summary.cost_display, "0.4");
}

#[tokio::test]
async fn session_id_is_hashed_in_the_key() {
    let t = TestRedis::new("sess_sum_hash").unwrap();
    let store = store(&t).await;
    let mine = team();
    let other = team();
    let owner = user();
    let hostile = "evil}{team:other}:x{";
    let k = session(mine, owner, hostile);
    store.record(&k, &delta("1", "m")).await.unwrap();

    let key = redis_key(&t, &k);
    assert!(!key.contains("evil") && !key.contains(hostile), "{key}");
    assert_eq!(hash_tag(&key), Some(format!("team:{mine}").as_str()));
    assert_eq!(k.digest_hex().len(), 32);

    let elsewhere = session(other, owner, hostile);
    assert_eq!(store.get(&elsewhere).await.unwrap(), None);
    let plain = session(mine, owner, "evil");
    assert_eq!(store.get(&plain).await.unwrap(), None);
}

#[tokio::test]
async fn owners_never_share_or_overwrite_a_session_id() {
    let t = TestRedis::new("sess_sum_owners").unwrap();
    let store = store(&t).await;
    let shared_team = team();
    let alice = user();
    let bob = user();
    let service = SessionOwner::Key(ApiKeyId::new(Ulid::new()));
    store
        .record(
            &session(shared_team, alice, "s"),
            &delta("2", "alice-model"),
        )
        .await
        .unwrap();
    store
        .record(&session(shared_team, bob, "s"), &delta("5", "bob-model"))
        .await
        .unwrap();

    let alices = store
        .get(&session(shared_team, alice, "s"))
        .await
        .unwrap()
        .unwrap();
    assert_eq!((alices.requests, alices.cost_display.as_str()), (1, "2"));
    assert_eq!(alices.last_served_model, "alice-model");
    let bobs = store
        .get(&session(shared_team, bob, "s"))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(bobs.last_served_model, "bob-model");
    assert_eq!(
        store
            .get(&session(shared_team, service, "s"))
            .await
            .unwrap(),
        None
    );
}

#[tokio::test]
async fn absent_and_unreachable_stores_are_told_apart() {
    let t = TestRedis::new("sess_sum_absent").unwrap();
    let live = store(&t).await;
    let k = session(team(), user(), "never-written");
    assert_eq!(live.get(&k).await.unwrap(), None);

    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://127.0.0.1:{port}")),
    });
    let down = RedisSessionSummaries::new(RedisClient::connect_lazy(cfg), KeySpace::new("lgw:"));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        down.record(&k, &delta("1", "m")).await,
        Err(SessionSummaryError::Unavailable)
    );
    assert_eq!(down.get(&k).await, Err(SessionSummaryError::Unavailable));
}

#[test]
fn session_ids_that_are_empty_or_too_long_have_no_key() {
    let owner = user();
    assert!(SessionKey::new(team(), owner, "").is_none());
    assert!(SessionKey::new(team(), owner, &"a".repeat(MAX_SESSION_ID_CHARS)).is_some());
    assert!(SessionKey::new(team(), owner, &"a".repeat(MAX_SESSION_ID_CHARS + 1)).is_none());
    assert!(SessionKey::new(team(), owner, &"é".repeat(MAX_SESSION_ID_CHARS)).is_some());
}

#[tokio::test]
async fn an_expired_summary_reads_as_absent() {
    let t = TestRedis::new("sess_sum_expired").unwrap();
    let store = store(&t).await;
    let k = session(team(), user(), "s-1");
    store.record(&k, &delta("1", "m")).await.unwrap();
    let mut conn = t.connection().await.unwrap();
    redis::cmd("PEXPIRE")
        .arg(redis_key(&t, &k))
        .arg(50)
        .query_async::<()>(&mut conn)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(store.get(&k).await.unwrap(), None);
}
