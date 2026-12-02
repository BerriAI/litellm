//! `RedisSandboxCache` (design §8.23.6) and `RedisOriginals` (design §8.23.10) on the shared Redis
//! under the case prefix: the sandbox of a session lives 15 minutes and an identity keeps at most
//! 10, and the originals of a compressed request are keyed by team so another team's call id reads
//! nothing.

use std::time::Duration;

use litellm_domain::ids::TeamId;
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisConfig, RedisMode, RedisOriginals, RedisSandboxCache,
};
use litellm_ports::compression::{OriginalsError, OriginalsStore};
use litellm_ports::sandbox::{SandboxCache, SandboxCachePolicy};
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;
use ulid::Ulid;

use super::limiter::connect;

const POLICY: SandboxCachePolicy = SandboxCachePolicy {
    ttl: Duration::from_secs(15 * 60),
    cap: 10,
};

async fn cache(t: &TestRedis) -> RedisSandboxCache {
    RedisSandboxCache::new(connect(t).await, KeySpace::new(t.prefix()))
}

#[tokio::test]
async fn a_session_reads_back_its_sandbox_and_another_session_gets_its_own() {
    let t = TestRedis::new("sbx_cache_roundtrip").unwrap();
    let cache = cache(&t).await;
    let first = Ulid::new();
    assert_eq!(
        cache.acquire("key-1", "s-1", first, POLICY).await.unwrap(),
        first
    );
    assert_eq!(
        cache
            .acquire("key-1", "s-1", Ulid::new(), POLICY)
            .await
            .unwrap(),
        first,
        "the same session keeps its sandbox"
    );
    let second = Ulid::new();
    assert_eq!(
        cache.acquire("key-1", "s-2", second, POLICY).await.unwrap(),
        second
    );
    let other_identity = Ulid::new();
    assert_eq!(
        cache
            .acquire("key-2", "s-1", other_identity, POLICY)
            .await
            .unwrap(),
        other_identity,
        "an identity never reads another identity's sandbox"
    );
}

#[tokio::test]
async fn sandbox_identity_cap_is_10_and_cache_ttl_is_15_minutes() {
    let t = TestRedis::new("sbx_cache_cap").unwrap();
    let cache = cache(&t).await;
    let mut ids = Vec::new();
    for session in 0..11 {
        let id = Ulid::new();
        ids.push(id);
        cache
            .acquire("key-1", &format!("s-{session}"), id, POLICY)
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let fresh = Ulid::new();
    assert_eq!(
        cache.acquire("key-1", "s-0", fresh, POLICY).await.unwrap(),
        fresh,
        "the eleventh session evicted the least recently used one"
    );
    assert_eq!(
        cache
            .acquire("key-1", "s-10", Ulid::new(), POLICY)
            .await
            .unwrap(),
        ids[10]
    );
    let mut conn = t.connection().await.unwrap();
    let keys: Vec<String> = redis::cmd("KEYS")
        .arg(format!("{}sbx:*", t.prefix()))
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(keys.len(), 2);
    for key in keys {
        let ttl: i64 = redis::cmd("PTTL")
            .arg(&key)
            .query_async(&mut conn)
            .await
            .unwrap();
        assert!(
            ttl > 14 * 60 * 1000 && ttl <= 15 * 60 * 1000,
            "ttl was {ttl} ms"
        );
    }
}

#[tokio::test]
async fn an_unused_sandbox_expires_with_its_lifetime() {
    let t = TestRedis::new("sbx_cache_expiry").unwrap();
    let cache = cache(&t).await;
    let short = SandboxCachePolicy {
        ttl: Duration::from_millis(100),
        cap: 10,
    };
    let first = Ulid::new();
    cache.acquire("key-1", "s-1", first, short).await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let second = Ulid::new();
    assert_eq!(
        cache.acquire("key-1", "s-1", second, short).await.unwrap(),
        second
    );
}

#[tokio::test]
async fn an_unreachable_redis_is_unavailable_not_a_panic() {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://127.0.0.1:{port}")),
    });
    cfg.connect_timeout = Duration::from_millis(300);
    cfg.key_prefix = "lgwtest:sbx_down:".to_owned();
    let down = RedisSandboxCache::new(
        RedisClient::connect_lazy(cfg),
        KeySpace::new("lgwtest:sbx_down:"),
    );
    assert!(down.acquire("k", "s", Ulid::new(), POLICY).await.is_err());
}

fn team() -> TeamId {
    TeamId::new(Ulid::new())
}

#[tokio::test]
async fn originals_are_stored_per_team_and_expire() {
    let t = TestRedis::new("originals_roundtrip").unwrap();
    let store = RedisOriginals::new(connect(&t).await, KeySpace::new(t.prefix()));
    let mine = team();
    store
        .put(mine, "01J0CALL", b"sealed-bytes", Duration::from_secs(900))
        .await
        .unwrap();
    assert_eq!(
        store.get(mine, "01J0CALL").await.unwrap().as_deref(),
        Some(&b"sealed-bytes"[..])
    );
    assert_eq!(
        store.get(team(), "01J0CALL").await.unwrap(),
        None,
        "another team's id of the same call reads nothing"
    );
    store
        .put(mine, "01J0SHORT", b"x", Duration::from_millis(50))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(store.get(mine, "01J0SHORT").await.unwrap(), None);
}

#[tokio::test]
async fn a_call_id_that_is_not_plain_never_reaches_a_key() {
    let t = TestRedis::new("originals_ids").unwrap();
    let store = RedisOriginals::new(connect(&t).await, KeySpace::new(t.prefix()));
    let mine = team();
    for bad in ["", "a}b", "a:b", "../x", &"a".repeat(65)] {
        assert_eq!(
            store.put(mine, bad, b"x", Duration::from_secs(5)).await,
            Err(OriginalsError::Unavailable)
        );
        assert_eq!(store.get(mine, bad).await.unwrap(), None);
    }
}
