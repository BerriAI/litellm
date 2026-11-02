use std::time::Duration;

use litellm_infra_redis::keys::hash_tag;
use litellm_infra_redis::{KeySpace, RedisCache, RedisClient, RedisConfig, RedisMode};
use litellm_ports::cache::{CacheError, CacheStore};
use litellm_test_suite::live;
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;

use super::{entry, key, store_contract, team};
use crate::infra_redis::limiter::connect;

async fn cache(t: &TestRedis) -> RedisCache {
    RedisCache::new(connect(t).await, KeySpace::new(t.prefix()))
}

#[tokio::test]
async fn contract() {
    let t = TestRedis::new("infra_cache_contract").unwrap();
    store_contract(&cache(&t).await).await;
}

#[tokio::test]
async fn payload_roundtrip_and_ttl() {
    let t = TestRedis::new("infra_cache_ttl").unwrap();
    let cache = cache(&t).await;
    let k = key(team(), 3);
    let stored = entry(&[0, 159, 146, 150, 255, 0], 1);
    cache.put(&k, stored.clone()).await.unwrap();
    assert_eq!(cache.get(&k).await, Ok(Some(stored)));

    let raw_key = KeySpace::new(t.prefix()).cache(&k.team.to_string(), &k.digest_hex());
    let mut conn = t.connection().await.unwrap();
    let pttl: i64 = redis::cmd("PTTL")
        .arg(&raw_key)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert!((1..=1000).contains(&pttl), "PX lifetime was {pttl}");

    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert_eq!(cache.get(&k).await, Ok(None));
}

#[tokio::test]
async fn zero_ttl_writes_nothing() {
    let t = TestRedis::new("infra_cache_zero_ttl").unwrap();
    let cache = cache(&t).await;
    let k = key(team(), 4);
    cache.put(&k, entry(b"x", 0)).await.unwrap();
    let raw_key = KeySpace::new(t.prefix()).cache(&k.team.to_string(), &k.digest_hex());
    let mut conn = t.connection().await.unwrap();
    let exists: i64 = redis::cmd("EXISTS")
        .arg(&raw_key)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(exists, 0);
}

#[tokio::test]
async fn truncated_value_is_corrupt() {
    let t = TestRedis::new("infra_cache_corrupt").unwrap();
    let cache = cache(&t).await;
    let k = key(team(), 5);
    let raw_key = KeySpace::new(t.prefix()).cache(&k.team.to_string(), &k.digest_hex());
    let mut conn = t.connection().await.unwrap();
    redis::cmd("SET")
        .arg(&raw_key)
        .arg(&b"abc"[..])
        .arg("PX")
        .arg(5000)
        .query_async::<()>(&mut conn)
        .await
        .unwrap();
    assert_eq!(cache.get(&k).await, Err(CacheError::Corrupt));
}

#[tokio::test]
async fn unreachable_redis_is_unavailable() {
    let port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let client = RedisClient::connect_lazy(RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://127.0.0.1:{port}")),
    }));
    let cache = RedisCache::new(client, KeySpace::new("lgwtest:unreachable:"));
    let k = key(team(), 6);
    assert_eq!(cache.get(&k).await, Err(CacheError::Unavailable));
    assert_eq!(
        cache.put(&k, entry(b"x", 5)).await,
        Err(CacheError::Unavailable)
    );
}

#[test]
fn keys_carry_team_hash_tag() {
    let space = KeySpace::new("lgwtest:tag:");
    let (team_a, team_b) = (team(), team());
    let first = key(team_a, 1);
    let second = key(team_a, 2);
    let key_of =
        |k: &litellm_ports::cache::CacheKey| space.cache(&k.team.to_string(), &k.digest_hex());

    assert_eq!(
        key_of(&first),
        format!("lgwtest:tag:cache:{{team:{team_a}}}:{}", "01".repeat(32))
    );
    assert_eq!(
        hash_tag(&key_of(&first)),
        Some(format!("team:{team_a}").as_str())
    );
    assert_eq!(hash_tag(&key_of(&first)), hash_tag(&key_of(&second)));
    assert_ne!(key_of(&first), key_of(&second));
    assert_ne!(
        hash_tag(&key_of(&first)),
        hash_tag(&key_of(&key(team_b, 1)))
    );
}

#[tokio::test]
async fn cluster_keys_share_slot() {
    let Some(env) = live::require(
        "infra_cache::redis::cluster_keys_share_slot",
        &["LITELLM_TEST_REDIS_CLUSTER_URLS"],
    )
    .unwrap() else {
        return;
    };
    let urls: Vec<String> = env["LITELLM_TEST_REDIS_CLUSTER_URLS"]
        .split(',')
        .map(|url| url.trim().to_owned())
        .collect();
    let t = TestRedis::new("infra_cache_cluster").unwrap();
    let space = KeySpace::new(t.prefix());
    let team = team();
    let keys = [key(team, 1), key(team, 2)];
    let cluster = redis::cluster::ClusterClient::new(urls.clone()).unwrap();
    let mut raw = cluster.get_async_connection().await.unwrap();
    let mut slots = Vec::new();
    for k in &keys {
        let slot: i64 = redis::cmd("CLUSTER")
            .arg("KEYSLOT")
            .arg(space.cache(&k.team.to_string(), &k.digest_hex()))
            .query_async(&mut raw)
            .await
            .unwrap();
        slots.push(slot);
    }
    assert_eq!(slots[0], slots[1]);

    let mut config = RedisConfig::new(RedisMode::Cluster {
        urls: urls.into_iter().map(SecretValue::new).collect(),
    });
    config.key_prefix = t.prefix().to_owned();
    let client = RedisClient::connect_lazy(config);
    let cache = RedisCache::new(client, space);
    let stored = entry(b"cluster payload", 30);
    let mut result = Err(CacheError::Unavailable);
    for _ in 0..50 {
        result = cache.put(&keys[0], stored.clone()).await;
        if result.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(result, Ok(()));
    assert_eq!(cache.get(&keys[0]).await, Ok(Some(stored)));
    cache.delete(&keys[0]).await.unwrap();
}
