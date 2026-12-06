use std::num::NonZeroUsize;
use std::time::Duration;

use litellm_infra_redis::keys::hash_tag;
use litellm_infra_redis::{
    KeySpace, RedisCache, RedisCacheAdmin, RedisClient, RedisConfig, RedisMode, WriteBatch,
};
use litellm_ports::cache::{CacheError, CacheKey, CacheStore};
use litellm_ports::cache_admin::{CacheAdmin, CacheNamespace};
use litellm_test_suite::live;
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;

use super::{assert_aged, entry, key, remaining_ttl_contract, store_contract, team};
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
async fn get_reports_the_remaining_ttl() {
    let t = TestRedis::new("infra_cache_remaining").unwrap();
    remaining_ttl_contract(&cache(&t).await).await;
}

#[tokio::test]
async fn payload_roundtrip_and_ttl() {
    let t = TestRedis::new("infra_cache_ttl").unwrap();
    let cache = cache(&t).await;
    let k = key(team(), 3);
    let stored = entry(&[0, 159, 146, 150, 255, 0], 1);
    cache.put(&k, stored.clone()).await.unwrap();
    assert_aged(cache.get(&k).await.unwrap(), &stored);

    let raw_key = KeySpace::new(t.prefix()).cache(&k.team.to_string(), &k.digest_hex());
    let mut conn = t.connection().await.unwrap();
    let pttl: i64 = redis::cmd("PTTL")
        .arg(&raw_key)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert!((901..=1000).contains(&pttl), "PX lifetime was {pttl}");

    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert_eq!(cache.get(&k).await, Ok(None));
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

// Buffered writes (appendix A.3.4 redis batch, ruling 70), on the real Redis rig.

fn batch(flush_size: usize, flush_interval: Duration) -> WriteBatch {
    WriteBatch {
        flush_size: NonZeroUsize::new(flush_size).unwrap(),
        flush_interval,
    }
}

async fn batched(t: &TestRedis, flush_size: usize, flush_interval: Duration) -> RedisCache {
    cache(t)
        .await
        .with_write_batch(batch(flush_size, flush_interval))
}

/// Whether the entry of `k` is stored in Redis itself (not only buffered).
async fn stored(t: &TestRedis, k: &CacheKey) -> bool {
    let raw_key = KeySpace::new(t.prefix()).cache(&k.team.to_string(), &k.digest_hex());
    let mut conn = t.connection().await.unwrap();
    redis::cmd("EXISTS")
        .arg(&raw_key)
        .query_async::<i64>(&mut conn)
        .await
        .unwrap()
        == 1
}

const LONG: Duration = Duration::from_secs(300);

#[tokio::test]
async fn a_batched_cache_honours_the_store_contract() {
    let t = TestRedis::new("infra_cache_batch_contract").unwrap();
    let cache = batched(&t, 100, LONG).await;
    store_contract(&cache).await;
    remaining_ttl_contract(&cache).await;
}

#[tokio::test]
async fn a_full_buffer_is_written_at_once_and_a_partial_one_waits() {
    let t = TestRedis::new("infra_cache_batch_size").unwrap();
    let cache = batched(&t, 3, LONG).await;
    let team = team();
    let keys = [key(team, 1), key(team, 2), key(team, 3), key(team, 4)];
    for k in &keys[..2] {
        cache.put(k, entry(b"held", 60)).await.unwrap();
    }
    for k in &keys[..2] {
        assert!(!stored(&t, k).await, "a partial buffer is not written");
    }
    cache.put(&keys[2], entry(b"held", 60)).await.unwrap();
    for k in &keys[..3] {
        assert!(stored(&t, k).await, "the full buffer is written");
    }
    cache.put(&keys[3], entry(b"held", 60)).await.unwrap();
    assert!(!stored(&t, &keys[3]).await);
    assert_aged(cache.get(&keys[3]).await.unwrap(), &entry(b"held", 60));
}

#[tokio::test]
async fn the_interval_and_the_shutdown_write_the_buffer_and_later_writes_go_straight_through() {
    let t = TestRedis::new("infra_cache_batch_timer").unwrap();
    let cache = batched(&t, 100, Duration::from_millis(200)).await;
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let flusher = cache.clone();
    let task = tokio::spawn(async move {
        flusher
            .flush_periodically(async move {
                stopped.await.ok();
            })
            .await
    });
    let team = team();
    let (by_timer, by_shutdown, after) = (key(team, 1), key(team, 2), key(team, 3));
    cache.put(&by_timer, entry(b"timer", 60)).await.unwrap();
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert!(stored(&t, &by_timer).await, "the interval wrote the buffer");

    let slow = batched(&t, 100, LONG).await;
    let (stop_slow, slow_stopped) = tokio::sync::oneshot::channel::<()>();
    let slow_flusher = slow.clone();
    let slow_task = tokio::spawn(async move {
        slow_flusher
            .flush_periodically(async move {
                slow_stopped.await.ok();
            })
            .await
    });
    slow.put(&by_shutdown, entry(b"shutdown", 60))
        .await
        .unwrap();
    assert!(!stored(&t, &by_shutdown).await);
    stop_slow.send(()).unwrap();
    slow_task.await.unwrap();
    assert!(
        stored(&t, &by_shutdown).await,
        "the shutdown wrote the buffer"
    );
    slow.put(&after, entry(b"after", 60)).await.unwrap();
    assert!(
        stored(&t, &after).await,
        "a write after shutdown is not buffered"
    );

    stop.send(()).unwrap();
    task.await.unwrap();
}

#[tokio::test]
async fn a_get_sees_the_buffered_write_over_an_older_stored_entry() {
    let t = TestRedis::new("infra_cache_batch_newer").unwrap();
    let k = key(team(), 1);
    cache(&t).await.put(&k, entry(b"older", 60)).await.unwrap();
    let cache = batched(&t, 100, LONG).await;
    cache.put(&k, entry(b"newer", 60)).await.unwrap();
    assert_aged(cache.get(&k).await.unwrap(), &entry(b"newer", 60));
}

#[tokio::test]
async fn a_spent_buffered_write_is_neither_returned_nor_written() {
    let t = TestRedis::new("infra_cache_batch_spent").unwrap();
    let cache = batched(&t, 100, LONG).await;
    let k = key(team(), 1);
    cache.put(&k, entry(b"short", 1)).await.unwrap();
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    assert_eq!(cache.get(&k).await, Ok(None));
    cache
        .put(&key(k.team, 2), entry(b"short", 1))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    cache.flush_periodically(std::future::ready(())).await;
    assert!(!stored(&t, &key(k.team, 2)).await);
}

/// A namespace flush on one instance fences the team before it removes anything: the writes
/// another instance still buffers for that team are neither returned nor written, while its
/// writes for other teams are.
#[tokio::test]
async fn a_namespace_flush_keeps_every_instances_buffered_writes_of_the_team_out() {
    let t = TestRedis::new("infra_cache_batch_flush").unwrap();
    let cfg = batch(100, LONG);
    let here = batched(&t, 100, LONG).await;
    let elsewhere = batched(&t, 100, LONG).await;
    let admin =
        RedisCacheAdmin::new(connect(&t).await, KeySpace::new(t.prefix())).with_write_fence(cfg);
    let (flushed, kept) = (team(), team());
    let (mine, theirs, read, other) = (
        key(flushed, 1),
        key(flushed, 2),
        key(flushed, 3),
        key(kept, 1),
    );
    here.put(&mine, entry(b"mine", 60)).await.unwrap();
    elsewhere.put(&theirs, entry(b"theirs", 60)).await.unwrap();
    elsewhere.put(&read, entry(b"read", 60)).await.unwrap();
    elsewhere.put(&other, entry(b"other", 60)).await.unwrap();

    admin
        .retire_namespace(&CacheNamespace(flushed))
        .await
        .unwrap();
    assert_eq!(here.forget_team(flushed), 1);

    assert_eq!(here.get(&mine).await, Ok(None));
    assert_eq!(
        elsewhere.get(&read).await,
        Ok(None),
        "a fenced write is not read"
    );
    elsewhere.flush_periodically(std::future::ready(())).await;
    assert!(!stored(&t, &theirs).await, "the fenced write is refused");
    assert!(
        stored(&t, &other).await,
        "another team's write goes through"
    );
}

/// A delete of one key fences it: a write of that key another instance buffers is not brought
/// back, and the other keys of the team are untouched.
#[tokio::test]
async fn a_deleted_key_is_not_brought_back_by_another_instances_buffered_write() {
    let t = TestRedis::new("infra_cache_batch_delete").unwrap();
    let elsewhere = batched(&t, 100, LONG).await;
    let reader = batched(&t, 100, LONG).await;
    let admin = RedisCacheAdmin::new(connect(&t).await, KeySpace::new(t.prefix()))
        .with_write_fence(batch(100, LONG));
    let team = team();
    let (deleted, kept) = (key(team, 1), key(team, 2));
    elsewhere.put(&deleted, entry(b"gone", 60)).await.unwrap();
    elsewhere.put(&kept, entry(b"kept", 60)).await.unwrap();
    reader.put(&deleted, entry(b"gone", 60)).await.unwrap();

    admin.delete_key(&deleted).await.unwrap();

    assert_eq!(
        reader.get(&deleted).await,
        Ok(None),
        "a fenced write is not read"
    );
    elsewhere.flush_periodically(std::future::ready(())).await;
    assert!(!stored(&t, &deleted).await, "the fenced write is refused");
    assert!(stored(&t, &kept).await);
    assert_eq!(elsewhere.get(&deleted).await, Ok(None));
}

#[test]
fn a_fence_outlives_the_longest_wait_of_a_buffered_write() {
    let cfg = batch(100, Duration::from_secs(5));
    assert_eq!(
        cfg.fence_ttl(Duration::from_secs(1)),
        Duration::from_secs(5 + 2 + 1)
    );
    let space = KeySpace::new("lgwtest:fence:");
    let team = team();
    let k = key(team, 1);
    let entry_key = space.cache(&team.to_string(), &k.digest_hex());
    let team_fence = space.cache_team_fence(&team.to_string());
    let key_fence = space.cache_key_fence(&team.to_string(), &k.digest_hex());
    assert_eq!(hash_tag(&team_fence), hash_tag(&entry_key));
    assert_eq!(hash_tag(&key_fence), hash_tag(&entry_key));
    assert!(
        !team_fence.starts_with(&space.scoped("cache", "team", &team.to_string(), &[""])),
        "a fence is outside the namespace a flush scans"
    );
}
