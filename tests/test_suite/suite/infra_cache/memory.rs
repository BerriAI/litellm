use std::time::Duration;

use litellm_infra_cache_memory::MemoryCache;
use litellm_ports::cache::CacheStore;

use super::{entry, key, store_contract, team};

#[tokio::test]
async fn contract() {
    store_contract(&MemoryCache::new(1 << 20)).await;
}

#[tokio::test]
async fn ttl_and_capacity_eviction() {
    let cache = MemoryCache::new(1 << 20);
    let k = key(team(), 1);
    cache.put(&k, entry(b"short", 1)).await.unwrap();
    assert!(cache.get(&k).await.unwrap().is_some());
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert_eq!(cache.get(&k).await, Ok(None));

    let capacity = 4096;
    let cache = MemoryCache::new(capacity);
    let team = team();
    let payload = vec![0xAB; 1000];
    for seed in 0..10 {
        cache
            .put(&key(team, seed), entry(&payload, 60))
            .await
            .unwrap();
    }
    let held = cache.weighted_bytes();
    assert!(held <= capacity, "{held} bytes held over {capacity}");
    assert!(held > capacity / 2, "evicted far more than needed: {held}");
    assert_eq!(cache.get(&key(team, 0)).await, Ok(None));
    assert!(cache.get(&key(team, 9)).await.unwrap().is_some());
}

#[tokio::test]
async fn weight_follows_payload_size() {
    let cache = MemoryCache::new(1 << 20);
    let team = team();
    cache.put(&key(team, 1), entry(&[0; 10], 60)).await.unwrap();
    let small = cache.weighted_bytes();
    cache
        .put(&key(team, 2), entry(&[0; 10_000], 60))
        .await
        .unwrap();
    assert!(cache.weighted_bytes() - small >= 10_000);
}

#[tokio::test]
async fn replacing_an_entry_takes_the_new_ttl() {
    let cache = MemoryCache::new(1 << 20);
    let k = key(team(), 1);
    cache.put(&k, entry(b"a", 1)).await.unwrap();
    cache.put(&k, entry(b"b", 5)).await.unwrap();
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert_eq!(cache.get(&k).await, Ok(Some(entry(b"b", 5))));
}
