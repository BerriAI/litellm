use std::time::{Duration, Instant};

use litellm_infra_cache_memory::MemoryCache;
use litellm_ports::cache::CacheStore;

use super::{entry, key, remaining_ttl_contract, store_contract, team};

#[tokio::test]
async fn contract() {
    store_contract(&MemoryCache::new(1 << 20)).await;
}

#[tokio::test]
async fn get_reports_the_remaining_ttl() {
    remaining_ttl_contract(&MemoryCache::new(1 << 20)).await;
}

#[tokio::test]
async fn ttl_and_capacity_eviction() {
    let cache = MemoryCache::new(1 << 20);
    let k = key(team(), 1);
    cache.put(&k, entry(b"short", 1)).await.unwrap();
    assert!(cache.get(&k).await.unwrap().is_some());
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert_eq!(cache.get(&k).await, Ok(None));

    let cache = MemoryCache::new(4096);
    let team = team();
    let payload = vec![0xAB; 1000];
    for seed in 0..10 {
        cache
            .put(&key(team, seed), entry(&payload, 60))
            .await
            .unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while cache.get(&key(team, 0)).await.unwrap().is_some() {
        assert!(
            Instant::now() < deadline,
            "the oldest entry was never evicted"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let mut kept = 0;
    for seed in 0..10 {
        kept += usize::from(cache.get(&key(team, seed)).await.unwrap().is_some());
    }
    assert!(
        (1..=3).contains(&kept),
        "{kept} entries of 1000+ bytes held in 4096"
    );
    assert!(cache.get(&key(team, 9)).await.unwrap().is_some());
}

#[tokio::test]
async fn replacing_an_entry_takes_the_new_ttl() {
    let cache = MemoryCache::new(1 << 20);
    let k = key(team(), 1);
    cache.put(&k, entry(b"a", 1)).await.unwrap();
    cache.put(&k, entry(b"b", 5)).await.unwrap();
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert_eq!(cache.get(&k).await.unwrap().unwrap().payload, &b"b"[..]);
}
