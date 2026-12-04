use std::time::Duration;

use bytes::Bytes;
use litellm_infra_cache_semantic::{FlushScan, RedisSemanticStore};
use litellm_infra_redis::KeySpace;
use litellm_ports::semantic_cache::{EntryId, SemanticEntry, SemanticStore};
use litellm_test_suite::redis::TestRedis;

use super::{entry, namespace, team};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

async fn store(case: &str, cap: usize) -> (RedisSemanticStore, TestRedis) {
    let redis = TestRedis::new(case).unwrap();
    let store = RedisSemanticStore::new(
        connect(&redis).await,
        KeySpace::new(redis.prefix()),
        cap,
        FlushScan {
            count: 2,
            steps_per_call: 1,
        },
    );
    (store, redis)
}

#[tokio::test]
async fn redis_store_ranks_best_first_within_the_threshold_and_k() {
    bounded(async {
        let (store, _redis) = store("semantic_redis_rank", 1000).await;
        let ns = namespace(team(), 1);
        store
            .put(&ns, entry(1, &[1.0, 0.0, 0.0], b"exact", 60))
            .await
            .unwrap();
        store
            .put(&ns, entry(2, &[0.9, 0.436, 0.0], b"near", 60))
            .await
            .unwrap();
        store
            .put(&ns, entry(3, &[0.0, 1.0, 0.0], b"far", 60))
            .await
            .unwrap();

        let hits = store.search(&ns, &[1.0, 0.0, 0.0], 10, 0.5).await.unwrap();
        let payloads: Vec<&[u8]> = hits.iter().map(|hit| hit.payload.as_ref()).collect();
        assert_eq!(payloads, [b"exact".as_ref(), b"near".as_ref()]);
        assert!((hits[0].score - 1.0).abs() < 1e-6);
        assert!(hits[0].score > hits[1].score);
        assert_eq!(
            store
                .search(&ns, &[1.0, 0.0, 0.0], 1, -1.0)
                .await
                .unwrap()
                .len(),
            1
        );
        assert!(
            store
                .search(&ns, &[1.0, 0.0], 10, -1.0)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            store
                .search(&ns, &[1.0, 0.0, 0.0], 0, -1.0)
                .await
                .unwrap()
                .is_empty()
        );
    })
    .await;
}

#[tokio::test]
async fn redis_namespaces_never_meet() {
    bounded(async {
        let (store, _redis) = store("semantic_redis_isolation", 1000).await;
        let (team_a, team_b) = (team(), team());
        store
            .put(&namespace(team_a, 1), entry(1, &[1.0, 0.0], b"a", 60))
            .await
            .unwrap();
        for other in [namespace(team_b, 1), namespace(team_a, 2)] {
            assert!(
                store
                    .search(&other, &[1.0, 0.0], 10, -1.0)
                    .await
                    .unwrap()
                    .is_empty()
            );
        }
        let own = store
            .search(&namespace(team_a, 1), &[1.0, 0.0], 10, -1.0)
            .await
            .unwrap();
        assert_eq!(own.len(), 1);
    })
    .await;
}

#[tokio::test]
async fn redis_put_replaces_the_same_id_and_delete_removes_it() {
    bounded(async {
        let (store, _redis) = store("semantic_redis_replace", 1000).await;
        let ns = namespace(team(), 1);
        store
            .put(&ns, entry(1, &[1.0, 0.0], b"first", 60))
            .await
            .unwrap();
        store
            .put(&ns, entry(1, &[1.0, 0.0], b"second", 60))
            .await
            .unwrap();
        let hits = store.search(&ns, &[1.0, 0.0], 10, -1.0).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].payload, Bytes::from_static(b"second"));
        store.delete(&ns, EntryId([1; 16])).await.unwrap();
        assert!(
            store
                .search(&ns, &[1.0, 0.0], 10, -1.0)
                .await
                .unwrap()
                .is_empty()
        );
        store.delete(&ns, EntryId([1; 16])).await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn redis_expired_entries_are_not_returned() {
    bounded(async {
        let (store, _redis) = store("semantic_redis_expiry", 1000).await;
        let ns = namespace(team(), 1);
        store
            .put(&ns, entry(1, &[1.0, 0.0], b"short", 1))
            .await
            .unwrap();
        store
            .put(&ns, entry(2, &[1.0, 0.0], b"long", 60))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(1300)).await;
        let hits = store.search(&ns, &[1.0, 0.0], 10, -1.0).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].payload, Bytes::from_static(b"long"));
    })
    .await;
}

#[tokio::test]
async fn redis_backend_is_bounded_at_1000_entries_per_namespace_and_evicts_oldest() {
    bounded(async {
        let (store, _redis) = store("semantic_redis_bound", 1000).await;
        let ns = namespace(team(), 1);
        for index in 0u32..1005 {
            let mut id = [0u8; 16];
            id[..4].copy_from_slice(&index.to_be_bytes());
            let vector = [1.0, f32::from(u16::try_from(index).unwrap()) / 1000.0, 0.5];
            let entry = SemanticEntry {
                id: EntryId(id),
                vector: vector.to_vec(),
                payload: Bytes::copy_from_slice(&index.to_be_bytes()),
                ttl: std::num::NonZeroU32::new(60).unwrap(),
            };
            store.put(&ns, entry).await.unwrap();
        }
        let hits = store
            .search(&ns, &[1.0, 0.0, 0.5], 5000, -1.0)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1000);
        let kept: std::collections::BTreeSet<u32> = hits
            .iter()
            .map(|hit| u32::from_be_bytes(hit.payload.as_ref().try_into().unwrap()))
            .collect();
        assert!(
            (0..5).all(|oldest| !kept.contains(&oldest)),
            "the five oldest are evicted"
        );
        assert!((5..1005).all(|newer| kept.contains(&newer)));
    })
    .await;
}

#[tokio::test]
async fn redis_refuses_an_unusable_vector() {
    bounded(async {
        let (store, _redis) = store("semantic_redis_vector", 1000).await;
        let ns = namespace(team(), 1);
        assert!(store.put(&ns, entry(1, &[], b"x", 60)).await.is_err());
        assert!(
            store
                .put(&ns, entry(1, &[f32::NAN, 1.0], b"x", 60))
                .await
                .is_err()
        );
    })
    .await;
}

#[tokio::test]
async fn redis_team_flush_removes_every_namespace_of_that_team_only() {
    bounded(async {
        let (store, redis) = store("semantic_redis_flush", 1000).await;
        let (mine, theirs) = (team(), team());
        for seed in 1..=3 {
            let ns = namespace(mine, seed);
            store
                .put(&ns, entry(1, &[1.0, 0.0], b"a", 60))
                .await
                .unwrap();
            store
                .put(&ns, entry(2, &[0.0, 1.0], b"b", 60))
                .await
                .unwrap();
        }
        store
            .put(&namespace(theirs, 1), entry(1, &[1.0, 0.0], b"t", 60))
            .await
            .unwrap();

        assert_eq!(store.flush_team(mine).await, Ok(6), "entries, not keys");
        for seed in 1..=3 {
            assert!(
                store
                    .search(&namespace(mine, seed), &[1.0, 0.0], 10, -1.0)
                    .await
                    .unwrap()
                    .is_empty()
            );
        }
        assert_eq!(
            store
                .search(&namespace(theirs, 1), &[1.0, 0.0], 10, -1.0)
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(store.flush_team(mine).await, Ok(0));
        let mut connection = redis.connection().await.unwrap();
        let left: Vec<String> = ::redis::cmd("KEYS")
            .arg(format!("{}*", redis.prefix()))
            .query_async(&mut connection)
            .await
            .unwrap();
        assert!(
            left.iter().all(|key| key.contains(&theirs.to_string())),
            "only the other team's keys remain: {left:?}"
        );
        assert_eq!(store.flush_team(theirs).await, Ok(1));
    })
    .await;
}
