//! `litellm-infra-cache-memory` (`memory`) and `RedisCache` (`redis`): both honour the
//! `CacheStore` contract (`store_contract`).

mod memory;
mod redis;

use bytes::Bytes;
use litellm_domain::ids::TeamId;
use litellm_ports::cache::{CacheEntry, CacheKey, CacheStore};
use ulid::Ulid;

pub(super) fn team() -> TeamId {
    TeamId::new(Ulid::new())
}

pub(super) fn key(team: TeamId, seed: u8) -> CacheKey {
    CacheKey {
        team,
        digest: [seed; 32],
    }
}

pub(super) fn entry(payload: &[u8], ttl_s: u32) -> CacheEntry {
    CacheEntry {
        payload: Bytes::copy_from_slice(payload),
        stored_at_ms: 1_700_000_123_456,
        ttl_s,
    }
}

pub(super) async fn store_contract(store: &impl CacheStore) {
    let (team_a, team_b) = (team(), team());
    let k = key(team_a, 7);
    assert_eq!(store.get(&k).await, Ok(None));

    let binary: Vec<u8> = (0..=255u8).chain([0, 0, 255, 10, 13]).collect();
    let stored = entry(&binary, 60);
    store.put(&k, stored.clone()).await.unwrap();
    assert_eq!(store.get(&k).await, Ok(Some(stored)));

    let replacement = entry(b"second", 60);
    store.put(&k, replacement.clone()).await.unwrap();
    assert_eq!(store.get(&k).await, Ok(Some(replacement)));

    let other_team = CacheKey {
        team: team_b,
        digest: k.digest,
    };
    assert_eq!(store.get(&other_team).await, Ok(None));
    let theirs = entry(b"theirs", 60);
    store.put(&other_team, theirs.clone()).await.unwrap();
    store.delete(&k).await.unwrap();
    assert_eq!(store.get(&k).await, Ok(None));
    assert_eq!(store.get(&other_team).await, Ok(Some(theirs)));

    store.delete(&k).await.unwrap();
    store.put(&k, entry(b"expired already", 0)).await.unwrap();
    assert_eq!(store.get(&k).await, Ok(None));
    store.delete(&other_team).await.unwrap();
}
