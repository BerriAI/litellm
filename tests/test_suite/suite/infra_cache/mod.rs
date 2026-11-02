//! `litellm-infra-cache-memory` (`memory`) and `RedisCache` (`redis`): both honour the
//! `CacheStore` contract (`store_contract`).

mod memory;
mod redis;

use std::num::NonZeroU32;
use std::time::Duration;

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
        ttl_s: NonZeroU32::new(ttl_s).unwrap(),
    }
}

/// `got` is `stored` with part of its lifetime used up.
pub(super) fn assert_aged(got: Option<CacheEntry>, stored: &CacheEntry) {
    let got = got.unwrap();
    assert_eq!(got.payload, stored.payload);
    assert_eq!(got.stored_at_ms, stored.stored_at_ms);
    assert!(
        got.ttl_s <= stored.ttl_s,
        "{} left of {}",
        got.ttl_s,
        stored.ttl_s
    );
}

/// After part of a 3 s lifetime, `get` reports what is left, not the lifetime `put` was given.
pub(super) async fn remaining_ttl_contract(store: &impl CacheStore) {
    let k = key(team(), 9);
    let stored = entry(b"aging", 3);
    store.put(&k, stored.clone()).await.unwrap();
    tokio::time::sleep(Duration::from_millis(1200)).await;
    let got = store.get(&k).await.unwrap().unwrap();
    assert_eq!(got.payload, stored.payload);
    assert!(got.ttl_s.get() < 3, "ttl_s on get was {}", got.ttl_s);
    store.delete(&k).await.unwrap();
}

pub(super) async fn store_contract(store: &impl CacheStore) {
    let (team_a, team_b) = (team(), team());
    let k = key(team_a, 7);
    assert_eq!(store.get(&k).await, Ok(None));

    let binary: Vec<u8> = (0..=255u8).chain([0, 0, 255, 10, 13]).collect();
    let stored = entry(&binary, 60);
    store.put(&k, stored.clone()).await.unwrap();
    assert_aged(store.get(&k).await.unwrap(), &stored);

    let replacement = entry(b"second", 60);
    store.put(&k, replacement.clone()).await.unwrap();
    assert_aged(store.get(&k).await.unwrap(), &replacement);

    let other_team = CacheKey {
        team: team_b,
        digest: k.digest,
    };
    assert_eq!(store.get(&other_team).await, Ok(None));
    let theirs = entry(b"theirs", 60);
    store.put(&other_team, theirs.clone()).await.unwrap();
    store.delete(&k).await.unwrap();
    assert_eq!(store.get(&k).await, Ok(None));
    assert_aged(store.get(&other_team).await.unwrap(), &theirs);

    store.delete(&k).await.unwrap();
    store.delete(&other_team).await.unwrap();
}
