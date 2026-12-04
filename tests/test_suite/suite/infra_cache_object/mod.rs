//! The object store L2 cache (`S3CacheStore`, `GcsCacheStore`, `AzureBlobCacheStore`) against
//! local fakes of the object REST of each store: the `CacheStore` contract, the object name, the
//! remaining TTL, the size cap, the error classes and the credential schemes.

mod azure_blob;
mod gcs;
mod s3;

use std::num::NonZeroU32;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::ids::TeamId;
use litellm_infra_cache_object::AccessToken;
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_ports::cache::{CacheEntry, CacheError, CacheKey, CacheStore};
use litellm_util::secret::SecretValue;
use ulid::Ulid;

use crate::app::router::fixture::FixedClock;

/// When the entries of these tests were stored.
pub(super) const STORED_AT_MS: u64 = 1_700_000_123_456;

pub(super) fn clock_at(offset_ms: u64) -> Arc<FixedClock> {
    FixedClock::at_ms(i64::try_from(STORED_AT_MS + offset_ms).unwrap())
}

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
        stored_at_ms: STORED_AT_MS,
        ttl_s: NonZeroU32::new(ttl_s).unwrap(),
    }
}

/// A bearer token source with a fixed answer.
pub(super) struct StaticToken(pub Result<&'static str, &'static str>);

impl AccessToken for StaticToken {
    fn token(&self) -> BoxFuture<'_, Result<SecretValue, CloudAuthError>> {
        let answer = self
            .0
            .map(SecretValue::new)
            .map_err(|reason| CloudAuthError::Token(reason.to_owned()));
        Box::pin(std::future::ready(answer))
    }
}

/// The behavior every store shares, run against `store` whose clock stands `offset_ms` after the
/// entries were stored. `object_path` is where the fake keeps the object of `key`.
pub(super) async fn remaining_ttl_and_expiry(
    store: &impl CacheStore,
    clock: &FixedClock,
    paths: impl Fn() -> Vec<String>,
) {
    let k = key(team(), 3);
    store.put(&k, entry(b"aging", 60)).await.unwrap();
    clock.set_ms(i64::try_from(STORED_AT_MS + 20_000).unwrap());
    assert_eq!(store.get(&k).await.unwrap().unwrap().ttl_s.get(), 40);
    clock.set_ms(i64::try_from(STORED_AT_MS + 20_500).unwrap());
    assert_eq!(
        store.get(&k).await.unwrap().unwrap().ttl_s.get(),
        40,
        "a started second counts as left"
    );
    clock.set_ms(i64::try_from(STORED_AT_MS + 60_000).unwrap());
    assert_eq!(store.get(&k).await, Ok(None), "the lifetime has run out");
    assert!(paths().is_empty(), "the expired object is deleted");
}

pub(super) fn is_backend_error(error: &CacheError) -> bool {
    matches!(error, CacheError::Backend(_))
}

/// Limits with a listing page of two names, so that a flush of a few objects walks pages.
pub(super) fn limits(max_object_bytes: usize) -> litellm_infra_cache_object::ObjectLimits {
    litellm_infra_cache_object::ObjectLimits {
        max_object_bytes,
        flush_page_size: 2,
        flush_max_pages: 50,
        flush_concurrency: 4,
    }
}

/// A flush of one team across listing pages: five objects of one team and two of another, pages of
/// two names. The team's objects go and the count is exact, the other team's stay readable, a
/// second flush finds nothing, and a flush that cannot finish is an error to repeat.
pub(super) async fn team_flush_contract<S>(
    store: &S,
    paths: impl Fn() -> Vec<String>,
    unavailable: impl Fn(Option<u16>),
) where
    S: CacheStore + litellm_ports::cache_admin::TeamFlush,
{
    let (mine, theirs) = (team(), team());
    for seed in 1..=5 {
        store
            .put(&key(mine, seed), entry(b"mine", 60))
            .await
            .unwrap();
    }
    for seed in 1..=2 {
        store
            .put(&key(theirs, seed), entry(b"theirs", 60))
            .await
            .unwrap();
    }
    assert_eq!(paths().len(), 7);

    unavailable(Some(503));
    assert_eq!(
        store.flush_team(mine).await,
        Err(CacheError::Unavailable),
        "a store that cannot answer fails the flush"
    );
    unavailable(None);
    assert_eq!(paths().len(), 7, "nothing was removed while it failed");

    assert_eq!(store.flush_team(mine).await, Ok(5));
    for seed in 1..=5 {
        assert_eq!(store.get(&key(mine, seed)).await, Ok(None));
    }
    for seed in 1..=2 {
        assert!(store.get(&key(theirs, seed)).await.unwrap().is_some());
    }
    assert_eq!(paths().len(), 2);
    assert_eq!(store.flush_team(mine).await, Ok(0));
    assert_eq!(store.flush_team(theirs).await, Ok(2));
    assert!(paths().is_empty());
}
