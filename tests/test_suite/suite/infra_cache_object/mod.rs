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
