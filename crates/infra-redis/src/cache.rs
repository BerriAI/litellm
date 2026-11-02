//! L2 response cache on Redis (design §8.5): `CacheStore` over the hash-tagged key
//! `cache:{team:<id>}:<hex digest>`. The payload is opaque (ciphertext, D41); it is stored behind
//! an 8-byte big-endian `stored_at_ms` in one string, with `PX` as lifetime, and `get` reports the
//! lifetime still left (`PTTL`).

use std::num::NonZeroU32;

use bytes::Bytes;
use litellm_ports::cache::{CacheEntry, CacheError, CacheKey, CacheStore};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

const HEADER_LEN: usize = 8;

/// [`CacheStore`] on Redis.
pub struct RedisCache {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    put: Script,
    delete: Script,
}

impl RedisCache {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisCache {
        RedisCache {
            client,
            keys,
            get: Script::new(include_str!("lua/cache_get.lua")),
            put: Script::new(include_str!("lua/cache_put.lua")),
            delete: Script::new(include_str!("lua/cache_delete.lua")),
        }
    }

    fn key(&self, k: &CacheKey) -> Vec<String> {
        vec![self.keys.cache(&k.team.to_string(), &k.digest_hex())]
    }
}

impl CacheStore for RedisCache {
    async fn get(&self, k: &CacheKey) -> Result<Option<CacheEntry>, CacheError> {
        let reply = self
            .client
            .eval(&self.get, &self.key(k), &[])
            .await
            .map_err(cache_error)?;
        match reply {
            Value::Nil => Ok(None),
            Value::Array(items) => match <[Value; 2]>::try_from(items) {
                Ok([Value::BulkString(raw), Value::Int(pttl_ms)]) => decode(raw, pttl_ms),
                _ => Err(CacheError::Corrupt),
            },
            _ => Err(CacheError::Corrupt),
        }
    }

    async fn put(&self, k: &CacheKey, e: CacheEntry) -> Result<(), CacheError> {
        let ttl_ms = u64::from(e.ttl_s.get()) * 1000;
        self.client
            .eval(
                &self.put,
                &self.key(k),
                &[encode(&e), ttl_ms.to_string().into_bytes()],
            )
            .await
            .map(drop)
            .map_err(cache_error)
    }

    async fn delete(&self, k: &CacheKey) -> Result<(), CacheError> {
        self.client
            .eval(&self.delete, &self.key(k), &[])
            .await
            .map(drop)
            .map_err(cache_error)
    }
}

fn encode(e: &CacheEntry) -> Vec<u8> {
    let mut raw = Vec::with_capacity(HEADER_LEN + e.payload.len());
    raw.extend_from_slice(&e.stored_at_ms.to_be_bytes());
    raw.extend_from_slice(&e.payload);
    raw
}

/// The entry in `raw` with `pttl_ms` rounded up to whole seconds; `None` when no lifetime is left.
fn decode(raw: Vec<u8>, pttl_ms: i64) -> Result<Option<CacheEntry>, CacheError> {
    let (stored_at_ms, _) = raw
        .split_first_chunk::<HEADER_LEN>()
        .ok_or(CacheError::Corrupt)?;
    let stored_at_ms = u64::from_be_bytes(*stored_at_ms);
    let left_s = u64::try_from(pttl_ms).unwrap_or(0).div_ceil(1000);
    let Some(ttl_s) = u32::try_from(left_s).ok().and_then(NonZeroU32::new) else {
        return Ok(None);
    };
    Ok(Some(CacheEntry {
        payload: Bytes::from(raw).split_off(HEADER_LEN),
        stored_at_ms,
        ttl_s,
    }))
}

fn cache_error(error: RedisError) -> CacheError {
    match error {
        RedisError::Down | RedisError::Timeout => CacheError::Unavailable,
        other => CacheError::Backend(other.to_string()),
    }
}
