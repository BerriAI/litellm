//! L2 response cache on Redis (design §8.5): `CacheStore` over the hash-tagged key
//! `cache:{team:<id>}:<hex digest>`. The payload is opaque (ciphertext, D41); it is stored behind a
//! 12-byte header of `stored_at_ms` and `ttl_s` (big endian) in one string, with `PX` as lifetime.

use litellm_ports::cache::{CacheEntry, CacheError, CacheKey, CacheStore};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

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
        match self
            .client
            .eval(&self.get, &self.key(k), &[])
            .await
            .map_err(cache_error)?
        {
            Value::Nil => Ok(None),
            Value::BulkString(raw) => decode(&raw).map(Some),
            _ => Err(CacheError::Corrupt),
        }
    }

    async fn put(&self, k: &CacheKey, e: CacheEntry) -> Result<(), CacheError> {
        if e.ttl_s == 0 {
            return Ok(());
        }
        let ttl_ms = u64::from(e.ttl_s) * 1000;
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
    let mut raw = Vec::with_capacity(12 + e.payload.len());
    raw.extend_from_slice(&e.stored_at_ms.to_be_bytes());
    raw.extend_from_slice(&e.ttl_s.to_be_bytes());
    raw.extend_from_slice(&e.payload);
    raw
}

fn decode(raw: &[u8]) -> Result<CacheEntry, CacheError> {
    let (stored_at_ms, rest) = raw.split_first_chunk::<8>().ok_or(CacheError::Corrupt)?;
    let (ttl_s, payload) = rest.split_first_chunk::<4>().ok_or(CacheError::Corrupt)?;
    Ok(CacheEntry {
        payload: bytes::Bytes::copy_from_slice(payload),
        stored_at_ms: u64::from_be_bytes(*stored_at_ms),
        ttl_s: u32::from_be_bytes(*ttl_s),
    })
}

fn cache_error(error: RedisError) -> CacheError {
    match error {
        RedisError::Down | RedisError::Timeout => CacheError::Unavailable,
        other => CacheError::Backend(other.to_string()),
    }
}
