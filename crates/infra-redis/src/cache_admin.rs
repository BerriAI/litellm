//! Operator access to the L2 response cache (design §8.23.26; plan P10 Task 23): `CacheAdmin` on
//! Redis. A namespace is retired by a bounded `SCAN` over its own hash-tagged key pattern with
//! `UNLINK`, a slice per script call; no `KEYS`, `FLUSHDB` or `FLUSHALL` is ever sent.

use std::time::Duration;

use litellm_ports::cache::{CacheError, CacheKey};
use litellm_ports::cache_admin::{CacheAdmin, CacheInfo, CacheNamespace};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

const SCAN_COUNT: &str = "500";
const SCAN_STEPS_PER_CALL: &str = "20";

pub struct RedisCacheAdmin {
    client: RedisClient,
    keys: KeySpace,
    delete: Script,
    flush: Script,
}

impl RedisCacheAdmin {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisCacheAdmin {
        RedisCacheAdmin {
            client,
            keys,
            delete: Script::new(include_str!("lua/cache_delete.lua")),
            flush: Script::new(include_str!("lua/cache_flush.lua")),
        }
    }
}

fn cache_error(error: RedisError) -> CacheError {
    match error {
        RedisError::Down | RedisError::Timeout => CacheError::Unavailable,
        other => CacheError::Backend(other.to_string()),
    }
}

/// `text` with the characters of a Redis glob made literal.
fn glob_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if matches!(c, '*' | '?' | '[' | ']' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// The value of `name` in the `name:value` lines of an `INFO` reply.
fn info_field(text: &str, name: &str) -> Option<u64> {
    text.lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))
        .and_then(|value| value.trim().parse().ok())
}

impl CacheAdmin for RedisCacheAdmin {
    async fn ping(&self) -> Result<Duration, CacheError> {
        self.client.ping().await.map_err(cache_error)
    }

    async fn info(&self) -> Result<CacheInfo, CacheError> {
        let memory = self.client.info("memory").await.map_err(cache_error)?;
        let stats = self.client.info("stats").await.map_err(cache_error)?;
        let keyspace_keys = self.client.db_size().await.map_err(cache_error)?;
        let field = |text: &str, name: &str| info_field(text, name).ok_or(CacheError::Corrupt);
        Ok(CacheInfo {
            keyspace_keys,
            used_memory_bytes: field(&memory, "used_memory")?,
            keyspace_hits: field(&stats, "keyspace_hits")?,
            keyspace_misses: field(&stats, "keyspace_misses")?,
        })
    }

    async fn delete_key(&self, k: &CacheKey) -> Result<(), CacheError> {
        let key = self.keys.cache(&k.team.to_string(), &k.digest_hex());
        self.client
            .eval(&self.delete, &[key], &[])
            .await
            .map(drop)
            .map_err(cache_error)
    }

    async fn retire_namespace(&self, ns: &CacheNamespace) -> Result<u64, CacheError> {
        let team = ns.0.to_string();
        let base = self.keys.scoped("cache", "team", &team, &[""]);
        let anchor = self.keys.scoped("cache", "team", &team, &["flush"]);
        let glob = format!("{}*", glob_literal(&base));
        let mut cursor = b"0".to_vec();
        let mut removed = 0_u64;
        loop {
            let reply = self
                .client
                .eval(
                    &self.flush,
                    std::slice::from_ref(&anchor),
                    &[
                        cursor,
                        glob.clone().into_bytes(),
                        SCAN_COUNT.as_bytes().to_vec(),
                        SCAN_STEPS_PER_CALL.as_bytes().to_vec(),
                    ],
                )
                .await
                .map_err(cache_error)?;
            let Value::Array(items) = reply else {
                return Err(CacheError::Corrupt);
            };
            let Ok([Value::BulkString(next), Value::Int(slice)]) = <[Value; 2]>::try_from(items)
            else {
                return Err(CacheError::Corrupt);
            };
            removed += u64::try_from(slice).map_err(|_| CacheError::Corrupt)?;
            if next == b"0" {
                return Ok(removed);
            }
            cursor = next;
        }
    }
}
