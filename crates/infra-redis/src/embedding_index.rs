//! Tool description vectors for semantic discovery (design §8.10.11, plan P7 Task 24): one hash
//! `lgw:emb:{emb:<sha256 hex of the scope>}` per scope, a field per key holding the vector as
//! little-endian `f32`. A key is `<scope>/<id>`. Every write renews the hash's expiry, so vectors
//! of descriptions that no longer exist age out.

use std::time::Duration;

use litellm_domain::mcp::semantic::cosine;
use litellm_ports::mcp::{EmbeddingIndex, EmbeddingIndexError};
use redis::Value;

use crate::client::RedisClient;
use crate::keys::KeySpace;
use crate::script::Script;
use crate::sessions::{digest_hex, millis};

const UPSERT_LUA: &str = "redis.call('HSET', KEYS[1], ARGV[1], ARGV[2]); redis.call('PEXPIRE', KEYS[1], ARGV[3]); return 1";
const READ_LUA: &str = "return redis.call('HGETALL', KEYS[1])";

pub struct RedisEmbeddingIndex {
    client: RedisClient,
    keys: KeySpace,
    ttl: Duration,
    upsert: Script,
    read: Script,
}

impl RedisEmbeddingIndex {
    pub fn new(client: RedisClient, keys: KeySpace, ttl: Duration) -> RedisEmbeddingIndex {
        RedisEmbeddingIndex {
            client,
            keys,
            ttl,
            upsert: Script::new(UPSERT_LUA),
            read: Script::new(READ_LUA),
        }
    }

    fn hash_key(&self, scope: &str) -> Vec<String> {
        vec![self.keys.scoped("emb", "emb", &digest_hex(scope), &[])]
    }
}

fn unavailable(error: crate::error::RedisError) -> EmbeddingIndexError {
    tracing::warn!(%error, "embedding index command failed");
    EmbeddingIndexError::Unavailable
}

fn encode(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn decode(raw: &[u8]) -> Option<Vec<f32>> {
    if raw.is_empty() || !raw.len().is_multiple_of(4) {
        return None;
    }
    Some(
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
    )
}

type Field = (Vec<u8>, Vec<u8>);

fn pairs(reply: Value) -> Result<Vec<Field>, EmbeddingIndexError> {
    let bulk = |value: Value| match value {
        Value::BulkString(bytes) => Ok(bytes),
        _ => Err(EmbeddingIndexError::Unavailable),
    };
    match reply {
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len() / 2);
            let mut iter = items.into_iter();
            while let (Some(field), Some(value)) = (iter.next(), iter.next()) {
                out.push((bulk(field)?, bulk(value)?));
            }
            Ok(out)
        }
        Value::Map(entries) => entries
            .into_iter()
            .map(|(field, value)| Ok((bulk(field)?, bulk(value)?)))
            .collect(),
        Value::Nil => Ok(Vec::new()),
        _ => Err(EmbeddingIndexError::Unavailable),
    }
}

impl EmbeddingIndex for RedisEmbeddingIndex {
    async fn upsert(&self, key: &str, vector: &[f32]) -> Result<(), EmbeddingIndexError> {
        let Some((scope, _)) = key.split_once('/') else {
            return Err(EmbeddingIndexError::InvalidKey);
        };
        if vector.is_empty() || vector.iter().any(|v| !v.is_finite()) {
            return Err(EmbeddingIndexError::InvalidVector);
        }
        self.client
            .eval(
                &self.upsert,
                &self.hash_key(scope),
                &[
                    key.as_bytes().to_vec(),
                    encode(vector),
                    millis(self.ttl).to_string().into_bytes(),
                ],
            )
            .await
            .map(|_| ())
            .map_err(unavailable)
    }

    async fn top_k(
        &self,
        query: &[f32],
        k: usize,
        scope: &str,
    ) -> Result<Vec<(String, f32)>, EmbeddingIndexError> {
        let reply = self
            .client
            .eval(&self.read, &self.hash_key(scope), &[])
            .await
            .map_err(unavailable)?;
        let mut scored: Vec<(String, f32)> = pairs(reply)?
            .into_iter()
            .filter_map(|(field, raw)| {
                let key = String::from_utf8(field).ok()?;
                let score = cosine(query, &decode(&raw)?)?;
                Some((key, score))
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }
}
