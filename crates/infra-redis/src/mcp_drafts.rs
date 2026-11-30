//! MCP server drafts on Redis (design §8.10.15): a sealed blob under `mcp:draft:{d:<id>}` that
//! expires on its own. The store sees ciphertext only; who may read a draft is the use case's rule.

use std::time::Duration;

use litellm_ports::mcp_server_ops::{DraftStore, DraftStoreError};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

const PUT: &str = "redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2]); return 1";
const GET: &str = "return redis.call('GET', KEYS[1])";
const DELETE: &str = "return redis.call('DEL', KEYS[1])";

/// [`DraftStore`] on Redis.
pub struct RedisMcpDrafts {
    client: RedisClient,
    keys: KeySpace,
    put: Script,
    get: Script,
    delete: Script,
}

impl RedisMcpDrafts {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisMcpDrafts {
        RedisMcpDrafts {
            client,
            keys,
            put: Script::new(PUT),
            get: Script::new(GET),
            delete: Script::new(DELETE),
        }
    }

    fn key(&self, id: &str) -> Vec<String> {
        vec![self.keys.scoped("mcp:draft", "d", id, &[])]
    }
}

fn unavailable(error: RedisError) -> DraftStoreError {
    tracing::warn!(event = "mcp_draft_store_failed", %error);
    DraftStoreError::Unavailable
}

impl DraftStore for RedisMcpDrafts {
    async fn put(&self, id: &str, sealed: Vec<u8>, ttl: Duration) -> Result<(), DraftStoreError> {
        let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1);
        self.client
            .eval(
                &self.put,
                &self.key(id),
                &[sealed, ttl_ms.to_string().into_bytes()],
            )
            .await
            .map(drop)
            .map_err(unavailable)
    }

    async fn get(&self, id: &str) -> Result<Option<Vec<u8>>, DraftStoreError> {
        match self
            .client
            .eval(&self.get, &self.key(id), &[])
            .await
            .map_err(unavailable)?
        {
            Value::BulkString(raw) => Ok(Some(raw)),
            _ => Ok(None),
        }
    }

    async fn delete(&self, id: &str) -> Result<bool, DraftStoreError> {
        Ok(matches!(
            self.client
                .eval(&self.delete, &self.key(id), &[])
                .await
                .map_err(unavailable)?,
            Value::Int(removed) if removed > 0
        ))
    }
}
