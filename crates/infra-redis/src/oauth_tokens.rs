//! Provider OAuth access tokens on Redis (design §8.16, plan P5 Task 16): one string per
//! credential version under `oauth:{credential:<id>}:<version>`, holding ciphertext, with `PX` as
//! lifetime. `get` reports the lifetime still left (`PTTL`).

use std::time::Duration;

use litellm_domain::ids::CredentialId;
use litellm_ports::credentials::{OauthTokenStore, OauthTokenStoreError, StoredOauthToken};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

/// [`OauthTokenStore`] on Redis.
pub struct RedisOauthTokens {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    put: Script,
    delete: Script,
}

impl RedisOauthTokens {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisOauthTokens {
        RedisOauthTokens {
            client,
            keys,
            get: Script::new(include_str!("lua/cache_get.lua")),
            put: Script::new(include_str!("lua/cache_put.lua")),
            delete: Script::new(include_str!("lua/cache_delete.lua")),
        }
    }

    fn key(&self, id: CredentialId, version: u64) -> Vec<String> {
        vec![self.keys.scoped(
            "oauth",
            "credential",
            &id.to_string(),
            &[&version.to_string()],
        )]
    }
}

impl OauthTokenStore for RedisOauthTokens {
    async fn get(
        &self,
        id: CredentialId,
        version: u64,
    ) -> Result<Option<StoredOauthToken>, OauthTokenStoreError> {
        let reply = self
            .client
            .eval(&self.get, &self.key(id, version), &[])
            .await
            .map_err(store_error)?;
        match reply {
            Value::Nil => Ok(None),
            Value::Array(items) => match <[Value; 2]>::try_from(items) {
                Ok([Value::BulkString(sealed), Value::Int(pttl_ms)]) => Ok(u64::try_from(pttl_ms)
                    .ok()
                    .filter(|ms| *ms > 0)
                    .map(|ms| StoredOauthToken {
                        sealed,
                        ttl_left: Duration::from_millis(ms),
                    })),
                _ => Err(OauthTokenStoreError::Backend("unexpected reply".to_owned())),
            },
            _ => Err(OauthTokenStoreError::Backend("unexpected reply".to_owned())),
        }
    }

    async fn put(
        &self,
        id: CredentialId,
        version: u64,
        sealed: &[u8],
        ttl: Duration,
    ) -> Result<(), OauthTokenStoreError> {
        let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1);
        self.client
            .eval(
                &self.put,
                &self.key(id, version),
                &[sealed.to_vec(), ttl_ms.to_string().into_bytes()],
            )
            .await
            .map(drop)
            .map_err(store_error)
    }

    async fn delete(&self, id: CredentialId, version: u64) -> Result<(), OauthTokenStoreError> {
        self.client
            .eval(&self.delete, &self.key(id, version), &[])
            .await
            .map(drop)
            .map_err(store_error)
    }
}

fn store_error(error: RedisError) -> OauthTokenStoreError {
    match error {
        RedisError::Down | RedisError::Timeout => OauthTokenStoreError::Unavailable,
        other => OauthTokenStoreError::Backend(other.to_string()),
    }
}
