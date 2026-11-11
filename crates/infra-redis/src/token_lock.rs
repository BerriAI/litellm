//! Single flight of upstream OAuth token refreshes (design §8.10.9, plan P7 Task 12): one
//! `lgw:mcp:{tok:<sha256 hex of the lock name>}:lock` key per lock holding the holder's token.
//! The lock stores no token and the name is hashed before it enters a key.

use std::time::Duration;

use litellm_ports::mcp::{LockHolder, TokenLock, TokenLockError};
use redis::Value;
use ulid::Ulid;

use crate::client::RedisClient;
use crate::keys::KeySpace;
use crate::script::Script;
use crate::sessions::{digest_hex, millis};

const ACQUIRE_LUA: &str = "return redis.call('SET', KEYS[1], ARGV[1], 'NX', 'PX', ARGV[2])";
const RELEASE_LUA: &str = "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) else return 0 end";

pub struct RedisTokenLock {
    client: RedisClient,
    keys: KeySpace,
    acquire: Script,
    release: Script,
}

impl RedisTokenLock {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisTokenLock {
        RedisTokenLock {
            client,
            keys,
            acquire: Script::new(ACQUIRE_LUA),
            release: Script::new(RELEASE_LUA),
        }
    }

    fn key(&self, name: &str) -> Vec<String> {
        vec![self.keys.scoped("mcp", "tok", &digest_hex(name), &["lock"])]
    }
}

fn unavailable(error: crate::error::RedisError) -> TokenLockError {
    tracing::warn!(%error, "token lock command failed");
    TokenLockError::Unavailable
}

impl TokenLock for RedisTokenLock {
    async fn try_acquire(
        &self,
        key: &str,
        ttl: Duration,
    ) -> Result<Option<LockHolder>, TokenLockError> {
        let holder = Ulid::new().to_string();
        let reply = self
            .client
            .eval(
                &self.acquire,
                &self.key(key),
                &[
                    holder.clone().into_bytes(),
                    millis(ttl).to_string().into_bytes(),
                ],
            )
            .await
            .map_err(unavailable)?;
        match reply {
            Value::Nil => Ok(None),
            Value::Okay | Value::SimpleString(_) => Ok(Some(LockHolder::new(holder))),
            _ => Err(TokenLockError::Unavailable),
        }
    }

    async fn release(&self, key: &str, holder: &LockHolder) -> Result<bool, TokenLockError> {
        let reply = self
            .client
            .eval(
                &self.release,
                &self.key(key),
                &[holder.as_str().as_bytes().to_vec()],
            )
            .await
            .map_err(unavailable)?;
        match reply {
            Value::Int(removed) => Ok(removed == 1),
            _ => Err(TokenLockError::Unavailable),
        }
    }
}
