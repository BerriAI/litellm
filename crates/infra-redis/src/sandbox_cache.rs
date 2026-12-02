//! The code sandbox cache on Redis (design §8.23.6): per identity a sorted set of the last use of
//! each session and a hash of the session's sandbox id, both under `sbx:{identity:<digest>}`. One
//! script keeps the lifetime and the cap exact across gateway instances.

use futures_util::future::BoxFuture;
use litellm_ports::sandbox::{SandboxCache, SandboxCacheError, SandboxCachePolicy};
use redis::Value;
use sha2::{Digest, Sha256};
use ulid::Ulid;

use crate::client::RedisClient;
use crate::keys::KeySpace;
use crate::script::Script;

/// [`SandboxCache`] on Redis.
pub struct RedisSandboxCache {
    client: RedisClient,
    keys: KeySpace,
    acquire: Script,
}

fn digest(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

impl RedisSandboxCache {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisSandboxCache {
        RedisSandboxCache {
            client,
            keys,
            acquire: Script::new(include_str!("lua/sandbox_acquire.lua")),
        }
    }

    /// Both keys of an identity share the hash tag of its digest. The identity and the session
    /// are text a request supplies, so only their digests reach a key or a field.
    fn keys_of(&self, identity: &str) -> Vec<String> {
        let id = digest(identity);
        vec![
            self.keys.scoped("sbx", "identity", &id, &["used"]),
            self.keys.scoped("sbx", "identity", &id, &["ids"]),
        ]
    }
}

impl SandboxCache for RedisSandboxCache {
    fn acquire<'a>(
        &'a self,
        identity: &'a str,
        session: &'a str,
        fresh: Ulid,
        policy: SandboxCachePolicy,
    ) -> BoxFuture<'a, Result<Ulid, SandboxCacheError>> {
        Box::pin(async move {
            let ttl_ms = u64::try_from(policy.ttl.as_millis())
                .unwrap_or(u64::MAX)
                .max(1);
            let reply = self
                .client
                .eval(
                    &self.acquire,
                    &self.keys_of(identity),
                    &[
                        digest(session).into_bytes(),
                        fresh.to_string().into_bytes(),
                        ttl_ms.to_string().into_bytes(),
                        policy.cap.max(1).to_string().into_bytes(),
                    ],
                )
                .await
                .map_err(|error| {
                    tracing::warn!(event = "sandbox_cache_failed", error = %error);
                    SandboxCacheError::Unavailable
                })?;
            match reply {
                Value::BulkString(bytes) => std::str::from_utf8(&bytes)
                    .ok()
                    .and_then(|text| text.parse::<Ulid>().ok())
                    .ok_or(SandboxCacheError::Unavailable),
                _ => Err(SandboxCacheError::Unavailable),
            }
        })
    }
}
