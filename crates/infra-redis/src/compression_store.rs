//! The originals of compressed requests on Redis (design §8.23.10): one sealed string per call at
//! `cmp:{team:<team>}:<call>` with `PX` as lifetime. The team is in the key, so a call id taken
//! from a request of another team reads nothing.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::TeamId;
use litellm_ports::compression::{OriginalsError, OriginalsStore};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

const MAX_CALL_CHARS: usize = 64;

/// [`OriginalsStore`] on Redis.
pub struct RedisOriginals {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    put: Script,
}

impl RedisOriginals {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisOriginals {
        RedisOriginals {
            client,
            keys,
            get: Script::new(include_str!("lua/cache_get.lua")),
            put: Script::new(include_str!("lua/cache_put.lua")),
        }
    }

    /// The key of a call, `None` for an id that is not plain alphanumerics: the id may come from a
    /// request the client wrote, and it must not reach the hash tag of a key.
    fn key(&self, team: TeamId, call: &str) -> Option<Vec<String>> {
        let plain = !call.is_empty()
            && call.chars().count() <= MAX_CALL_CHARS
            && call.chars().all(|c| c.is_ascii_alphanumeric());
        plain.then(|| vec![self.keys.scoped("cmp", "team", &team.to_string(), &[call])])
    }
}

fn store_error(error: &RedisError) -> OriginalsError {
    tracing::warn!(event = "compression_originals_store_failed", error = %error);
    OriginalsError::Unavailable
}

impl OriginalsStore for RedisOriginals {
    fn put<'a>(
        &'a self,
        team: TeamId,
        call: &'a str,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), OriginalsError>> {
        Box::pin(async move {
            let Some(key) = self.key(team, call) else {
                return Err(OriginalsError::Unavailable);
            };
            let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1);
            self.client
                .eval(
                    &self.put,
                    &key,
                    &[sealed.to_vec(), ttl_ms.to_string().into_bytes()],
                )
                .await
                .map(drop)
                .map_err(|error| store_error(&error))
        })
    }

    fn get<'a>(
        &'a self,
        team: TeamId,
        call: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, OriginalsError>> {
        Box::pin(async move {
            let Some(key) = self.key(team, call) else {
                return Ok(None);
            };
            let reply = self
                .client
                .eval(&self.get, &key, &[])
                .await
                .map_err(|error| store_error(&error))?;
            match reply {
                Value::Nil => Ok(None),
                Value::Array(items) => match <[Value; 2]>::try_from(items) {
                    Ok([Value::BulkString(sealed), Value::Int(_)]) => Ok(Some(sealed)),
                    _ => Err(OriginalsError::Unavailable),
                },
                _ => Err(OriginalsError::Unavailable),
            }
        })
    }
}
