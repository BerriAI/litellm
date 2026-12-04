//! The cached access token of a user's personal provider connection (plan P10 Task 14; design
//! §7.3.5, user ruling 28 of 2026-12-04): the key space the call path stores it in, sealed by the
//! caller and kept for the token's own lifetime, and the removal that comes before a connection
//! row is deleted.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{CredentialId, UserId};
use litellm_ports::provider_connections::{ConnectionRepoError, PersonalTokenCache};
use redis::Value;

use crate::client::RedisClient;
use crate::keys::KeySpace;
use crate::script::Script;

pub struct RedisPersonalTokens {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    put: Script,
}

impl RedisPersonalTokens {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisPersonalTokens {
        RedisPersonalTokens {
            client,
            keys,
            get: Script::new(include_str!("lua/cache_get.lua")),
            put: Script::new(include_str!("lua/cache_put.lua")),
        }
    }

    /// `{prefix}usertok:{user:<id>}:<credential id>`.
    pub fn key(&self, user: UserId, credential: CredentialId) -> String {
        self.keys.scoped(
            "usertok",
            "user",
            &user.to_string(),
            &[&credential.to_string()],
        )
    }
}

fn backend(error: impl std::fmt::Display) -> ConnectionRepoError {
    ConnectionRepoError::Db(error.to_string())
}

impl PersonalTokenCache for RedisPersonalTokens {
    fn invalidate(
        &self,
        user: UserId,
        credential: CredentialId,
    ) -> BoxFuture<'_, Result<(), ConnectionRepoError>> {
        Box::pin(async move {
            self.client
                .del(&self.key(user, credential))
                .await
                .map(drop)
                .map_err(backend)
        })
    }

    fn load(
        &self,
        user: UserId,
        credential: CredentialId,
    ) -> BoxFuture<'_, Result<Option<Vec<u8>>, ConnectionRepoError>> {
        Box::pin(async move {
            let reply = self
                .client
                .eval(&self.get, &[self.key(user, credential)], &[])
                .await
                .map_err(backend)?;
            match reply {
                Value::Nil => Ok(None),
                Value::Array(items) => match <[Value; 2]>::try_from(items) {
                    Ok([Value::BulkString(sealed), Value::Int(pttl_ms)]) => {
                        Ok((pttl_ms > 0).then_some(sealed))
                    }
                    _ => Err(backend("unexpected reply")),
                },
                _ => Err(backend("unexpected reply")),
            }
        })
    }

    fn store<'a>(
        &'a self,
        user: UserId,
        credential: CredentialId,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), ConnectionRepoError>> {
        Box::pin(async move {
            let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1);
            self.client
                .eval(
                    &self.put,
                    &[self.key(user, credential)],
                    &[sealed.to_vec(), ttl_ms.to_string().into_bytes()],
                )
                .await
                .map(drop)
                .map_err(backend)
        })
    }
}
