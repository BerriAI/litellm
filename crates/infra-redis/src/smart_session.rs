//! The session state of the complexity router on Redis (design §8.24.3):
//! `lgw:cxs:{profile:<id>}:<org>:<sha256 hex of the session>` holds one sealed blob. The session id
//! comes from the client, so only its digest enters a key, and the organization is part of the key.
//! The store never sees what the blob holds; reads do not extend its lifetime.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{OrgId, RouterProfileId};
use litellm_ports::smart_state::{SmartSession, SmartStateError};
use redis::Value;
use sha2::{Digest, Sha256};

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

pub struct RedisSmartSession {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    put: Script,
}

impl RedisSmartSession {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisSmartSession {
        RedisSmartSession {
            client,
            keys,
            get: Script::new(include_str!("lua/cache_get.lua")),
            put: Script::new(include_str!("lua/cache_put.lua")),
        }
    }

    /// The key of a session of `profile` in `org`.
    pub fn key(&self, profile: RouterProfileId, org: OrgId, session: &str) -> String {
        let digest = hex::encode(Sha256::digest(session.as_bytes()));
        self.keys.scoped(
            "cxs",
            "profile",
            &profile.to_string(),
            &[&org.to_string(), &digest],
        )
    }
}

fn store_error(error: RedisError) -> SmartStateError {
    match error {
        RedisError::Down | RedisError::Timeout => SmartStateError::Unavailable,
        RedisError::CrossSlot { .. } | RedisError::InvalidUrl | RedisError::Command(_) => {
            SmartStateError::Corrupt
        }
    }
}

impl SmartSession for RedisSmartSession {
    fn get<'a>(
        &'a self,
        profile: RouterProfileId,
        org: OrgId,
        session: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, SmartStateError>> {
        Box::pin(async move {
            let keys = [self.key(profile, org, session)];
            match self
                .client
                .eval(&self.get, &keys, &[])
                .await
                .map_err(store_error)?
            {
                Value::Nil => Ok(None),
                Value::Array(items) => match <[Value; 2]>::try_from(items) {
                    Ok([Value::BulkString(sealed), Value::Int(_)]) => Ok(Some(sealed)),
                    _ => Err(SmartStateError::Corrupt),
                },
                _ => Err(SmartStateError::Corrupt),
            }
        })
    }

    fn put<'a>(
        &'a self,
        profile: RouterProfileId,
        org: OrgId,
        session: &'a str,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            let keys = [self.key(profile, org, session)];
            let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1);
            self.client
                .eval(
                    &self.put,
                    &keys,
                    &[sealed.to_vec(), ttl_ms.to_string().into_bytes()],
                )
                .await
                .map(drop)
                .map_err(store_error)
        })
    }
}
