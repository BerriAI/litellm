//! The context an adaptive router session leaves for its next turn on Redis (design §8.24.4):
//! `lgw:ads:{profile:<id>}:<org>:<sha256 hex of the session>` holds bytes the caller sealed under
//! the team data key. A session id comes from the client, so only its digest enters a key, and the
//! organization is part of the key; this store never sees the content in the clear.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{OrgId, RouterProfileId};
use litellm_ports::smart_state::{AdaptiveSessions, SmartStateError};
use redis::Value;
use sha2::{Digest, Sha256};

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

pub struct RedisAdaptiveSessions {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    set: Script,
}

impl RedisAdaptiveSessions {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisAdaptiveSessions {
        RedisAdaptiveSessions {
            client,
            keys,
            get: Script::new(include_str!("lua/smart_adaptive_session_get.lua")),
            set: Script::new(include_str!("lua/smart_adaptive_session_set.lua")),
        }
    }

    fn key(&self, profile: RouterProfileId, org: OrgId, session: &str) -> String {
        let digest = hex::encode(Sha256::digest(session.as_bytes()));
        self.keys.scoped(
            "ads",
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

impl AdaptiveSessions for RedisAdaptiveSessions {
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
                Value::BulkString(raw) => Ok(Some(raw)),
                _ => Err(SmartStateError::Corrupt),
            }
        })
    }

    fn set<'a>(
        &'a self,
        profile: RouterProfileId,
        org: OrgId,
        session: &'a str,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            let keys = [self.key(profile, org, session)];
            let millis = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1);
            let args = [sealed.to_vec(), millis.to_string().into_bytes()];
            self.client
                .eval(&self.set, &keys, &args)
                .await
                .map(drop)
                .map_err(store_error)
        })
    }
}
