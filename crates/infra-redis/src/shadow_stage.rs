//! The replay body of a request sampled for a shadow evaluation on Redis (design §8.24.7):
//! `lgw:shs:{org:<id>}:<request id>` holds bytes the caller sealed under the team data key. The
//! organization is part of the key, the value is never read in the clear here, and it expires on its
//! own, so nothing needs cleaning up.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{OrgId, RequestId};
use litellm_ports::smart_state::{ShadowStage, SmartStateError};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

pub struct RedisShadowStage {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    set: Script,
}

impl RedisShadowStage {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisShadowStage {
        RedisShadowStage {
            client,
            keys,
            get: Script::new(include_str!("lua/shadow_stage_get.lua")),
            set: Script::new(include_str!("lua/shadow_stage_set.lua")),
        }
    }

    fn key(&self, org: OrgId, request: RequestId) -> String {
        self.keys
            .scoped("shs", "org", &org.to_string(), &[&request.to_string()])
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

impl ShadowStage for RedisShadowStage {
    fn get<'a>(
        &'a self,
        org: OrgId,
        request: RequestId,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, SmartStateError>> {
        Box::pin(async move {
            let keys = [self.key(org, request)];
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
        org: OrgId,
        request: RequestId,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            let keys = [self.key(org, request)];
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
