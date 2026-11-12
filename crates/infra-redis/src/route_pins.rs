//! Session pins of `Route` verdicts on Redis (design §8.20.3): `aff:{org:<id>}:<sha256 hex>`
//! holds the model group a session was routed to. A session id comes from the client, so only
//! its digest enters a key, and the organization is part of the key so tenants never share a pin.

use std::str::FromStr;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_ports::guardrail::{RoutePinError, RoutePins};
use redis::Value;
use sha2::{Digest, Sha256};

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

pub struct RedisRoutePins {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    set: Script,
}

impl RedisRoutePins {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisRoutePins {
        RedisRoutePins {
            client,
            keys,
            get: Script::new(include_str!("lua/route_pin_get.lua")),
            set: Script::new(include_str!("lua/route_pin_set.lua")),
        }
    }

    fn key(&self, org: OrgId, session: &str) -> String {
        let digest = hex::encode(Sha256::digest(session.as_bytes()));
        self.keys.scoped("aff", "org", &org.to_string(), &[&digest])
    }
}

fn store_error(error: RedisError) -> RoutePinError {
    match error {
        RedisError::Down | RedisError::Timeout => RoutePinError::Unavailable,
        RedisError::CrossSlot { .. } | RedisError::InvalidUrl | RedisError::Command(_) => {
            RoutePinError::Corrupt
        }
    }
}

impl RoutePins for RedisRoutePins {
    fn get<'a>(
        &'a self,
        org: OrgId,
        session: &'a str,
    ) -> BoxFuture<'a, Result<Option<ModelGroupId>, RoutePinError>> {
        Box::pin(async move {
            let keys = [self.key(org, session)];
            match self
                .client
                .eval(&self.get, &keys, &[])
                .await
                .map_err(store_error)?
            {
                Value::Nil => Ok(None),
                Value::BulkString(raw) => std::str::from_utf8(&raw)
                    .ok()
                    .and_then(|text| ModelGroupId::from_str(text).ok())
                    .map(Some)
                    .ok_or(RoutePinError::Corrupt),
                _ => Err(RoutePinError::Corrupt),
            }
        })
    }

    fn set<'a>(
        &'a self,
        org: OrgId,
        session: &'a str,
        group: ModelGroupId,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), RoutePinError>> {
        Box::pin(async move {
            let keys = [self.key(org, session)];
            let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1);
            let args = [
                group.to_string().into_bytes(),
                ttl_ms.to_string().into_bytes(),
            ];
            self.client
                .eval(&self.set, &keys, &args)
                .await
                .map(drop)
                .map_err(store_error)
        })
    }
}
