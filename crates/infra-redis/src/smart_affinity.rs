//! Session affinity of the smart routers on Redis (design §8.24.1):
//! `lgw:saff:{router:<id>}:<org>:<sha256 hex of the session>` holds `<target group id>[|<tier>]`.
//! A session id comes from the client, so only its digest enters a key; the organization is part
//! of the key; the value is a group id and a tier label, never content.

use std::str::FromStr;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_ports::smart_state::{AffinityEntry, SmartAffinity, SmartStateError};
use redis::Value;
use sha2::{Digest, Sha256};

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

pub struct RedisSmartAffinity {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    set: Script,
}

impl RedisSmartAffinity {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisSmartAffinity {
        RedisSmartAffinity {
            client,
            keys,
            get: Script::new(include_str!("lua/smart_affinity_get.lua")),
            set: Script::new(include_str!("lua/smart_affinity_set.lua")),
        }
    }

    fn key(&self, router: ModelGroupId, org: OrgId, session: &str) -> String {
        let digest = hex::encode(Sha256::digest(session.as_bytes()));
        self.keys.scoped(
            "saff",
            "router",
            &router.to_string(),
            &[&org.to_string(), &digest],
        )
    }
}

fn ttl_ms(ttl: Duration) -> String {
    u64::try_from(ttl.as_millis())
        .unwrap_or(u64::MAX)
        .max(1)
        .to_string()
}

fn store_error(error: RedisError) -> SmartStateError {
    match error {
        RedisError::Down | RedisError::Timeout => SmartStateError::Unavailable,
        RedisError::CrossSlot { .. } | RedisError::InvalidUrl | RedisError::Command(_) => {
            SmartStateError::Corrupt
        }
    }
}

fn encode(entry: &AffinityEntry) -> String {
    match &entry.tier {
        Some(tier) => format!("{}|{tier}", entry.target),
        None => entry.target.to_string(),
    }
}

fn decode(raw: &[u8]) -> Result<AffinityEntry, SmartStateError> {
    let text = std::str::from_utf8(raw).map_err(|_| SmartStateError::Corrupt)?;
    let (group, tier) = match text.split_once('|') {
        Some((group, tier)) => (group, Some(tier.to_owned())),
        None => (text, None),
    };
    let target = ModelGroupId::from_str(group).map_err(|_| SmartStateError::Corrupt)?;
    Ok(AffinityEntry { target, tier })
}

impl SmartAffinity for RedisSmartAffinity {
    fn get<'a>(
        &'a self,
        router: ModelGroupId,
        org: OrgId,
        session: &'a str,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<Option<AffinityEntry>, SmartStateError>> {
        Box::pin(async move {
            let keys = [self.key(router, org, session)];
            let args = [ttl_ms(ttl).into_bytes()];
            match self
                .client
                .eval(&self.get, &keys, &args)
                .await
                .map_err(store_error)?
            {
                Value::Nil => Ok(None),
                Value::BulkString(raw) => decode(&raw).map(Some),
                _ => Err(SmartStateError::Corrupt),
            }
        })
    }

    fn set<'a>(
        &'a self,
        router: ModelGroupId,
        org: OrgId,
        session: &'a str,
        entry: &'a AffinityEntry,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            let keys = [self.key(router, org, session)];
            let args = [encode(entry).into_bytes(), ttl_ms(ttl).into_bytes()];
            self.client
                .eval(&self.set, &keys, &args)
                .await
                .map(drop)
                .map_err(store_error)
        })
    }
}
