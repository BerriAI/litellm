//! One-time login flow state and SAML assertion replay protection on Redis (design §8.21.4,
//! §8.21.10; plan Task 17): `oidc:{id:<sha256 hex>}`, `saml_req:{…}`, `login_code:{…}` and
//! `saml_replay:{…}`. Identifiers are hashed before they enter a key, and every key has a
//! lifetime.

use std::time::Duration;

use jiff::Timestamp;
use litellm_ports::sessions::{FlowKind, FlowStore, ReplayGuard, SessionStoreError};
use redis::Value;

use crate::client::RedisClient;
use crate::keys::KeySpace;
use crate::script::Script;
use crate::sessions::{digest_hex, millis, store_error};

const PUT_LUA: &str = "return redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])";
const TAKE_LUA: &str = "return redis.call('GETDEL', KEYS[1])";
const FIRST_USE_LUA: &str = "return redis.call('SET', KEYS[1], '1', 'NX', 'PX', ARGV[1])";

/// [`FlowStore`] and [`ReplayGuard`] on Redis.
pub struct RedisFlowStore {
    client: RedisClient,
    keys: KeySpace,
    put: Script,
    take: Script,
    first_use: Script,
}

impl RedisFlowStore {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisFlowStore {
        RedisFlowStore {
            client,
            keys,
            put: Script::new(PUT_LUA),
            take: Script::new(TAKE_LUA),
            first_use: Script::new(FIRST_USE_LUA),
        }
    }

    fn key(&self, family: &str, id: &str) -> Vec<String> {
        vec![self.keys.scoped(family, "id", &digest_hex(id), &[])]
    }
}

fn family(kind: FlowKind) -> &'static str {
    match kind {
        FlowKind::Oidc => "oidc",
        FlowKind::SamlRequest => "saml_req",
        FlowKind::LoginCode => "login_code",
    }
}

impl FlowStore for RedisFlowStore {
    async fn put(
        &self,
        kind: FlowKind,
        id: &str,
        value: &[u8],
        ttl: Duration,
    ) -> Result<(), SessionStoreError> {
        self.client
            .eval(
                &self.put,
                &self.key(family(kind), id),
                &[value.to_vec(), millis(ttl).to_string().into_bytes()],
            )
            .await
            .map(drop)
            .map_err(store_error)
    }

    async fn take(&self, kind: FlowKind, id: &str) -> Result<Option<Vec<u8>>, SessionStoreError> {
        let reply = self
            .client
            .eval(&self.take, &self.key(family(kind), id), &[])
            .await
            .map_err(store_error)?;
        match reply {
            Value::Nil => Ok(None),
            Value::BulkString(value) => Ok(Some(value)),
            _ => Err(SessionStoreError::Corrupt),
        }
    }
}

impl ReplayGuard for RedisFlowStore {
    async fn first_use(
        &self,
        assertion_id: &str,
        until: Timestamp,
    ) -> Result<bool, SessionStoreError> {
        let reply = self
            .client
            .eval(
                &self.first_use,
                &self.key("saml_replay", assertion_id),
                &[remaining_ms(until).to_string().into_bytes()],
            )
            .await
            .map_err(store_error)?;
        match reply {
            Value::Nil => Ok(false),
            Value::Okay | Value::SimpleString(_) => Ok(true),
            _ => Err(SessionStoreError::Corrupt),
        }
    }
}

/// Milliseconds from now until `until`, at least 1: an assertion already past its end is still
/// remembered for an instant rather than stored without a lifetime.
fn remaining_ms(until: Timestamp) -> u64 {
    u64::try_from(
        until
            .as_millisecond()
            .saturating_sub(Timestamp::now().as_millisecond()),
    )
    .unwrap_or(0)
    .max(1)
}
