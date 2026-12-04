//! The classifier circuit breakers of smart routers on Redis (design §8.24.3, D9): one hash per
//! (organization, profile, classifier group) at `smart_brk:{org:<id>}:<profile>:<group>`, changed
//! only by Lua so that the single recovery probe is granted to exactly one caller across every
//! gateway instance. The transitions are those of the domain breaker; the key carries the
//! organization, so one organization's classifier never decides for another's.

use futures_util::future::BoxFuture;
use litellm_domain::smart_routing::complexity::breaker::Permit;
pub use litellm_ports::smart_state::BreakerKey;
use litellm_ports::smart_state::{ClassifierBreakers, SmartStateError};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

/// An open breaker is forgotten this long after its last opening, whatever the cooldown.
pub const KEY_TTL_SECONDS: u64 = 24 * 3600;

pub struct RedisSmartBreaker {
    client: RedisClient,
    keys: KeySpace,
    acquire: Script,
    success: Script,
    failure: Script,
    release: Script,
}

impl RedisSmartBreaker {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisSmartBreaker {
        RedisSmartBreaker {
            client,
            keys,
            acquire: Script::new(include_str!("lua/smart_breaker_acquire.lua")),
            success: Script::new(include_str!("lua/smart_breaker_success.lua")),
            failure: Script::new(include_str!("lua/smart_breaker_failure.lua")),
            release: Script::new(include_str!("lua/smart_breaker_release.lua")),
        }
    }

    pub fn key(&self, key: &BreakerKey) -> String {
        self.keys.scoped(
            "smart_brk",
            "org",
            &key.org,
            &[&key.profile, &key.classifier_group],
        )
    }

    /// A permit while the breaker is closed, or the probe permit for the one caller that arrives
    /// first after the cooldown; `None` for everyone else. A store failure is returned: the caller
    /// treats the breaker as closed and logs a warning (OD-15).
    pub async fn acquire(
        &self,
        key: &BreakerKey,
        now_ms: u64,
    ) -> Result<Option<Permit>, RedisError> {
        let reply = self
            .client
            .eval(
                &self.acquire,
                &[self.key(key)],
                &[now_ms.to_string().into_bytes()],
            )
            .await?;
        match reply {
            Value::Array(fields) => match fields.as_slice() {
                [Value::Int(granted), Value::Int(generation)] => {
                    let generation = u64::try_from(*generation)
                        .map_err(|_| RedisError::Command("negative generation".to_owned()))?;
                    Ok((*granted == 1).then_some(Permit { generation }))
                }
                _ => Err(RedisError::Command("unexpected breaker reply".to_owned())),
            },
            _ => Err(RedisError::Command("unexpected breaker reply".to_owned())),
        }
    }

    /// The probe of `permit`'s generation succeeded; true when the breaker closed.
    pub async fn record_success(
        &self,
        key: &BreakerKey,
        permit: Permit,
    ) -> Result<bool, RedisError> {
        let reply = self
            .client
            .eval(
                &self.success,
                &[self.key(key)],
                &[permit.generation.to_string().into_bytes()],
            )
            .await?;
        Ok(matches!(reply, Value::Int(1)))
    }

    /// The probe of `permit`'s generation ended with no verdict; true when it was handed back.
    pub async fn release(&self, key: &BreakerKey, permit: Permit) -> Result<bool, RedisError> {
        let reply = self
            .client
            .eval(
                &self.release,
                &[self.key(key)],
                &[permit.generation.to_string().into_bytes()],
            )
            .await?;
        Ok(matches!(reply, Value::Int(1)))
    }

    /// A call admitted under `permit` failed; true when the breaker opened.
    pub async fn record_failure(
        &self,
        key: &BreakerKey,
        permit: Permit,
        is_timeout: bool,
        now_ms: u64,
        cooldown_ms: u64,
    ) -> Result<bool, RedisError> {
        let reply = self
            .client
            .eval(
                &self.failure,
                &[self.key(key)],
                &[
                    permit.generation.to_string().into_bytes(),
                    if is_timeout {
                        b"1".to_vec()
                    } else {
                        b"0".to_vec()
                    },
                    now_ms.to_string().into_bytes(),
                    cooldown_ms.to_string().into_bytes(),
                    KEY_TTL_SECONDS.to_string().into_bytes(),
                ],
            )
            .await?;
        Ok(matches!(reply, Value::Int(1)))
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

impl ClassifierBreakers for RedisSmartBreaker {
    fn acquire<'a>(
        &'a self,
        key: &'a BreakerKey,
        now_ms: u64,
    ) -> BoxFuture<'a, Result<Option<Permit>, SmartStateError>> {
        Box::pin(async move {
            RedisSmartBreaker::acquire(self, key, now_ms)
                .await
                .map_err(store_error)
        })
    }

    fn record_success<'a>(
        &'a self,
        key: &'a BreakerKey,
        permit: Permit,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            RedisSmartBreaker::record_success(self, key, permit)
                .await
                .map(drop)
                .map_err(store_error)
        })
    }

    fn record_failure<'a>(
        &'a self,
        key: &'a BreakerKey,
        permit: Permit,
        is_timeout: bool,
        now_ms: u64,
        cooldown_ms: u64,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            RedisSmartBreaker::record_failure(self, key, permit, is_timeout, now_ms, cooldown_ms)
                .await
                .map(drop)
                .map_err(store_error)
        })
    }

    fn release<'a>(
        &'a self,
        key: &'a BreakerKey,
        permit: Permit,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(async move {
            RedisSmartBreaker::release(self, key, permit)
                .await
                .map(drop)
                .map_err(store_error)
        })
    }
}
