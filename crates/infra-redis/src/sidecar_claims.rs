//! The cross-instance claim of a `db_exceptions` window (design §8.22.4):
//! `al:{dbx:<error class>}:<window>`, set once with `NX` and kept for the window.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_ports::alerting::{ClaimError, SidecarClaims};
use redis::Value;

use crate::client::RedisClient;
use crate::keys::KeySpace;
use crate::script::Script;

pub struct RedisSidecarClaims {
    client: RedisClient,
    keys: KeySpace,
    claim: Script,
}

impl RedisSidecarClaims {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisSidecarClaims {
        RedisSidecarClaims {
            client,
            keys,
            claim: Script::new(include_str!("lua/sidecar_claim.lua")),
        }
    }

    pub fn key(&self, class: &str, window: i64) -> String {
        self.keys.scoped("al", "dbx", class, &[&window.to_string()])
    }
}

impl SidecarClaims for RedisSidecarClaims {
    fn claim<'a>(
        &'a self,
        class: &'a str,
        window: i64,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<bool, ClaimError>> {
        Box::pin(async move {
            let seconds = ttl.as_secs().max(1).to_string().into_bytes();
            match self
                .client
                .eval(&self.claim, &[self.key(class, window)], &[seconds])
                .await
            {
                Ok(Value::Int(1)) => Ok(true),
                Ok(Value::Int(0)) => Ok(false),
                Ok(_) | Err(_) => Err(ClaimError::Unavailable),
            }
        })
    }
}
