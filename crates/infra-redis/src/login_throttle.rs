//! Login throttling on Redis (design §8.21.10, D11; plan Task 17): per-source failure counters and
//! bans under `loginfail:{src:<source>}`, and the cross-source failure counter of a username under
//! `loginfail:{user:<sha256 hex>}`. Usernames only enter a key as a digest.
//!
//! Lua only counts. The delay curve, the alert level, and the limits are domain's
//! (`slow_delay`, `SLOW_ALERT_AT`, `ThrottleParams`) and are handed to the script.

use std::time::Duration;

use litellm_domain::identity::login::normalize_login_name;
use litellm_domain::identity::throttle::{
    SLOW_ALERT_AT, ThrottleParams, ThrottleSource, slow_delay, validate_throttle,
};
use litellm_ports::sessions::{FailureOutcome, LoginThrottle, SessionStoreError, ThrottleState};
use redis::Value;

use crate::client::RedisClient;
use crate::keys::KeySpace;
use crate::script::Script;
use crate::sessions::digest_hex;

/// [`LoginThrottle`] on Redis.
pub struct RedisLoginThrottle {
    client: RedisClient,
    keys: KeySpace,
    script: Script,
}

impl RedisLoginThrottle {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisLoginThrottle {
        RedisLoginThrottle {
            client,
            keys,
            script: Script::new(include_str!("lua/login_throttle.lua")),
        }
    }

    fn source_key(&self, src: &ThrottleSource, part: &str, rest: &[&str]) -> String {
        let parts: Vec<&str> = std::iter::once(part).chain(rest.iter().copied()).collect();
        self.keys.scoped("loginfail", "src", src.as_str(), &parts)
    }

    fn user_key(&self, username: &str) -> String {
        self.keys
            .scoped("loginfail", "user", &user_digest(username), &[])
    }

    async fn run(&self, keys: &[String], args: &[&[u8]]) -> Result<Vec<i64>, SessionStoreError> {
        let args: Vec<Vec<u8>> = args.iter().map(|arg| arg.to_vec()).collect();
        let reply = self
            .client
            .eval(&self.script, keys, &args)
            .await
            .map_err(SessionStoreError::from)?;
        let Value::Array(items) = reply else {
            return Err(SessionStoreError::Corrupt);
        };
        items
            .into_iter()
            .map(|item| match item {
                Value::Int(n) => Ok(n),
                _ => Err(SessionStoreError::Corrupt),
            })
            .collect()
    }

    async fn banned(&self, src: &ThrottleSource) -> Result<Option<Duration>, SessionStoreError> {
        let reply = self
            .run(&[self.source_key(src, "ban", &[])], &[b"ban"])
            .await?;
        ban_from(&reply)
    }

    async fn user_count(&self, username: &str) -> Result<Duration, SessionStoreError> {
        let reply = self
            .run(
                &[self.user_key(username)],
                &[b"user_read", &delay_base(), &delay_cap()],
            )
            .await?;
        match reply[..] {
            [_, delay_ms] => Ok(duration_ms(delay_ms)),
            _ => Err(SessionStoreError::Corrupt),
        }
    }
}

impl LoginThrottle for RedisLoginThrottle {
    async fn check(
        &self,
        src: &ThrottleSource,
        username: &str,
    ) -> Result<ThrottleState, SessionStoreError> {
        if let Some(retry_after) = self.banned(src).await? {
            return Ok(ThrottleState::Banned { retry_after });
        }
        let delay = self.user_count(username).await?;
        Ok(ThrottleState::Allowed { delay })
    }

    async fn record_failure(
        &self,
        src: &ThrottleSource,
        username: &str,
        p: &ThrottleParams,
    ) -> Result<FailureOutcome, SessionStoreError> {
        validate_throttle(p).map_err(|_| SessionStoreError::InvalidParams)?;
        let window_ms = u64::from(p.window_s) * 1000;
        let ban_ms = u64::from(p.ban_s) * 1000;
        let source = self
            .run(
                &[
                    self.source_key(src, "ban", &[]),
                    self.source_key(src, "count", &[]),
                    self.source_key(src, "pair", &[&user_digest(username)]),
                ],
                &[
                    b"src_fail",
                    p.max_failures.to_string().as_bytes(),
                    window_ms.to_string().as_bytes(),
                    ban_ms.to_string().as_bytes(),
                ],
            )
            .await?;
        if let Some(retry_after) = ban_from(&source)? {
            return Ok(FailureOutcome {
                state: ThrottleState::Banned { retry_after },
                slow_alert: false,
            });
        }
        let user = self
            .run(
                &[self.user_key(username)],
                &[
                    b"user_fail",
                    &delay_base(),
                    &delay_cap(),
                    window_ms.to_string().as_bytes(),
                    SLOW_ALERT_AT.to_string().as_bytes(),
                ],
            )
            .await?;
        match user[..] {
            [_, delay_ms, alert] => Ok(FailureOutcome {
                state: ThrottleState::Allowed {
                    delay: duration_ms(delay_ms),
                },
                slow_alert: alert == 1,
            }),
            _ => Err(SessionStoreError::Corrupt),
        }
    }

    async fn record_success(
        &self,
        src: &ThrottleSource,
        username: &str,
    ) -> Result<(), SessionStoreError> {
        let pair = self.source_key(src, "pair", &[&user_digest(username)]);
        self.run(&[pair], &[b"clear"]).await?;
        self.run(&[self.user_key(username)], &[b"clear"])
            .await
            .map(drop)
    }
}

fn user_digest(username: &str) -> String {
    digest_hex(&normalize_login_name(username))
}

fn delay_base() -> Vec<u8> {
    slow_delay(1).as_millis().to_string().into_bytes()
}

fn delay_cap() -> Vec<u8> {
    slow_delay(u32::MAX).as_millis().to_string().into_bytes()
}

fn duration_ms(ms: i64) -> Duration {
    Duration::from_millis(u64::try_from(ms).unwrap_or(0))
}

fn ban_from(reply: &[i64]) -> Result<Option<Duration>, SessionStoreError> {
    match *reply {
        [0, _] => Ok(None),
        [1, left_ms] => Ok(Some(duration_ms(left_ms))),
        _ => Err(SessionStoreError::Corrupt),
    }
}
