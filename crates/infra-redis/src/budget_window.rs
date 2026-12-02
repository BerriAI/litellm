//! The window counters of provider budget routing on Redis (design §8.24.8):
//! `bw:{<kind>:<id>}:<window start>` holds the spend of one window in nano units, an integer, so
//! additions from many instances never lose a cent to rounding. A counter expires on its own
//! after its window can no longer matter. The keys of different budgets live in different
//! cluster slots, so a batch read is one single-key script call per counter, run together.

use std::time::Duration;

use futures_util::future::{BoxFuture, try_join_all};
use litellm_domain::router::budget_window::CounterKey;
use litellm_ports::budget_window::{BudgetWindow, BudgetWindowError};
use redis::Value;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

/// Nano units in one currency unit: the counter's integer scale.
const NANOS: i64 = 1_000_000_000;
const NANO_SCALE: u32 = 9;

pub struct RedisBudgetWindow {
    client: RedisClient,
    keys: KeySpace,
    add: Script,
    read: Script,
}

impl RedisBudgetWindow {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisBudgetWindow {
        RedisBudgetWindow {
            client,
            keys,
            add: Script::new(include_str!("lua/budget_window_add.lua")),
            read: Script::new(include_str!("lua/budget_window_read.lua")),
        }
    }

    fn key(&self, key: &CounterKey) -> String {
        self.keys.scoped(
            "bw",
            key.kind.as_str(),
            &key.id,
            &[&key.window_start.to_string()],
        )
    }

    async fn read_one(&self, key: &CounterKey) -> Result<Decimal, BudgetWindowError> {
        let keys = [self.key(key)];
        match self
            .client
            .eval(&self.read, &keys, &[])
            .await
            .map_err(unavailable)?
        {
            Value::Nil => Ok(Decimal::ZERO),
            Value::Int(nanos) => Ok(Decimal::new(nanos, NANO_SCALE)),
            Value::BulkString(raw) => std::str::from_utf8(&raw)
                .ok()
                .and_then(|text| text.parse::<i64>().ok())
                .map(|nanos| Decimal::new(nanos, NANO_SCALE))
                .ok_or(BudgetWindowError::Unavailable),
            _ => Err(BudgetWindowError::Unavailable),
        }
    }
}

fn unavailable(error: RedisError) -> BudgetWindowError {
    tracing::debug!(event = "budget_window_redis_failed", %error);
    BudgetWindowError::Unavailable
}

impl BudgetWindow for RedisBudgetWindow {
    fn add<'a>(
        &'a self,
        key: &'a CounterKey,
        amount: Decimal,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), BudgetWindowError>> {
        Box::pin(async move {
            let nanos = amount
                .checked_mul(Decimal::from(NANOS))
                .map(|scaled| scaled.trunc())
                .and_then(|scaled| scaled.to_i64())
                .ok_or_else(|| BudgetWindowError::Amount(amount.to_string()))?;
            if nanos <= 0 {
                return Ok(());
            }
            let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1);
            let keys = [self.key(key)];
            let args = [
                nanos.to_string().into_bytes(),
                ttl_ms.to_string().into_bytes(),
            ];
            self.client
                .eval(&self.add, &keys, &args)
                .await
                .map(drop)
                .map_err(unavailable)
        })
    }

    fn read_many<'a>(
        &'a self,
        keys: &'a [CounterKey],
    ) -> BoxFuture<'a, Result<Vec<Decimal>, BudgetWindowError>> {
        Box::pin(async move { try_join_all(keys.iter().map(|key| self.read_one(key))).await })
    }
}
