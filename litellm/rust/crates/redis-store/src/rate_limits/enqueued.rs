use std::{sync::LazyLock, time::Duration};

use litellm_redis_client::{
    Script, Value,
    commands::{self, unexpected_reply},
};

use super::{Local, RateLimits};
use crate::{Error, Pending, Send, memory::UpdateGuard, request::pending};

const RESERVE_ENQUEUED_TOKENS: &str = r#"
local amount = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
if current + amount > limit then
    return {0, current}
end
local updated = redis.call('INCRBY', KEYS[1], amount)
redis.call('EXPIRE', KEYS[1], ttl)
return {1, updated}
"#;

const REFUND_ENQUEUED_TOKENS: &str = r#"
local updated = redis.call('DECRBY', KEYS[1], tonumber(ARGV[1]))
if updated <= 0 then
    redis.call('DEL', KEYS[1])
end
return 1
"#;

const RESERVE_EXPIRING_ENQUEUED_TOKENS: &str = r#"
local charge = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local now = tonumber(ARGV[4])
local function charge_of(member)
    return tonumber(string.match(member, '^(%d+):'))
end
local expired = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
local total = redis.call('GET', KEYS[2])
local current = 0
if total and redis.call('EXISTS', KEYS[1]) == 1 then
    current = tonumber(total)
    for _, member in ipairs(expired) do
        current = current - charge_of(member)
    end
else
    for _, member in ipairs(redis.call('ZRANGE', KEYS[1], 0, -1)) do
        current = current + charge_of(member)
    end
end
if current + charge > limit then
    redis.call('SET', KEYS[2], current, 'EX', ttl)
    return {0, current}
end
redis.call('ZADD', KEYS[1], now + ttl, ARGV[5])
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('SET', KEYS[2], current + charge, 'EX', ttl)
return {1, current + charge}
"#;

const RELEASE_ENQUEUED_TOKENS: &str = r#"
if redis.call('ZREM', KEYS[1], ARGV[1]) == 1 and redis.call('EXISTS', KEYS[2]) == 1 then
    if redis.call('DECRBY', KEYS[2], tonumber(string.match(ARGV[1], '^(%d+):'))) <= 0 then
        redis.call('DEL', KEYS[2])
    end
end
return 1
"#;

const SAVE_RESERVATION: &str = r#"
redis.call('SET', KEYS[1], ARGV[1], 'EX', tonumber(ARGV[2]))
return 1
"#;

const POP_RESERVATION: &str = r#"
local value = redis.call('GET', KEYS[1])
if value and value ~= '' then
    redis.call('SET', KEYS[1], '', 'EX', tonumber(ARGV[1]))
end
return value
"#;

static RESERVE: LazyLock<Script> = LazyLock::new(|| Script::new(RESERVE_ENQUEUED_TOKENS));
static REFUND: LazyLock<Script> = LazyLock::new(|| Script::new(REFUND_ENQUEUED_TOKENS));
static RESERVE_EXPIRING: LazyLock<Script> =
    LazyLock::new(|| Script::new(RESERVE_EXPIRING_ENQUEUED_TOKENS));
static RELEASE: LazyLock<Script> = LazyLock::new(|| Script::new(RELEASE_ENQUEUED_TOKENS));
static SAVE: LazyLock<Script> = LazyLock::new(|| Script::new(SAVE_RESERVATION));
static POP: LazyLock<Script> = LazyLock::new(|| Script::new(POP_RESERVATION));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnqueuedReply {
    pub reserved: bool,
    pub count: i64,
}

impl RateLimits {
    pub fn enqueued_reserve(
        &self,
        key: &str,
        amount: i64,
        ttl_seconds: i64,
        limit: i64,
    ) -> Option<Pending<EnqueuedReply>> {
        let args = vec![
            amount.to_string(),
            ttl_seconds.to_string(),
            limit.to_string(),
        ];
        Some(pending(self.batch(Send::Now)?.add(
            commands::eval::<Value>(&RESERVE, &[key], args).map(enqueued_reply),
        )))
    }

    pub fn enqueued_refund(&self, key: &str, amount: i64) -> Option<Pending<()>> {
        Some(pending(self.batch(Send::Now)?.add(
            commands::eval::<Value>(&REFUND, &[key], vec![amount.to_string()]).map(ignore_reply),
        )))
    }

    pub fn enqueued_reserve_expiring(
        &self,
        keys: [&str; 2],
        charge: i64,
        ttl_seconds: i64,
        limit: i64,
        now: f64,
        member: &str,
    ) -> Option<Pending<EnqueuedReply>> {
        let args = vec![
            charge.to_string(),
            ttl_seconds.to_string(),
            limit.to_string(),
            now.to_string(),
            member.to_owned(),
        ];
        Some(pending(self.batch(Send::Now)?.add(
            commands::eval::<Value>(&RESERVE_EXPIRING, &keys, args).map(enqueued_reply),
        )))
    }

    pub fn enqueued_release(&self, keys: [&str; 2], member: &str) -> Option<Pending<()>> {
        Some(pending(self.batch(Send::Now)?.add(
            commands::eval::<Value>(&RELEASE, &keys, vec![member.to_owned()]).map(ignore_reply),
        )))
    }

    pub fn enqueued_record_save(
        &self,
        key: &str,
        value: &str,
        ttl_seconds: i64,
    ) -> Option<Pending<()>> {
        let args = vec![value.to_owned(), ttl_seconds.to_string()];
        Some(pending(self.batch(Send::Now)?.add(
            commands::eval::<Value>(&SAVE, &[key], args).map(ignore_reply),
        )))
    }

    pub fn enqueued_record_pop(
        &self,
        key: &str,
        ttl_seconds: i64,
    ) -> Option<Pending<Option<String>>> {
        Some(pending(self.batch(Send::Now)?.add(
            commands::eval::<Value>(&POP, &[key], vec![ttl_seconds.to_string()]).map(record),
        )))
    }

    pub fn enqueued_guard(&self) -> UpdateGuard<'_> {
        self.cache.memory().guard()
    }

    pub fn get_raw_local(&self, key: &str) -> Result<Option<Local>, Error> {
        Ok(self.cache.memory().get(key)?)
    }

    pub fn set_raw_local(&self, key: &str, value: Local, ttl: Duration) -> Result<(), Error> {
        Ok(self.cache.memory().set(key, value, Some(ttl))?)
    }

    pub fn refresh_raw_local(&self, key: &str, value: Local, ttl: Duration) -> Result<(), Error> {
        Ok(self.cache.memory().refresh(key, value, ttl)?)
    }

    pub fn delete_raw_local(&self, key: &str) -> Result<(), Error> {
        Ok(self.cache.memory().delete(key)?)
    }
}

fn ignore_reply(_: Value) -> Result<(), litellm_redis_client::Error> {
    Ok(())
}

fn enqueued_reply(reply: Value) -> Result<EnqueuedReply, litellm_redis_client::Error> {
    match reply {
        Value::Array(items) => match items.as_slice() {
            [Value::Int(reserved), Value::Int(count)] => Ok(EnqueuedReply {
                reserved: *reserved == 1,
                count: *count,
            }),
            _ => Err(unexpected_reply(
                "enqueued-token script reply is not an (applied, count) pair",
            )),
        },
        _ => Err(unexpected_reply(
            "enqueued-token script reply is not a list",
        )),
    }
}

fn record(reply: Value) -> Result<Option<String>, litellm_redis_client::Error> {
    match reply {
        Value::Nil => Ok(None),
        Value::BulkString(bytes) => String::from_utf8(bytes)
            .map(Some)
            .map_err(|_| unexpected_reply("enqueued-token record is not UTF-8")),
        Value::SimpleString(text) => Ok(Some(text)),
        _ => Err(unexpected_reply(
            "enqueued-token record pop reply is not a string",
        )),
    }
}
