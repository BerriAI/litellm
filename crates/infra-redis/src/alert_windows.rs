//! The alert window counters on Redis (design §8.22.1): `al:{deployment:<id>}:err5xx:<minute>`,
//! `al:{deployment:<id>}:slow:<minute>` and `al:{region:<provider:region>}:err:<minute>`, each a
//! hash that expires 15 minutes after its last write.

use std::str::from_utf8;
use std::time::Duration;

use futures_util::future::{BoxFuture, join_all};
use litellm_ports::alerting::{AlertWindows, WindowCell, WindowError, WindowKind};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

pub const WINDOW_TTL: Duration = Duration::from_secs(15 * 60);
const MAX_MINUTES: i64 = 60;

pub struct RedisAlertWindows {
    client: RedisClient,
    keys: KeySpace,
    incr: Script,
    read: Script,
}

impl RedisAlertWindows {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisAlertWindows {
        RedisAlertWindows {
            client,
            keys,
            incr: Script::new(include_str!("lua/alert_window_incr.lua")),
            read: Script::new(include_str!("lua/alert_window_read.lua")),
        }
    }

    pub fn key(&self, kind: WindowKind, subject: &str, minute: i64) -> String {
        let minute = minute.to_string();
        match kind {
            WindowKind::Err5xx => {
                self.keys
                    .scoped("al", "deployment", subject, &["err5xx", &minute])
            }
            WindowKind::Slow => self
                .keys
                .scoped("al", "deployment", subject, &["slow", &minute]),
            WindowKind::RegionErr => self.keys.scoped("al", "region", subject, &["err", &minute]),
        }
    }

    async fn read_one(
        &self,
        kind: WindowKind,
        subject: &str,
        minute: i64,
    ) -> Result<Option<(i64, WindowCell)>, WindowError> {
        let reply = self
            .client
            .eval(&self.read, &[self.key(kind, subject, minute)], &[])
            .await
            .map_err(window_error)?;
        match reply {
            Value::Nil | Value::Boolean(false) => Ok(None),
            Value::Array(fields) => decode(fields).map(|cell| Some((minute, cell))),
            _ => Err(WindowError::Corrupt),
        }
    }
}

fn number(value: &Value) -> Result<u64, WindowError> {
    match value {
        Value::Nil => Ok(0),
        Value::BulkString(raw) => from_utf8(raw)
            .ok()
            .and_then(|text| text.parse().ok())
            .ok_or(WindowError::Corrupt),
        _ => Err(WindowError::Corrupt),
    }
}

fn decode(fields: Vec<Value>) -> Result<WindowCell, WindowError> {
    let [count, max, first] = <[Value; 3]>::try_from(fields).map_err(|_| WindowError::Corrupt)?;
    let first = match first {
        Value::Nil => None,
        Value::BulkString(raw) => Some(String::from_utf8(raw).map_err(|_| WindowError::Corrupt)?),
        _ => return Err(WindowError::Corrupt),
    };
    Ok(WindowCell {
        count: number(&count)?,
        max: number(&max)?,
        first,
    })
}

fn window_error(error: RedisError) -> WindowError {
    match error {
        RedisError::Down | RedisError::Timeout => WindowError::Unavailable,
        _ => WindowError::Corrupt,
    }
}

impl AlertWindows for RedisAlertWindows {
    fn incr<'a>(
        &'a self,
        kind: WindowKind,
        subject: &'a str,
        minute: i64,
        count: u64,
        max: u64,
        sample: Option<&'a str>,
    ) -> BoxFuture<'a, Result<(), WindowError>> {
        Box::pin(async move {
            self.client
                .eval(
                    &self.incr,
                    &[self.key(kind, subject, minute)],
                    &[
                        WINDOW_TTL.as_secs().to_string().into_bytes(),
                        count.to_string().into_bytes(),
                        max.to_string().into_bytes(),
                        sample.unwrap_or_default().as_bytes().to_vec(),
                    ],
                )
                .await
                .map(drop)
                .map_err(window_error)
        })
    }

    fn read<'a>(
        &'a self,
        kind: WindowKind,
        subject: &'a str,
        from: i64,
        to: i64,
    ) -> BoxFuture<'a, Result<Vec<(i64, WindowCell)>, WindowError>> {
        Box::pin(async move {
            let to = to.min(from.saturating_add(MAX_MINUTES));
            let cells =
                join_all((from..=to).map(|minute| self.read_one(kind, subject, minute))).await;
            cells
                .into_iter()
                .collect::<Result<Vec<_>, _>>()
                .map(|found| found.into_iter().flatten().collect())
        })
    }
}
