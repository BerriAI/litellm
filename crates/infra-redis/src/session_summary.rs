//! The session summary on Redis (design §8.26.3): one hash per session at
//! `sess_sum:{team:<id>}:<digest>`, written by one script so that the tally and its lifetime
//! never separate. The cost is an integer count of 10^-12 units, so sums are exact.

use std::str::from_utf8;

use futures_util::future::BoxFuture;
use litellm_ports::session_summary::{
    SESSION_SUMMARY_TTL_SECONDS, SessionDelta, SessionKey, SessionSummary, SessionSummaryError,
    SessionSummaryStore,
};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

pub struct RedisSessionSummaries {
    client: RedisClient,
    keys: KeySpace,
    record: Script,
    get: Script,
}

impl RedisSessionSummaries {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisSessionSummaries {
        RedisSessionSummaries {
            client,
            keys,
            record: Script::new(include_str!("lua/session_summary_record.lua")),
            get: Script::new(include_str!("lua/session_summary_get.lua")),
        }
    }

    fn key(&self, k: &SessionKey) -> Vec<String> {
        vec![
            self.keys
                .session_summary(&k.team().to_string(), &k.digest_hex()),
        ]
    }
}

impl SessionSummaryStore for RedisSessionSummaries {
    fn record<'a>(
        &'a self,
        k: &'a SessionKey,
        d: &'a SessionDelta,
    ) -> BoxFuture<'a, Result<(), SessionSummaryError>> {
        Box::pin(async move {
            self.client
                .eval(
                    &self.record,
                    &self.key(k),
                    &[
                        d.cost_units().to_string().into_bytes(),
                        d.served_model().as_bytes().to_vec(),
                        SESSION_SUMMARY_TTL_SECONDS.to_string().into_bytes(),
                    ],
                )
                .await
                .map(drop)
                .map_err(store_error)
        })
    }

    fn get<'a>(
        &'a self,
        k: &'a SessionKey,
    ) -> BoxFuture<'a, Result<Option<SessionSummary>, SessionSummaryError>> {
        Box::pin(async move {
            let reply = self
                .client
                .eval(&self.get, &self.key(k), &[])
                .await
                .map_err(store_error)?;
            match reply {
                Value::Nil | Value::Boolean(false) => Ok(None),
                Value::Array(fields) => decode(k, fields).map(Some),
                _ => Err(SessionSummaryError::Corrupt),
            }
        })
    }
}

fn decode(k: &SessionKey, fields: Vec<Value>) -> Result<SessionSummary, SessionSummaryError> {
    let [
        Value::BulkString(requests),
        Value::BulkString(cost),
        Value::BulkString(model),
    ] = <[Value; 3]>::try_from(fields).map_err(|_| SessionSummaryError::Corrupt)?
    else {
        return Err(SessionSummaryError::Corrupt);
    };
    let number = |raw: &[u8]| {
        from_utf8(raw)
            .ok()
            .and_then(|text| text.parse::<i64>().ok())
            .ok_or(SessionSummaryError::Corrupt)
    };
    let requests = u64::try_from(number(&requests)?).map_err(|_| SessionSummaryError::Corrupt)?;
    let model = String::from_utf8(model).map_err(|_| SessionSummaryError::Corrupt)?;
    Ok(SessionSummary::from_tally(
        k.session_id(),
        requests,
        number(&cost)?,
        model,
    ))
}

fn store_error(error: RedisError) -> SessionSummaryError {
    match error {
        RedisError::Down | RedisError::Timeout => SessionSummaryError::Unavailable,
        _ => SessionSummaryError::Backend,
    }
}
