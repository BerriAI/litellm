use std::{sync::LazyLock, time::Duration};

use litellm_redis_client::{Declared, Expiry, RedisBatch, RedisClient, Script, commands};

use super::{SpendCounter, SpendCounters, lua};
use crate::{Error, Number};

static HOLD: LazyLock<Script> = LazyLock::new(|| Script::new(lua::HOLD));
static START_OVER: LazyLock<Script> = LazyLock::new(|| Script::new(lua::START_OVER));
static RENEW: LazyLock<Script> = LazyLock::new(|| Script::new(lua::RENEW));
static RESIZE: LazyLock<Script> = LazyLock::new(|| Script::new(lua::RESIZE));
static CLAIM: LazyLock<Script> = LazyLock::new(|| Script::new(lua::CLAIM));

fn millis(ttl: Duration) -> u64 {
    u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX)
}

/// The counter and the two records of its holds, `None` for a counter whose key leaves no name in
/// its cluster slot.
fn hold_keys(client: &RedisClient, counter: &SpendCounter) -> Option<[String; 3]> {
    let key = counter.stored_key();
    let expiries = client.sibling_key(&key, "hold_expiries")?;
    let amounts = client.sibling_key(&key, "hold_amounts")?;
    Some([key, expiries, amounts])
}

/// The records of every counter's holds, which are dropped with the counter.
pub(super) fn record_keys(client: &RedisClient, counters: &[SpendCounter]) -> Vec<String> {
    counters
        .iter()
        .filter_map(|counter| hold_keys(client, counter))
        .flat_map(|[_, expiries, amounts]| [expiries, amounts])
        .collect()
}

/// Which counters [`start_over`] writes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Write {
    Always,
    IfMissing,
}

/// Starts `counter` over at `spend` without the holds recorded on it, answering whether it wrote.
pub(super) async fn start_over(
    client: &RedisClient,
    counter: &SpendCounter,
    spend: Number,
    ttl: Duration,
    write: Write,
) -> Result<bool, Error> {
    let key = counter.stored_key();
    let records = record_keys(client, std::slice::from_ref(counter));
    let keys: Vec<&str> = std::iter::once(&key)
        .chain(&records)
        .map(String::as_str)
        .collect();
    let args = (
        spend.to_json(),
        ttl.as_secs(),
        u8::from(write == Write::IfMissing),
    );
    let written: i64 = client
        .send(commands::eval(&START_OVER, &keys, args))
        .await?;
    Ok(written == 1)
}

impl SpendCounters {
    /// [`increment_many`](Self::increment_many) for the cost `id` holds on each counter while its
    /// request is in flight, answering the totals in order. Holds whose owners died are taken out
    /// first. Without Redis the counters are this process's own, so a hold dies with them.
    pub async fn hold_many(
        &self,
        id: &str,
        holds: &[(SpendCounter, Number)],
    ) -> Result<Vec<Number>, Error> {
        let Some(remote) = self.cache.redis().get() else {
            return self.increment_many(holds).await;
        };
        let pipeline = RedisBatch::pipelined(remote.client.clone());
        let totals = holds.iter().map(|(counter, amount)| {
            let ttl = self.ttl(counter, remote.default_ttl);
            let amount = amount.as_f64();
            pipeline.add(match hold_keys(&remote.client, counter) {
                Some(keys) => commands::eval::<f64>(
                    &HOLD,
                    &keys.each_ref().map(String::as_str),
                    (id, amount, millis(ttl)),
                ),
                None => commands::incr_by_float(
                    &counter.stored_key(),
                    Number::Float(amount).into(),
                    Some(Expiry::Refresh(ttl)),
                ),
            })
        });
        let totals = Declared::all(totals.collect::<Vec<_>>()).await;
        holds
            .iter()
            .zip(totals)
            .map(|((counter, _), total)| {
                let total = Number::Float(total?);
                self.cache
                    .memory()
                    .set(&counter.stored_key(), total, None)?;
                Ok(total)
            })
            .collect()
    }

    /// Records that the hold `id` has on each counter is now `amount`.
    pub async fn resize_holds(
        &self,
        id: &str,
        counters: &[SpendCounter],
        amount: f64,
    ) -> Result<(), Error> {
        self.run_on_holds(&RESIZE, counters, &[id, &amount.to_string()])
            .await
            .map(|_| ())
    }

    /// Ends the hold `id` has on each counter, answering in order what was already taken out of the
    /// counter because the hold had expired.
    pub async fn claim_holds(
        &self,
        id: &str,
        counters: &[SpendCounter],
    ) -> Result<Vec<f64>, Error> {
        let taken = self.run_on_holds(&CLAIM, counters, &[id]).await?;
        Ok(taken.into_iter().map(Option::unwrap_or_default).collect())
    }

    /// [`refresh_ttl`](Self::refresh_ttl) that also keeps the hold `id` has on the counter.
    pub async fn renew_hold(&self, id: &str, counter: &SpendCounter) -> Result<bool, Error> {
        let Some(remote) = self.cache.redis().get() else {
            return Ok(false);
        };
        let Some(keys) = hold_keys(&remote.client, counter) else {
            return self.refresh_ttl(counter).await;
        };
        let ttl = millis(self.ttl(counter, remote.default_ttl));
        let renewed: i64 = remote
            .client
            .send(commands::eval(
                &RENEW,
                &keys.each_ref().map(String::as_str),
                (id, ttl),
            ))
            .await?;
        Ok(renewed == 1)
    }

    /// Runs `script` on each counter that records its holds, in one round trip. The others, and
    /// every counter without Redis, answer `None`.
    async fn run_on_holds(
        &self,
        script: &Script,
        counters: &[SpendCounter],
        args: &[&str],
    ) -> Result<Vec<Option<f64>>, Error> {
        let Some(client) = self.cache.redis().client() else {
            return Ok(vec![None; counters.len()]);
        };
        let pipeline = RedisBatch::pipelined(client.clone());
        let declared: Vec<Option<Declared<f64>>> = counters
            .iter()
            .map(|counter| {
                let keys = hold_keys(client, counter)?;
                Some(pipeline.add(commands::eval(
                    script,
                    &keys.each_ref().map(String::as_str),
                    args,
                )))
            })
            .collect();
        let mut answers = Vec::with_capacity(declared.len());
        for reply in declared {
            answers.push(match reply {
                Some(reply) => Some(reply.resolve().await?),
                None => None,
            });
        }
        Ok(answers)
    }
}
