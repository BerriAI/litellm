//! The Redis lists a proxy pod parks its pending database writes in until the pod holding the
//! writer lock drains them, when `use_redis_transaction_buffer` is on: spend updates, daily spend
//! rows, spend logs, tool discoveries, gateway request counts, and request errors. Each op sends
//! what the `RedisCache` method the proxy called for it sent.

mod keys;
mod types;

use std::{sync::Arc, time::Duration};

use futures_util::future::{join_all, try_join_all};
use litellm_redis_client::{Declared, Feature, RedisBatch, RedisClient, commands};
use tokio::sync::OnceCell;

use crate::Error;
pub use keys::Queue;
pub use types::{GatewayCount, RequestErrorCount};

pub const MAX_PARKED_ROWS: usize = 100_000;

const LEGACY_QUEUES: &[Queue] = &[
    Queue::Balances,
    Queue::DailyUser,
    Queue::DailyTeam,
    Queue::DailyOrg,
    Queue::DailyEndUser,
    Queue::DailyTag,
    Queue::DailyAgent,
    Queue::DailyCustomerMember,
    Queue::Window,
    Queue::SpendLogs,
];

const PUBLISH_ONCE: &str = r#"
if redis.call('EXISTS', KEYS[2]) == 1 then return redis.call('LLEN', KEYS[1]) end
local size = redis.call('LLEN', KEYS[1])
for i = 3, #ARGV, 1024 do
    size = redis.call('RPUSH', KEYS[1], unpack(ARGV, i, math.min(i + 1023, #ARGV)))
end
if tonumber(ARGV[1]) > 0 then redis.call('LTRIM', KEYS[1], -tonumber(ARGV[1]), -1) end
if tonumber(ARGV[2]) > 0 then redis.call('EXPIRE', KEYS[1], ARGV[2]) end
redis.call('SET', KEYS[2], '1', 'EX', 86400)
return size
"#;

/// What one delivery appends to each queue. When scripting is available, receipts make retries
/// idempotent.
pub struct LegacySpendBatch {
    delivery: String,
    entries: Vec<(Queue, Vec<String>)>,
}

impl LegacySpendBatch {
    /// A batch under a receipt of its own.
    pub fn fresh(values: impl IntoIterator<Item = (Queue, String)>) -> Self {
        Self::delivered(uuid::Uuid::new_v4().to_string(), values)
    }

    /// A batch under the receipt its caller retries it with. Each queue takes its `values` in the
    /// order given, and the queues are written in the order they first appear.
    pub fn delivered(delivery: String, values: impl IntoIterator<Item = (Queue, String)>) -> Self {
        let mut entries: Vec<(Queue, Vec<String>)> = Vec::new();
        for (queue, value) in values {
            match entries.iter_mut().find(|(held, _)| *held == queue) {
                Some((_, held)) => held.push(value),
                None => entries.push((queue, vec![value])),
            }
        }
        Self { delivery, entries }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Takes out each queue whose outcome is a success, in the batch's queue order, and answers
    /// the first failure. What stays is what a retry owes.
    fn settle(&mut self, outcomes: Vec<Result<usize, Error>>) -> Result<(), Error> {
        let mut outcomes = outcomes.into_iter();
        let mut first_failure = None;
        self.entries.retain(|_| match outcomes.next() {
            Some(Ok(_)) => false,
            Some(Err(error)) => {
                first_failure.get_or_insert(error);
                true
            }
            None => true,
        });
        first_failure.map_or(Ok(()), Err)
    }
}

/// What a pipelined drain took from one queue, and the failure that cut it short.
type Taken = (Vec<String>, Option<Error>);

/// The values of a drain some of whose queues failed are already out of Redis, so they are kept
/// and the failed queues read as empty. A drain that took nothing fails as its first failure.
fn retained(taken: Vec<Taken>) -> Result<Vec<Vec<String>>, Error> {
    let took_any = taken.iter().any(|(values, _)| !values.is_empty());
    let (values, failures): (Vec<_>, Vec<_>) = taken.into_iter().unzip();
    match failures.into_iter().flatten().next() {
        Some(error) if took_any => {
            tracing::error!(%error, "Redis spend drain kept the successful pops after a list command failed");
            Ok(values)
        }
        Some(error) => Err(error),
        None => Ok(values),
    }
}

fn texts(values: impl IntoIterator<Item = Vec<u8>>) -> Vec<String> {
    values
        .into_iter()
        .map(|value| String::from_utf8_lossy(&value).into_owned())
        .collect()
}

/// The buffer's lists on the client, namespace, and circuit breaker of the Redis they live in.
#[derive(Clone)]
pub struct TransactionBuffer {
    client: RedisClient,
    max_len: usize,
    ttl: Duration,
    scripted_legacy: Arc<OnceCell<bool>>,
}

impl TransactionBuffer {
    pub fn new(client: RedisClient) -> Self {
        Self {
            client,
            max_len: 10_000,
            ttl: Duration::from_secs(86_400),
            scripted_legacy: Arc::new(OnceCell::new()),
        }
    }

    pub fn with_limits(self, max_len: usize, ttl: Duration) -> Self {
        Self {
            max_len,
            ttl,
            ..self
        }
    }

    pub async fn park_spend_logs(&self, values: &[String]) -> Result<usize, Error> {
        self.push_bounded(Queue::SpendLogs, values, MAX_PARKED_ROWS, self.ttl)
            .await
    }

    /// `async_rpush`: appends `values` to `queue`, answering its length.
    pub async fn push(&self, queue: Queue, values: &[String]) -> Result<usize, Error> {
        Ok(self
            .client
            .send(commands::rpush(queue.into(), values))
            .await?)
    }

    /// `async_rpush_and_trim`: appends `values` to `queue` and keeps its newest `max_len`,
    /// answering its length before the trim.
    pub async fn push_trimmed(
        &self,
        queue: Queue,
        values: &[String],
        max_len: usize,
    ) -> Result<usize, Error> {
        self.push_bounded(queue, values, max_len, Duration::ZERO)
            .await
    }

    pub async fn push_bounded(
        &self,
        queue: Queue,
        values: &[String],
        max_len: usize,
        ttl: Duration,
    ) -> Result<usize, Error> {
        Ok(self
            .client
            .send(commands::rpush_and_trim(queue.into(), values, max_len, ttl))
            .await?)
    }

    /// `async_rpush_pipeline`: appends each queue's values in one pipeline, answering each
    /// queue's length in the order given.
    pub async fn push_all(&self, entries: &[(Queue, Vec<String>)]) -> Result<Vec<usize>, Error> {
        self.push_all_bounded(entries, 0, Duration::ZERO).await
    }

    pub async fn push_all_bounded(
        &self,
        entries: &[(Queue, Vec<String>)],
        max_len: usize,
        ttl: Duration,
    ) -> Result<Vec<usize>, Error> {
        let batch = RedisBatch::pipelined(self.client.clone());
        let declared: Vec<_> = entries
            .iter()
            .map(|(queue, values)| {
                batch.add(commands::rpush_and_trim(
                    (*queue).into(),
                    values,
                    max_len,
                    ttl,
                ))
            })
            .collect();
        batch.flush().await;
        Ok(try_join_all(declared.into_iter().map(Declared::resolve)).await?)
    }

    pub async fn lengths(&self, queues: &[Queue]) -> Result<Vec<usize>, Error> {
        let batch = RedisBatch::pipelined(self.client.clone());
        let declared: Vec<_> = queues
            .iter()
            .map(|queue| batch.add(commands::llen((*queue).into())))
            .collect();
        batch.flush().await;
        Ok(try_join_all(declared.into_iter().map(Declared::resolve)).await?)
    }

    /// `async_lpop`: takes up to `count` of the oldest values of `queue`, in one `LPOP key count`
    /// or, on a server without it, one `LPOP key` for each value asked for.
    pub async fn pop(&self, queue: Queue, count: usize) -> Result<Vec<String>, Error> {
        let key = queue.into();
        match self.client.supports(Feature::CountedListPop).await? {
            true => Ok(texts(
                self.client.send(commands::lpop_count(key, count)).await?,
            )),
            false => {
                let mut popped = Vec::new();
                for _ in 0..count {
                    popped.extend(self.client.send(commands::lpop(key)).await?);
                }
                Ok(texts(popped))
            }
        }
    }

    fn receipt(&self, key: &str, delivery: &str) -> Result<String, Error> {
        Ok(self
            .client
            .namespace()
            .colocated_sibling(key, delivery)
            .ok_or_else(|| {
                commands::unexpected_reply("cannot address transaction receipt in the queue slot")
            })?)
    }

    fn legacy_cap(&self, queue: Queue) -> usize {
        match queue {
            Queue::SpendLogs => MAX_PARKED_ROWS,
            _ => self.max_len,
        }
    }

    async fn supports_legacy_receipts(&self) -> Result<bool, Error> {
        let pipeline = RedisBatch::pipelined(self.client.clone());
        let replies = LEGACY_QUEUES
            .iter()
            .map(|queue| {
                pipeline.add(commands::eval_source::<i64>(
                    "return 1",
                    &[(*queue).into()],
                    Vec::<String>::new(),
                ))
            })
            .collect::<Vec<_>>();
        pipeline.flush().await;
        let mut allowed = true;
        for reply in replies {
            match reply.resolve().await {
                Ok(_) => (),
                Err(error) if error.permission_denied() => allowed = false,
                Err(error) => return Err(error.into()),
            }
        }
        if !allowed {
            tracing::warn!(
                "Redis denied scripting, falling back to list writes without spend delivery receipts"
            );
        }
        Ok(allowed)
    }

    /// The length of each queue after it took the batch's values, in the batch's queue order.
    pub async fn publish_legacy(&self, batch: &LegacySpendBatch) -> Result<Vec<usize>, Error> {
        self.publish_each(batch).await?.into_iter().collect()
    }

    /// Publishes `batch` and takes out of it each queue Redis confirmed, so after a failure it
    /// holds only what a retry owes. A confirmed queue is then never sent again: its receipt
    /// lasts a day and a retry can outlast it, and a client denied scripting has no receipt.
    pub async fn publish_legacy_owed(&self, batch: &mut LegacySpendBatch) -> Result<(), Error> {
        let outcomes = self.publish_each(batch).await?;
        batch.settle(outcomes)
    }

    /// What each queue answered to the batch's values, in the batch's queue order.
    async fn publish_each(
        &self,
        batch: &LegacySpendBatch,
    ) -> Result<Vec<Result<usize, Error>>, Error> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        // Choose before any writes. An ambiguous script failure must never replay as a list push.
        let scripted = *self
            .scripted_legacy
            .get_or_try_init(|| self.supports_legacy_receipts())
            .await?;
        let pipeline = RedisBatch::pipelined(self.client.clone());
        let mut replies = Vec::with_capacity(batch.entries.len());
        let ttl = self.ttl.as_secs().to_string();
        for (queue, values) in &batch.entries {
            let key = <&str>::from(*queue);
            let cap = self.legacy_cap(*queue);
            if !scripted {
                replies.push(pipeline.add(commands::rpush_and_trim(key, values, cap, self.ttl)));
                continue;
            }
            let receipt = self.receipt(key, &batch.delivery)?;
            let cap = cap.to_string();
            let args: Vec<_> = [cap.as_str(), ttl.as_str()]
                .into_iter()
                .chain(values.iter().map(String::as_str))
                .collect();
            replies.push(pipeline.add(commands::eval_source(PUBLISH_ONCE, &[key, &receipt], args)));
        }
        pipeline.flush().await;
        Ok(join_all(replies.into_iter().map(Declared::resolve))
            .await
            .into_iter()
            .map(|reply| reply.map_err(Error::from))
            .collect())
    }

    pub async fn gateway_counts(&self, rows: &[GatewayCount]) -> Result<(), Error> {
        self.snapshot(Queue::GatewayRequests, rows).await
    }

    pub async fn request_errors(&self, rows: &[RequestErrorCount]) -> Result<(), Error> {
        self.snapshot(Queue::RequestErrors, rows).await
    }

    async fn snapshot<T: serde::Serialize>(&self, queue: Queue, rows: &[T]) -> Result<(), Error> {
        if rows.is_empty() {
            return Ok(());
        }
        let entry = serde_json::to_string(rows)
            .map_err(|_| commands::unexpected_reply("invalid transaction snapshot"))?;
        let size = self
            .push_bounded(queue, &[entry], self.max_len, self.ttl)
            .await?;
        if self.max_len > 0 && size > self.max_len {
            tracing::warn!(
                ?queue,
                cap = self.max_len,
                dropped = size - self.max_len,
                "Redis transaction buffer exceeded its cap"
            );
        }
        Ok(())
    }

    /// `async_lpop_pipeline`: takes up to each queue's count of its oldest values in one
    /// pipeline, answered in the order given. A queue whose pop failed reads as empty when
    /// another queue gave up values.
    pub async fn pop_all(&self, takes: &[(Queue, usize)]) -> Result<Vec<Vec<String>>, Error> {
        let by_count = self.client.supports(Feature::CountedListPop).await?;
        let batch = RedisBatch::pipelined(self.client.clone());
        match by_count {
            true => {
                let declared: Vec<_> = takes
                    .iter()
                    .map(|(queue, count)| batch.add(commands::lpop_count((*queue).into(), *count)))
                    .collect();
                batch.flush().await;
                let popped = join_all(declared.into_iter().map(Declared::resolve)).await;
                retained(
                    popped
                        .into_iter()
                        .map(|queue| match queue {
                            Ok(values) => (texts(values), None),
                            Err(error) => (Vec::new(), Some(error.into())),
                        })
                        .collect(),
                )
            }
            false => {
                let declared: Vec<Vec<_>> = takes
                    .iter()
                    .map(|(queue, count)| {
                        (0..(*count).max(1))
                            .map(|_| batch.add(commands::lpop((*queue).into())))
                            .collect()
                    })
                    .collect();
                batch.flush().await;
                let popped = join_all(declared.into_iter().map(|singles| async {
                    let popped = join_all(singles.into_iter().map(Declared::resolve)).await;
                    let (values, failures): (Vec<_>, Vec<_>) =
                        popped.into_iter().partition(Result::is_ok);
                    (
                        texts(values.into_iter().filter_map(Result::ok).flatten()),
                        failures.into_iter().find_map(Result::err).map(Error::from),
                    )
                }))
                .await;
                retained(popped)
            }
        }
    }
}
