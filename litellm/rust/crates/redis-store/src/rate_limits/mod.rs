mod enqueued;
mod keys;
mod lua;
mod scripts;
mod types;

use std::{sync::Arc, time::Duration};

use litellm_redis_client::{Declared, RedisBatch, RedisClient, Slot, Timeouts};

pub use self::enqueued::EnqueuedReply;
pub use self::keys::{Counter, Entry, Kind, Scope};
use self::types::Settlement;
pub use self::types::{
    AcquireReply, Applied, AtomicCounter, AtomicReply, Gauge, GuardedIncrement, GuardedReply,
    Increment, Local, Settled, WindowCount,
};
use crate::{
    Error, Number, Pending, RequestRedis, Send,
    dual_cache::{DualCache, MemorySettings, PipelineIncrement},
    memory::{Clock, UpdateGuard, UpdateLock, system_clock},
    remote::{Remote, RemoteSlot},
    request::pending,
};

const MEMORY_ENTRIES: usize = 10_000;

/// The v3 rate limiter's keyspace: its memory tier, its Lua scripts and the plain counter writes
/// `DualCache` made for it in Python. The admission logic stays with the caller. A script needs
/// Redis, so without one it declares nothing and answers `None`.
pub struct RateLimits {
    cache: DualCache<Local>,
}

impl RateLimits {
    /// `backfill_ttl` is the `default_in_memory_ttl` of the `DualCache` this tier replaces. An
    /// increment without a TTL takes the remote's default.
    pub fn new(remote: Option<Remote>, backfill_ttl: Option<Duration>) -> Self {
        Self::with_clock(remote, backfill_ttl, system_clock())
    }

    pub fn with_clock(remote: Option<Remote>, backfill_ttl: Option<Duration>, now: Clock) -> Self {
        Self {
            cache: DualCache::new(
                Arc::new(RemoteSlot::new(remote)),
                MemorySettings {
                    entries: Some(MEMORY_ENTRIES),
                    ttl: backfill_ttl,
                },
                now,
            ),
        }
    }

    pub fn has_redis(&self) -> bool {
        self.cache.redis().get().is_some()
    }

    /// `_group_keys_by_hash_tag`: indices of `scopes` sharing a cluster slot, in first-seen order,
    /// or one group when the client is not a cluster and grouping is not forced.
    pub fn slot_groups(&self, scopes: &[Scope], force: bool) -> Vec<Vec<usize>> {
        let by_slot = force
            || self
                .cache
                .redis()
                .client()
                .is_some_and(RedisClient::is_cluster);
        if !by_slot {
            return vec![(0..scopes.len()).collect()];
        }
        scopes
            .iter()
            .enumerate()
            .fold(
                Vec::<(Slot, Vec<usize>)>::new(),
                |mut groups, (index, scope)| {
                    let slot = Slot::for_key(scope.window_key());
                    match groups.iter_mut().find(|(seen, _)| *seen == slot) {
                        Some((_, members)) => members.push(index),
                        None => groups.push((slot, vec![index])),
                    }
                    groups
                },
            )
            .into_iter()
            .map(|(_, members)| members)
            .collect()
    }

    pub fn memory_guard(&self) -> UpdateGuard<'_> {
        self.cache.memory().guard()
    }

    pub fn memory_updates(&self) -> &UpdateLock {
        self.cache.memory().updates()
    }

    pub fn get_local(&self, entry: &Entry) -> Result<Option<Local>, Error> {
        Ok(self.cache.memory().get(&entry.key())?)
    }

    pub fn set_local(
        &self,
        entry: &Entry,
        value: Local,
        ttl: Option<Duration>,
    ) -> Result<(), Error> {
        Ok(self.cache.memory().set(&entry.key(), value, ttl)?)
    }

    pub fn refresh_local(&self, entry: &Entry, value: Local, ttl: Duration) -> Result<(), Error> {
        Ok(self.cache.memory().refresh(&entry.key(), value, ttl)?)
    }

    /// `DualCache.async_get_cache`, backfilling memory for `backfill_ttl` or the store's default.
    /// A key `request` already read as missing from Redis is not read again.
    pub async fn get(
        &self,
        request: Option<&RequestRedis>,
        entry: &Entry,
        backfill_ttl: Option<Duration>,
    ) -> Result<Option<Local>, Error> {
        self.cache.get(request, &entry.key(), backfill_ttl).await
    }

    pub fn sliding_window(
        &self,
        send: Send<'_>,
        counters: &[Counter],
        now: i64,
        window_size: i64,
    ) -> Option<Pending<Vec<WindowCount>>> {
        Some(pending(scripts::sliding_window(
            &self.batch(send)?,
            counters,
            now,
            window_size,
        )))
    }

    pub fn read_counters(
        &self,
        send: Send<'_>,
        counters: &[Counter],
    ) -> Option<Pending<Vec<Option<String>>>> {
        Some(pending(scripts::read_counters(
            &self.batch(send)?,
            counters,
        )))
    }

    pub fn check_and_increment(
        &self,
        send: Send<'_>,
        counters: &[AtomicCounter],
    ) -> Option<Pending<AtomicReply>> {
        Some(pending(scripts::check_and_increment(
            &self.batch(send)?,
            counters,
        )))
    }

    pub fn guarded_increment(
        &self,
        send: Send<'_>,
        increment: &GuardedIncrement,
    ) -> Option<Pending<GuardedReply>> {
        Some(pending(self.declare_guarded_increment(
            send,
            increment,
            &Settlement::once(),
        )?))
    }

    /// `guarded_increment` sent now, and once more when Redis may have run it without answering.
    /// `None` without Redis.
    pub async fn guarded_increment_now(&self, increment: &GuardedIncrement) -> Option<Settled> {
        let settlement = self.retryable_settlement();
        let first =
            pending(self.declare_guarded_increment(Send::Now, increment, &settlement)?).await;
        Some(
            settle(GUARDED, first, settlement.resend_within, || {
                self.declare_guarded_increment(Send::Now, increment, &settlement)
                    .map(pending)
            })
            .await,
        )
    }

    pub fn parallel_acquire(
        &self,
        send: Send<'_>,
        gauges: &[Gauge],
        slot_ttl: Duration,
        slot_id: &str,
    ) -> Option<Pending<AcquireReply>> {
        Some(pending(scripts::parallel_acquire(
            &self.batch(send)?,
            gauges,
            slot_ttl,
            slot_id,
        )))
    }

    pub fn parallel_release(
        &self,
        send: Send<'_>,
        gauges: &[Scope],
        slot_id: &str,
    ) -> Option<Pending<Vec<i64>>> {
        Some(pending(self.declare_release(send, gauges, slot_id)?))
    }

    pub fn parallel_count(
        &self,
        send: Send<'_>,
        gauges: &[Scope],
        slot_ttl: Duration,
    ) -> Option<Pending<Vec<i64>>> {
        Some(pending(scripts::parallel_count(
            &self.batch(send)?,
            gauges,
            slot_ttl,
        )))
    }

    pub fn token_increment(
        &self,
        send: Send<'_>,
        increments: &[Increment],
    ) -> Option<Pending<Vec<f64>>> {
        Some(pending(self.declare_token_increment(
            send,
            increments,
            &Settlement::once(),
        )?))
    }

    /// `token_increment` sent now, and once more when Redis may have run it without answering.
    /// `None` without Redis.
    pub async fn token_increment_now(&self, increments: &[Increment]) -> Option<Settled> {
        let settlement = self.retryable_settlement();
        let first =
            pending(self.declare_token_increment(Send::Now, increments, &settlement)?).await;
        Some(
            settle(TOKEN, first, settlement.resend_within, || {
                self.declare_token_increment(Send::Now, increments, &settlement)
                    .map(pending)
            })
            .await,
        )
    }

    /// `TOKEN_INCREMENT_SCRIPT` on the request's post-call batch, sent once more on its own when
    /// Redis may have run it without answering. A script Redis did not run falls back to
    /// `increment_many`, and one it may have run that never answered counts in memory alone.
    /// `false` without Redis.
    pub fn token_increment_post_call(
        self: &Arc<Self>,
        request: &RequestRedis,
        increments: Vec<Increment>,
    ) -> bool {
        let settlement = self.retryable_settlement();
        let Some(declared) =
            self.declare_token_increment(Send::PostCall(request), &increments, &settlement)
        else {
            return false;
        };
        let store = Arc::clone(self);
        request.spawn(async move {
            let first = declared.await_reply().await.map_err(Error::from);
            let settled = settle(TOKEN, first, settlement.resend_within, || {
                store
                    .declare_token_increment(Send::Now, &increments, &settlement)
                    .map(pending)
            })
            .await;
            match settled {
                Settled::Applied => {}
                Settled::NotApplied(error) => {
                    crate::failure_log::redis_failure!(
                        &error,
                        "TTL preservation failed, falling back to regular pipeline"
                    );
                    store.increment_many(&increments).await;
                }
                Settled::MayHaveApplied(error) => {
                    crate::failure_log::redis_failure!(
                        &error,
                        "TTL preservation may have applied in Redis, so the tokens are counted in memory only"
                    );
                    store.increment_many_local(&increments);
                }
            }
        });
        true
    }

    pub fn guarded_increment_post_call(
        self: &Arc<Self>,
        request: &RequestRedis,
        increment: GuardedIncrement,
        counter: String,
    ) -> bool {
        let settlement = self.retryable_settlement();
        let Some(declared) =
            self.declare_guarded_increment(Send::PostCall(request), &increment, &settlement)
        else {
            return false;
        };
        let store = Arc::clone(self);
        request.spawn(async move {
            let first = declared.await_reply().await.map_err(Error::from);
            let settled = settle(GUARDED, first, settlement.resend_within, || {
                store
                    .declare_guarded_increment(Send::Now, &increment, &settlement)
                    .map(pending)
            })
            .await;
            let plain = Increment {
                counter: increment.counter,
                amount: increment.amount,
                ttl: increment.ttl,
            };
            let positive = plain.amount.as_f64() > 0.0;
            match settled {
                Settled::Applied => {}
                Settled::NotApplied(error) => {
                    crate::failure_log::redis_failure!(
                        &error,
                        format!("Window-guarded token adjustment failed for {counter}")
                    );
                    if positive {
                        store.increment(&plain).await;
                    }
                }
                Settled::MayHaveApplied(error) => {
                    crate::failure_log::redis_failure!(
                        &error,
                        format!(
                            "Window-guarded token adjustment for {counter} may have applied in Redis, so it is counted in memory only"
                        )
                    );
                    if positive {
                        store.increment_many_local(std::slice::from_ref(&plain));
                    }
                }
            }
        });
        true
    }

    /// `PARALLEL_RELEASE_SCRIPT` on the request's post-call batch; the caller has already freed
    /// the slot in memory. `false` without Redis.
    pub fn parallel_release_post_call(
        &self,
        request: &RequestRedis,
        gauges: &[Scope],
        slot_id: &str,
        on_failure: impl FnOnce() + std::marker::Send + 'static,
    ) -> bool {
        let Some(declared) = self.declare_release(Send::PostCall(request), gauges, slot_id) else {
            return false;
        };
        request.spawn(async move {
            if let Err(error) = declared.await_reply().await {
                crate::failure_log::redis_failure!(
                    &error,
                    "parallel_release_script failed after the slot was released in memory"
                );
                on_failure();
            }
        });
        true
    }

    /// `DualCache.async_increment_cache`. A Redis failure answers with the memory count, and an
    /// entry memory cannot add to with `None`.
    pub async fn increment(&self, increment: &Increment) -> Option<Number> {
        self.cache
            .increment(&increment.counter.key(), increment.amount, increment.ttl)
            .await
    }

    /// `DualCache.async_increment_cache_pipeline`, whose failures only log.
    pub async fn increment_many(&self, increments: &[Increment]) {
        self.cache.increment_pipeline(&pipeline(increments)).await;
    }

    pub fn increment_many_local(&self, increments: &[Increment]) {
        if let Err(error) = self.cache.increment_pipeline_local(&pipeline(increments)) {
            crate::failure_log::redis_failure!(&error, "in-memory increment failed");
        }
    }

    /// `DualCache.async_increment_cache_pipeline_post_call`: memory now, the Redis increments on
    /// the request's post-call batch.
    pub fn increment_many_post_call(&self, request: &RequestRedis, increments: &[Increment]) {
        self.cache
            .increment_pipeline_post_call(request, &pipeline(increments));
    }

    fn declare_release(
        &self,
        send: Send<'_>,
        gauges: &[Scope],
        slot_id: &str,
    ) -> Option<Declared<Vec<i64>>> {
        Some(scripts::parallel_release(
            &self.batch(send)?,
            gauges,
            slot_id,
        ))
    }

    fn declare_token_increment(
        &self,
        send: Send<'_>,
        increments: &[Increment],
        settlement: &Settlement,
    ) -> Option<Declared<Vec<f64>>> {
        Some(scripts::token_increment(
            &self.batch(send)?,
            increments,
            settlement,
        ))
    }

    fn declare_guarded_increment(
        &self,
        send: Send<'_>,
        increment: &GuardedIncrement,
        settlement: &Settlement,
    ) -> Option<Declared<GuardedReply>> {
        Some(scripts::guarded_increment(
            &self.batch(send)?,
            increment,
            settlement,
        ))
    }

    fn batch(&self, send: Send<'_>) -> Option<RedisBatch> {
        self.cache.redis().batch(send)
    }

    /// The first send ran at most one reply timeout before it failed, and a resend gets one connect
    /// and one reply timeout after that to finish or is dropped, so the key outlives twice that.
    fn retryable_settlement(&self) -> Settlement {
        let (ttl, resend_within) =
            self.cache
                .redis()
                .client()
                .map_or((Duration::ZERO, Duration::ZERO), |client| {
                    let Timeouts { response, connect } = client.timeouts();
                    let resend_within = response + connect;
                    ((response + resend_within) * 2, resend_within)
                });
        Settlement {
            id: settlement_id(),
            ttl,
            resend_within,
        }
    }

    /// Drops everything this process holds in memory and leaves Redis alone.
    pub fn flush_local(&self) -> Result<(), Error> {
        Ok(self.cache.memory().flush()?)
    }
}

const TOKEN: &str = "token_increment_script";
const GUARDED: &str = "window_guarded_token_increment_script";

fn settlement_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

impl Settlement {
    fn once() -> Self {
        Self {
            id: settlement_id(),
            ttl: Duration::ZERO,
            resend_within: Duration::ZERO,
        }
    }
}

/// A send that may have run without answering goes out once more under the same settlement id,
/// which the script applies at most once while its key lives. A resend still unfinished after
/// `resend_within` is dropped, since it could reach Redis after the key expired.
async fn settle<T>(
    script: &str,
    first: Result<T, Error>,
    resend_within: Duration,
    retry: impl FnOnce() -> Option<Pending<T>>,
) -> Settled {
    let error = match first {
        Ok(_) => return Settled::Applied,
        Err(error) => error,
    };
    if !error.may_have_applied() {
        return Settled::NotApplied(error);
    }
    crate::failure_log::redis_failure!(
        &error,
        format!("{script} may have run without answering, sending it once more")
    );
    let Some(retried) = retry() else {
        return Settled::MayHaveApplied(error);
    };
    match tokio::time::timeout(resend_within, retried).await {
        Ok(Ok(_)) => Settled::Applied,
        Ok(Err(resent)) => Settled::MayHaveApplied(resent),
        Err(_) => Settled::MayHaveApplied(error),
    }
}

fn pipeline(increments: &[Increment]) -> Vec<PipelineIncrement> {
    increments
        .iter()
        .map(|increment| PipelineIncrement {
            key: increment.counter.key(),
            amount: increment.amount,
            ttl: increment.ttl,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use futures_util::FutureExt;

    use super::*;
    use crate::DecodeError;

    #[rstest::rstest]
    #[case::finished_in_time(Duration::ZERO, "applied")]
    #[case::finished_after_its_window(Duration::from_millis(300), "may have applied")]
    #[tokio::test]
    async fn a_resend_counts_as_applied_only_when_it_finishes_within_its_window(
        #[case] resend_takes: Duration,
        #[case] expected: &str,
    ) {
        let unreadable_reply = Error::Decode(DecodeError::Shape("reply cut short"));

        let settled = settle::<()>(
            TOKEN,
            Err(unreadable_reply),
            Duration::from_millis(100),
            || Some(tokio::time::sleep(resend_takes).map(Ok).boxed()),
        )
        .await;

        let outcome = match settled {
            Settled::Applied => "applied",
            Settled::MayHaveApplied(_) => "may have applied",
            Settled::NotApplied(_) => "not applied",
        };
        assert_eq!(outcome, expected);
    }
}
