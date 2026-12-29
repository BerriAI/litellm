mod keys;
mod types;

use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use tokio::sync::{Mutex, MutexGuard};

use litellm_python_compat::repr::to_str;
use litellm_redis_client::{Declared, Expiry, RedisBatch, commands};

pub use self::keys::{NotASpendCounter, SpendCounter};
pub use self::types::{LostSeed, Reading};
use crate::{
    Error, ErrorKind, Number, Pending, RequestRedis, Send,
    dual_cache::{DualCache, MemorySettings},
    memory::{Clock, system_clock},
    remote::{Remote, RemoteSlot},
};

/// `RedisCache.async_set_max`, sent as `EVAL` like it: a counter only ever rises to the
/// authoritative spend. While a spend reset's fence (`KEYS[2]`) stands, it rises no higher than the
/// spend the reset left, or not at all when the reset left none it knew. A repair keeps the longer
/// of its own TTL (`ARGV[2]` seconds) and the one charges gave the counter.
const SET_MAX: &str = concat!(
    "local spend = ARGV[1] ",
    "local cap = KEYS[2] and redis.call('GET', KEYS[2]) ",
    "if cap == '-' then return redis.call('GET', KEYS[1]) end ",
    "if cap and tonumber(cap) < tonumber(spend) then spend = cap end ",
    "local cur = redis.call('GET', KEYS[1]) ",
    "if cur == false or tonumber(cur) < tonumber(spend) then ",
    "local left = redis.call('PTTL', KEYS[1]) ",
    "local ttl = tonumber(ARGV[2]) * 1000 ",
    "if left > ttl then ttl = left end ",
    "redis.call('SET', KEYS[1], spend) ",
    "if ttl > 0 then redis.call('PEXPIRE', KEYS[1], ttl) end ",
    "return spend end ",
    "return cur"
);

/// A budget hold's increment, which leaves the counter the longer of its TTL and the Redis TTL
/// (`ARGV[2]` milliseconds): a hold waits on no DB write, so one a dead worker left behind expires
/// with the counter's last charge or a Redis TTL after the hold.
const HOLD: &str = concat!(
    "local total = redis.call('INCRBYFLOAT', KEYS[1], ARGV[1]) ",
    "local ttl = tonumber(ARGV[2]) ",
    "if redis.call('PTTL', KEYS[1]) < ttl then redis.call('PEXPIRE', KEYS[1], ttl) end ",
    "return total"
);

/// A reservation lease's renewal, which leaves the counter the longer of its TTL and the Redis TTL
/// (`ARGV[1]` milliseconds), and `0` for a counter Redis no longer holds.
const RENEW: &str = concat!(
    "local left = redis.call('PTTL', KEYS[1]) ",
    "if left == -2 then return 0 end ",
    "if left < tonumber(ARGV[1]) then redis.call('PEXPIRE', KEYS[1], ARGV[1]) end ",
    "return 1"
);

/// `SPEND_DB_FLOOR_CACHE_TTL_SECONDS`: how long a process answers a counter's floor from the row
/// spend it last read, so a counter that stays stale costs at most one row read per counter per
/// window.
pub const FLOOR_TTL: Duration = Duration::from_secs(5);

/// How long a spend reset caps a repair or seed that may carry the spend from before it: one that
/// read the row before the reset committed, or a floor another process cached for up to
/// [`FLOOR_TTL`].
pub const RESET_FENCE_TTL: Duration = Duration::from_secs(2 * FLOOR_TTL.as_secs());

const RESET_FENCE: &str = "reset_fence";

/// The fence of a reset that does not know the spend it left, which holds every repair off.
const FENCE_HOLDS_ALL: &str = "-";

/// How soon a spend reset Redis refused is sent again, the wait doubling up to
/// [`RESET_RETRY_MAX`].
const RESET_RETRY_FIRST: Duration = Duration::from_secs(1);
const RESET_RETRY_MAX: Duration = Duration::from_secs(30);

/// How many locks [`SpendCounters::lock_seeds`] spreads the counters over. Two counters share one
/// only when their keys hash to it, so a seed rarely waits on an unrelated counter, and the memory
/// stays fixed however many counters the process sees.
const SEED_LOCK_STRIPES: usize = 256;

/// The seed locks [`SpendCounters::lock_seeds`] took, released when dropped.
pub struct SeedLocks<'a> {
    #[expect(dead_code, reason = "held only to release on drop")]
    held: Vec<MutexGuard<'a, ()>>,
    waited: bool,
}

impl SeedLocks<'_> {
    /// Whether another seed held one of the locks first, so a counter may have been seeded since
    /// the caller last read it.
    pub fn has_waited(&self) -> bool {
        self.waited
    }
}

/// The proxy's spend counters: Redis shared by every pod, and this pod's memory copy that answers
/// only when Redis cannot. Like `spend_counter_cache`'s callers in Python, most ops reach past
/// `DualCache` to its Redis and its memory.
pub struct SpendCounters {
    cache: DualCache<Number>,
    counter_ttl_millis: AtomicU64,
    /// The newest spend reset this process sent for each counter whose reset Redis has not taken
    /// yet, so a retry of an older reset never overwrites a newer one.
    pending_resets: std::sync::Mutex<HashMap<String, u64>>,
    reset_generation: AtomicU64,
    /// `SpendCounterReseed._get_lock`'s per counter locks, striped: a seed in this process holds
    /// its counter's lock from the cold read to the write, and a memory-only increment waits for it.
    seed_locks: Box<[Mutex<()>]>,
}

impl SpendCounters {
    pub fn new(remote: Option<Remote>) -> Self {
        Self::with_clock(remote, system_clock())
    }

    pub fn with_clock(remote: Option<Remote>, now: Clock) -> Self {
        Self {
            cache: DualCache::new(
                Arc::new(RemoteSlot::new(remote)),
                MemorySettings::default(),
                now,
            ),
            counter_ttl_millis: AtomicU64::new(0),
            pending_resets: std::sync::Mutex::new(HashMap::new()),
            reset_generation: AtomicU64::new(0),
            seed_locks: (0..SEED_LOCK_STRIPES).map(|_| Mutex::new(())).collect(),
        }
    }

    /// Locks `counters` against another seed in this process, as `SpendCounterReseed.coalesced`
    /// does around its DB read. When [`SeedLocks::has_waited`], the caller reads the counters again, so
    /// a counter another task seeded meanwhile is not read from the DB twice; an uncontended seed
    /// skips that read. Stripes are taken in index order, so two callers locking overlapping sets
    /// never wait on each other.
    pub async fn lock_seeds(&self, counters: &[SpendCounter]) -> SeedLocks<'_> {
        let mut stripes: Vec<usize> = counters.iter().map(seed_stripe).collect();
        stripes.sort_unstable();
        stripes.dedup();
        let mut held = Vec::with_capacity(stripes.len());
        let mut waited = false;
        for stripe in stripes {
            let lock = &self.seed_locks[stripe];
            held.push(match lock.try_lock() {
                Ok(guard) => guard,
                Err(_) => {
                    waited = true;
                    lock.lock().await
                }
            });
        }
        SeedLocks { held, waited }
    }

    /// The least TTL a Redis write gives a counter, so it outlives the DB write that holds its
    /// charges and its next seed never reads a row still missing them.
    pub fn set_counter_ttl(&self, ttl: Duration) {
        let millis = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX);
        self.counter_ttl_millis.store(millis, Ordering::Relaxed);
    }

    fn ttl(&self, default_ttl: Duration) -> Duration {
        default_ttl.max(Duration::from_millis(
            self.counter_ttl_millis.load(Ordering::Relaxed),
        ))
    }

    /// `DualCache.attach_redis_cache`: memory stays, and `false` means a Redis was already attached.
    pub fn attach(&self, remote: Remote) -> bool {
        self.cache.redis().attach(remote)
    }

    pub fn has_redis(&self) -> bool {
        self.cache.redis().get().is_some()
    }

    /// The Redis client's TTL, which a seed, repair, or reset gives a counter, `None` without Redis.
    /// A charge gives it at least the counter TTL.
    pub fn redis_ttl(&self) -> Option<Duration> {
        self.cache.redis().get().map(|remote| remote.default_ttl)
    }

    /// `read_spend_counter_cache_value`: Redis first. `RedisCache.async_get_cache` swallows an unreachable
    /// `GET` as a miss, so an open breaker, a transport error, or a value `float()` refuses reads memory instead.
    pub async fn read(&self, counter: &SpendCounter) -> Result<Reading, Error> {
        let Some(client) = self.cache.redis().client() else {
            return Ok(Reading::Memory(self.get_local(counter)?));
        };
        match client
            .send(commands::get::<Vec<u8>>(&counter.stored_key()))
            .await
        {
            Ok(raw) => match types::decode(raw) {
                Ok(value) => Ok(Reading::Redis(value)),
                Err(error) => {
                    tracing::debug!(%error, "spend counter Redis value did not decode, falling back to memory");
                    Ok(Reading::Memory(self.get_local(counter)?))
                }
            },
            Err(litellm_redis_client::Error::BreakerOpen) => {
                Ok(Reading::Memory(self.get_local(counter)?))
            }
            Err(error) => {
                crate::failure_log::redis_failure!(&error, "spend counter Redis read failed");
                Ok(Reading::Memory(self.get_local(counter)?))
            }
        }
    }

    /// One `MGET` for many counters on the batch `send` picks; `None` without Redis. The read
    /// resolves to `None` when it failed, so each caller reads on its own.
    pub fn read_many(
        &self,
        send: Send<'_>,
        counters: &[SpendCounter],
    ) -> Option<Pending<Option<Vec<Option<Number>>>>> {
        let batch = self.cache.redis().batch(send)?;
        let keys: Vec<String> = counters.iter().map(SpendCounter::stored_key).collect();
        let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
        let read = batch.add(commands::mget::<Vec<u8>>(&keys));
        Some(Box::pin(async move {
            let decoded = read
                .resolve()
                .await
                .map_err(Error::from)
                .and_then(|replies| {
                    replies
                        .into_iter()
                        .map(|raw| Ok(types::decode(raw)?))
                        .collect::<Result<Vec<_>, Error>>()
                });
            Ok(decoded
                .inspect_err(|error| {
                    tracing::debug!(%error, "spend counter batch read failed, falling back to per-key reads");
                })
                .ok())
        }))
    }

    /// `increment_spend_counter_cache`: `INCRBYFLOAT` refreshing the TTL, mirrored into memory. A
    /// failed increment may or may not have landed, so the counter is dropped everywhere before the
    /// error returns. Without Redis it is a memory increment.
    pub async fn increment(&self, counter: &SpendCounter, amount: Number) -> Result<Number, Error> {
        let Some(remote) = self.cache.redis().get() else {
            let _seeding = self.lock_seeds(std::slice::from_ref(counter)).await;
            return self.increment_local(counter, amount);
        };
        let key = counter.stored_key();
        let increment = commands::incr_by_float(
            &key,
            amount.into(),
            Some(Expiry::Refresh(self.ttl(remote.default_ttl))),
        );
        match remote.client.send(increment).await {
            Ok(total) => {
                let total = Number::Float(total);
                self.cache.memory().set(&key, total, None)?;
                Ok(total)
            }
            Err(error) => {
                self.invalidate(std::slice::from_ref(counter)).await;
                Err(error.into())
            }
        }
    }

    /// `run_spend_counter_pipeline`: every increment in one round trip, totals in order. The caller
    /// decides what a failure means for counters whose increment may or may not have landed.
    pub async fn increment_many(
        &self,
        increments: &[(SpendCounter, Number)],
    ) -> Result<Vec<Number>, Error> {
        let Some(remote) = self.cache.redis().get() else {
            let counters: Vec<SpendCounter> = increments.iter().map(|(c, _)| c.clone()).collect();
            let _seeding = self.lock_seeds(&counters).await;
            return increments
                .iter()
                .map(|(counter, amount)| self.increment_local(counter, *amount))
                .collect();
        };
        let pipeline = RedisBatch::pipelined(remote.client.clone());
        let totals = increments.iter().map(|(counter, amount)| {
            pipeline.add(commands::incr_by_float(
                &counter.stored_key(),
                (*amount).into(),
                Some(Expiry::Refresh(self.ttl(remote.default_ttl))),
            ))
        });
        let totals = Declared::all(totals.collect::<Vec<_>>()).await;
        increments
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

    /// Budget holds, every one in one round trip, totals in order, like [`Self::increment_many`]
    /// but leaving each counter the longer of its TTL and the Redis TTL (see [`HOLD`]). A Redis
    /// that refuses scripts takes them as [`Self::increment_many`].
    pub async fn hold_many(&self, holds: &[(SpendCounter, Number)]) -> Result<Vec<Number>, Error> {
        let Some(remote) = self.cache.redis().get() else {
            return self.increment_many(holds).await;
        };
        let ttl = millis(remote.default_ttl);
        let pipeline = RedisBatch::pipelined(remote.client.clone());
        let declared: Vec<Declared<f64>> = holds
            .iter()
            .map(|(counter, amount)| {
                pipeline.add(commands::eval_source(
                    HOLD,
                    &[&counter.stored_key()],
                    (to_str(&amount.to_value()), ttl.clone()),
                ))
            })
            .collect();
        let totals: Vec<Result<f64, Error>> = Declared::all(declared)
            .await
            .into_iter()
            .map(|total| total.map_err(Error::from))
            .collect();
        if totals
            .iter()
            .any(|total| matches!(total, Err(error) if error.kind() == ErrorKind::Rejected))
        {
            return self.increment_many(holds).await;
        }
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

    /// `increment_many` on the request's post-call batch. Each total reaches memory once the batch
    /// goes out, and a counter whose increment failed is dropped everywhere. `false` without Redis.
    /// The request tracks the increments when a committed counter is among them, so a reader later
    /// in the request knows whether its own charge has its reply.
    pub fn increment_many_post_call(
        self: &Arc<Self>,
        request: &RequestRedis,
        increments: &[(SpendCounter, Number)],
    ) -> bool {
        let Some(remote) = self.cache.redis().get() else {
            return false;
        };
        let batch = Send::PostCall(request).batch(&remote.client);
        let declared = increments
            .iter()
            .map(|(counter, amount)| {
                let total = batch.add(commands::incr_by_float(
                    &counter.stored_key(),
                    (*amount).into(),
                    Some(Expiry::Refresh(self.ttl(remote.default_ttl))),
                ));
                (counter.clone(), total)
            })
            .collect::<Vec<_>>();
        let store = Arc::clone(self);
        let charges_committed_spend = increments
            .iter()
            .any(|(counter, _)| matches!(counter, SpendCounter::Committed(_)));
        let mirror = async move {
            for (counter, total) in declared {
                match total.await_reply().await {
                    Ok(total) => {
                        if let Err(error) = store.cache.memory().set(
                            &counter.stored_key(),
                            Number::Float(total),
                            None,
                        ) {
                            tracing::warn!(%error, "mirroring a spend counter total into memory failed");
                        }
                    }
                    Err(error) => {
                        let key = counter.stored_key();
                        crate::failure_log::redis_failure!(
                            &error,
                            &format!(
                                "spend counter {key} increment did not land in the post-call pipeline; invalidating it"
                            ),
                        );
                        store.invalidate(std::slice::from_ref(&counter)).await;
                    }
                }
            }
        };
        if charges_committed_spend {
            request.spawn_tracked(mirror);
        } else {
            request.spawn(mirror);
        }
        true
    }

    /// `_repair_stale_spend_counter`: raise Redis to `spend`, never lowering it nor past a standing
    /// spend reset's fence, and mirror what Redis then holds into memory. The repaired counter lives
    /// the Redis TTL unless charges gave it longer, since its spend came from the row and only a
    /// charge waits on a DB write. `None` without Redis, where memory alone rises, else what Redis
    /// holds afterwards. When Redis fails, memory rises as it would without Redis.
    pub async fn set_max(
        &self,
        counter: &SpendCounter,
        spend: Number,
    ) -> Result<Option<Number>, Error> {
        let key = counter.stored_key();
        let raise_memory = || {
            self.cache
                .memory()
                .set_if(&key, spend, None, |cached| cached.as_f64() < spend.as_f64())
        };
        let Some(remote) = self.cache.redis().get() else {
            raise_memory()?;
            return Ok(None);
        };
        let fence = remote.client.sibling_key(&key, RESET_FENCE);
        let keys: Vec<&str> = std::iter::once(key.as_str())
            .chain(fence.as_deref())
            .collect();
        let args = (
            to_str(&spend.to_value()),
            remote.default_ttl.as_secs().to_string(),
        );
        let stored: Option<f64> = match remote
            .client
            .send(commands::eval_source(SET_MAX, &keys, args))
            .await
        {
            Ok(stored) => stored,
            Err(error) => {
                raise_memory()?;
                return Err(error.into());
            }
        };
        match stored {
            Some(stored) => self.cache.memory().set(&key, Number::Float(stored), None)?,
            None => self.cache.memory().delete(&key)?,
        }
        Ok(stored.map(Number::Float))
    }

    /// `SpendCounterReseed.coalesced(_window)`: seed a cold counter with `SET NX` so one pod wins,
    /// answer with whatever the counter holds, and mirror it into memory. Without Redis, memory
    /// keeps the larger of the seed and what it held. A seed lives the Redis TTL, since its spend
    /// came from the row and only a charge waits on a DB write, and while a spend reset's fence
    /// stands it is lowered to the spend the reset left, so a row read from before the reset cannot
    /// come back.
    pub async fn seed(
        &self,
        counter: &SpendCounter,
        spend: Number,
        lost: LostSeed,
    ) -> Result<Number, Error> {
        let key = counter.stored_key();
        let Some(Remote {
            client,
            default_ttl,
        }) = self.cache.redis().get()
        else {
            return Ok(self.cache.memory().update(&key, None, |cached| {
                Ok(match cached {
                    Some(cached) if cached.as_f64() > spend.as_f64() => {
                        Number::Float(cached.as_f64())
                    }
                    _ => spend,
                })
            })?);
        };
        let pipeline = RedisBatch::pipelined(client.clone());
        let written = pipeline.add(commands::set_nx(&key, spend.to_json(), *default_ttl));
        let fence = client
            .sibling_key(&key, RESET_FENCE)
            .map(|fence| pipeline.add(commands::get::<Vec<u8>>(&fence)));
        let won = written.resolve().await?;
        let cap = match fence {
            Some(fence) => match fence.resolve().await? {
                Some(raw) if raw == FENCE_HOLDS_ALL.as_bytes() => None,
                raw => types::decode(raw)?,
            },
            None => None,
        };
        let capped = cap.filter(|cap| cap.as_f64() < spend.as_f64());
        let ttl = *default_ttl;
        let current = if won {
            match capped {
                Some(cap) => {
                    let lowered = commands::incr_by_float(
                        &key,
                        Number::Float(cap.as_f64() - spend.as_f64()).into(),
                        None,
                    );
                    Number::Float(client.send(lowered).await?)
                }
                None => spend,
            }
        } else {
            match types::decode(client.send(commands::get::<Vec<u8>>(&key)).await?)? {
                Some(winner) => Number::Float(winner.as_f64()),
                None => match lost {
                    LostSeed::ReturnSeed => spend,
                    LostSeed::Increment => {
                        let increment = commands::incr_by_float(
                            &key,
                            capped.unwrap_or(spend).into(),
                            Some(Expiry::KeepExisting(ttl)),
                        );
                        Number::Float(client.send(increment).await?)
                    }
                },
            }
        };
        self.cache.memory().set(&key, current, None)?;
        Ok(current)
    }

    /// A spend reset: memory, then Redis, each for `ttl` or its own default. Redis takes the reset's
    /// fence in the same round trip, ahead of the counter, and a reset Redis refused is sent again
    /// in the background (see [`Self::reset`]).
    pub async fn set(
        self: &Arc<Self>,
        counter: &SpendCounter,
        spend: Number,
        ttl: Option<Duration>,
    ) -> Result<(), Error> {
        self.cache.memory().set(&counter.stored_key(), spend, ttl)?;
        let Some(remote) = self.cache.redis().get() else {
            return Ok(());
        };
        let reset = Reset {
            counter: counter.clone(),
            spend: Some(spend),
            cap: Some(spend),
        };
        self.reset(remote, vec![reset], ttl.unwrap_or(remote.default_ttl))
            .await
    }

    /// Drop counters from memory, then from Redis in one round trip.
    pub async fn delete(&self, counters: &[SpendCounter]) -> Result<(), Error> {
        let keys: Vec<String> = counters.iter().map(SpendCounter::stored_key).collect();
        self.cache.delete_keys(&keys).await
    }

    /// [`Self::delete`] for a spend reset, which fences each counter at the spend the reset left
    /// first, so a repair or seed that read the spend from before the reset cannot write it back,
    /// and sends a drop Redis refused again in the background (see [`Self::reset`]). A counter
    /// whose reset left a spend this process does not know (`None`) holds every repair off instead.
    pub async fn delete_after_reset(
        self: &Arc<Self>,
        counters: &[(SpendCounter, Option<Number>)],
    ) -> Result<(), Error> {
        for (counter, _) in counters {
            self.cache.memory().delete(&counter.stored_key())?;
        }
        let Some(remote) = self.cache.redis().get() else {
            return Ok(());
        };
        let resets = counters
            .iter()
            .map(|(counter, left)| Reset {
                counter: counter.clone(),
                spend: None,
                cap: *left,
            })
            .collect();
        self.reset(remote, resets, remote.default_ttl).await
    }

    /// Sends `resets` to Redis, fences first. A counter now lives as long as the DB write that
    /// holds its charges, so a reset Redis refused would leave the spend from before it enforced
    /// that long: until Redis takes it, the reset is sent again with a doubling wait, giving up once
    /// the counter it left has had time to expire on its own or a newer reset of the counter was
    /// sent from this process.
    async fn reset(
        self: &Arc<Self>,
        remote: &Remote,
        resets: Vec<Reset>,
        ttl: Duration,
    ) -> Result<(), Error> {
        let claimed: Vec<(Reset, u64)> = resets
            .into_iter()
            .map(|reset| {
                let generation = self.claim_reset(&reset.counter);
                (reset, generation)
            })
            .collect();
        match write_resets(remote, claimed.iter().map(|(reset, _)| reset), ttl).await {
            Ok(()) => {
                self.release_resets(&claimed);
                Ok(())
            }
            Err(error) => {
                self.retry_resets(claimed, ttl, self.ttl(remote.default_ttl));
                Err(error)
            }
        }
    }

    fn retry_resets(
        self: &Arc<Self>,
        claimed: Vec<(Reset, u64)>,
        ttl: Duration,
        give_up_after: Duration,
    ) {
        let store = Arc::clone(self);
        drop(litellm_call_scope::spawn_detached(async move {
            let deadline = tokio::time::Instant::now() + give_up_after;
            let mut pending = claimed;
            let mut wait = RESET_RETRY_FIRST;
            while tokio::time::Instant::now() + wait < deadline {
                tokio::time::sleep(wait).await;
                pending.retain(|(reset, generation)| {
                    store.is_newest_reset(&reset.counter, *generation)
                });
                let Some(remote) = store.cache.redis().get() else {
                    return;
                };
                if pending.is_empty() {
                    return;
                }
                if write_resets(remote, pending.iter().map(|(reset, _)| reset), ttl)
                    .await
                    .is_ok()
                {
                    store.release_resets(&pending);
                    return;
                }
                wait = (wait * 2).min(RESET_RETRY_MAX);
            }
            let keys: Vec<String> = pending
                .iter()
                .map(|(reset, _)| reset.counter.stored_key())
                .collect();
            tracing::warn!(
                counters = ?keys,
                "spend reset never reached Redis; the counters keep the spend from before it until they expire"
            );
            store.release_resets(&pending);
        }));
    }

    fn claim_reset(&self, counter: &SpendCounter) -> u64 {
        let generation = self.reset_generation.fetch_add(1, Ordering::Relaxed);
        self.pending_resets()
            .insert(counter.stored_key(), generation);
        generation
    }

    fn is_newest_reset(&self, counter: &SpendCounter, generation: u64) -> bool {
        self.pending_resets().get(&counter.stored_key()) == Some(&generation)
    }

    fn release_resets(&self, claimed: &[(Reset, u64)]) {
        let mut pending = self.pending_resets();
        for (reset, generation) in claimed {
            let key = reset.counter.stored_key();
            if pending.get(&key) == Some(generation) {
                pending.remove(&key);
            }
        }
    }

    fn pending_resets(&self) -> std::sync::MutexGuard<'_, HashMap<String, u64>> {
        self.pending_resets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// `refresh_spend_counter_ttl`, the reservation lease's renewal (see [`RENEW`]): `false` without
    /// Redis or for a counter Redis no longer holds.
    pub async fn refresh_ttl(&self, counter: &SpendCounter) -> Result<bool, Error> {
        let Some(remote) = self.cache.redis().get() else {
            return Ok(false);
        };
        let key = counter.stored_key();
        let renewed: Result<i64, Error> = remote
            .client
            .send(commands::eval_source(
                RENEW,
                &[&key],
                (millis(remote.default_ttl),),
            ))
            .await
            .map_err(Error::from);
        match renewed {
            Ok(renewed) => Ok(renewed == 1),
            Err(error) if error.kind() == ErrorKind::Rejected => Ok(remote
                .client
                .send(commands::expire(&key, self.ttl(remote.default_ttl)))
                .await?),
            Err(error) => Err(error),
        }
    }

    /// The row spend this process last read for `counter`, or a spend reset announced for it, kept
    /// in memory beside the counter for `ttl` as `spend_db_floor:{key}`.
    pub fn floor(&self, counter: &SpendCounter) -> Result<Option<Number>, Error> {
        Ok(self.cache.memory().get(&counter.floor_key())?)
    }

    pub fn set_floor(
        &self,
        counter: &SpendCounter,
        spend: Number,
        ttl: Option<Duration>,
    ) -> Result<(), Error> {
        Ok(self.cache.memory().set(&counter.floor_key(), spend, ttl)?)
    }

    pub fn delete_floor(&self, counter: &SpendCounter) -> Result<(), Error> {
        Ok(self.cache.memory().delete(&counter.floor_key())?)
    }

    pub fn get_local(&self, counter: &SpendCounter) -> Result<Option<Number>, Error> {
        Ok(self.cache.memory().get(&counter.stored_key())?)
    }

    pub fn set_local(
        &self,
        counter: &SpendCounter,
        spend: Number,
        ttl: Option<Duration>,
    ) -> Result<(), Error> {
        Ok(self.cache.memory().set(&counter.stored_key(), spend, ttl)?)
    }

    pub fn delete_local(&self, counter: &SpendCounter) -> Result<(), Error> {
        Ok(self.cache.memory().delete(&counter.stored_key())?)
    }

    /// `DualCache.async_increment_cache(local_only=True)`, which passes `InMemoryCache` no TTL.
    pub fn increment_local(&self, counter: &SpendCounter, amount: Number) -> Result<Number, Error> {
        Ok(self
            .cache
            .memory()
            .increment(&counter.stored_key(), amount, None)?)
    }

    pub fn flush_local(&self) -> Result<(), Error> {
        Ok(self.cache.memory().flush()?)
    }

    pub fn snapshot(&self) -> Result<Vec<(String, Number)>, Error> {
        Ok(self.cache.memory().entries()?)
    }

    /// `invalidate_spend_counter`: memory always, Redis best effort.
    pub async fn invalidate(&self, counters: &[SpendCounter]) {
        if let Err(error) = self.delete(counters).await {
            tracing::debug!(%error, "dropping spend counters from Redis failed");
        }
    }
}

/// One counter's spend reset: set to `spend`, or dropped so the next read reseeds it from the row,
/// its fence holding `cap`, the spend the reset left, when known.
#[derive(Clone)]
struct Reset {
    counter: SpendCounter,
    spend: Option<Number>,
    cap: Option<Number>,
}

/// Each reset's fence, then its write, in one pipeline. A failed fence only logs, since the reset
/// it guards still landed.
async fn write_resets<'a>(
    remote: &Remote,
    resets: impl Iterator<Item = &'a Reset> + Clone,
    ttl: Duration,
) -> Result<(), Error> {
    let pipeline = RedisBatch::pipelined(remote.client.clone());
    let fences = fence(&pipeline, remote, resets.clone());
    let sets: Vec<Declared<()>> = resets
        .clone()
        .filter_map(|reset| {
            reset.spend.map(|spend| {
                pipeline.add(commands::set(
                    &reset.counter.stored_key(),
                    spend.to_json(),
                    ttl,
                ))
            })
        })
        .collect();
    let drops: Vec<Declared<usize>> = resets
        .filter(|reset| reset.spend.is_none())
        .map(|reset| pipeline.add(commands::del(&[&reset.counter.stored_key()])))
        .collect();
    let set = Declared::all(sets).await;
    let dropped = Declared::all(drops).await;
    log_failed_fences(Declared::all(fences).await);
    set.into_iter().try_for_each(|set| set)?;
    dropped
        .into_iter()
        .try_for_each(|dropped| dropped.map(drop))?;
    Ok(())
}

/// A reset's fence on each counter, in the counter's cluster slot, holding the spend the reset
/// left. A counter whose key no hash tag can share a slot with goes unfenced.
fn fence<'a>(
    pipeline: &RedisBatch,
    remote: &Remote,
    resets: impl Iterator<Item = &'a Reset>,
) -> Vec<Declared<()>> {
    resets
        .filter_map(|reset| {
            let fence = remote
                .client
                .sibling_key(&reset.counter.stored_key(), RESET_FENCE)?;
            let cap = match reset.cap {
                Some(cap) => to_str(&cap.to_value()),
                None => FENCE_HOLDS_ALL.to_owned(),
            };
            Some(pipeline.add(commands::set(&fence, cap, RESET_FENCE_TTL)))
        })
        .collect()
}

/// A fence that did not land leaves its reset standing, only open to a late repair.
fn log_failed_fences(fences: Vec<Result<(), litellm_redis_client::Error>>) {
    for error in fences.into_iter().filter_map(Result::err) {
        tracing::debug!(%error, "spend reset fence write failed");
    }
}

fn millis(ttl: Duration) -> String {
    u64::try_from(ttl.as_millis())
        .unwrap_or(u64::MAX)
        .to_string()
}

/// The seed lock stripe a counter's key hashes to.
fn seed_stripe(counter: &SpendCounter) -> usize {
    let mut hasher = DefaultHasher::new();
    counter.stored_key().hash(&mut hasher);
    usize::try_from(hasher.finish() % SEED_LOCK_STRIPES as u64).unwrap_or_default()
}
