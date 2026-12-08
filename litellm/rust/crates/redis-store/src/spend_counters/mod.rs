mod keys;
mod types;

use std::{
    collections::{HashSet, VecDeque},
    hash::{DefaultHasher, Hash, Hasher},
    sync::{
        Arc, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use tokio::sync::{Mutex, MutexGuard, Semaphore, SemaphorePermit};

use litellm_python_compat::{datetime::IsoDateTime, repr::to_str};
use litellm_redis_client::{Declared, Expiry, RedisBatch, commands};

pub use self::keys::{NotASpendCounter, SpendCounter};
use self::types::Local;
pub use self::types::{LostSeed, Reading};
use crate::{
    Error, Number, Pending, RequestRedis, Send,
    dual_cache::{DualCache, MemorySettings},
    memory::{Clock, system_clock},
    remote::{Remote, RemoteSlot},
};

/// `RedisCache.async_set_max`, byte for byte, sent as `EVAL` like it: a counter only ever rises to
/// the authoritative spend.
const SET_MAX: &str = concat!(
    "local cur = redis.call('GET', KEYS[1]) ",
    "if cur == false or tonumber(cur) < tonumber(ARGV[1]) then ",
    "redis.call('SET', KEYS[1], ARGV[1]) ",
    "if tonumber(ARGV[2]) > 0 then redis.call('EXPIRE', KEYS[1], ARGV[2]) end ",
    "return ARGV[1] end ",
    "return cur"
);

/// `SPEND_DB_FLOOR_CACHE_TTL_SECONDS`: how long a process answers a counter's floor from the row
/// spend it last read, so a counter that stays stale costs at most one row read per counter per
/// window.
pub const FLOOR_TTL: Duration = Duration::from_secs(5);

/// The TTL a read that names a counter's budget period gives the counter's memory entry, which
/// holds the period and this process's copy of the spend together, when it has none. It matches
/// the 600 seconds `InMemoryCache` gives a new copy. A read never moves a live entry's deadline, so
/// a copy refused against expires on time and a spend lowered on its row alone is read again.
const PERIOD_TTL: Duration = Duration::from_secs(600);

/// How far this process's clock may run behind the clock of Python's budget reset job. A
/// `budget_reset_at` is taken as passed from this long before it, so a row the job rolled over
/// while this clock still reads before the old reset time is rolled over here too, and a period
/// moved by an edit made within this long of the old reset time is taken for a reset.
pub const SKEW_MARGIN: Duration = Duration::from_secs(5);

/// How many budget period row reads this process runs at once across all counters. A read is one
/// key row by its primary key, so two at a time answer hundreds of refusing keys a second while
/// leaving most of the default ten connection pool to auth reads and spend writes.
pub const PERIOD_READS_AT_ONCE: usize = 2;

/// How many locks [`SpendCounters::lock_seeds`] spreads the counters over. Two counters share one
/// only when their keys hash to it, so a seed rarely waits on an unrelated counter, and the memory
/// stays fixed however many counters the process sees.
const SEED_LOCK_STRIPES: usize = 256;

/// What a `budget_reset_at` a row read named did to this process's copy of a counter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Followed {
    /// The copy stays, under the period this process keeps for it now.
    Kept(IsoDateTime),
    /// The copy and its floor were dropped, as a copy from the period before a reset.
    Rolled(IsoDateTime),
}

impl Followed {
    /// The period this process keeps for the counter.
    pub fn period(self) -> IsoDateTime {
        match self {
            Self::Kept(period) | Self::Rolled(period) => period,
        }
    }
}

/// What [`SpendCounters::follow_period`] does with the period it is named against the one kept.
enum Step {
    Keep(IsoDateTime),
    Adopt,
    Roll,
}

/// A claim on one budget period row read, holding one of [`PERIOD_READS_AT_ONCE`] until dropped.
pub struct PeriodRead<'a> {
    #[expect(dead_code, reason = "held only to release on drop")]
    running: SemaphorePermit<'a>,
}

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
    cache: DualCache<Local>,
    committed_ttl_millis: AtomicU64,
    /// `SpendCounterReseed._get_lock`'s per counter locks, striped: a seed in this process holds
    /// its counter's lock from the cold read to the write, and a memory-only increment waits for it.
    seed_locks: Box<[Mutex<()>]>,
    period_reads: PeriodReads,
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
                now.clone(),
            ),
            committed_ttl_millis: AtomicU64::new(0),
            seed_locks: (0..SEED_LOCK_STRIPES).map(|_| Mutex::new(())).collect(),
            period_reads: PeriodReads {
                now,
                claims: std::sync::Mutex::default(),
                running: Semaphore::new(PERIOD_READS_AT_ONCE),
            },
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

    /// The least TTL a Redis write gives a [`SpendCounter::Committed`] twin, so it outlives the DB
    /// write that holds its charges and its next seed never reads a total still missing them.
    pub fn set_committed_ttl(&self, ttl: Duration) {
        let millis = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX);
        self.committed_ttl_millis.store(millis, Ordering::Relaxed);
    }

    fn ttl(&self, counter: &SpendCounter, default_ttl: Duration) -> Duration {
        match counter {
            SpendCounter::Committed(_)
            | SpendCounter::CustomerOrg(_)
            | SpendCounter::CustomerTeam(_)
            | SpendCounter::CustomerMember(_)
            | SpendCounter::App(_)
            | SpendCounter::AppCustomerOrg(_)
            | SpendCounter::AppCustomerMember(_) => default_ttl.max(Duration::from_millis(
                self.committed_ttl_millis.load(Ordering::Relaxed),
            )),
            _ => default_ttl,
        }
    }

    /// A committed twin's expiry moves out on every charge, on a cluster too, so it never expires
    /// while a charge it holds is still on its way to the DB.
    fn post_call_expiry(&self, counter: &SpendCounter, default_ttl: Duration) -> Expiry {
        let ttl = self.ttl(counter, default_ttl);
        match counter {
            SpendCounter::Committed(_) => Expiry::Refresh(ttl),
            _ => Expiry::KeepExisting(ttl),
        }
    }

    /// `DualCache.attach_redis_cache`: memory stays, and `false` means a Redis was already attached.
    pub fn attach(&self, remote: Remote) -> bool {
        self.cache.redis().attach(remote)
    }

    pub fn has_redis(&self) -> bool {
        self.cache.redis().get().is_some()
    }

    /// The TTL every Redis write gives a counter, `None` without Redis.
    pub fn redis_ttl(&self) -> Option<Duration> {
        self.cache.redis().get().map(|remote| remote.default_ttl)
    }

    /// `read_spend_counter_cache_value`: Redis first. `RedisCache.async_get_cache` swallows an unreachable
    /// `GET` as a miss, so an open breaker, a transport error, or a value `float()` refuses reads memory instead.
    pub async fn read(&self, counter: &SpendCounter) -> Result<Reading, Error> {
        let Some(client) = self.cache.redis().client() else {
            return Ok(Reading::Memory(self.get_local(counter)?));
        };
        match client.send(commands::get::<Vec<u8>>(&counter.key())).await {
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
        let keys: Vec<String> = counters.iter().map(SpendCounter::key).collect();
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
        let key = counter.key();
        let increment = commands::incr_by_float(
            &key,
            amount.into(),
            Some(Expiry::Refresh(self.ttl(counter, remote.default_ttl))),
        );
        match remote.client.send(increment).await {
            Ok(total) => self.write_local(&key, None, |_| Number::Float(total)),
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
                &counter.key(),
                (*amount).into(),
                Some(Expiry::Refresh(self.ttl(counter, remote.default_ttl))),
            ))
        });
        let totals = Declared::all(totals.collect::<Vec<_>>()).await;
        increments
            .iter()
            .zip(totals)
            .map(|((counter, _), total)| {
                let total = Number::Float(total?);
                self.write_local(&counter.key(), None, |_| total)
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
                    &counter.key(),
                    (*amount).into(),
                    Some(self.post_call_expiry(counter, remote.default_ttl)),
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
                        if let Err(error) =
                            store.write_local(&counter.key(), None, |_| Number::Float(total))
                        {
                            tracing::warn!(%error, "mirroring a spend counter total into memory failed");
                        }
                    }
                    Err(error) => {
                        let key = counter.key();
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

    /// `_repair_stale_spend_counter`: raise memory and Redis to `spend`, never lowering either.
    /// `None` without Redis, else what Redis holds afterwards.
    pub async fn set_max(
        &self,
        counter: &SpendCounter,
        spend: Number,
    ) -> Result<Option<Number>, Error> {
        let key = counter.key();
        self.write_local(&key, None, |held| match held {
            Some(cached) if cached.as_f64() < spend.as_f64() => spend,
            Some(cached) => cached,
            None => spend,
        })?;
        let Some(remote) = self.cache.redis().get() else {
            return Ok(None);
        };
        let args = (
            to_str(&spend.to_value()),
            self.ttl(counter, remote.default_ttl).as_secs().to_string(),
        );
        let stored: Option<f64> = remote
            .client
            .send(commands::eval_source(SET_MAX, &[&key], args))
            .await?;
        Ok(stored.map(Number::Float))
    }

    /// `SpendCounterReseed.coalesced(_window)`: seed a cold counter with `SET NX` so one pod wins,
    /// answer with whatever the counter holds, and mirror it into memory. Without Redis, memory
    /// keeps the larger of the seed and what it held.
    pub async fn seed(
        &self,
        counter: &SpendCounter,
        spend: Number,
        lost: LostSeed,
    ) -> Result<Number, Error> {
        self.seed_in_period(counter, spend, lost, None).await
    }

    /// [`Self::seed`], keeping `period`, the `budget_reset_at` of the row the seed was read for,
    /// with the copy written to memory, in place of any period memory kept for it. A period is only
    /// ever written here together with a spend, so a copy seeded with Redis keeps its period for a
    /// later read that Redis cannot answer.
    pub async fn seed_in_period(
        &self,
        counter: &SpendCounter,
        spend: Number,
        lost: LostSeed,
        period: Option<IsoDateTime>,
    ) -> Result<Number, Error> {
        let key = counter.key();
        let Some(Remote {
            client,
            default_ttl,
        }) = self.cache.redis().get()
        else {
            return self.write_local_in(&key, None, period, |held| match held {
                Some(cached) if cached.as_f64() > spend.as_f64() => Number::Float(cached.as_f64()),
                _ => spend,
            });
        };
        let ttl = self.ttl(counter, *default_ttl);
        let current = if client
            .send(commands::set_nx(&key, spend.to_json(), ttl))
            .await?
        {
            spend
        } else {
            match types::decode(client.send(commands::get::<Vec<u8>>(&key)).await?)? {
                Some(winner) => Number::Float(winner.as_f64()),
                None => match lost {
                    LostSeed::ReturnSeed => spend,
                    LostSeed::Increment => {
                        let increment = commands::incr_by_float(
                            &key,
                            spend.into(),
                            Some(Expiry::KeepExisting(ttl)),
                        );
                        Number::Float(client.send(increment).await?)
                    }
                },
            }
        };
        self.write_local_in(&key, None, period, |_| current)
    }

    /// A spend reset: memory, then Redis, each for `ttl` or its own default.
    pub async fn set(
        &self,
        counter: &SpendCounter,
        spend: Number,
        ttl: Option<Duration>,
    ) -> Result<(), Error> {
        let key = counter.key();
        self.write_local(&key, ttl, |_| spend)?;
        let Some(remote) = self.cache.redis().get() else {
            return Ok(());
        };
        let ttl = ttl.unwrap_or_else(|| self.ttl(counter, remote.default_ttl));
        remote
            .client
            .send(commands::set(&key, spend.to_json(), ttl))
            .await?;
        Ok(())
    }

    /// Drop counters from memory, keeping each one's budget period, then from Redis in one round
    /// trip.
    pub async fn delete(&self, counters: &[SpendCounter]) -> Result<(), Error> {
        let keys: Vec<String> = counters.iter().map(SpendCounter::key).collect();
        keys.iter().try_for_each(|key| self.forget_local(key))?;
        self.cache.delete_remote(&keys).await
    }

    /// `refresh_spend_counter_ttl`: `false` without Redis or for a counter Redis no longer holds.
    pub async fn refresh_ttl(&self, counter: &SpendCounter) -> Result<bool, Error> {
        let Some(remote) = self.cache.redis().get() else {
            return Ok(false);
        };
        Ok(remote
            .client
            .send(commands::expire(
                &counter.key(),
                self.ttl(counter, remote.default_ttl),
            ))
            .await?)
    }

    /// The row spend this process last read for `counter`, or a spend reset announced for it, kept
    /// in memory beside the counter for `ttl` as `spend_db_floor:{key}`.
    pub fn floor(&self, counter: &SpendCounter) -> Result<Option<Number>, Error> {
        Ok(self
            .cache
            .memory()
            .get(&counter.floor_key())?
            .and_then(|floor| floor.spend))
    }

    pub fn set_floor(
        &self,
        counter: &SpendCounter,
        spend: Number,
        ttl: Option<Duration>,
    ) -> Result<(), Error> {
        Ok(self
            .cache
            .memory()
            .set(&counter.floor_key(), Local::spend(spend), ttl)?)
    }

    pub fn delete_floor(&self, counter: &SpendCounter) -> Result<(), Error> {
        Ok(self.cache.memory().delete(&counter.floor_key())?)
    }

    /// Follows `reset_at`, a `budget_reset_at` a read of `counter`'s row named, in the copy's own
    /// memory entry and never in Redis, keeping a live entry's deadline and giving a new one
    /// [`PERIOD_TTL`]. Python's budget reset job rolls a row over only once its `budget_reset_at`
    /// has passed, and `/key/update` moves it to a time after now, so against the period kept:
    /// - none kept: the copy may hold spend from before any reset, so it is dropped with its floor
    /// - the same, or an earlier one already passed (a cached row from before a reset): kept as is
    /// - another one before [`SKEW_MARGIN`] ahead of the kept reset time: an edit of the schedule,
    ///   whose time is kept with the copy
    /// - another one from then on: a reset, so the copy and its floor are dropped
    ///
    /// With Redis, memory only answers when Redis cannot, so a counter with no entry here has no
    /// copy to protect, and `reset_at` is answered as kept without writing an entry that could evict
    /// other counters' copies and floors.
    pub fn follow_period(
        &self,
        counter: &SpendCounter,
        reset_at: IsoDateTime,
    ) -> Result<Followed, Error> {
        let key = counter.key();
        let memory = self.cache.memory();
        let _guard = memory.guard();
        let Some(held) = self.held_for_period(&key)? else {
            return Ok(Followed::Kept(reset_at));
        };
        let (local, followed) = match self.step(held.period, reset_at) {
            Step::Keep(kept) => (held, Followed::Kept(kept)),
            Step::Adopt => (
                Local {
                    period: Some(reset_at),
                    ..held
                },
                Followed::Kept(reset_at),
            ),
            Step::Roll => {
                memory.delete(&counter.floor_key())?;
                let fresh = Local {
                    spend: None,
                    period: Some(reset_at),
                };
                (fresh, Followed::Rolled(reset_at))
            }
        };
        memory.set(&key, local, Some(PERIOD_TTL))?;
        Ok(followed)
    }

    /// Whether [`Self::follow_period`] would drop `counter`'s copy for `reset_at` now, so a caller
    /// can take the counter's seed lock first.
    pub fn rolls_over(&self, counter: &SpendCounter, reset_at: IsoDateTime) -> Result<bool, Error> {
        Ok(self
            .held_for_period(&counter.key())?
            .is_some_and(|held| matches!(self.step(held.period, reset_at), Step::Roll)))
    }

    /// What memory holds at `key` for following a budget period, `None` when there is nothing to
    /// follow: no entry while Redis holds the counter.
    fn held_for_period(&self, key: &str) -> Result<Option<Local>, Error> {
        let held = self.cache.memory().get(key)?;
        Ok(match held {
            None if self.has_redis() => None,
            held => Some(held.unwrap_or_default()),
        })
    }

    fn step(&self, kept: Option<IsoDateTime>, named: IsoDateTime) -> Step {
        let Some(kept) = kept else {
            return Step::Roll;
        };
        let now = self.period_reads.now_micros();
        let margin = micros(SKEW_MARGIN);
        let (kept_at, named_at) = (kept.utc_microseconds(), named.utc_microseconds());
        if named_at == kept_at || (named_at < kept_at && named_at <= now.saturating_add(margin)) {
            Step::Keep(kept)
        } else if now < kept_at.saturating_sub(margin) {
            Step::Adopt
        } else {
            Step::Roll
        }
    }

    /// A claim on reading `counter`'s row for its budget period now, `None` while `kept`, the end
    /// of the period this process keeps for it, is more than [`SKEW_MARGIN`] away, since Python's
    /// budget reset job rolls a row over only after it. It is also `None` within [`FLOOR_TTL`] of the counter's last
    /// claim, as a floor is read, so a counter that keeps refusing reads its row once per window,
    /// and while [`PERIOD_READS_AT_ONCE`] reads are running, so refusals never queue on the database.
    pub fn claim_period_read(
        &self,
        counter: &SpendCounter,
        kept: IsoDateTime,
    ) -> Option<PeriodRead<'_>> {
        self.period_reads.claim(counter, kept)
    }

    pub fn get_local(&self, counter: &SpendCounter) -> Result<Option<Number>, Error> {
        Ok(self
            .cache
            .memory()
            .get(&counter.key())?
            .and_then(|local| local.spend))
    }

    pub fn set_local(
        &self,
        counter: &SpendCounter,
        spend: Number,
        ttl: Option<Duration>,
    ) -> Result<(), Error> {
        self.write_local(&counter.key(), ttl, |_| spend).map(drop)
    }

    /// Drops this process's copy of `counter`, keeping its budget period.
    pub fn delete_local(&self, counter: &SpendCounter) -> Result<(), Error> {
        self.forget_local(&counter.key())
    }

    /// `DualCache.async_increment_cache(local_only=True)`, which passes `InMemoryCache` no TTL.
    pub fn increment_local(&self, counter: &SpendCounter, amount: Number) -> Result<Number, Error> {
        self.write_local(&counter.key(), None, |held| {
            held.unwrap_or(Number::Int(0)) + amount
        })
    }

    pub fn flush_local(&self) -> Result<(), Error> {
        Ok(self.cache.memory().flush()?)
    }

    /// The spend copies and floors memory holds, by key.
    pub fn snapshot(&self) -> Result<Vec<(String, Number)>, Error> {
        Ok(self
            .cache
            .memory()
            .entries()?
            .into_iter()
            .filter_map(|(key, local)| local.spend.map(|spend| (key, spend)))
            .collect())
    }

    /// Writes the copy at `key` as `spend` makes it from the copy memory held, keeping the budget
    /// period beside it. A copy written into an entry that held none starts a fresh `ttl`, so a
    /// period a read kept first never shortens the copy's life.
    fn write_local(
        &self,
        key: &str,
        ttl: Option<Duration>,
        spend: impl FnOnce(Option<Number>) -> Number,
    ) -> Result<Number, Error> {
        self.write_local_in(key, ttl, None, spend)
    }

    /// [`Self::write_local`], keeping `period`, when there is one, with the copy in place of the
    /// period memory kept.
    fn write_local_in(
        &self,
        key: &str,
        ttl: Option<Duration>,
        period: Option<IsoDateTime>,
        spend: impl FnOnce(Option<Number>) -> Number,
    ) -> Result<Number, Error> {
        let memory = self.cache.memory();
        let _guard = memory.guard();
        let held = memory.get(key)?.unwrap_or_default();
        let written = spend(held.spend);
        let local = Local {
            spend: Some(written),
            period: period.or(held.period),
        };
        match held.spend {
            Some(_) => memory.set(key, local, ttl)?,
            None => memory.renew(key, local, ttl)?,
        }
        Ok(written)
    }

    /// Drops the copy at `key`, keeping the entry while it holds a budget period.
    fn forget_local(&self, key: &str) -> Result<(), Error> {
        let memory = self.cache.memory();
        let _guard = memory.guard();
        let kept = match memory.get(key)? {
            Some(Local {
                period: Some(period),
                ..
            }) => memory.set(
                key,
                Local {
                    spend: None,
                    period: Some(period),
                },
                None,
            ),
            _ => memory.delete(key),
        };
        Ok(kept?)
    }

    /// `invalidate_spend_counter`: memory always, Redis best effort.
    pub async fn invalidate(&self, counters: &[SpendCounter]) {
        if let Err(error) = self.delete(counters).await {
            tracing::debug!(%error, "dropping spend counters from Redis failed");
        }
    }
}

/// The counters whose row this process read for its budget period within the last [`FLOOR_TTL`],
/// kept apart from the counters' memory so that no spend copy written into a full memory can evict
/// a claim. It holds one entry per row read in the window, so it grows only as the reads it limits.
struct PeriodReads {
    now: Clock,
    claims: std::sync::Mutex<PeriodClaims>,
    running: Semaphore,
}

#[derive(Default)]
struct PeriodClaims {
    held: HashSet<SpendCounter>,
    by_age: VecDeque<(Duration, SpendCounter)>,
}

impl PeriodReads {
    fn now_micros(&self) -> i64 {
        micros((self.now)())
    }

    fn claim(&self, counter: &SpendCounter, kept: IsoDateTime) -> Option<PeriodRead<'_>> {
        let now = (self.now)();
        if micros(now).saturating_add(micros(SKEW_MARGIN)) < kept.utc_microseconds() {
            return None;
        }
        let running = self.running.try_acquire().ok()?;
        let mut claims = self.claims.lock().unwrap_or_else(PoisonError::into_inner);
        while claims
            .by_age
            .front()
            .is_some_and(|(claimed_at, _)| *claimed_at + FLOOR_TTL <= now)
        {
            if let Some((_, expired)) = claims.by_age.pop_front() {
                claims.held.remove(&expired);
            }
        }
        if !claims.held.insert(counter.clone()) {
            return None;
        }
        claims.by_age.push_back((now, counter.clone()));
        Some(PeriodRead { running })
    }
}

fn micros(duration: Duration) -> i64 {
    i64::try_from(duration.as_micros()).unwrap_or(i64::MAX)
}

/// The seed lock stripe a counter's key hashes to.
fn seed_stripe(counter: &SpendCounter) -> usize {
    let mut hasher = DefaultHasher::new();
    counter.key().hash(&mut hasher);
    usize::try_from(hasher.finish() % SEED_LOCK_STRIPES as u64).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::{SpendCounter, SpendCounters};
    use rstest::rstest;
    use std::time::Duration;

    #[rstest]
    #[case::organization(SpendCounter::CustomerOrg("tenant:lifetime".into()))]
    #[case::team(SpendCounter::CustomerTeam("team:lifetime".into()))]
    #[case::member(SpendCounter::CustomerMember("member:lifetime".into()))]
    #[case::app(SpendCounter::App("app:lifetime".into()))]
    #[case::app_organization(SpendCounter::AppCustomerOrg("app:org:lifetime".into()))]
    #[case::app_member(SpendCounter::AppCustomerMember("app:member:lifetime".into()))]
    fn customer_counters_outlive_the_pending_database_flush(#[case] counter: SpendCounter) {
        let store = SpendCounters::new(None);
        store.set_committed_ttl(Duration::from_secs(120));
        assert_eq!(
            store.ttl(&counter, Duration::from_secs(1)),
            Duration::from_secs(120)
        );
    }
}
