mod keys;
mod types;
mod writers;

use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use tokio::{
    runtime::Handle,
    sync::{Mutex, MutexGuard},
};

use futures_util::future::join_all;
use litellm_python_compat::repr::to_str;
use litellm_redis_client::{Command, Declared, Expiry, RedisBatch, RedisClient, commands};

pub use self::keys::{NotASpendCounter, SpendCounter};
pub use self::types::{LostSeed, Reading};
use crate::{
    Error, Number, Pending, RequestRedis, Send,
    cache_invalidation::{CacheInvalidation, Invalidation},
    dual_cache::{DualCache, MemorySettings},
    memory::{Clock, system_clock},
    remote::{Remote, RemoteSlot},
};

/// `RedisCache.async_set_max`, sent as `EVAL` like it: a counter only ever rises to the
/// authoritative spend. While a spend reset's fence (`KEYS[2]`) stands, it rises no higher than the
/// spend the reset left, or not at all when the reset left none it knew.
const SET_MAX: &str = concat!(
    "local spend = ARGV[1] ",
    "local cap = KEYS[2] and redis.call('GET', KEYS[2]) ",
    "if cap == '-' then return redis.call('GET', KEYS[1]) end ",
    "if cap and tonumber(cap) < tonumber(spend) then spend = cap end ",
    "local cur = redis.call('GET', KEYS[1]) ",
    "if cur == false or tonumber(cur) < tonumber(spend) then ",
    "redis.call('SET', KEYS[1], spend) ",
    "if tonumber(ARGV[2]) > 0 then redis.call('EXPIRE', KEYS[1], ARGV[2]) end ",
    "return spend end ",
    "return cur"
);

/// `SPEND_DB_FLOOR_CACHE_TTL_SECONDS`: how long a process answers a counter's floor from the row
/// spend it last read, so a counter that stays stale costs at most one row read per counter per
/// window.
pub const FLOOR_TTL: Duration = Duration::from_secs(5);

/// How long a spend reset caps a repair or seed that may carry the spend from before it: one whose
/// row read started before the reset committed, which Python bounds at 10s
/// (`PROXY_DB_LOOKUP_DEADLINE_SECONDS`), then kept as a floor for up to [`FLOOR_TTL`], with room
/// to spare for a read replica running behind.
pub const RESET_FENCE_TTL: Duration = Duration::from_secs(30);

const RESET_FENCE: &str = "reset_fence";

/// `INCRBYFLOAT` that leaves a standing expiry alone, for a charge that must not renew a committed
/// twin. A missing twin stays missing, so the next read seeds it from its row, and the charge
/// answers what the twin would have held.
const CHARGE_KEEPING_EXPIRY: &str = concat!(
    "if redis.call('EXISTS', KEYS[1]) == 0 then return ARGV[1] end ",
    "return redis.call('INCRBYFLOAT', KEYS[1], ARGV[1])"
);

/// Sets a committed twin to `ARGV[1]` for `ARGV[3]` seconds, unless a charge renewed it since its
/// TTL read `ARGV[2]`.
const REPAIR_TWIN: &str = concat!(
    "local left = redis.call('TTL', KEYS[1]) ",
    "if left >= 0 and left <= tonumber(ARGV[2]) then ",
    "redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[3]) end"
);

/// The fence of a reset that does not know the spend it left, which holds every repair off.
const FENCE_HOLDS_ALL: &str = "-";

/// How often a spend reset Redis refused is sent again, which bounds how long it outlasts the
/// outage.
const RESET_RETRY_EVERY: Duration = Duration::from_secs(1);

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
    committed_ttl_millis: AtomicU64,
    /// The newest spend reset this process sent for each counter whose reset Redis has not taken
    /// yet, so a retry of an older reset never overwrites a newer one.
    pending_resets: std::sync::Mutex<HashMap<String, u64>>,
    reset_generation: AtomicU64,
    /// Where a reset Redis refused is broadcast, so another worker sends it again if this one dies
    /// first.
    resend_channel: OnceLock<CacheInvalidation>,
    /// Resets Redis refused, this process's or heard from another, one per counter, all sent again
    /// together by one task (see [`Self::queue_resends`]).
    resends: std::sync::Mutex<HashMap<String, Resend>>,
    resending: AtomicBool,
    /// `SpendCounterReseed._get_lock`'s per counter locks, striped: a seed in this process holds
    /// its counter's lock from the cold read to the write, and a memory-only increment waits for it.
    seed_locks: Box<[Mutex<()>]>,
    writers: Arc<writers::Writers>,
}

impl SpendCounters {
    pub fn new(remote: Option<Remote>) -> Self {
        Self::with_clock(remote, system_clock())
    }

    pub fn with_clock(remote: Option<Remote>, now: Clock) -> Self {
        Self {
            writers: writers::Writers::new(Arc::clone(&now)),
            cache: DualCache::new(
                Arc::new(RemoteSlot::new(remote)),
                MemorySettings::default(),
                now,
            ),
            committed_ttl_millis: AtomicU64::new(0),
            pending_resets: std::sync::Mutex::new(HashMap::new()),
            reset_generation: AtomicU64::new(0),
            resend_channel: OnceLock::new(),
            resends: std::sync::Mutex::new(HashMap::new()),
            resending: AtomicBool::new(false),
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

    /// Broadcast every reset Redis refuses on `channel`, whose workers send it again (see
    /// [`Self::resend_reset`]).
    pub fn broadcast_refused_resets_on(&self, channel: CacheInvalidation) {
        drop(self.resend_channel.set(channel));
    }

    /// A reset another worker broadcast after Redis refused it: sent again from this process as a
    /// drop behind its fence once Redis takes writes, unless a newer reset of the counter is sent
    /// from here first.
    pub fn resend_reset(self: &Arc<Self>, counter: SpendCounter, cap: Option<Number>) {
        let Some(remote) = self.cache.redis().get() else {
            return;
        };
        let reset = Reset {
            ttl: self.ttl(&counter, remote.default_ttl),
            counter,
            spend: None,
            if_present: false,
            cap,
        };
        let generation = self.claim_reset(&reset.counter);
        self.queue_resends(vec![(reset, generation)], self.give_up_after(remote));
    }

    fn give_up_after(&self, remote: &Remote) -> Duration {
        remote.default_ttl.max(Duration::from_millis(
            self.committed_ttl_millis.load(Ordering::Relaxed),
        ))
    }

    fn broadcast_refused(&self, resets: &[(Reset, u64)]) {
        let Some(channel) = self.resend_channel.get() else {
            return;
        };
        for (reset, _) in resets {
            let cache_key = reset.counter.resend_key();
            let invalidation = match reset.cap {
                Some(cap) => Invalidation::Set {
                    cache_key,
                    value: cap,
                    ttl: Some(Number::Int(
                        i64::try_from(RESET_FENCE_TTL.as_secs()).unwrap_or_default(),
                    )),
                },
                None => Invalidation::Evict(cache_key),
            };
            if !channel.publish(&invalidation) {
                tracing::warn!(
                    counter = reset.counter.key(),
                    "broadcasting a refused spend reset was dropped"
                );
            }
        }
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
        let runtime = Handle::current();
        self.keep_beating_for(remote, std::slice::from_ref(counter), &runtime);
        let key = counter.stored_key();
        let increment = self.charge(
            &remote.client,
            counter,
            amount,
            Expiry::Refresh(self.ttl(counter, remote.default_ttl)),
            &runtime,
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
        let counters: Vec<SpendCounter> = increments.iter().map(|(c, _)| c.clone()).collect();
        let runtime = Handle::current();
        self.keep_beating_for(remote, &counters, &runtime);
        let pipeline = RedisBatch::pipelined(remote.client.clone());
        let totals = increments.iter().map(|(counter, amount)| {
            pipeline.add(self.charge(
                &remote.client,
                counter,
                *amount,
                Expiry::Refresh(self.ttl(counter, remote.default_ttl)),
                &runtime,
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
                let total = batch.add(self.charge(
                    &remote.client,
                    counter,
                    *amount,
                    self.post_call_expiry(counter, remote.default_ttl),
                    request.runtime(),
                ));
                (counter.clone(), total)
            })
            .collect::<Vec<_>>();
        let store = Arc::clone(self);
        let charges_committed_spend = increments
            .iter()
            .any(|(counter, _)| matches!(counter, SpendCounter::Committed(_)));
        if charges_committed_spend {
            self.writers.keep_beating(&remote.client, request.runtime());
        }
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

    /// A charge's `INCRBYFLOAT` with `expiry`. On a committed twin this worker does not vouch for
    /// (see [`writers::Writers::judge`]) the charge leaves the expiry alone and never creates the
    /// twin, so it cannot renew a twin whose every writer stopped nor stand in for its row, and
    /// starts judging the twin's writers, so the worker's later charges renew it once one is known
    /// to run.
    fn charge(
        &self,
        client: &RedisClient,
        counter: &SpendCounter,
        amount: Number,
        expiry: Expiry,
        runtime: &Handle,
    ) -> Command<f64> {
        let key = counter.stored_key();
        let (Expiry::Refresh(ttl) | Expiry::KeepExisting(ttl)) = expiry;
        if !matches!(counter, SpendCounter::Committed(_)) || self.writers.vouches_for(&key) {
            return commands::incr_by_float(&key, amount.into(), Some(expiry));
        }
        self.writers.start_judging(client, &key, ttl, runtime);
        commands::eval_source(CHARGE_KEEPING_EXPIRY, &[&key], to_str(&amount.to_value()))
    }

    /// `_repair_stale_spend_counter`: raise Redis to `spend`, never lowering it nor past a standing
    /// spend reset's fence, and mirror what Redis then holds into memory. `None` without Redis,
    /// where memory alone rises, else what Redis holds afterwards. When Redis fails, memory rises as
    /// it would without Redis.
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
            self.ttl(counter, remote.default_ttl).as_secs().to_string(),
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
    /// keeps the larger of the seed and what it held. While a spend reset's fence stands, the seed is
    /// lowered to the spend the reset left, so a row read from before the reset cannot come back. A
    /// counter with a committed twin seeds no lower than the twin, so one that expired while its
    /// charges wait on a batched DB write keeps them.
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
        let twin_counter = counter.clone().committed_twin();
        let pipeline = RedisBatch::pipelined(client.clone());
        let ttl = self.ttl(counter, *default_ttl);
        let written = pipeline.add(commands::set_nx(&key, spend.to_json(), ttl));
        let fence = client
            .sibling_key(&key, RESET_FENCE)
            .map(|fence| pipeline.add(commands::get::<Vec<u8>>(&fence)));
        let twin = twin_counter
            .as_ref()
            .map(|twin| pipeline.add(commands::get::<Vec<u8>>(&twin.stored_key())));
        let won = written.resolve().await.inspect_err(|_| {
            if twin_counter.is_some() {
                self.writers.keep_beating(client, &Handle::current());
            }
        })?;
        if matches!(counter, SpendCounter::Committed(_)) {
            self.writers.vouch(&key, ttl);
        }
        let cap = match fence {
            Some(fence) => match fence.resolve().await? {
                Some(raw) if raw == FENCE_HOLDS_ALL.as_bytes() => None,
                raw => types::decode(raw)?,
            },
            None => None,
        };
        let committed = match twin {
            Some(twin) => types::decode(twin.resolve().await?)?,
            None => None,
        };
        let owed = self
            .owed(client, counter, committed, spend, *default_ttl)
            .await;
        if let (Owed::Orphaned(left), Some(twin)) = (&owed, &twin_counter) {
            let row = cap
                .filter(|cap| cap.as_f64() < spend.as_f64())
                .unwrap_or(spend);
            self.repair_twin(client, twin, row, *left, *default_ttl)
                .await;
        }
        let expiry = match owed {
            Owed::Unsure(_) => Expiry::Refresh(ttl.min(writers::UNSURE_FOR)),
            Owed::Nothing | Owed::Orphaned(_) | Owed::Twin(_) => Expiry::KeepExisting(ttl),
        };
        let target = seed_target(spend, owed.committed(), cap);
        let current = if won {
            match target {
                Some(target) => {
                    let moved = commands::incr_by_float(
                        &key,
                        Number::Float(target.as_f64() - spend.as_f64()).into(),
                        Some(expiry),
                    );
                    Number::Float(client.send(moved).await?)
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
                            target.unwrap_or(spend).into(),
                            Some(expiry),
                        );
                        Number::Float(client.send(increment).await?)
                    }
                },
            }
        };
        self.cache.memory().set(&key, current, None)?;
        Ok(current)
    }

    /// What `counter`'s committed twin holds in Redis, so a counter with no row to seed from reads
    /// no lower than it. `None` for a counter with no twin or without Redis.
    pub async fn committed_spend(&self, counter: &SpendCounter) -> Result<Option<Number>, Error> {
        let Some(twin) = counter.clone().committed_twin() else {
            return Ok(None);
        };
        let Some(Remote {
            client,
            default_ttl,
        }) = self.cache.redis().get()
        else {
            return Ok(None);
        };
        let committed = types::decode(
            client
                .send(commands::get::<Vec<u8>>(&twin.stored_key()))
                .await?,
        )?;
        Ok(self
            .owed(client, counter, committed, Number::Int(0), *default_ttl)
            .await
            .committed())
    }

    /// One writer heartbeat now, standing in for the ones this store sends on its own every
    /// second once it charges committed twins.
    pub async fn beat_writers(&self) -> Result<(), Error> {
        let Some(remote) = self.cache.redis().get() else {
            return Ok(());
        };
        self.writers.beat(&remote.client).await
    }

    /// A worker charging a committed twin keeps a heartbeat in Redis while it runs, so a twin whose
    /// every writer has stopped can be told apart from one whose charges are still on their way.
    fn keep_beating_for(&self, remote: &Remote, counters: &[SpendCounter], runtime: &Handle) {
        if counters
            .iter()
            .any(|counter| matches!(counter, SpendCounter::Committed(_)))
        {
            self.writers.keep_beating(&remote.client, runtime);
        }
    }

    /// `committed`, what `counter`'s twin holds, unless it is above `spend` and every worker that
    /// was running at the twin's last renewed charge has stopped: those charges then never reach the
    /// DB, and a spend reset Redis refused for the twin is never sent again. Kept, as unsure, when
    /// that cannot be told yet.
    async fn owed(
        &self,
        client: &RedisClient,
        counter: &SpendCounter,
        committed: Option<Number>,
        spend: Number,
        default_ttl: Duration,
    ) -> Owed {
        let Some(committed) = committed else {
            return Owed::Nothing;
        };
        self.writers.keep_beating(client, &Handle::current());
        let Some(twin) = counter.clone().committed_twin() else {
            return Owed::Twin(committed);
        };
        if committed.as_f64() <= spend.as_f64() {
            return Owed::Twin(committed);
        }
        match self
            .writers
            .judge(client, &twin.stored_key(), self.ttl(&twin, default_ttl))
            .await
        {
            writers::Judged::Running => Owed::Twin(committed),
            writers::Judged::Stopped(left) => Owed::Orphaned(left),
            writers::Judged::Gone => Owed::Nothing,
            writers::Judged::Unknown => Owed::Unsure(committed),
        }
    }

    /// Sets a twin whose every writer stopped to `row`, the spend its counter seeds from, so the
    /// charges that follow count on from there and cannot renew what the stopped workers took with
    /// them. A charge that renewed the twin since its TTL read `left` keeps it as it is.
    async fn repair_twin(
        &self,
        client: &RedisClient,
        twin: &SpendCounter,
        row: Number,
        left: Duration,
        default_ttl: Duration,
    ) {
        let repaired = client
            .send(commands::eval_source::<()>(
                REPAIR_TWIN,
                &[&twin.stored_key()],
                (
                    row.to_json(),
                    left.as_secs().to_string(),
                    self.ttl(twin, default_ttl).as_secs().to_string(),
                ),
            ))
            .await;
        if let Err(error) = repaired {
            tracing::debug!(%error, "repairing a spend counter twin failed");
        }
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
            if_present: false,
            cap: Some(spend),
            ttl: ttl.unwrap_or_else(|| self.ttl(counter, remote.default_ttl)),
        };
        self.reset(remote, vec![reset]).await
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
    /// A committed twin whose reset left a known spend is set to it rather than dropped, so it goes
    /// on counting the charges that follow from there, and a Redis that refuses only deletes still
    /// takes it.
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
                spend: matches!(counter, SpendCounter::Committed(_))
                    .then_some(*left)
                    .flatten(),
                if_present: true,
                cap: *left,
                ttl: self.ttl(counter, remote.default_ttl),
            })
            .collect();
        self.reset(remote, resets).await
    }

    /// Sends `resets` to Redis, fences first. A committed twin lives as long as the DB write that
    /// holds its charges, and an expired counter reseeds from it, so a reset Redis refused would
    /// leave the spend from before it enforced that long: each write Redis refused is broadcast and
    /// sent again (see [`Self::queue_resends`]), while the writes it took stand.
    async fn reset(self: &Arc<Self>, remote: &Remote, resets: Vec<Reset>) -> Result<(), Error> {
        let claimed: Vec<(Reset, u64)> = resets
            .into_iter()
            .map(|reset| {
                let generation = self.claim_reset(&reset.counter);
                (reset, generation)
            })
            .collect();
        let outcomes = write_resets(remote, claimed.iter().map(|(reset, _)| reset)).await;
        let (landed, refused): (Vec<_>, Vec<_>) = claimed
            .into_iter()
            .zip(outcomes)
            .partition(|(_, outcome)| outcome.is_ok());
        self.release_resets(landed.iter().map(|(claim, _)| claim));
        let (refused, errors): (Vec<(Reset, u64)>, Vec<Error>) = refused
            .into_iter()
            .filter_map(|(claim, outcome)| outcome.err().map(|error| (claim, error)))
            .unzip();
        let Some(error) = errors.into_iter().next() else {
            return Ok(());
        };
        self.broadcast_refused(&refused);
        self.queue_resends(refused, self.give_up_after(remote));
        Err(error)
    }

    /// Queues `refused` to be sent again, each until Redis takes it, a newer reset of its counter is
    /// sent from this process, or its twin has had time to expire on its own. One task per process
    /// sends every queued reset in one pipeline every [`RESET_RETRY_EVERY`] while Redis refuses,
    /// so a bulk reset during an outage costs each worker one pipeline a tick. A resend drops the counter rather than writing the spend back, so the
    /// next read reseeds it from the row, which holds any newer reset another process sent
    /// meanwhile, and it fences only a counter no newer reset has fenced.
    fn queue_resends(self: &Arc<Self>, refused: Vec<(Reset, u64)>, give_up_after: Duration) {
        let deadline = tokio::time::Instant::now() + give_up_after;
        self.resends()
            .extend(refused.into_iter().map(|(reset, generation)| {
                (
                    reset.counter.stored_key(),
                    Resend {
                        reset,
                        generation,
                        deadline,
                    },
                )
            }));
        if !self.resending.swap(true, Ordering::AcqRel) {
            let store = Arc::clone(self);
            drop(litellm_call_scope::spawn_detached(store.drain_resends()));
        }
    }

    async fn drain_resends(self: Arc<Self>) {
        loop {
            tokio::time::sleep(RESET_RETRY_EVERY).await;
            let due = self.due_resends();
            let Some(remote) = self.cache.redis().get().filter(|_| !due.is_empty()) else {
                self.resending.store(false, Ordering::Release);
                if self.resends().is_empty() || self.resending.swap(true, Ordering::AcqRel) {
                    return;
                }
                continue;
            };
            let outcomes = write_resent_resets(remote, due.iter().map(|(reset, _)| reset)).await;
            let landed: Vec<(Reset, u64)> = due
                .into_iter()
                .zip(outcomes)
                .filter_map(|(claim, outcome)| outcome.is_ok().then_some(claim))
                .collect();
            self.finish_resends(&landed);
        }
    }

    /// The queued resets still worth sending: a newer reset of the counter was not sent from here
    /// since, and its twin could not have expired on its own yet.
    fn due_resends(&self) -> Vec<(Reset, u64)> {
        let now = tokio::time::Instant::now();
        let mut resends = self.resends();
        let expired: Vec<(Reset, u64)> = resends
            .values()
            .filter(|resend| resend.deadline <= now)
            .map(|resend| (resend.reset.clone(), resend.generation))
            .collect();
        if !expired.is_empty() {
            let keys: Vec<String> = expired
                .iter()
                .map(|(reset, _)| reset.counter.stored_key())
                .collect();
            tracing::warn!(
                counters = ?keys,
                "spend reset never reached Redis; the counters keep the spend from before it until they expire"
            );
            self.release_resets(expired.iter());
        }
        resends.retain(|_, resend| {
            resend.deadline > now && self.is_newest_reset(&resend.reset.counter, resend.generation)
        });
        resends
            .values()
            .map(|resend| (resend.reset.clone(), resend.generation))
            .collect()
    }

    fn finish_resends(&self, landed: &[(Reset, u64)]) {
        let mut resends = self.resends();
        for (reset, generation) in landed {
            let key = reset.counter.stored_key();
            if resends.get(&key).map(|resend| resend.generation) == Some(*generation) {
                resends.remove(&key);
            }
        }
        self.release_resets(landed.iter());
    }

    fn resends(&self) -> std::sync::MutexGuard<'_, HashMap<String, Resend>> {
        self.resends
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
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

    fn release_resets<'a>(&self, claimed: impl Iterator<Item = &'a (Reset, u64)>) {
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

    /// `refresh_spend_counter_ttl`: `false` without Redis or for a counter Redis no longer holds.
    pub async fn refresh_ttl(&self, counter: &SpendCounter) -> Result<bool, Error> {
        let Some(remote) = self.cache.redis().get() else {
            return Ok(false);
        };
        Ok(remote
            .client
            .send(commands::expire(
                &counter.stored_key(),
                self.ttl(counter, remote.default_ttl),
            ))
            .await?)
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

/// What a cold counter owes its committed twin.
enum Owed {
    Nothing,
    Twin(Number),
    /// The twin, kept only because this worker cannot yet tell whether its writers still run.
    Unsure(Number),
    /// Nothing, as every writer of the twin stopped, read when it had this long left to live.
    Orphaned(Duration),
}

impl Owed {
    fn committed(&self) -> Option<Number> {
        match self {
            Self::Nothing | Self::Orphaned(_) => None,
            Self::Twin(committed) | Self::Unsure(committed) => Some(*committed),
        }
    }
}

/// What a cold counter's seed has to move to from the row's `spend`: down to the cap a reset fenced
/// it at, as the row may have been read before the reset, then up to its committed twin, read live,
/// whose charges can still be waiting on a batched DB write. `None` when the row's spend stands.
fn seed_target(spend: Number, committed: Option<Number>, cap: Option<Number>) -> Option<Number> {
    let capped = cap.filter(|cap| cap.as_f64() < spend.as_f64());
    let row = capped.unwrap_or(spend);
    committed
        .filter(|committed| committed.as_f64() > row.as_f64())
        .or(capped)
}

/// One counter's spend reset: set to `spend` for `ttl`, only where it exists when `if_present`, or
/// dropped so the next read reseeds it from the row, its fence holding `cap`, the spend the reset
/// left, when known.
#[derive(Clone)]
struct Reset {
    counter: SpendCounter,
    spend: Option<Number>,
    if_present: bool,
    cap: Option<Number>,
    ttl: Duration,
}

/// Each reset's fence, then its write, in one pipeline, with each write's outcome in order. A
/// failed fence only logs, since the reset it guards still went through.
async fn write_resets<'a>(
    remote: &Remote,
    resets: impl Iterator<Item = &'a Reset> + Clone,
) -> Vec<Result<(), Error>> {
    let pipeline = RedisBatch::pipelined(remote.client.clone());
    let fences = fence(&pipeline, remote, resets.clone());
    let writes: Vec<Write> = resets.map(|reset| Write::add(&pipeline, reset)).collect();
    let outcomes = join_all(writes.into_iter().map(Write::outcome)).await;
    log_failed_fences(Declared::all(fences).await);
    outcomes
}

/// One reset's write on a pipeline.
enum Write {
    Set(Declared<()>),
    SetIfPresent(Declared<bool>),
    Drop(Declared<usize>),
}

impl Write {
    fn add(pipeline: &RedisBatch, reset: &Reset) -> Self {
        let key = reset.counter.stored_key();
        match (reset.spend, reset.if_present) {
            (Some(spend), true) => {
                Self::SetIfPresent(pipeline.add(commands::set_xx(&key, spend.to_json(), reset.ttl)))
            }
            (Some(spend), false) => {
                Self::Set(pipeline.add(commands::set(&key, spend.to_json(), reset.ttl)))
            }
            (None, _) => Self::Drop(pipeline.add(commands::del(&[&key]))),
        }
    }

    async fn outcome(self) -> Result<(), Error> {
        match self {
            Self::Set(set) => Ok(set.resolve().await?),
            Self::SetIfPresent(set) => Ok(set.resolve().await.map(drop)?),
            Self::Drop(dropped) => Ok(dropped.resolve().await.map(drop)?),
        }
    }
}

/// A reset Redis refused, waiting to be sent again.
struct Resend {
    reset: Reset,
    generation: u64,
    deadline: tokio::time::Instant,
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
            let (fence, cap) = fence_of(remote, reset)?;
            Some(pipeline.add(commands::set(&fence, cap, RESET_FENCE_TTL)))
        })
        .collect()
}

/// Resent resets' drops in one pipeline, each behind its fence unless a newer reset's fence is
/// already there, with each drop's outcome in order.
async fn write_resent_resets<'a>(
    remote: &Remote,
    resets: impl Iterator<Item = &'a Reset> + Clone,
) -> Vec<Result<(), Error>> {
    let pipeline = RedisBatch::pipelined(remote.client.clone());
    let fences: Vec<Declared<bool>> = resets
        .clone()
        .filter_map(|reset| {
            let (fence, cap) = fence_of(remote, reset)?;
            Some(pipeline.add(commands::set_nx(&fence, cap, RESET_FENCE_TTL)))
        })
        .collect();
    let drops: Vec<Declared<usize>> = resets
        .map(|reset| pipeline.add(commands::del(&[&reset.counter.stored_key()])))
        .collect();
    let dropped = Declared::all(drops).await;
    log_failed_fences(
        Declared::all(fences)
            .await
            .into_iter()
            .map(|fenced| fenced.map(drop))
            .collect(),
    );
    dropped
        .into_iter()
        .map(|dropped| Ok(dropped.map(drop)?))
        .collect()
}

fn fence_of(remote: &Remote, reset: &Reset) -> Option<(String, String)> {
    let fence = remote
        .client
        .sibling_key(&reset.counter.stored_key(), RESET_FENCE)?;
    let cap = match reset.cap {
        Some(cap) => to_str(&cap.to_value()),
        None => FENCE_HOLDS_ALL.to_owned(),
    };
    Some((fence, cap))
}

/// A fence that did not land leaves its reset standing, only open to a late repair.
fn log_failed_fences(fences: Vec<Result<(), litellm_redis_client::Error>>) {
    for error in fences.into_iter().filter_map(Result::err) {
        tracing::debug!(%error, "spend reset fence write failed");
    }
}

/// The seed lock stripe a counter's key hashes to.
fn seed_stripe(counter: &SpendCounter) -> usize {
    let mut hasher = DefaultHasher::new();
    counter.stored_key().hash(&mut hasher);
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
