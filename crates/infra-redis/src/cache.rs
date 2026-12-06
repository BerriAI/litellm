//! L2 response cache on Redis (design §8.5): `CacheStore` over the hash-tagged key
//! `cache:{team:<id>}:<hex digest>`. The payload is opaque (ciphertext, D41); it is stored behind
//! an 8-byte big-endian `stored_at_ms` in one string, with `PX` as lifetime, and `get` reports the
//! lifetime still left (`PTTL`).
//!
//! With a [`WriteBatch`] (appendix A.3.4 redis batch, ruling 70; the reference's
//! `redis_batch_writing_buffer`), `put` keeps the entry in this instance's memory and the buffer
//! is written by one pipeline per team when it holds `flush_size` entries, every
//! `flush_interval`, and once at shutdown. Buffered entries are cache only, never billing state; a
//! buffer that cannot be written is dropped (a later miss). A flush of a team namespace and a delete
//! of a key set a fence (`cache_fence:{team:<id>}[:<digest>]`) before they remove anything, and a
//! buffered write is refused while a fence of its team or key exists, so no instance's buffer can
//! bring back what a flush or a delete removed. A `get` of a key this instance holds a buffered
//! write for returns that write unless a fence was set since.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::future::join_all;
use litellm_domain::ids::TeamId;
use litellm_ports::cache::{CacheEntry, CacheError, CacheKey, CacheStore};
use redis::Value;
use tokio::time::MissedTickBehavior;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

const HEADER_LEN: usize = 8;
/// Added to a fence's lifetime beyond the longest a buffered write can take to land.
const FENCE_MARGIN: Duration = Duration::from_secs(1);
/// The `(keys, args)` of one script call of a pipeline.
type ScriptCall = (Vec<String>, Vec<Vec<u8>>);

/// The write buffer settings of the bootstrap `[cache.redis_batch]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteBatch {
    /// The buffer is written as soon as it holds this many entries.
    pub flush_size: NonZeroUsize,
    /// The buffer is written at least this often.
    pub flush_interval: Duration,
}

impl WriteBatch {
    /// How long a flush or a delete fences buffered writes: longer than a write can wait in a
    /// buffer (`flush_interval`) plus twice the reply timeout (a pipeline that timed out may still
    /// be applied late), plus a margin.
    pub fn fence_ttl(&self, response_timeout: Duration) -> Duration {
        self.flush_interval
            .saturating_add(response_timeout.saturating_mul(2))
            .saturating_add(FENCE_MARGIN)
    }
}

/// One buffered write and when it was buffered.
struct Pending {
    entry: CacheEntry,
    at: Instant,
}

#[derive(Default)]
struct Buffered {
    pending: HashMap<CacheKey, Pending>,
    /// Set by the shutdown flush: later writes are no longer buffered.
    closed: bool,
}

struct WriteBuffer {
    cfg: WriteBatch,
    fence_ttl: Duration,
    state: Mutex<Buffered>,
}

enum Push {
    Held,
    Full(Vec<(CacheKey, Pending)>),
    Closed(CacheEntry),
}

impl WriteBuffer {
    fn lock(&self) -> MutexGuard<'_, Buffered> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Buffers `entry` at `k` (replacing a write of `k` still buffered); a full buffer is handed
    /// back whole to be written.
    fn push(&self, k: CacheKey, entry: CacheEntry) -> Push {
        let mut state = self.lock();
        if state.closed {
            return Push::Closed(entry);
        }
        state.pending.insert(
            k,
            Pending {
                entry,
                at: Instant::now(),
            },
        );
        if state.pending.len() >= self.cfg.flush_size.get() {
            Push::Full(state.pending.drain().collect())
        } else {
            Push::Held
        }
    }

    fn take(&self, close: bool) -> Vec<(CacheKey, Pending)> {
        let mut state = self.lock();
        state.closed |= close;
        state.pending.drain().collect()
    }

    fn peek(&self, k: &CacheKey) -> Option<(CacheEntry, Instant)> {
        self.lock()
            .pending
            .get(k)
            .map(|pending| (pending.entry.clone(), pending.at))
    }

    fn forget(&self, k: &CacheKey) {
        self.lock().pending.remove(k);
    }

    fn forget_team(&self, team: TeamId) -> u64 {
        let mut state = self.lock();
        let before = state.pending.len();
        state.pending.retain(|k, _| k.team != team);
        u64::try_from(before - state.pending.len()).unwrap_or(u64::MAX)
    }
}

/// What one write of the buffer came to.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Flushed {
    stored: u64,
    fenced: u64,
    expired: u64,
}

/// [`CacheStore`] on Redis.
#[derive(Clone)]
pub struct RedisCache {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    put: Script,
    put_fenced: Script,
    fenced: Script,
    delete: Script,
    buffer: Option<Arc<WriteBuffer>>,
}

impl RedisCache {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisCache {
        RedisCache {
            client,
            keys,
            get: Script::new(include_str!("lua/cache_get.lua")),
            put: Script::new(include_str!("lua/cache_put.lua")),
            put_fenced: Script::new(include_str!("lua/cache_put_fenced.lua")),
            fenced: Script::new(include_str!("lua/cache_fenced.lua")),
            delete: Script::new(include_str!("lua/cache_delete.lua")),
            buffer: None,
        }
    }

    /// Buffers the writes as `batch` says; [`RedisCache::flush_periodically`] must run beside the
    /// cache for the interval and shutdown flushes.
    pub fn with_write_batch(mut self, batch: WriteBatch) -> RedisCache {
        self.buffer = Some(Arc::new(WriteBuffer {
            cfg: batch,
            fence_ttl: batch.fence_ttl(self.client.response_timeout()),
            state: Mutex::default(),
        }));
        self
    }

    /// Writes the buffer every `flush_interval` until `stop` completes, then once more and stops
    /// buffering (later writes go straight to Redis, still refused by a fence). Returns at once
    /// without a write buffer.
    pub async fn flush_periodically(&self, stop: impl Future<Output = ()>) {
        let Some(buffer) = self.buffer.clone() else {
            return;
        };
        let mut stop = std::pin::pin!(stop);
        let mut tick = tokio::time::interval(buffer.cfg.flush_interval);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        tick.tick().await;
        loop {
            tokio::select! {
                () = &mut stop => break,
                _ = tick.tick() => {
                    self.write(buffer.take(false), "interval").await;
                }
            }
        }
        self.write(buffer.take(true), "shutdown").await;
    }

    /// Drops this instance's buffered writes of `team` (a flush of its namespace) and returns how
    /// many went.
    pub fn forget_team(&self, team: TeamId) -> u64 {
        self.buffer
            .as_ref()
            .map_or(0, |buffer| buffer.forget_team(team))
    }

    /// Drops this instance's buffered write of `k` (a delete of the key).
    pub fn forget_key(&self, k: &CacheKey) {
        if let Some(buffer) = &self.buffer {
            buffer.forget(k);
        }
    }

    fn key(&self, k: &CacheKey) -> Vec<String> {
        vec![self.keys.cache(&k.team.to_string(), &k.digest_hex())]
    }

    /// The entry key with the fences of its team and of itself, one hash tag.
    fn fenced_keys(&self, k: &CacheKey) -> Vec<String> {
        let (team, digest) = (k.team.to_string(), k.digest_hex());
        vec![
            self.keys.cache(&team, &digest),
            self.keys.cache_team_fence(&team),
            self.keys.cache_key_fence(&team, &digest),
        ]
    }

    /// Writes `batch`, one pipeline per team (one cluster slot each), and logs the result. Returns
    /// the first failure; the entries that were not written are dropped.
    async fn write(
        &self,
        batch: Vec<(CacheKey, Pending)>,
        trigger: &'static str,
    ) -> Option<CacheError> {
        if batch.is_empty() {
            return None;
        }
        let mut flushed = Flushed::default();
        let mut teams: BTreeMap<TeamId, Vec<ScriptCall>> = BTreeMap::new();
        for (k, pending) in batch {
            let Some(remaining) = left(&pending.entry, pending.at) else {
                flushed.expired += 1;
                continue;
            };
            teams.entry(k.team).or_default().push((
                self.fenced_keys(&k),
                vec![
                    encode(&pending.entry),
                    remaining.as_millis().max(1).to_string().into_bytes(),
                ],
            ));
        }
        let replies = join_all(
            teams
                .values()
                .map(|calls| self.client.eval_pipeline(&self.put_fenced, calls)),
        )
        .await;
        let mut failure = None;
        for reply in replies {
            match reply {
                Ok(values) => {
                    for value in values {
                        match value {
                            Value::Int(1) => flushed.stored += 1,
                            Value::Int(0) => flushed.fenced += 1,
                            _ => {
                                failure.get_or_insert(CacheError::Corrupt);
                            }
                        }
                    }
                }
                Err(error) => {
                    failure.get_or_insert(cache_error(error));
                }
            }
        }
        match failure {
            None => {
                tracing::debug!(
                    trigger,
                    stored = flushed.stored,
                    fenced = flushed.fenced,
                    expired = flushed.expired,
                    "cache write buffer flushed"
                );
                None
            }
            Some(error) => {
                tracing::warn!(
                    trigger,
                    %error,
                    stored = flushed.stored,
                    fenced = flushed.fenced,
                    expired = flushed.expired,
                    teams = teams.len(),
                    "cache write buffer not fully flushed, the rest is dropped"
                );
                Some(error)
            }
        }
    }

    /// The buffered write of `k`, when this instance holds one that is still alive and no fence
    /// was set since; a spent or fenced one is dropped, and the stored entry is read instead.
    async fn buffered(&self, k: &CacheKey) -> Result<Option<CacheEntry>, CacheError> {
        let Some(buffer) = &self.buffer else {
            return Ok(None);
        };
        let Some((entry, at)) = buffer.peek(k) else {
            return Ok(None);
        };
        if let Some(ttl_s) = left(&entry, at).and_then(whole_seconds) {
            let fences = self.fenced_keys(k).split_off(1);
            match self
                .client
                .eval(&self.fenced, &fences, &[])
                .await
                .map_err(cache_error)?
            {
                Value::Int(0) => return Ok(Some(CacheEntry { ttl_s, ..entry })),
                Value::Int(_) => {}
                _ => return Err(CacheError::Corrupt),
            }
        }
        buffer.forget(k);
        Ok(None)
    }
}

impl CacheStore for RedisCache {
    async fn get(&self, k: &CacheKey) -> Result<Option<CacheEntry>, CacheError> {
        if let Some(entry) = self.buffered(k).await? {
            return Ok(Some(entry));
        }
        let reply = self
            .client
            .eval(&self.get, &self.key(k), &[])
            .await
            .map_err(cache_error)?;
        match reply {
            Value::Nil => Ok(None),
            Value::Array(items) => match <[Value; 2]>::try_from(items) {
                Ok([Value::BulkString(raw), Value::Int(pttl_ms)]) => decode(raw, pttl_ms),
                _ => Err(CacheError::Corrupt),
            },
            _ => Err(CacheError::Corrupt),
        }
    }

    async fn put(&self, k: &CacheKey, e: CacheEntry) -> Result<(), CacheError> {
        let ttl_ms = u64::from(e.ttl_s.get()) * 1000;
        let Some(buffer) = &self.buffer else {
            return self
                .client
                .eval(
                    &self.put,
                    &self.key(k),
                    &[encode(&e), ttl_ms.to_string().into_bytes()],
                )
                .await
                .map(drop)
                .map_err(cache_error);
        };
        match buffer.push(*k, e) {
            Push::Held => Ok(()),
            Push::Full(batch) => self.write(batch, "size").await.map_or(Ok(()), Err),
            Push::Closed(e) => self
                .client
                .eval(
                    &self.put_fenced,
                    &self.fenced_keys(k),
                    &[encode(&e), ttl_ms.to_string().into_bytes()],
                )
                .await
                .map(drop)
                .map_err(cache_error),
        }
    }

    async fn delete(&self, k: &CacheKey) -> Result<(), CacheError> {
        if let Some(buffer) = &self.buffer {
            buffer.forget(k);
            let fence = self
                .keys
                .cache_key_fence(&k.team.to_string(), &k.digest_hex());
            set_fence(&self.client, &self.put, fence, buffer.fence_ttl).await?;
        }
        self.client
            .eval(&self.delete, &self.key(k), &[])
            .await
            .map(drop)
            .map_err(cache_error)
    }
}

/// Sets `fence` for `ttl` with the plain put script (`SET … PX`); an existing fence is renewed.
pub(crate) async fn set_fence(
    client: &RedisClient,
    put: &Script,
    fence: String,
    ttl: Duration,
) -> Result<(), CacheError> {
    let ttl_ms = ttl.as_millis().max(1).to_string().into_bytes();
    client
        .eval(put, &[fence], &[b"1".to_vec(), ttl_ms])
        .await
        .map(drop)
        .map_err(cache_error)
}

/// What is left of a buffered entry's lifetime; `None` once it is spent.
fn left(entry: &CacheEntry, at: Instant) -> Option<Duration> {
    Duration::from_secs(u64::from(entry.ttl_s.get()))
        .checked_sub(at.elapsed())
        .filter(|left| !left.is_zero())
}

/// `left` rounded up to whole seconds, as `get` reports a lifetime.
fn whole_seconds(left: Duration) -> Option<NonZeroU32> {
    u32::try_from(left.as_millis().div_ceil(1000))
        .ok()
        .and_then(NonZeroU32::new)
}

fn encode(e: &CacheEntry) -> Vec<u8> {
    let mut raw = Vec::with_capacity(HEADER_LEN + e.payload.len());
    raw.extend_from_slice(&e.stored_at_ms.to_be_bytes());
    raw.extend_from_slice(&e.payload);
    raw
}

/// The entry in `raw` with `pttl_ms` rounded up to whole seconds; `None` when no lifetime is left.
fn decode(raw: Vec<u8>, pttl_ms: i64) -> Result<Option<CacheEntry>, CacheError> {
    let (stored_at_ms, _) = raw
        .split_first_chunk::<HEADER_LEN>()
        .ok_or(CacheError::Corrupt)?;
    let stored_at_ms = u64::from_be_bytes(*stored_at_ms);
    let left_s = u64::try_from(pttl_ms).unwrap_or(0).div_ceil(1000);
    let Some(ttl_s) = u32::try_from(left_s).ok().and_then(NonZeroU32::new) else {
        return Ok(None);
    };
    Ok(Some(CacheEntry {
        payload: Bytes::from(raw).split_off(HEADER_LEN),
        stored_at_ms,
        ttl_s,
    }))
}

fn cache_error(error: RedisError) -> CacheError {
    match error {
        RedisError::Down | RedisError::Timeout => CacheError::Unavailable,
        other => CacheError::Backend(other.to_string()),
    }
}
