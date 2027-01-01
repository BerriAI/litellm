//! The workers charging committed twins, as their heartbeats in Redis show them. A twin's charges
//! wait in its writers' memory for a batched DB write, and a spend reset Redis refused waits there
//! to be sent again, so once every worker that was running at a twin's last charge has stopped,
//! neither will ever arrive and the twin stops holding a cold counter up.

use std::{
    collections::hash_map::RandomState,
    hash::BuildHasher,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use litellm_redis_client::{RedisClient, commands};

use crate::{Error, memory::Clock};

const WRITERS: &str = "spend_counter_writers";

const BEAT_EVERY: Duration = Duration::from_secs(1);

/// How long a counter seeded from a twin lives while its reader cannot yet judge the twin's
/// writers: the two heartbeats that make the reader [`Writers::ready`].
pub(super) const UNSURE_FOR: Duration = BEAT_EVERY.saturating_mul(2);

/// How long a worker counts as running after its last heartbeat. A running worker judged stopped
/// costs only what main costs, a cold counter seeded from its row alone.
const LIVE_FOR: Duration = BEAT_EVERY.saturating_mul(5);

const FORGET_AFTER: Duration = Duration::from_secs(600);

/// Clock skew between hosts, plus the second a twin's TTL is read to.
const SLACK: Duration = Duration::from_secs(2);

const BEAT: &str = concat!(
    "redis.call('ZADD', KEYS[1], ARGV[2], ARGV[1]) ",
    "redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[3]) ",
    "redis.call('PEXPIRE', KEYS[1], ARGV[4]) ",
    "return 1"
);

/// 1 when a worker that beat since `ARGV[1]` started by `ARGV[2]`, each member being
/// `<started ms>:<pid>:<nonce>`.
const ANY_RUNNING_SINCE: &str = concat!(
    "for _, writer in ipairs(redis.call('ZRANGEBYSCORE', KEYS[1], ARGV[1], '+inf')) do ",
    "local started = tonumber(string.match(writer, '^(%d+):')) ",
    "if started and started <= tonumber(ARGV[2]) then return 1 end ",
    "end ",
    "return 0"
);

pub(super) struct Writers {
    id: String,
    started: Duration,
    now: Clock,
    beating: AtomicBool,
    beats_in_a_row: Mutex<(u32, Duration)>,
}

impl Writers {
    pub(super) fn new(now: Clock) -> Arc<Self> {
        let started = now();
        let nonce = RandomState::new().hash_one(std::process::id());
        Arc::new(Self {
            id: format!("{}:{}:{nonce:x}", started.as_millis(), std::process::id()),
            started,
            now,
            beating: AtomicBool::new(false),
            beats_in_a_row: Mutex::new((0, Duration::ZERO)),
        })
    }

    /// Starts this worker's heartbeat, once, until the store is dropped.
    pub(super) fn keep_beating(self: &Arc<Self>, client: &RedisClient) {
        if self.beating.swap(true, Ordering::AcqRel) {
            return;
        }
        let writers = Arc::downgrade(self);
        let client = client.clone();
        drop(litellm_call_scope::spawn_detached(async move {
            loop {
                tokio::time::sleep(BEAT_EVERY).await;
                let Some(writers) = writers.upgrade() else {
                    return;
                };
                if let Err(error) = writers.beat(&client).await {
                    tracing::debug!(%error, "spend counter writer heartbeat failed");
                }
            }
        }));
    }

    /// One heartbeat now, in place of the ones [`Self::keep_beating`] would send.
    pub(super) async fn beat(&self, client: &RedisClient) -> Result<(), Error> {
        self.beating.store(true, Ordering::Release);
        let now = (self.now)();
        let sent = client
            .send(commands::eval_source::<i64>(
                BEAT,
                &[WRITERS],
                (
                    &self.id,
                    millis(now),
                    millis(now.saturating_sub(FORGET_AFTER)),
                    millis(FORGET_AFTER),
                ),
            ))
            .await;
        let mut beats = self
            .beats_in_a_row
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *beats = match sent {
            Ok(_) => (beats.0.saturating_add(1), now),
            Err(_) => (0, beats.1),
        };
        drop(beats);
        sent.map(drop).map_err(Error::from)
    }

    /// Whether Redis has taken two of this worker's heartbeats in a row, the last one recent. Only
    /// then has every running worker had a beat in since Redis last refused writes, so a worker
    /// missing from the heartbeats has stopped rather than been refused.
    pub(super) fn ready(&self) -> bool {
        let (in_a_row, last) = *self
            .beats_in_a_row
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        in_a_row >= 2 && (self.now)().saturating_sub(last) <= LIVE_FOR
    }

    /// Whether every worker that was running `since_charge` ago has stopped, read only once
    /// [`Self::ready`].
    pub(super) async fn all_stopped_since(
        &self,
        client: &RedisClient,
        since_charge: Duration,
    ) -> Result<bool, Error> {
        let now = (self.now)();
        let charged = now.saturating_sub(since_charge) + SLACK;
        if self.started <= charged {
            return Ok(false);
        }
        let running: i64 = client
            .send(commands::eval_source(
                ANY_RUNNING_SINCE,
                &[WRITERS],
                (millis(now.saturating_sub(LIVE_FOR)), millis(charged)),
            ))
            .await?;
        Ok(running == 0)
    }
}

fn millis(at: Duration) -> u64 {
    u64::try_from(at.as_millis()).unwrap_or(u64::MAX)
}
