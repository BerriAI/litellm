//! The workers charging committed twins, as their heartbeats in Redis show them. A twin's charges
//! wait in its writers' memory for a batched DB write, and a spend reset Redis refused waits there
//! to be sent again, so once every worker that was running at a twin's last renewed charge has
//! stopped, neither will ever arrive and the twin stops holding a cold counter up.

use std::{
    collections::hash_map::RandomState,
    hash::BuildHasher,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use litellm_redis_client::{RedisClient, Ttl, commands};
use tokio::{runtime::Handle, sync::watch};

use crate::{
    Error,
    memory::{Clock, Memory},
};

const WRITERS: &str = "spend_counter_writers";

const BEAT_EVERY: Duration = Duration::from_secs(1);

/// How long a counter seeded from a twin lives when its reader could not judge the twin's writers
/// within [`READY_WITHIN`], so the next seed judges them again.
pub(super) const UNSURE_FOR: Duration = BEAT_EVERY.saturating_mul(2);

/// How long a worker counts as running after its last heartbeat. A running worker judged stopped
/// costs only what main costs, a cold counter seeded from its row alone.
const LIVE_FOR: Duration = BEAT_EVERY.saturating_mul(5);

/// How long a judgement waits for the heartbeats that make its worker [`Writers::ready`], as after
/// a restart or once Redis takes writes again, before it keeps the twin as unsure.
const READY_WITHIN: Duration = BEAT_EVERY.saturating_mul(3);

const FORGET_AFTER: Duration = Duration::from_secs(600);

/// How many twins a worker remembers vouching for. One it forgot costs a `TTL` read after its next
/// charge.
const VOUCHED_TWINS: usize = 10_000;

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

/// Drops `KEYS[1]` unless a charge renewed it since its TTL read `ARGV[1]`.
const DROP_ORPHAN: &str = concat!(
    "local left = redis.call('TTL', KEYS[1]) ",
    "if left >= 0 and left <= tonumber(ARGV[1]) then redis.call('DEL', KEYS[1]) end"
);

/// What a reader can tell about the workers that were running at a twin's last renewed charge.
pub(super) enum Judged {
    Running,
    /// Every one has stopped, as read when the twin had this long left to live.
    Stopped(Duration),
    /// The twin is gone, dropped or expired since its reader read it.
    Gone,
    Unknown,
}

pub(super) struct Writers {
    id: String,
    started: Duration,
    now: Clock,
    beating: AtomicBool,
    beats_in_a_row: watch::Sender<(u32, Duration)>,
    /// `true` for each twin this worker vouches for, `false` while a judgement it started is due.
    vouched: Memory<bool>,
}

impl Writers {
    pub(super) fn new(now: Clock) -> Arc<Self> {
        let started = now();
        let nonce = RandomState::new().hash_one(std::process::id());
        Arc::new(Self {
            id: format!("{}:{}:{nonce:x}", started.as_millis(), std::process::id()),
            started,
            vouched: Memory::new(Some(VOUCHED_TWINS), &now),
            now,
            beating: AtomicBool::new(false),
            beats_in_a_row: watch::Sender::new((0, Duration::ZERO)),
        })
    }

    /// Starts this worker's heartbeat on `runtime`, once, until the store is dropped.
    pub(super) fn keep_beating(self: &Arc<Self>, client: &RedisClient, runtime: &Handle) {
        if self.beating.swap(true, Ordering::AcqRel) {
            return;
        }
        let writers = Arc::downgrade(self);
        let client = client.clone();
        drop(litellm_call_scope::spawn_detached_on(runtime, async move {
            loop {
                let Some(beating) = writers.upgrade() else {
                    return;
                };
                if let Err(error) = beating.beat(&client).await {
                    tracing::debug!(%error, "spend counter writer heartbeat failed");
                }
                drop(beating);
                tokio::time::sleep(BEAT_EVERY).await;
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
        self.beats_in_a_row.send_modify(|beats| {
            *beats = match sent {
                Ok(_) => (beats.0.saturating_add(1), now),
                Err(_) => (0, beats.1),
            };
        });
        sent.map(drop).map_err(Error::from)
    }

    /// Whether Redis has taken two of this worker's heartbeats in a row, the last one recent. Only
    /// then has every running worker had a beat in since Redis last refused writes, so a worker
    /// missing from the heartbeats has stopped rather than been refused.
    fn ready(&self, (in_a_row, last): (u32, Duration)) -> bool {
        in_a_row >= 2 && (self.now)().saturating_sub(last) <= LIVE_FOR
    }

    async fn became_ready(&self) -> bool {
        let mut beats = self.beats_in_a_row.subscribe();
        tokio::time::timeout(READY_WITHIN, beats.wait_for(|beats| self.ready(*beats)))
            .await
            .is_ok_and(|seen| seen.is_ok())
    }

    /// Whether a worker that was running at `twin`'s last renewed charge still runs.
    pub(super) async fn judge(&self, client: &RedisClient, twin: &str, ttl: Duration) -> Judged {
        if !self.became_ready().await {
            return Judged::Unknown;
        }
        let left = match client.send(commands::ttl(twin)).await {
            Ok(Ttl::Expires(left)) => left,
            Ok(Ttl::Missing) => return Judged::Gone,
            Ok(Ttl::Persistent) | Err(_) => return Judged::Unknown,
        };
        match self
            .all_stopped_since(client, ttl.saturating_sub(left))
            .await
        {
            Ok(false) => {
                self.vouch(twin, ttl);
                Judged::Running
            }
            Ok(true) => Judged::Stopped(left),
            Err(error) => {
                tracing::debug!(%error, "reading the spend counter writers' heartbeats failed");
                Judged::Unknown
            }
        }
    }

    /// Whether this worker seeded `twin` or judged its writers running, within the twin's TTL, so
    /// its charge may renew the twin.
    pub(super) fn vouches_for(&self, twin: &str) -> bool {
        matches!(self.vouched.get(twin), Ok(Some(true)))
    }

    pub(super) fn vouch(&self, twin: &str, ttl: Duration) {
        if let Err(error) = self.vouched.refresh(twin, true, ttl) {
            tracing::debug!(%error, "remembering a vouched spend counter twin failed");
        }
    }

    /// Judges `twin`'s writers on `runtime`, at most once a heartbeat for a twin this worker does
    /// not vouch for, and drops the twin once every one of them has stopped, so the next read
    /// seeds it again from its row.
    pub(super) fn start_judging(
        self: &Arc<Self>,
        client: &RedisClient,
        twin: &str,
        ttl: Duration,
        runtime: &Handle,
    ) {
        let claimed = matches!(self.vouched.get(twin), Ok(None))
            && self.vouched.set(twin, false, Some(BEAT_EVERY)).is_ok();
        if !claimed {
            return;
        }
        let writers = Arc::clone(self);
        let client = client.clone();
        let twin = twin.to_owned();
        drop(litellm_call_scope::spawn_detached_on(runtime, async move {
            let Judged::Stopped(left) = writers.judge(&client, &twin, ttl).await else {
                return;
            };
            let dropped = client
                .send(commands::eval_source::<()>(
                    DROP_ORPHAN,
                    &[&twin],
                    left.as_secs().to_string(),
                ))
                .await;
            if let Err(error) = dropped {
                tracing::debug!(%error, "dropping a spend counter twin whose writers all stopped failed");
            }
        }));
    }

    /// Whether every worker that was running `since_charge` ago has stopped, read only once
    /// [`Self::ready`].
    async fn all_stopped_since(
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
