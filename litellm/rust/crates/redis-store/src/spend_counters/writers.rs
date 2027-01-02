//! The workers charging committed twins, as their heartbeats in Redis show them. A twin's charges
//! wait in its writers' memory for a batched DB write, and a spend reset Redis refused waits there
//! to be sent again, so once every worker that was running at a twin's last renewed charge has
//! stopped, neither will ever arrive and the twin stops holding a cold counter up. A worker that
//! cannot tell yet whether one still runs holds its own charges back from the twin until it can,
//! so a twin it drops or a reader repairs never takes them along.

use std::{
    collections::hash_map::RandomState,
    hash::BuildHasher,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use futures_util::future::join_all;
use litellm_python_compat::repr::to_str;
use litellm_redis_client::{Command, Expiry, RedisClient, Ttl, commands};
use tokio::{runtime::Handle, sync::watch};

use super::{RESET_FENCE, RESET_FENCE_TTL};
use crate::{
    Error, Number,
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

/// Adds `ARGV[1]`, the charges a worker held back from twin `KEYS[1]` since `ARGV[2]` ms ago, and
/// renews the twin for `ARGV[4]` ms. 0 instead when a reset fenced the twin (`KEYS[2]`, for
/// `ARGV[3]` ms) since, as those charges count against the spend before the reset, and -1 when the
/// twin is gone, so the worker holds them until the twin is seeded again.
const SETTLE: &str = concat!(
    "local fenced = KEYS[2] and redis.call('PTTL', KEYS[2]) or -2 ",
    "if fenced > 0 and tonumber(ARGV[3]) - fenced <= tonumber(ARGV[2]) then return 0 end ",
    "if redis.call('EXISTS', KEYS[1]) == 0 then return -1 end ",
    "redis.call('INCRBYFLOAT', KEYS[1], ARGV[1]) ",
    "redis.call('PEXPIRE', KEYS[1], ARGV[4]) ",
    "return 1"
);

/// A charge of `ARGV[5]` that also settles what the worker held back, as [`SETTLE`] does, answering
/// the twin's total.
const CHARGE_SETTLING: &str = concat!(
    "local fenced = KEYS[2] and redis.call('PTTL', KEYS[2]) or -2 ",
    "if not (fenced > 0 and tonumber(ARGV[3]) - fenced <= tonumber(ARGV[2])) then ",
    "redis.call('INCRBYFLOAT', KEYS[1], ARGV[1]) end ",
    "local total = redis.call('INCRBYFLOAT', KEYS[1], ARGV[5]) ",
    "redis.call('PEXPIRE', KEYS[1], ARGV[4]) ",
    "return total"
);

/// What twin `KEYS[1]` would hold with the charges held back from it, `ARGV[1]`, added.
const WITH_HELD: &str = concat!(
    "local twin = redis.call('GET', KEYS[1]) ",
    "if not twin then return ARGV[1] end ",
    "return tostring(tonumber(twin) + tonumber(ARGV[1]))"
);

const SETTLED: i64 = 1;
const FENCED: i64 = 0;

/// How long a worker holds a twin's charges back. A reset in that time still shows its fence when
/// they are settled, so none of them counts after it.
const HOLD_FOR: Duration = RESET_FENCE_TTL;

/// A twin's charges a worker held back, from the first of them on.
#[derive(Clone)]
struct Held {
    amount: Number,
    since: Duration,
    ttl: Duration,
}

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
    held: Memory<Held>,
}

impl Writers {
    pub(super) fn new(now: Clock) -> Arc<Self> {
        let started = now();
        let nonce = RandomState::new().hash_one(std::process::id());
        Arc::new(Self {
            id: format!("{}:{}:{nonce:x}", started.as_millis(), std::process::id()),
            started,
            vouched: Memory::new(Some(VOUCHED_TWINS), &now),
            held: Memory::new(Some(VOUCHED_TWINS), &now),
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
        let settling = runtime.clone();
        drop(litellm_call_scope::spawn_detached_on(runtime, async move {
            loop {
                let Some(beating) = writers.upgrade() else {
                    return;
                };
                if let Err(error) = beating.beat(&client).await {
                    tracing::debug!(%error, "spend counter writer heartbeat failed");
                }
                drop(litellm_call_scope::spawn_detached_on(
                    &settling,
                    beating.settle_held(&client, &settling),
                ));
                drop(beating);
                tokio::time::sleep(BEAT_EVERY).await;
            }
        }));
    }

    /// One heartbeat now, in place of the ones [`Self::keep_beating`] would send, and the settles
    /// that follow it.
    pub(super) async fn heartbeat(self: &Arc<Self>, client: &RedisClient) -> Result<(), Error> {
        let beat = self.beat(client).await;
        self.settle_held(client, &Handle::current()).await;
        beat
    }

    async fn beat(&self, client: &RedisClient) -> Result<(), Error> {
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

    /// A charge to `twin`, which this worker vouches for, that settles what it held back too.
    pub(super) fn charge(
        &self,
        client: &RedisClient,
        twin: &str,
        amount: Number,
        expiry: Expiry,
    ) -> Command<f64> {
        let Some(held) = self.take_held(twin) else {
            return commands::incr_by_float(twin, amount.into(), Some(expiry));
        };
        let (Expiry::Refresh(ttl) | Expiry::KeepExisting(ttl)) = expiry;
        let (held_amount, held_for, fenced_for, renew_for) = self.settling(&held, ttl);
        let keys = settling_keys(client, twin);
        commands::eval_source(
            CHARGE_SETTLING,
            &keys.iter().map(String::as_str).collect::<Vec<_>>(),
            (
                held_amount,
                held_for,
                fenced_for,
                renew_for,
                to_str(&amount.to_value()),
            ),
        )
    }

    /// A charge to `twin`, which this worker does not vouch for, held back from the twin until a
    /// judgement it starts on `runtime` finds a writer of the twin running. It answers what the
    /// twin would hold with every charge held back added.
    pub(super) fn hold_back(
        self: &Arc<Self>,
        client: &RedisClient,
        twin: &str,
        amount: Number,
        ttl: Duration,
        runtime: &Handle,
    ) -> Command<f64> {
        let now = (self.now)();
        let held = {
            let _guard = self.held.guard();
            let held = match self.held.get(twin) {
                Ok(Some(held)) => Held {
                    amount: held.amount + amount,
                    ..held
                },
                _ => Held {
                    amount,
                    since: now,
                    ttl,
                },
            };
            self.keep_held(twin, &held, now);
            held.amount
        };
        self.start_judging(client, twin, ttl, runtime);
        commands::eval_source(WITH_HELD, &[twin], to_str(&held.to_value()))
    }

    /// Forgets the charges held back from `twin`, whose spend a reset replaced.
    pub(super) fn drop_held(&self, twin: &str) {
        if let Err(error) = self.held.delete(twin) {
            tracing::debug!(%error, "forgetting a spend counter twin's held charges failed");
        }
    }

    /// Judges `twin`'s writers on `runtime`, at most once a heartbeat for a twin this worker does
    /// not vouch for. Once one of them is found running, the charges held back from the twin go
    /// into it, and once every one has stopped, the twin is dropped, so the next read seeds it
    /// again from its row.
    fn start_judging(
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
            match writers.judge(&client, &twin, ttl).await {
                Judged::Running => writers.settle(&client, &twin).await,
                Judged::Stopped(left) => drop_orphan(&client, &twin, left).await,
                Judged::Gone | Judged::Unknown => {}
            }
        }));
    }

    /// Settles every twin this worker holds charges back from and vouches for, and judges the
    /// writers of the rest again on `runtime`, as a charge would.
    fn settle_held(
        self: &Arc<Self>,
        client: &RedisClient,
        runtime: &Handle,
    ) -> impl Future<Output = ()> + use<> {
        let held = self.held.entries().unwrap_or_default();
        let settles: Vec<_> = held
            .into_iter()
            .filter_map(|(twin, Held { ttl, .. })| {
                if !self.vouches_for(&twin) {
                    self.start_judging(client, &twin, ttl, runtime);
                    return None;
                }
                let writers = Arc::clone(self);
                let client = client.clone();
                Some(async move { writers.settle(&client, &twin).await })
            })
            .collect();
        async move {
            join_all(settles).await;
        }
    }

    async fn settle(&self, client: &RedisClient, twin: &str) {
        let Some(held) = self.take_held(twin) else {
            return;
        };
        let keys = settling_keys(client, twin);
        let settled = client
            .send(commands::eval_source::<i64>(
                SETTLE,
                &keys.iter().map(String::as_str).collect::<Vec<_>>(),
                self.settling(&held, held.ttl),
            ))
            .await;
        match settled {
            Ok(SETTLED | FENCED) => {}
            Ok(_) => self.put_back(twin, held),
            Err(error) => {
                tracing::debug!(%error, "settling a spend counter twin's held charges failed");
                self.put_back(twin, held);
            }
        }
    }

    fn settling(&self, held: &Held, ttl: Duration) -> (String, u64, u64, u64) {
        (
            to_str(&held.amount.to_value()),
            millis((self.now)().saturating_sub(held.since)),
            millis(RESET_FENCE_TTL),
            millis(ttl),
        )
    }

    fn take_held(&self, twin: &str) -> Option<Held> {
        let _guard = self.held.guard();
        let held = self.held.get(twin).ok().flatten()?;
        self.drop_held(twin);
        Some(held)
    }

    /// Holds a settle's charges back again, beside any held back since, when the twin was gone.
    fn put_back(&self, twin: &str, held: Held) {
        let _guard = self.held.guard();
        let held = match self.held.get(twin) {
            Ok(Some(newer)) => Held {
                amount: held.amount + newer.amount,
                since: held.since.min(newer.since),
                ttl: held.ttl,
            },
            _ => held,
        };
        self.keep_held(twin, &held, (self.now)());
    }

    /// Keeps `held` until [`HOLD_FOR`] after the first of its charges.
    fn keep_held(&self, twin: &str, held: &Held, now: Duration) {
        let left = HOLD_FOR.saturating_sub(now.saturating_sub(held.since));
        if left.is_zero() {
            self.drop_held(twin);
            return;
        }
        if let Err(error) = self.held.refresh(twin, held.clone(), left) {
            tracing::debug!(%error, "holding a spend counter twin's charges back failed");
        }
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

/// Drops `twin` unless a charge renewed it since its TTL read `left`.
async fn drop_orphan(client: &RedisClient, twin: &str, left: Duration) {
    let dropped = client
        .send(commands::eval_source::<()>(
            DROP_ORPHAN,
            &[twin],
            left.as_secs().to_string(),
        ))
        .await;
    if let Err(error) = dropped {
        tracing::debug!(%error, "dropping a spend counter twin whose writers all stopped failed");
    }
}

/// The twin, then its reset fence when the fence can share the twin's cluster slot.
fn settling_keys(client: &RedisClient, twin: &str) -> Vec<String> {
    std::iter::once(twin.to_owned())
        .chain(client.sibling_key(twin, RESET_FENCE))
        .collect()
}

fn millis(at: Duration) -> u64 {
    u64::try_from(at.as_millis()).unwrap_or(u64::MAX)
}
