//! Releases of parallel-request slots that Redis did not accept, kept until Redis takes them.
//!
//! A release that fails frees its slot in this process's memory only, so Redis keeps counting the
//! slot until it is `SLOT_TTL_SECONDS` old and the key is served below its limit for that long.
//! The engine hands every failed release to [`ReleaseRetries`], and one detached task sends them
//! again, oldest first, until Redis accepts them or they reach that age. Sending a release twice
//! is safe, since the script removes one slot id and removing an absent id changes nothing.
//!
//! A round ends at the first release Redis cannot be reached for, so an outage costs one call a
//! round, and goes on past a release Redis rejects. It writes nothing to memory, since the failed
//! release already freed the slot there and the reply can be older than a newer acquire's.
//!
//! The task owns a marker the list sees weakly, so however a task ends, the next failed release
//! starts another.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
    time::Duration,
};

use litellm_redis_store::{Send as RedisSend, rate_limits::RateLimits};
use tokio::runtime::Handle;
use tracing::instrument::WithSubscriber;

use crate::{
    engine::{Now, SLOT_TTL_SECONDS, SlotAcquisition},
    failure::Failure,
};

pub(crate) const MAX_WAITING_RELEASES: usize = 1000;

pub(crate) const RELEASE_RETRY_INTERVAL: Duration = Duration::from_secs(5);

struct Waiting {
    acquisition: SlotAcquisition,
    failed_at: f64,
}

struct RetryTask;

#[derive(Default)]
struct Queue {
    waiting: VecDeque<Waiting>,
    not_kept: u64,
    task: Weak<RetryTask>,
}

impl Queue {
    fn keep(&mut self, acquisition: &SlotAcquisition, failed_at: f64) {
        if self
            .waiting
            .iter()
            .any(|waiting| waiting.acquisition.slot_id == acquisition.slot_id)
        {
            return;
        }
        if self.waiting.len() >= MAX_WAITING_RELEASES {
            self.not_kept += 1;
            return;
        }
        self.waiting.push_back(Waiting {
            acquisition: acquisition.clone(),
            failed_at,
        });
    }

    fn task_to_start(&mut self) -> Option<Arc<RetryTask>> {
        if self.task.strong_count() > 0 {
            return None;
        }
        let task = Arc::new(RetryTask);
        self.task = Arc::downgrade(&task);
        Some(task)
    }
}

#[derive(Default)]
struct Round {
    accepted: u64,
    expired: u64,
}

/// The failed releases of one engine, at most [`MAX_WAITING_RELEASES`] and one per slot, each with
/// the time it first failed. A release that fails while the list is full, or outside a Tokio
/// runtime, is counted and dropped, and Redis counts its slot until the slot expires.
pub(crate) struct ReleaseRetries {
    store: Arc<RateLimits>,
    now: Now,
    interval: Duration,
    queue: Mutex<Queue>,
}

impl ReleaseRetries {
    pub(crate) fn new(store: Arc<RateLimits>, now: Now, interval: Duration) -> Arc<Self> {
        Arc::new(Self {
            store,
            now,
            interval,
            queue: Mutex::default(),
        })
    }

    pub(crate) fn keep(self: &Arc<Self>, acquisition: &SlotAcquisition) {
        let Ok(runtime) = Handle::try_current() else {
            self.queue().not_kept += 1;
            return;
        };
        let failed_at = (self.now)();
        let task = {
            let mut queue = self.queue();
            queue.keep(acquisition, failed_at);
            queue.task_to_start()
        };
        if let Some(task) = task {
            drop(litellm_call_scope::spawn_detached_on(
                &runtime,
                retry(Arc::downgrade(self), task, self.interval).with_current_subscriber(),
            ));
        }
    }

    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn waiting_at(&self, index: usize) -> Option<(SlotAcquisition, f64)> {
        self.queue()
            .waiting
            .get(index)
            .map(|waiting| (waiting.acquisition.clone(), waiting.failed_at))
    }

    async fn release(&self, acquisition: &SlotAcquisition) -> Result<(), Failure> {
        let Some(release) =
            self.store
                .parallel_release(RedisSend::Now, &acquisition.gauges, &acquisition.slot_id)
        else {
            return Err(Failure::no_redis());
        };
        release.await.map(drop).map_err(Failure::from)
    }

    async fn round(&self) -> Round {
        let now = (self.now)();
        let mut round = Round::default();
        let mut index = 0;
        while let Some((acquisition, failed_at)) = self.waiting_at(index) {
            if now - failed_at >= SLOT_TTL_SECONDS as f64 {
                self.queue().waiting.remove(index);
                round.expired += 1;
                continue;
            }
            match self.release(&acquisition).await {
                Ok(()) => {
                    self.queue().waiting.remove(index);
                    round.accepted += 1;
                }
                Err(failure) if failure.redis_unreachable() => break,
                Err(_) => index += 1,
            }
        }
        round
    }

    async fn retry_once(&self) -> bool {
        let Round { accepted, expired } = self.round().await;
        let (waiting, not_kept) = {
            let mut queue = self.queue();
            if queue.waiting.is_empty() {
                queue.task = Weak::new();
            }
            (queue.waiting.len(), std::mem::take(&mut queue.not_kept))
        };
        if expired > 0 || not_kept > 0 {
            tracing::warn!(
                accepted,
                waiting,
                expired,
                not_kept,
                "parallel_release_script sent again"
            );
        } else if accepted > 0 {
            tracing::info!(
                accepted,
                waiting,
                expired,
                not_kept,
                "parallel_release_script sent again"
            );
        }
        waiting > 0
    }
}

async fn retry(retries: Weak<ReleaseRetries>, _task: Arc<RetryTask>, interval: Duration) {
    loop {
        tokio::time::sleep(interval).await;
        let Some(retries) = retries.upgrade() else {
            return;
        };
        if !retries.retry_once().await {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        net::TcpListener,
        sync::atomic::{AtomicBool, AtomicU64, Ordering},
    };

    use litellm_circuit_breaker::{Breaker, Config, State, Transition};
    use litellm_redis_client::{
        CallEvent, Credentials, FailureKind, Namespace, Operation, Outcome, RedisClient,
        RedisConfig, RedisEvents, Standalone, Target, Timeouts,
    };
    use litellm_redis_store::{
        Number, Remote,
        rate_limits::{AcquireReply, Entry, Gauge, Local, Scope},
    };
    use litellm_redis_testing::{RedisServer, eventually};
    use litellm_tracing::{Level, Logger, Metadata, Record, Sink};
    use rstest::{fixture, rstest};
    use serde_json::{Map, Value, json};
    use tokio::runtime::Runtime;

    use super::*;

    const T0: f64 = 1_700_000_000.0;
    const SLOT_TTL: f64 = SLOT_TTL_SECONDS as f64;
    const TARGET: &str = "litellm_callbacks_parallel_request_limiter::release_retry";
    const A_SHORT_INTERVAL: Duration = Duration::from_millis(10);
    const NO_ANSWER_AFTER: Duration = Duration::from_millis(200);
    const AN_ANSWER_UNDER_ANY_LOAD: Duration = Duration::from_secs(30);

    #[derive(Default)]
    struct Clock {
        seconds: AtomicU64,
        fails_the_next_read: AtomicBool,
    }

    impl Clock {
        fn at(seconds: f64) -> Arc<Self> {
            let clock = Self::default();
            clock.set(seconds);
            Arc::new(clock)
        }

        fn now(&self) -> f64 {
            assert!(
                !self.fails_the_next_read.swap(false, Ordering::SeqCst),
                "the clock fails this read"
            );
            f64::from_bits(self.seconds.load(Ordering::SeqCst))
        }

        fn set(&self, seconds: f64) {
            self.seconds.store(seconds.to_bits(), Ordering::SeqCst);
        }

        fn fail_the_next_read(&self) {
            self.fails_the_next_read.store(true, Ordering::SeqCst);
        }

        fn failed_a_read(&self) -> bool {
            !self.fails_the_next_read.load(Ordering::SeqCst)
        }
    }

    type Line = (Level, String, Map<String, Value>);

    fn line(level: Level, accepted: u64, waiting: u64, expired: u64, not_kept: u64) -> Line {
        let Value::Object(counts) = json!({
            "accepted": accepted,
            "waiting": waiting,
            "expired": expired,
            "not_kept": not_kept,
        }) else {
            unreachable!("an object literal");
        };
        (
            level,
            "parallel_release_script sent again".to_owned(),
            counts,
        )
    }

    #[derive(Clone, Default)]
    struct Lines(Arc<Mutex<Vec<Line>>>);

    impl Lines {
        fn take(&self) -> Vec<Line> {
            std::mem::take(&mut *self.0.lock().unwrap())
        }

        async fn next(&self) -> Line {
            eventually(async || self.take().pop()).await
        }
    }

    impl Sink for Lines {
        fn is_enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }

        fn emit(&self, record: &Record) {
            if record.metadata.target() == TARGET {
                self.0.lock().unwrap().push((
                    *record.metadata.level(),
                    record.message.clone(),
                    record.fields.clone(),
                ));
            }
        }
    }

    #[derive(Default)]
    struct Calls(Mutex<Vec<(Operation, Outcome)>>);

    impl Calls {
        fn take(&self) -> Vec<(Operation, Outcome)> {
            std::mem::take(&mut *self.0.lock().unwrap())
        }
    }

    impl RedisEvents for Calls {
        fn call(&self, event: &CallEvent) {
            self.0
                .lock()
                .unwrap()
                .push((event.operation, event.outcome));
        }

        fn breaker(&self, _: &Transition<State>) {}
    }

    fn slot_of(key: &str, number: usize) -> SlotAcquisition {
        SlotAcquisition {
            slot_id: format!("slot-{number}"),
            gauges: vec![Scope {
                descriptor: "api_key".to_owned(),
                value: key.to_owned(),
            }],
        }
    }

    fn slot(number: usize) -> SlotAcquisition {
        slot_of("k", number)
    }

    fn gauge_key(key: &str) -> String {
        format!("{{api_key:{key}}}:max_parallel_requests")
    }

    fn retries(
        store: &Arc<RateLimits>,
        clock: &Arc<Clock>,
        interval: Duration,
    ) -> Arc<ReleaseRetries> {
        let clock = Arc::clone(clock);
        ReleaseRetries::new(Arc::clone(store), Arc::new(move || clock.now()), interval)
    }

    fn keep_failed(retries: &ReleaseRetries, count: usize) {
        for number in 0..count {
            retries.queue().keep(&slot(number), T0);
        }
    }

    fn no_redis() -> Arc<RateLimits> {
        Arc::new(RateLimits::new(None, None))
    }

    fn runtime() -> Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
    }

    struct Connected {
        store: Arc<RateLimits>,
        calls: Arc<Calls>,
    }

    fn connect(port: u16, response: Duration, breaker: Option<Breaker>) -> Connected {
        let calls = Arc::new(Calls::default());
        let client = RedisClient::new(RedisConfig {
            target: Target::Standalone(Standalone {
                host: "127.0.0.1".to_owned(),
                port,
                tls: None,
                db: 0,
            }),
            credentials: Credentials::NONE,
            namespace: Namespace::default(),
            timeouts: Timeouts::new(response, None),
            breaker,
            events: Some(calls.clone()),
            health_check: None,
            keepalive: true,
        })
        .unwrap();
        let store = Arc::new(RateLimits::new(
            Some(Remote {
                client,
                default_ttl: Duration::from_secs(60),
            }),
            None,
        ));
        Connected { store, calls }
    }

    struct Redis {
        server: RedisServer,
        store: Arc<RateLimits>,
        calls: Arc<Calls>,
    }

    impl Redis {
        async fn hold_and_fail(&self, retries: &ReleaseRetries, count: usize) {
            for number in 0..count {
                let slot = slot(number);
                let gauges: Vec<Gauge> = slot
                    .gauges
                    .iter()
                    .map(|scope| Gauge {
                        scope: scope.clone(),
                        limit: i64::from(u32::MAX),
                    })
                    .collect();
                let reply = self
                    .store
                    .parallel_acquire(
                        RedisSend::Now,
                        &gauges,
                        Duration::from_secs(SLOT_TTL_SECONDS as u64),
                        &slot.slot_id,
                    )
                    .unwrap()
                    .await
                    .unwrap();
                assert!(matches!(reply, AcquireReply::Acquired(_)), "{reply:?}");
                retries.queue().keep(&slot, T0);
            }
        }

        async fn slots(&self) -> Vec<String> {
            self.server
                .cli(&["ZRANGE", &gauge_key("k"), "0", "-1"])
                .await
                .unwrap()
                .lines()
                .filter(|member| !member.is_empty())
                .map(str::to_owned)
                .collect()
        }

        async fn reject_releases_of(&self, key: &str) {
            let gauge = gauge_key(key);
            self.server.cli(&["SET", &gauge, "text"]).await.unwrap();
            assert_eq!(
                self.server.cli(&["TYPE", &gauge]).await.unwrap().trim(),
                "string"
            );
        }
    }

    #[fixture]
    async fn redis() -> Redis {
        let server = RedisServer::start().await.unwrap();
        let Connected { store, calls } = connect(server.port(), AN_ANSWER_UNDER_ANY_LOAD, None);
        Redis {
            server,
            store,
            calls,
        }
    }

    #[derive(Clone, Copy)]
    enum Outage {
        NoAnswer,
        NoListener,
        OpenBreaker,
    }

    struct Unreachable {
        store: Arc<RateLimits>,
        calls: Arc<Calls>,
        _listener: Option<TcpListener>,
    }

    async fn unreachable(outage: Outage) -> Unreachable {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        match outage {
            Outage::NoAnswer => {
                let Connected { store, calls } = connect(port, NO_ANSWER_AFTER, None);
                Unreachable {
                    store,
                    calls,
                    _listener: Some(listener),
                }
            }
            Outage::NoListener => {
                drop(listener);
                let Connected { store, calls } = connect(port, AN_ANSWER_UNDER_ANY_LOAD, None);
                Unreachable {
                    store,
                    calls,
                    _listener: None,
                }
            }
            Outage::OpenBreaker => {
                drop(listener);
                let breaker = Breaker::new(
                    Config {
                        failure_threshold: 1,
                        ..Config::default()
                    },
                    Box::new(|_| {}),
                );
                let Connected { store, calls } =
                    connect(port, AN_ANSWER_UNDER_ANY_LOAD, Some(breaker));
                store
                    .parallel_release(RedisSend::Now, &slot(0).gauges, "opens the breaker")
                    .unwrap()
                    .await
                    .unwrap_err();
                assert_eq!(
                    calls.take(),
                    vec![(Operation::Script, Outcome::Failed(FailureKind::Transport))]
                );
                Unreachable {
                    store,
                    calls,
                    _listener: None,
                }
            }
        }
    }

    #[rstest]
    #[case::when_redis_does_not_answer(Outage::NoAnswer, FailureKind::Timeout)]
    #[case::when_the_connection_fails(Outage::NoListener, FailureKind::Transport)]
    #[case::when_the_breaker_is_open(Outage::OpenBreaker, FailureKind::BreakerOpen)]
    #[tokio::test]
    async fn a_round_ends_at_the_first_release_redis_cannot_be_reached_for(
        #[case] outage: Outage,
        #[case] failure: FailureKind,
    ) {
        let redis = unreachable(outage).await;
        let retries = retries(&redis.store, &Clock::at(T0), RELEASE_RETRY_INTERVAL);
        keep_failed(&retries, 3);
        let lines = Lines::default();

        let waiting = Logger::new(lines.clone())
            .instrument(retries.retry_once())
            .await;

        assert!(waiting);
        assert_eq!(
            redis.calls.take(),
            vec![(Operation::Script, Outcome::Failed(failure))]
        );
        assert_eq!(retries.queue().waiting.len(), 3);
        assert_eq!(lines.take(), vec![]);
    }

    #[rstest]
    #[tokio::test]
    async fn a_round_sends_the_oldest_release_first_and_goes_on_past_one_redis_rejects(
        #[future(awt)] redis: Redis,
    ) {
        let retries = retries(&redis.store, &Clock::at(T0), RELEASE_RETRY_INTERVAL);
        redis.reject_releases_of("rejected").await;
        retries.queue().keep(&slot_of("rejected", 9), T0);
        redis.hold_and_fail(&retries, 2).await;
        redis.calls.take();
        let lines = Lines::default();

        let waiting = Logger::new(lines.clone())
            .instrument(retries.retry_once())
            .await;

        assert!(waiting);
        assert_eq!(
            redis.calls.take(),
            vec![
                (Operation::Script, Outcome::Failed(FailureKind::Server)),
                (Operation::Script, Outcome::Succeeded),
                (Operation::Script, Outcome::Succeeded),
            ]
        );
        assert_eq!(redis.slots().await, Vec::<String>::new());
        assert_eq!(lines.take(), vec![line(Level::INFO, 2, 1, 0, 0)]);
    }

    #[rstest]
    #[tokio::test]
    async fn a_round_writes_nothing_into_the_memory_of_the_worker(#[future(awt)] redis: Redis) {
        let retries = retries(&redis.store, &Clock::at(T0), RELEASE_RETRY_INTERVAL);
        redis.hold_and_fail(&retries, 1).await;
        let gauge = Entry::Gauge(slot(0).gauges.remove(0));
        let in_memory = Local::Number(Number::Int(7));
        redis
            .store
            .set_local(&gauge, in_memory.clone(), None)
            .unwrap();

        retries.retry_once().await;

        assert_eq!(redis.slots().await, Vec::<String>::new());
        assert_eq!(redis.store.get_local(&gauge).unwrap(), Some(in_memory));
    }

    #[rstest]
    #[case::one_second_younger_is_sent(SLOT_TTL - 1.0, 0, line(Level::INFO, 1, 0, 0, 0))]
    #[case::as_old_is_dropped(SLOT_TTL, 1, line(Level::WARN, 0, 0, 1, 0))]
    #[tokio::test]
    async fn a_release_waits_until_it_is_as_old_as_a_slot_lives(
        #[future(awt)] redis: Redis,
        #[case] age: f64,
        #[case] slots_left: usize,
        #[case] logged: Line,
    ) {
        let clock = Clock::at(T0);
        let retries = retries(&redis.store, &clock, RELEASE_RETRY_INTERVAL);
        redis.hold_and_fail(&retries, 1).await;
        clock.set(T0 + age);
        let lines = Lines::default();

        Logger::new(lines.clone())
            .instrument(retries.retry_once())
            .await;

        assert_eq!(redis.slots().await.len(), slots_left);
        assert_eq!(lines.take(), vec![logged]);
    }

    #[rstest]
    #[tokio::test]
    async fn a_slot_whose_release_fails_twice_waits_once_from_its_first_failure(
        #[future(awt)] redis: Redis,
    ) {
        let clock = Clock::at(T0);
        let retries = retries(&redis.store, &clock, RELEASE_RETRY_INTERVAL);
        redis.hold_and_fail(&retries, 1).await;
        retries.queue().keep(&slot(0), T0 + SLOT_TTL - 1.0);
        clock.set(T0 + SLOT_TTL);
        let lines = Lines::default();

        Logger::new(lines.clone())
            .instrument(retries.retry_once())
            .await;

        assert_eq!(redis.slots().await.len(), 1);
        assert_eq!(lines.take(), vec![line(Level::WARN, 0, 0, 1, 0)]);
    }

    #[tokio::test]
    async fn a_full_list_drops_the_next_release_and_counts_it() {
        let retries = retries(&no_redis(), &Clock::at(T0), RELEASE_RETRY_INTERVAL);
        keep_failed(&retries, MAX_WAITING_RELEASES + 1);
        let lines = Lines::default();

        Logger::new(lines.clone())
            .instrument(retries.retry_once())
            .await;

        assert_eq!(
            lines.take(),
            vec![line(Level::WARN, 0, MAX_WAITING_RELEASES as u64, 0, 1)]
        );
    }

    #[test]
    fn a_release_that_fails_outside_a_runtime_is_counted_as_not_kept() {
        let retries = retries(&no_redis(), &Clock::at(T0), RELEASE_RETRY_INTERVAL);
        let lines = Lines::default();

        retries.keep(&slot(0));

        runtime().block_on(Logger::new(lines.clone()).instrument(retries.retry_once()));
        assert_eq!(lines.take(), vec![line(Level::WARN, 0, 0, 0, 1)]);
    }

    #[tokio::test]
    async fn a_release_that_fails_while_a_task_lives_starts_no_second_task() {
        let retries = retries(&no_redis(), &Clock::at(T0), RELEASE_RETRY_INTERVAL);
        let tasks = Handle::current().metrics();
        retries.keep(&slot(0));
        assert_eq!(tasks.num_alive_tasks(), 1);

        retries.keep(&slot(1));

        assert_eq!(tasks.num_alive_tasks(), 1);
    }

    #[tokio::test]
    async fn a_release_starts_a_task_again_after_a_round_panicked() {
        let clock = Clock::at(T0);
        let retries = retries(&no_redis(), &clock, A_SHORT_INTERVAL);
        let lines = Lines::default();

        let logged = Logger::new(lines.clone())
            .instrument(async {
                retries.keep(&slot(0));
                clock.fail_the_next_read();
                eventually(async || clock.failed_a_read().then_some(())).await;
                clock.set(T0 + SLOT_TTL);
                retries.keep(&slot(1));
                lines.next().await
            })
            .await;

        assert_eq!(logged, line(Level::WARN, 0, 1, 1, 0));
    }

    #[test]
    fn a_release_starts_a_task_again_after_the_runtime_of_the_last_task_ended() {
        let clock = Clock::at(T0);
        let retries = retries(&no_redis(), &clock, A_SHORT_INTERVAL);
        let lines = Lines::default();
        let logger = Logger::new(lines.clone());
        let ended = runtime();
        ended.block_on(logger.instrument(async { retries.keep(&slot(0)) }));
        drop(ended);
        clock.set(T0 + SLOT_TTL);

        let logged = runtime().block_on(logger.instrument(async {
            retries.keep(&slot(1));
            lines.next().await
        }));

        assert_eq!(logged, line(Level::WARN, 0, 1, 1, 0));
    }

    #[tokio::test]
    async fn a_release_that_fails_while_the_last_task_ends_starts_a_task() {
        let clock = Clock::at(T0);
        let retries = retries(&no_redis(), &clock, A_SHORT_INTERVAL);
        let lines = Lines::default();

        let logged = Logger::new(lines.clone())
            .instrument(async {
                let ending = retries.queue().task_to_start();
                retries.queue().keep(&slot(0), T0 - SLOT_TTL);
                assert!(!retries.retry_once().await);
                assert_eq!(lines.take(), vec![line(Level::WARN, 0, 0, 1, 0)]);
                retries.keep(&slot(1));
                clock.set(T0 + SLOT_TTL);
                let logged = lines.next().await;
                drop(ending);
                logged
            })
            .await;

        assert_eq!(logged, line(Level::WARN, 0, 0, 1, 0));
    }
}
