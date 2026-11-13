//! `HealthView` (plan Task 15): the one-second state cache and the per-second batched report,
//! over the real Redis store. Only the clock is replaced.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_app::router::health::{Failure, HealthView, Outcome};
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::health::HealthState;
use litellm_infra_redis::{KeySpace, RedisClient, RedisConfig, RedisHealthStore, RedisMode};
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::clock::Clock;
use litellm_ports::health::{
    CooldownOpened, HealthError, HealthKey, HealthReport, HealthStore, MinuteUsage,
};
use litellm_ports::telemetry::ServiceMetrics;
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::spans::SpanCapture;
use litellm_util::secret::SecretValue;
use redis::aio::MultiplexedConnection;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::app::router::fixture::World;
use crate::infra_redis::limiter::connect;

struct TestClock(Mutex<Timestamp>);

impl TestClock {
    fn new() -> Arc<TestClock> {
        Arc::new(TestClock(Mutex::new(
            Timestamp::from_second(1_800_000_000).unwrap(),
        )))
    }

    fn advance(&self, by: Duration) {
        let mut now = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *now = now
            .checked_add(SignedDuration::try_from(by).unwrap())
            .unwrap();
    }
}

impl Clock for TestClock {
    fn now(&self) -> Timestamp {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The real store, counting the calls that reach it.
struct CountingStore {
    inner: RedisHealthStore,
    snapshots: AtomicUsize,
    reports: AtomicUsize,
    fail_snapshots: AtomicBool,
}

impl CountingStore {
    async fn new(t: &TestRedis) -> Arc<CountingStore> {
        CountingStore::over(connect(t).await, t)
    }

    fn over(client: RedisClient, t: &TestRedis) -> Arc<CountingStore> {
        Arc::new(CountingStore {
            inner: RedisHealthStore::new(client, KeySpace::new(t.prefix())),
            snapshots: AtomicUsize::new(0),
            reports: AtomicUsize::new(0),
            fail_snapshots: AtomicBool::new(false),
        })
    }

    fn snapshots(&self) -> usize {
        self.snapshots.load(Ordering::SeqCst)
    }

    fn reports(&self) -> usize {
        self.reports.load(Ordering::SeqCst)
    }
}

impl HealthStore for CountingStore {
    fn snapshot<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<HealthState>, HealthError>> {
        self.snapshots.fetch_add(1, Ordering::SeqCst);
        if self.fail_snapshots.load(Ordering::SeqCst) {
            return Box::pin(async { Err(HealthError::Unavailable) });
        }
        self.inner.snapshot(keys)
    }

    fn report<'a>(
        &'a self,
        batch: &'a [HealthReport],
    ) -> BoxFuture<'a, Result<Vec<CooldownOpened>, HealthError>> {
        self.reports.fetch_add(1, Ordering::SeqCst);
        self.inner.report(batch)
    }

    fn usage<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<MinuteUsage>, HealthError>> {
        self.inner.usage(keys)
    }

    fn try_probe<'a>(
        &'a self,
        k: &'a HealthKey,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<bool, HealthError>> {
        self.inner.try_probe(k, ttl)
    }

    fn affinity_get<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
    ) -> BoxFuture<'a, Result<Option<DeploymentId>, HealthError>> {
        self.inner.affinity_get(key, group)
    }

    fn affinity_set<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
        deployment: DeploymentId,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), HealthError>> {
        self.inner.affinity_set(key, group, deployment, ttl)
    }
}

fn key() -> HealthKey {
    HealthKey {
        deployment: DeploymentId::new(Ulid::new()),
        captured: None,
        org: None,
    }
}

fn failure(status: u16, class: UpstreamErrorClass, cooldown_ms: u64) -> Failure {
    Failure {
        status,
        class,
        single: false,
        lone: false,
        allowed_fails: None,
        cooldown_ms: cooldown_ms.try_into().unwrap(),
    }
}

async fn hget(conn: &mut MultiplexedConnection, key: String, field: &str) -> Option<u64> {
    redis::cmd("HGET")
        .arg(key)
        .arg(field)
        .query_async(conn)
        .await
        .unwrap()
}

fn stats_key(t: &TestRedis, k: &HealthKey) -> String {
    format!("{}hs:{{deployment:{}}}:stats", t.prefix(), k.deployment)
}

#[tokio::test]
async fn local_cache_refreshes_each_second() {
    let t = TestRedis::new("view_cache").unwrap();
    let store = CountingStore::new(&t).await;
    let clock = TestClock::new();
    let view = HealthView::new(store.clone(), clock.clone());
    let mut conn = t.connection().await.unwrap();
    let k = key();

    assert_eq!(view.state(&k).await, HealthState::Healthy);
    assert_eq!(store.snapshots(), 1);

    redis::cmd("HSET")
        .arg(format!(
            "{}hs:{{deployment:{}}}:state",
            t.prefix(),
            k.deployment
        ))
        .arg("s")
        .arg(1)
        .arg("until")
        .arg(4_000_000_000_000_000_u64)
        .arg("cd")
        .arg(5_000)
        .query_async::<()>(&mut conn)
        .await
        .unwrap();

    clock.advance(Duration::from_millis(999));
    assert_eq!(view.state(&k).await, HealthState::Healthy);
    assert_eq!(store.snapshots(), 1);

    clock.advance(Duration::from_millis(1));
    assert!(matches!(
        view.state(&k).await,
        HealthState::CoolingDown { .. }
    ));
    assert_eq!(store.snapshots(), 2);

    assert!(matches!(
        view.state(&k).await,
        HealthState::CoolingDown { .. }
    ));
    assert_eq!(store.snapshots(), 2);
}

#[tokio::test]
async fn counts_batched_per_second() {
    let t = TestRedis::new("view_batch").unwrap();
    let store = CountingStore::new(&t).await;
    let view = HealthView::new(store.clone(), TestClock::new());
    let mut conn = t.connection().await.unwrap();
    let spans = SpanCapture::install();
    let k = key();

    for _ in 0..100 {
        view.record(&k, Outcome::Success { probe: false });
    }
    assert_eq!(store.reports(), 0);
    view.flush().await;
    view.flush().await;

    assert_eq!(store.reports(), 1);
    let closed = spans.closed("health.report");
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].get("items").map(String::as_str), Some("1"));
    assert_eq!(hget(&mut conn, stats_key(&t, &k), "req").await, Some(100));
    assert_eq!(hget(&mut conn, stats_key(&t, &k), "fail").await, Some(0));
}

#[tokio::test]
async fn request_attributable_failures_are_counted_but_never_trip() {
    let t = TestRedis::new("view_attributable").unwrap();
    let store = CountingStore::new(&t).await;
    let clock = TestClock::new();
    let view = HealthView::new(store.clone(), clock.clone());
    let mut conn = t.connection().await.unwrap();
    let k = key();

    for _ in 0..10 {
        view.record(
            &k,
            Outcome::Failure {
                failure: failure(400, UpstreamErrorClass::BadRequest, 5_000),
                probe: false,
            },
        );
    }
    view.flush().await;
    clock.advance(Duration::from_secs(1));

    assert_eq!(view.state(&k).await, HealthState::Healthy);
    assert_eq!(hget(&mut conn, stats_key(&t, &k), "req").await, Some(10));
    assert_eq!(hget(&mut conn, stats_key(&t, &k), "fail").await, Some(0));
}

#[tokio::test]
async fn failures_trip_the_breaker_and_a_successful_probe_closes_it() {
    let t = TestRedis::new("view_cycle").unwrap();
    let store = CountingStore::new(&t).await;
    let clock = TestClock::new();
    let view = HealthView::new(store.clone(), clock.clone());
    let k = key();
    let server = failure(500, UpstreamErrorClass::Overloaded, 1);

    for _ in 0..6 {
        view.record(
            &k,
            Outcome::Failure {
                failure: server,
                probe: false,
            },
        );
    }
    view.flush().await;
    clock.advance(Duration::from_secs(1));
    assert!(matches!(
        view.state(&k).await,
        HealthState::CoolingDown { .. }
    ));

    let deadline = Instant::now() + Duration::from_secs(5);
    while !store.try_probe(&k, Duration::from_secs(30)).await.unwrap() {
        assert!(Instant::now() < deadline, "the cooldown never ended");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    view.record(&k, Outcome::Success { probe: true });
    view.flush().await;
    clock.advance(Duration::from_secs(1));

    assert_eq!(view.state(&k).await, HealthState::Healthy);
}

#[tokio::test]
async fn run_reports_every_second_and_once_more_on_shutdown() {
    let t = TestRedis::new("view_run").unwrap();
    let store = CountingStore::new(&t).await;
    let view = Arc::new(HealthView::new(store.clone(), TestClock::new()));
    let shutdown = CancellationToken::new();
    let k = key();

    view.record(&k, Outcome::Success { probe: false });
    let task = tokio::spawn({
        let (view, shutdown) = (Arc::clone(&view), shutdown.clone());
        async move { view.run(shutdown).await }
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    while store.reports() < 1 {
        assert!(Instant::now() < deadline, "no report within the interval");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    view.record(&k, Outcome::Success { probe: false });
    shutdown.cancel();
    task.await.unwrap();
    assert_eq!(store.reports(), 2);
}

#[tokio::test]
async fn an_unreachable_store_leaves_the_deployment_routable_and_drops_the_batch() {
    let t = TestRedis::new("view_down").unwrap();
    let url = SecretValue::new("redis://127.0.0.1:1".to_owned());
    let mut cfg = RedisConfig::new(RedisMode::Single { url });
    cfg.key_prefix = t.prefix().to_owned();
    let store = CountingStore::over(RedisClient::connect_lazy(cfg), &t);
    let view = HealthView::new(store.clone(), TestClock::new());
    let k = key();

    assert_eq!(view.state(&k).await, HealthState::Healthy);
    view.record(&k, Outcome::Success { probe: false });
    view.flush().await;
    view.flush().await;

    assert_eq!(store.reports(), 1);
}

#[tokio::test]
async fn a_probe_answered_with_a_request_error_closes_the_breaker() {
    let t = TestRedis::new("view_probe_request_error").unwrap();
    let store = CountingStore::new(&t).await;
    let clock = TestClock::new();
    let view = HealthView::new(store.clone(), clock.clone());
    let k = key();
    let server = failure(500, UpstreamErrorClass::Overloaded, 1);

    for _ in 0..6 {
        view.record(
            &k,
            Outcome::Failure {
                failure: server,
                probe: false,
            },
        );
    }
    view.flush().await;
    let deadline = Instant::now() + Duration::from_secs(5);
    while !store.try_probe(&k, Duration::from_secs(30)).await.unwrap() {
        assert!(Instant::now() < deadline, "the cooldown never ended");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    for class in [
        UpstreamErrorClass::BadRequest,
        UpstreamErrorClass::ContextWindow,
        UpstreamErrorClass::ContentPolicy,
    ] {
        view.record(
            &k,
            Outcome::Failure {
                failure: failure(400, class, 5_000),
                probe: true,
            },
        );
        view.flush().await;
        clock.advance(Duration::from_secs(1));
        assert_eq!(view.state(&k).await, HealthState::Healthy, "{class:?}");
        view.record(
            &k,
            Outcome::Failure {
                failure: server,
                probe: false,
            },
        );
        view.flush().await;
        let deadline = Instant::now() + Duration::from_secs(5);
        while !store.try_probe(&k, Duration::from_secs(30)).await.unwrap() {
            assert!(Instant::now() < deadline, "the cooldown never ended");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

#[tokio::test]
async fn a_store_error_keeps_the_last_known_state() {
    let t = TestRedis::new("view_fallback").unwrap();
    let store = CountingStore::new(&t).await;
    let clock = TestClock::new();
    let view = HealthView::new(store.clone(), clock.clone());
    let mut conn = t.connection().await.unwrap();
    let k = key();
    redis::cmd("HSET")
        .arg(format!(
            "{}hs:{{deployment:{}}}:state",
            t.prefix(),
            k.deployment
        ))
        .arg("s")
        .arg(1)
        .arg("until")
        .arg(4_000_000_000_000_000_u64)
        .arg("cd")
        .arg(5_000)
        .query_async::<()>(&mut conn)
        .await
        .unwrap();
    assert!(matches!(
        view.state(&k).await,
        HealthState::CoolingDown { .. }
    ));

    store.fail_snapshots.store(true, Ordering::SeqCst);
    clock.advance(Duration::from_secs(1));
    assert!(matches!(
        view.state(&k).await,
        HealthState::CoolingDown { .. }
    ));
    assert_eq!(store.snapshots(), 2);

    store.fail_snapshots.store(false, Ordering::SeqCst);
    clock.advance(Duration::from_secs(1));
    assert!(matches!(
        view.state(&k).await,
        HealthState::CoolingDown { .. }
    ));
    assert_eq!(store.snapshots(), 3);
}

#[tokio::test]
async fn an_opened_cooldown_is_counted_once_under_its_provider() {
    let mut world = World::new();
    let group = world.group("chat", Default::default());
    let public = world.deployment(group, "openai");
    let secret = world.private_group(None, "secret-alias");
    let private = world.deployment(secret, "tenant-provider");
    let snapshot = world.publish().await;
    let t = TestRedis::new("view_cooldown_metrics").unwrap();
    let store = CountingStore::new(&t).await;
    let registry = Arc::new(MetricsRegistry::new(BTreeSet::new()).unwrap());
    let view = HealthView::new(store, TestClock::new())
        .with_cooldown_metrics(snapshot, registry.clone() as Arc<dyn ServiceMetrics>);
    let trip = |deployment| {
        let k = HealthKey {
            deployment,
            captured: None,
            org: None,
        };
        for _ in 0..6 {
            view.record(
                &k,
                Outcome::Failure {
                    failure: failure(500, UpstreamErrorClass::Overloaded, 1),
                    probe: false,
                },
            );
        }
    };

    trip(public);
    view.flush().await;
    trip(public);
    view.flush().await;
    trip(private);
    view.flush().await;

    let text = registry.render();
    assert!(
        text.contains("litellm_deployment_cooldowns_total{provider=\"openai\"} 1\n"),
        "{text}"
    );
    assert!(
        text.contains("litellm_deployment_cooldowns_total{provider=\"org_private\"} 1\n"),
        "{text}"
    );
    assert!(!text.contains("tenant-provider"), "{text}");
}
