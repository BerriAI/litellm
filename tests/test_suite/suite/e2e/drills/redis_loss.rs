//! Redis loss and failover (design §11, §13.1 "Redis"). The financial truth lives in PostgreSQL,
//! so losing every Redis key must leave the ledger as it was, must not gate readiness, must refuse
//! new rate-limited calls while fail-closed, must not cancel work in flight and must start every
//! limiter window from zero. The first case kills and restarts a Redis server the case started
//! itself; the second drives the hook of a disposable Redis Cluster.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use litellm_domain::limits::{LimitPolicy, RateLimits};
use litellm_test_suite::server::run;
use rust_decimal::Decimal;
use serial_test::serial;

use super::support::{
    GATEWAY_CONFIG, OwnedRedis, WARMUP, assert_backlog_settles, chat, drill_pool, frozen_rto,
    ledger_findings, ledger_totals, observe, require_binary, require_drill,
};
use crate::server::p3_wiring::{DEFAULT_UPSTREAM_MODEL, Gateway, Upstream};
use crate::server::set;

const RPM: u64 = 3;
/// Long enough for a call to still be in flight when its Redis is killed.
const UPSTREAM_DELAY: Duration = Duration::from_millis(1500);
/// The three admitted calls must not straddle a minute boundary of the rate window.
const LATEST_WINDOW_START: u64 = 15;
const CLUSTER_URLS: &str = "LITELLM_TEST_REDIS_CLUSTER_URLS";
const FAILOVER_CMD: &str = "LITELLM_TEST_REDIS_FAILOVER_CMD";
/// Ready again within 30 s after total Redis loss, frozen by design 13.1
/// (ruling 64: PG 120 s, Redis 30 s).
const PROPOSED_RTO: Duration = Duration::from_secs(30);
const AFTER_HOOK: Duration = Duration::from_secs(60);

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// Waits for the next minute when more than `LATEST_WINDOW_START` seconds of the current one have
/// passed, so that the whole sequence fits in one rate window.
async fn align_to_window_start() {
    let second = unix_seconds() % 60;
    if second > LATEST_WINDOW_START {
        tokio::time::sleep(Duration::from_secs(61 - second)).await;
    }
}

async fn wait_for_spend_events(gateway: &Gateway, expected: i64) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while ledger_totals(gateway.pool()).await.spend_events < expected {
        assert!(
            Instant::now() < deadline,
            "{expected} settled calls never reached the ledger"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn redis_total_loss_degrades_per_section_13_1() {
    let test = "e2e::drills::redis_total_loss_degrades_per_section_13_1";
    if !require_binary(test, "redis-server", "--version") {
        return;
    }
    let mut redis = OwnedRedis::start("e2e_drills_redis_loss").await.unwrap();
    let upstream = Upstream::start(UPSTREAM_DELAY).await;
    let policy = LimitPolicy {
        rate: Some(RateLimits {
            rpm: Some(RPM),
            ..RateLimits::default()
        }),
        ..LimitPolicy::default()
    };
    let redis_url = redis.url();
    let gateway = Gateway::open_configured(
        "e2e_drills_redis_loss_gateway",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        Some(policy),
        |_, config| set(config, "redis.url", toml::Value::String(redis_url)),
    )
    .await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());

    align_to_window_start().await;
    let window = unix_seconds() / 60;
    for call in 0..RPM - 1 {
        let (status, _, body) = chat(port, &key).await;
        assert_eq!(status, 200, "call {call}: {body}");
    }
    // The last call of the window is in flight when Redis is lost: it is not cancelled.
    let in_flight = tokio::spawn({
        let key = key.clone();
        async move { chat(port, &key).await }
    });
    upstream.wait_for_calls(usize::try_from(RPM).unwrap()).await;
    redis.kill().unwrap();
    let (status, _, body) = in_flight.await.unwrap();
    assert_eq!(
        status, 200,
        "the call in flight when Redis was lost: {body}"
    );
    wait_for_spend_events(&gateway, i64::try_from(RPM).unwrap()).await;
    let before = ledger_totals(gateway.pool()).await;
    assert_eq!(before.reserved, Decimal::ZERO, "{before:?}");

    // Redis never gates readiness (D13).
    for _ in 0..10 {
        let (status, body) = gateway.server().get("/health/ready").await.unwrap();
        assert_eq!(status, 200, "readiness while Redis is down: {body}");
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    // Fail-closed: a rate-limited call is refused and never reaches the upstream.
    let (status, _, body) = chat(port, &key).await;
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("ratelimit_unavailable"), "{body}");
    assert_eq!(upstream.calls(), usize::try_from(RPM).unwrap());
    assert_eq!(
        ledger_totals(gateway.pool()).await,
        before,
        "the ledger changed while Redis was down"
    );

    // Total loss: an empty Redis on the same port. The limiter windows start from zero, so the
    // window the three calls exhausted admits three calls again.
    redis.restart_empty().await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(40);
    let first = loop {
        let (status, _, body) = chat(port, &key).await;
        if status != 503 {
            break (status, body);
        }
        assert!(
            Instant::now() < deadline,
            "the gateway never reconnected to the restarted Redis"
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    assert_eq!(first.0, 200, "the first call after the loss: {}", first.1);
    for call in 1..RPM {
        let (status, _, body) = chat(port, &key).await;
        assert_eq!(status, 200, "call {call} after the loss: {body}");
    }
    let (status, _, body) = chat(port, &key).await;
    assert_eq!(status, 429, "the fresh window is limited again: {body}");
    assert_eq!(
        unix_seconds() / 60,
        window,
        "the rate window rolled during the case; the result is inconclusive, run it again"
    );
    wait_for_spend_events(&gateway, i64::try_from(2 * RPM).unwrap()).await;
    assert_eq!(ledger_totals(gateway.pool()).await.reserved, Decimal::ZERO);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn redis_cluster_failover_meets_the_frozen_rto_with_the_ledger_untouched() {
    let test = "e2e::drills::redis_cluster_failover_meets_the_frozen_rto_with_the_ledger_untouched";
    let Some(vars) = require_drill(test, &[CLUSTER_URLS, FAILOVER_CMD]) else {
        return;
    };
    let check = run(&["check-config", vars[GATEWAY_CONFIG].as_str()], &[]).unwrap();
    assert_eq!(
        check.status.code(),
        Some(0),
        "check-config of the drill gateway"
    );
    let config: toml::Table =
        toml::from_str(&std::fs::read_to_string(&vars[GATEWAY_CONFIG]).unwrap()).unwrap();
    let fail_open = config
        .get("ratelimit")
        .and_then(|table| table.get("fail_open"))
        .and_then(toml::Value::as_bool)
        .unwrap_or(false);
    assert!(
        !fail_open,
        "the drill gateway must be fail-closed (ratelimit.fail_open = false)"
    );
    let bound = frozen_rto(PROPOSED_RTO);
    let observed = observe(
        "e2e_drills_redis_failover",
        &vars,
        WARMUP + bound + AFTER_HOOK,
        WARMUP,
        &vars[FAILOVER_CMD],
        &[],
    )
    .await;
    // The canary key must carry a rate limit: without one the switch is invisible and the case
    // fails with "no failed sample" instead of passing vacuously.
    super::support::assert_outage_within(&observed.rows, WARMUP, bound);
    assert!(
        observed.rows.iter().all(|row| row.ready == 200),
        "Redis gated readiness (D13)"
    );
    assert!(
        observed
            .rows
            .iter()
            .filter(|row| !row.healthy())
            .all(|row| row.canary == 503),
        "a refused call during the switch must be a 503"
    );
    let findings = ledger_findings(&vars, &observed.acked).await;
    assert!(findings.is_empty(), "{findings:?}");
    let pool = drill_pool(&vars).await;
    assert_backlog_settles(&pool).await;
    pool.close().await;
}
