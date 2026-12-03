//! PostgreSQL failover under load (design §11 "PostgreSQL 故障切换", §13.1, §4.1): the drill
//! harness around the failover hook of a disposable primary and synchronous standby. The in-flight
//! long stream across a failover is `app::billing::live::pg_failover_long_stream`; this case adds
//! the measured RTO, the refusal window and the RPO check of the ledger.

use std::time::{Duration, Instant};

use litellm_test_suite::drill_probe::{ledger_check, parse_request_ids};
use litellm_test_suite::server::run;
use serial_test::serial;

use super::support::{
    GATEWAY_CONFIG, Sampler, WARMUP, assert_backlog_settles,
    assert_down_window_refuses_billed_calls, assert_outage_within, drill_pool, frozen_rto,
    ledger_findings, observe, recovered, require_drill,
};
use crate::server::p3_wiring::{DEFAULT_UPSTREAM_MODEL, Gateway, Upstream};

const CMD_VAR: &str = "LITELLM_TEST_PG_FAILOVER_CMD";
const ADMIN_VAR: &str = "LITELLM_TEST_PG_FAILOVER_ADMIN_URL";
/// `billing.pg_failover_rto` default (plan OD-5 proposal; not frozen by the design).
const PROPOSED_RTO: Duration = Duration::from_secs(120);
/// Time after the hook for the recovery and the stable run to show up in the timeline.
const AFTER_HOOK: Duration = Duration::from_secs(120);

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn pg_failover_under_load_meets_the_frozen_rto_and_rpo() {
    let test = "e2e::drills::pg_failover_under_load_meets_the_frozen_rto_and_rpo";
    let Some(vars) = require_drill(test, &[CMD_VAR, ADMIN_VAR]) else {
        return;
    };
    // `lease_ttl > pg_failover_rto` is a startup rule: the drill's configuration must pass it.
    let check = run(&["check-config", vars[GATEWAY_CONFIG].as_str()], &[]).unwrap();
    assert_eq!(
        check.status.code(),
        Some(0),
        "check-config of the drill gateway: {}",
        String::from_utf8_lossy(&check.stderr)
    );
    let bound = frozen_rto(PROPOSED_RTO);
    let observed = observe(
        "e2e_drills_pg_failover",
        &vars,
        WARMUP + bound + AFTER_HOOK,
        WARMUP,
        &vars[CMD_VAR],
        &[(ADMIN_VAR, vars[ADMIN_VAR].as_str())],
    )
    .await;
    assert_outage_within(&observed.rows, WARMUP, bound);
    assert_down_window_refuses_billed_calls(&observed.rows);
    let findings = ledger_findings(&vars, &observed.acked).await;
    assert!(
        findings.is_empty(),
        "RPO findings:\n{}",
        findings
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    );
    let pool = drill_pool(&vars).await;
    assert_backlog_settles(&pool).await;
    pool.close().await;
}

/// Healthy time before the case database is closed.
/// How long a call admitted just before the closure may still be served.
const IN_FLIGHT_GRACE: Duration = Duration::from_millis(500);
const LOCAL_WARMUP: Duration = Duration::from_secs(3);
/// How long the database stays closed.
const LOCAL_OUTAGE: Duration = Duration::from_secs(5);
/// Generous: the gateway reconnects within its readiness probe and pool periods.
const LOCAL_BOUND: Duration = Duration::from_secs(60);

async fn wait_until(what: &str, timeout: Duration, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !done() {
        assert!(
            Instant::now() < deadline,
            "{what} did not happen in {timeout:?}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The local twin of the failover drill: the case database of a running gateway is closed to new
/// connections and its sessions are terminated, which is what the gateway sees of a primary that
/// went away, and then reopened. Only the database of this case is touched.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn pg_outage_on_a_case_database_refuses_billed_calls_and_recovers_with_the_ledger_intact() {
    let upstream = Upstream::start(Duration::ZERO).await;
    let gateway = Gateway::open_configured(
        "e2e_drills_pg_outage",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    let sampling_started = Instant::now();
    let sampler = Sampler::start(gateway.port(), gateway.key());
    tokio::time::sleep(LOCAL_WARMUP).await;

    let (closed, terminated) = gateway.db().close_to_new_connections().await.unwrap();
    let closed_ms = u64::try_from(sampling_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    assert!(
        terminated > 0,
        "the gateway held no connection to terminate"
    );
    // A call admitted just before the closure may still reach the upstream; none after it.
    tokio::time::sleep(IN_FLIGHT_GRACE).await;
    let calls_while_closed = upstream.calls();
    wait_until("the first failed sample", Duration::from_secs(30), || {
        sampler.rows().iter().any(|row| !row.healthy())
    })
    .await;
    tokio::time::sleep(LOCAL_OUTAGE).await;
    assert_eq!(
        upstream.calls(),
        calls_while_closed,
        "a billed call reached the upstream while PostgreSQL was unavailable"
    );

    // A billed call that waits for the database is served only after it is back: what the refusal
    // is judged by is the instant a success is answered, not the instant the call was sent, and
    // no call may have reached the upstream during the whole closure.
    let reopened_ms = u64::try_from(sampling_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    assert_eq!(
        upstream.calls(),
        calls_while_closed,
        "a billed call reached the upstream before PostgreSQL was reopened"
    );
    closed.reopen().await.unwrap();
    wait_until("a stable recovery", LOCAL_BOUND, || {
        recovered(&sampler.rows())
    })
    .await;
    let (rows, acked, served) = sampler.finish().await;
    assert_outage_within(&rows, LOCAL_WARMUP, LOCAL_BOUND);
    let judged_from_ms = closed_ms + u64::try_from(IN_FLIGHT_GRACE.as_millis()).unwrap_or(u64::MAX);
    let served_while_closed: Vec<u64> = served
        .iter()
        .copied()
        .filter(|at| (judged_from_ms..reopened_ms).contains(at))
        .collect();
    eprintln!(
        "pg_failover timeline: closed at {closed_ms} ms, reopened at {reopened_ms} ms, billed calls answered with a success at {served:?} ms, readiness not 200 at {:?} ms",
        rows.iter()
            .filter(|row| row.ready != 200)
            .map(|row| row.at_ms)
            .collect::<Vec<_>>()
    );
    assert!(
        served_while_closed.is_empty(),
        "billed calls were served while PostgreSQL was closed, at {served_while_closed:?} ms"
    );
    assert!(
        rows.iter()
            .any(|row| !row.healthy() && (row.canary == 503 || row.canary == 0)),
        "the failure window shows neither a 503 nor a refused connection"
    );

    let ids = parse_request_ids(&acked.join("\n")).unwrap();
    assert!(!ids.is_empty(), "no call was acknowledged");
    let findings = ledger_check(gateway.pool(), &ids, &[]).await.unwrap();
    assert!(findings.is_empty(), "{findings:?}");
    assert_backlog_settles(gateway.pool()).await;
}
