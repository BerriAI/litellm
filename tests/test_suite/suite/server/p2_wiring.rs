//! P2 server wiring (plan Task 23a, 23b): the `[auth]` section and the master key checks of
//! `check-config` and startup, `idempotency_cleanup` led by admin instances only, the
//! `[billing]` and `[keys]` sections and their checks, the P2 jobs by role, billing recovery on
//! the data plane, the startup partition `ensure` and the PostgreSQL health feed.

use std::time::{Duration, Instant};

use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::billing::StopAfter;
use litellm_test_suite::env::TestEnv;
use litellm_test_suite::server::ServerProcess;
use serial_test::serial;

use super::config::check_config;
use super::{Fixture, STARTUP, STARTUP_STEPS, instance_id, is_step, readiness, set, str_field};
use crate::app::billing::crash::Probe;
use crate::infra_postgres::billing::Ledger;

/// The fixture's secret file that holds the master key the `[auth]` section references.
const MASTER_KEY_SECRET: &str = "litellm_master_key";

/// A master key of 28 characters, four short of the minimum.
fn short_master_key() -> String {
    format!("mk{}", ulid::Ulid::new()).to_lowercase()
}

/// A valid master key of 36 characters.
fn master_key() -> String {
    format!("mk-master-{}", ulid::Ulid::new()).to_lowercase()
}

/// `fx.config()` with every `[auth]` key at its documented default and the master key by
/// reference (the fixture's secret file `litellm_master_key`).
fn auth_defaults(fx: &Fixture) -> toml::Table {
    let mut config = fx.config();
    let master_key_ref = fx.secret_ref(MASTER_KEY_SECRET);
    let auth: toml::Table = toml::from_str(&format!(
        r#"
cache_ttl = "60s"
cache_capacity = 100000
negative_ttl = "10s"
fail_threshold = 20
break_glass = false
master_key = "{master_key_ref}"
"#
    ))
    .unwrap();
    config.insert("auth".to_owned(), toml::Value::Table(auth));
    config
}

/// Starts a server whose referenced master key file holds `master_key`.
fn spawn_with_master_key(
    fx: &Fixture,
    case: &str,
    config: &toml::Table,
    master_key: &str,
) -> ServerProcess {
    fx.secret_file(MASTER_KEY_SECRET, master_key);
    fx.spawn(case, config, &[])
}

fn startup_steps(server: &ServerProcess) -> Vec<String> {
    server
        .log_lines()
        .iter()
        .filter_map(|line| str_field(line, "startup_step").map(str::to_owned))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn auth_defaults_load_and_startup_steps_are_unchanged() {
    let fx = Fixture::new("server_p2_auth_defaults");
    let without = toml::to_string(&fx.config()).unwrap();
    let (code, stderr) = check_config("server_p2_auth_absent", &without);
    assert_eq!(code, Some(0), "{stderr}");
    let config = auth_defaults(&fx);
    let (code, stderr) = check_config(
        "server_p2_auth_explicit",
        &toml::to_string(&config).unwrap(),
    );
    assert_eq!(code, Some(0), "{stderr}");

    let key = master_key();
    let server = spawn_with_master_key(&fx, "server_p2_auth_defaults", &config, &key);
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    assert_eq!(startup_steps(&server), STARTUP_STEPS);
    assert!(
        !server.output_text().contains(&key),
        "master key leaked into the output"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn short_master_key_or_unknown_auth_key_exits_2_without_echo() {
    let fx = Fixture::new("server_p2_master_key");
    let short = short_master_key();

    let mut inline = auth_defaults(&fx);
    set(
        &mut inline,
        "auth.master_key",
        toml::Value::String(short.clone()),
    );
    let (code, stderr) = check_config(
        "server_p2_master_key_inline",
        &toml::to_string(&inline).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("auth.master_key"), "{stderr}");
    assert!(stderr.contains("at least 32 characters"), "{stderr}");
    assert!(!stderr.contains(&short), "master key echoed: {stderr}");

    let mut unknown = auth_defaults(&fx);
    set(&mut unknown, "auth.bogus", toml::Value::Integer(1));
    let (code, stderr) = check_config(
        "server_p2_auth_unknown",
        &toml::to_string(&unknown).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("bogus"), "{stderr}");

    // By reference the value is only known at startup: the `secrets_kek` step refuses it.
    let mut server =
        spawn_with_master_key(&fx, "server_p2_master_key_ref", &auth_defaults(&fx), &short);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(str_field(&failed, "step"), Some("secrets_kek"), "{failed}");
    assert_eq!(
        str_field(&failed, "error_kind"),
        Some("master_key_invalid"),
        "{failed}"
    );
    let error = str_field(&failed, "error").unwrap();
    assert!(error.contains("auth.master_key"), "{failed}");
    assert!(error.contains("at least 32 characters"), "{failed}");
    assert!(
        !server.output_text().contains(&short),
        "master key leaked: {}",
        server.output_text()
    );
}

/// `(leader_instance_id, leader_epoch)` of `job`, when the job has a leader (the statement of
/// `server::startup::leader_of`, so it shares its offline metadata).
async fn job_leader(pool: &sqlx::PgPool, job: &str) -> Option<(sqlx::types::Uuid, i64)> {
    sqlx::query!(
        "SELECT leader_instance_id, leader_epoch FROM job_runs WHERE job_name = $1",
        job
    )
    .fetch_optional(pool)
    .await
    .unwrap()
    .and_then(|row| {
        row.leader_instance_id
            .map(|leader| (leader, row.leader_epoch))
    })
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn idempotency_cleanup_is_led_by_admin_instances_only() {
    let fx = Fixture::new("server_p2_cleanup");
    let data_plane = fx.spawn(
        "server_p2_cleanup_data_plane",
        &fx.config(),
        &["--role", "data-plane"],
    );
    data_plane.wait_ready(STARTUP).await.unwrap();
    let data_plane_id = to_uuid(instance_id(&data_plane).await.ulid());
    let pool = fx.db.pool().await.unwrap();
    // Longer than the scheduler's election interval (5 s): alone, the data plane would have
    // been elected by now if it ran admin jobs.
    tokio::time::sleep(Duration::from_secs(8)).await;
    assert_eq!(
        job_leader(&pool, "idempotency_cleanup")
            .await
            .map(|(leader, _)| leader),
        None
    );

    let admin = fx.spawn(
        "server_p2_cleanup_admin",
        &fx.config(),
        &["--role", "admin"],
    );
    admin.wait_ready(STARTUP).await.unwrap();
    let admin_id = to_uuid(instance_id(&admin).await.ulid());
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match job_leader(&pool, "idempotency_cleanup")
            .await
            .map(|(leader, _)| leader)
        {
            Some(leader) => {
                assert_eq!(leader, admin_id, "idempotency_cleanup led by a non-admin");
                assert_ne!(leader, data_plane_id);
                break;
            }
            None => {
                assert!(Instant::now() < deadline, "idempotency_cleanup not elected");
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
    }
    pool.close().await;
}

/// The P2 jobs every role registers; the scheduler elects them on admin instances only.
const P2_JOBS: [&str; 5] = [
    "partition_maintenance",
    "billing_archive",
    "idempotency_cleanup",
    "key_lifecycle",
    "ptu_fixed_cost",
];

/// `fx.config()` with every `[billing]` and `[keys]` key at its documented default.
fn billing_defaults(fx: &Fixture) -> toml::Table {
    let mut config = fx.config();
    let sections: toml::Table = toml::from_str(
        r#"
[billing]
lease_ttl = "600s"
pg_failover_rto = "120s"
recovery_interval = "60s"
recovery_batch = 100
accrual_lookback_days = 7
partition_lock_timeout = "500ms"
partition_startup_attempts = 5
partition_startup_backoff = "250ms"

[billing.backlog]
org_deployment_threshold = 100
platform_deployment_threshold = 1000
refresh = "10s"

[billing.retention]
spend_events = "13 months"
reconciliation_sla = "30d"
month_margin = "1h"

[keys]
rotation_grace = "24h"
claim_window = "7d"
"#,
    )
    .unwrap();
    config.extend(sections);
    config
}

/// The `fields.event` of a log line.
fn event(line: &serde_json::Value) -> Option<&str> {
    str_field(line, "event")
}

/// The billing defaults of `fx` with `path = value` on top, as TOML text.
fn with(fx: &Fixture, path: &str, value: toml::Value) -> String {
    let mut config = billing_defaults(fx);
    set(&mut config, path, value);
    toml::to_string(&config).unwrap()
}

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ttl_not_above_rto_exits_2() {
    let fx = Fixture::new("server_p2_ttl_rto");
    let mut config = billing_defaults(&fx);
    set(&mut config, "billing.lease_ttl", text("60s"));
    set(&mut config, "billing.pg_failover_rto", text("60s"));
    let (code, stderr) = check_config(
        "server_p2_ttl_rto_check",
        &toml::to_string(&config).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("lease_ttl_not_above_rto"), "{stderr}");
    assert!(stderr.contains("billing.lease_ttl"), "{stderr}");

    let mut server = fx.spawn("server_p2_ttl_rto", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(
        str_field(&failed, "step"),
        Some("bootstrap_config"),
        "{failed}"
    );
    assert_eq!(
        str_field(&failed, "error_kind"),
        Some("config_invalid"),
        "{failed}"
    );
    let error = str_field(&failed, "error").unwrap();
    assert!(error.contains("lease_ttl_not_above_rto"), "{failed}");
    assert!(error.contains("billing.lease_ttl"), "{failed}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn unknown_billing_key_is_rejected() {
    let fx = Fixture::new("server_p2_billing_unknown");
    let defaults = toml::to_string(&billing_defaults(&fx)).unwrap();
    let (code, stderr) = check_config("server_p2_billing_defaults", &defaults);
    assert_eq!(code, Some(0), "{stderr}");

    let config = with(&fx, "billing.bogus", toml::Value::Integer(1));
    let (code, stderr) = check_config("server_p2_billing_unknown_check", &config);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("billing"), "{stderr}");
    assert!(stderr.contains("bogus"), "{stderr}");

    let mut server = fx.spawn(
        "server_p2_billing_unknown",
        &toml::from_str(&config).unwrap(),
        &[],
    );
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
}

/// Every `[billing]`/`[keys]` rule exits 2 from `check-config` naming the key path, without
/// echoing the rejected value or any other configured value.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn p2_config_rules_exit_2_with_the_key_path_only() {
    let fx = Fixture::new("server_p2_rules");
    let redis_url = TestEnv::get().unwrap().redis_url.clone();
    let int = toml::Value::Integer;
    // (key set, value, key path the error names, rejected text that must not be echoed)
    let cases: Vec<(&str, toml::Value, &str, Option<&str>)> = vec![
        // The PTU lookback and the ledger's accrual window are one value (E-T22-1) …
        (
            "billing.accrual_lookback_days",
            int(0),
            "billing.accrual_lookback_days",
            None,
        ),
        // … whose reach must stay younger than the archive fence age (E-T12-1):
        // 2 × 600 s + 3 d is shorter than 7 + 1 days.
        (
            "billing.retention.reconciliation_sla",
            text("3d"),
            "billing.accrual_lookback_days",
            Some("3d"),
        ),
        (
            "billing.recovery_batch",
            int(0),
            "billing.recovery_batch",
            None,
        ),
        (
            "billing.backlog.org_deployment_threshold",
            int(0),
            "billing.backlog.org_deployment_threshold",
            None,
        ),
        (
            "billing.backlog.refresh",
            text("0s"),
            "billing.backlog.refresh",
            Some("0s"),
        ),
        (
            "billing.retention.spend_events",
            text("13 weeks"),
            "billing.retention.spend_events",
            Some("13 weeks"),
        ),
        (
            "billing.retention.spend_events",
            text("0 months"),
            "billing.retention.spend_events",
            Some("0 months"),
        ),
        (
            "billing.retention.spend_events_max_bytes",
            int(0),
            "billing.retention.spend_events_max_bytes",
            None,
        ),
        (
            "billing.partition_lock_timeout",
            text("0s"),
            "billing.partition_lock_timeout",
            Some("0s"),
        ),
        (
            "keys.rotation_grace",
            text("0s"),
            "keys.rotation_grace",
            Some("0s"),
        ),
        (
            "keys.claim_window",
            text("soon"),
            "keys.claim_window",
            Some("soon"),
        ),
        ("keys.bogus", int(1), "keys", None),
        // PostgreSQL takes `lock_timeout` in whole milliseconds up to INT_MAX ms: a value it
        // would round or refuse fails here, not at startup (exit 4) or in the daily job.
        (
            "billing.partition_lock_timeout",
            text("500us"),
            "billing.partition_lock_timeout",
            Some("500us"),
        ),
        (
            "billing.partition_lock_timeout",
            text("1500us"),
            "billing.partition_lock_timeout",
            Some("1500us"),
        ),
        (
            "billing.partition_lock_timeout",
            text("30d"),
            "billing.partition_lock_timeout",
            Some("30d"),
        ),
        // Ruling 133: the start-up partition retry is bounded.
        (
            "billing.partition_startup_attempts",
            int(0),
            "billing.partition_startup_attempts",
            None,
        ),
        (
            "billing.partition_startup_attempts",
            int(21),
            "billing.partition_startup_attempts",
            None,
        ),
        (
            "billing.partition_startup_backoff",
            text("0s"),
            "billing.partition_startup_backoff",
            Some("0s"),
        ),
        (
            "billing.partition_startup_backoff",
            text("61s"),
            "billing.partition_startup_backoff",
            Some("61s"),
        ),
        (
            "billing.retention.spend_events",
            text("1201 months"),
            "billing.retention.spend_events",
            Some("1201 months"),
        ),
    ];
    for (index, (path, value, key, rejected)) in cases.into_iter().enumerate() {
        let (code, stderr) =
            check_config(&format!("server_p2_rules_{index}"), &with(&fx, path, value));
        assert_eq!(code, Some(2), "{path}: {stderr}");
        assert!(stderr.contains(key), "{path}: {stderr}");
        assert!(
            !stderr.contains(&redis_url),
            "{path}: value echoed: {stderr}"
        );
        if let Some(rejected) = rejected {
            assert!(!stderr.contains(rejected), "{path}: value echoed: {stderr}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn admin_role_registers_p2_jobs() {
    let fx = Fixture::new("server_p2_admin_jobs");
    let admin = fx.spawn(
        "server_p2_admin_jobs",
        &billing_defaults(&fx),
        &["--role", "admin"],
    );
    admin.wait_ready(STARTUP).await.unwrap();
    let admin_id = to_uuid(instance_id(&admin).await.ulid());
    let pool = fx.db.pool().await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    for job in P2_JOBS {
        loop {
            if let Some((leader, epoch)) = job_leader(&pool, job).await {
                assert_eq!(leader, admin_id, "{job} led by another instance");
                assert!(epoch >= 1, "{job}: leader_epoch {epoch}");
                break;
            }
            assert!(Instant::now() < deadline, "{job} not elected");
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
    assert!(
        !admin
            .log_lines()
            .iter()
            .any(|line| event(line) == Some("billing_recovery_started")),
        "an admin instance runs billing recovery"
    );
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn data_plane_runs_recovery_not_admin_jobs() {
    let l = Ledger::open("server_p2_recovery", 2).await;
    let deployment = l.deployment().await;
    // Its lease (3 s) has expired by the time the server's recovery runs.
    let (op, _) = Probe::run(&l, deployment, StopAfter::Reserved).await.kill();
    let Ledger {
        db, pools, pool, ..
    } = l;
    pools.close().await.unwrap();
    let fx = Fixture::with_db("server_p2_recovery", db);
    let mut config = billing_defaults(&fx);
    set(&mut config, "billing.recovery_interval", text("1s"));
    let server = fx.spawn("server_p2_recovery", &config, &["--role", "data-plane"]);
    server.wait_ready(STARTUP).await.unwrap();
    let id = to_uuid(instance_id(&server).await.ulid());
    server
        .wait_for_log(
            |line| event(line) == Some("billing_recovery_started"),
            STARTUP,
        )
        .await
        .unwrap();

    // No admin instance exists: only the startup `ensure` can have made this month's
    // partitions (the schema creates none).
    let partitions = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
            WHERE inh.inhparent IN ('spend_events'::regclass,
                                    'billing_operations_archive'::regclass)
              AND c.relname IN ('spend_events_p' || to_char(now() AT TIME ZONE 'UTC', 'YYYYMM'),
                                'billing_operations_archive_p'
                                  || to_char(now() AT TIME ZONE 'UTC', 'YYYYMM'))"#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(partitions, 2);
    let day_partitions = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
            WHERE inh.inhparent IN ('event_log'::regclass, 'event_payloads'::regclass)
              AND c.relname ~ '_p[0-9]{8}$'"#
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        day_partitions, 16,
        "the daily event log tables start with the same week ahead the daily job keeps"
    );

    // Recovery cancels the expired reservation even inside its start-up grace.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let state = sqlx::query_scalar!(
            "SELECT state FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        if state == "cancelled" {
            break;
        }
        assert!(Instant::now() < deadline, "{op} is still {state}");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    // Longer than the election interval (5 s): a data plane is never elected for them.
    tokio::time::sleep(Duration::from_secs(8)).await;
    for job in P2_JOBS {
        if let Some((leader, _)) = job_leader(&pool, job).await {
            assert_ne!(leader, id, "{job} led by the data plane");
        }
    }
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn probe_feeds_pg_health() {
    let fx = Fixture::new("server_p2_pg_health");
    let mut config = billing_defaults(&fx);
    set(&mut config, "billing.recovery_interval", text("1s"));
    let server = fx.spawn("server_p2_pg_health", &config, &["--role", "data-plane"]);
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(
            |line| event(line) == Some("billing_recovery_started"),
            STARTUP,
        )
        .await
        .unwrap();
    let grace_started =
        |line: &serde_json::Value| event(line) == Some("billing_recovery_grace_started");
    assert!(!server.log_lines().iter().any(grace_started));

    // Every connection of the instance is terminated and none can be reopened until
    // `reopen`, so a readiness probe fails (a terminated idle connection alone is replaced on
    // acquire and would not fail one).
    let (closed, killed) = fx.db.close_to_new_connections().await.unwrap();
    assert!(killed > 0);
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (_, body) = readiness(&server).await;
        if body["checks"]["postgres"] != "ok" {
            break;
        }
        assert!(Instant::now() < deadline, "no failed probe: {body}");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    closed.reopen().await.unwrap();

    // The probe's recovery reaches the recovery loop through the feed.
    server
        .wait_for_log(grace_started, Duration::from_secs(30))
        .await
        .unwrap();
}

/// The backlog guard's refresh is a background task of the instance: SIGTERM stops it with the
/// recovery loop before the pools close, so shutdown completes cleanly (exit 0, within the
/// grace period, no refresh against closed pools).
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn shutdown_stops_the_backlog_guard_cleanly() {
    let fx = Fixture::new("server_p2_guard_shutdown");
    let mut config = billing_defaults(&fx);
    set(&mut config, "billing.backlog.refresh", text("100ms"));
    set(&mut config, "billing.recovery_interval", text("1s"));
    let mut server = fx.spawn(
        "server_p2_guard_shutdown",
        &config,
        &["--role", "data-plane"],
    );
    server.wait_ready(STARTUP).await.unwrap();
    server
        .wait_for_log(
            |line| event(line) == Some("billing_recovery_started"),
            STARTUP,
        )
        .await
        .unwrap();
    // Several refreshes run before the stop.
    tokio::time::sleep(Duration::from_secs(1)).await;
    server.sigterm().unwrap();
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(0), "{}", server.output_text());
    server
        .wait_for_log(|line| line["message"] == "shutdown_complete", STARTUP)
        .await
        .unwrap();
    let lines = server.log_lines();
    for unwanted in [
        "background_stop_timeout",
        "background task failed",
        "shutdown_incomplete",
    ] {
        assert!(
            !lines.iter().any(|line| line["message"]
                .as_str()
                .is_some_and(|m| m.starts_with(unwanted))),
            "{unwanted}: {}",
            server.output_text()
        );
    }
    assert!(
        !lines
            .iter()
            .any(|line| event(line) == Some("billing_backlog_refresh_failed")),
        "{}",
        server.output_text()
    );
}

/// Takes the session advisory lock `litellm_ensure_partitions` serializes `spend_events` on, the
/// lock a starting instance waits for while another one creates that table's partitions.
async fn hold_spend_events_partition_lock(conn: &mut sqlx::PgConnection) {
    let locked = sqlx::query_scalar!(
        r#"SELECT pg_try_advisory_lock('spend_events'::regclass::oid::bigint) AS "locked!""#
    )
    .fetch_one(conn)
    .await
    .unwrap();
    assert!(
        locked,
        "the spend_events partition lock is free in a fresh database"
    );
}

async fn release_spend_events_partition_lock(conn: &mut sqlx::PgConnection) {
    let unlocked = sqlx::query_scalar!(
        r#"SELECT pg_advisory_unlock('spend_events'::regclass::oid::bigint) AS "unlocked!""#
    )
    .fetch_one(conn)
    .await
    .unwrap();
    assert!(unlocked);
}

/// The billing defaults of `fx` with the start-up partition retry set to `attempts` and
/// `backoff` behind a 500 ms `lock_timeout`.
fn partition_retry_config(fx: &Fixture, attempts: i64, backoff: &str) -> toml::Table {
    let mut config = billing_defaults(fx);
    set(&mut config, "billing.partition_lock_timeout", text("500ms"));
    set(
        &mut config,
        "billing.partition_startup_attempts",
        toml::Value::Integer(attempts),
    );
    set(
        &mut config,
        "billing.partition_startup_backoff",
        text(backoff),
    );
    config
}

/// Ruling 133: two instances that start together while the partition lock of `spend_events` is
/// held past their `lock_timeout` retry the start-up `ensure`, and both come up once it is free.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn instances_starting_together_behind_a_held_partition_lock_retry_and_both_come_up() {
    let fx = Fixture::new("server_p2_partition_retry");
    let pool = fx.db.pool().await.unwrap();
    let mut holder = pool.acquire().await.unwrap();
    hold_spend_events_partition_lock(&mut holder).await;
    let config = partition_retry_config(&fx, 5, "250ms");
    let first = fx.spawn("server_p2_partition_retry_a", &config, &[]);
    let second = fx.spawn("server_p2_partition_retry_b", &config, &[]);
    for server in [&first, &second] {
        let retry = server
            .wait_for_log(
                |line| event(line) == Some("partition_ensure_retry"),
                STARTUP,
            )
            .await
            .unwrap();
        assert_eq!(str_field(&retry, "table"), Some("spend_events"), "{retry}");
    }
    release_spend_events_partition_lock(&mut holder).await;
    first.wait_ready(STARTUP).await.unwrap();
    second.wait_ready(STARTUP).await.unwrap();
    drop(holder);
    pool.close().await;
}

/// Ruling 133: a partition lock held past every attempt still fails the start-up (fail closed):
/// exit 4, `partition_ensure_failed` in step `postgres`, after `attempts − 1` retries.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_partition_lock_held_past_every_attempt_still_fails_startup() {
    let fx = Fixture::new("server_p2_partition_exhausted");
    let pool = fx.db.pool().await.unwrap();
    let mut holder = pool.acquire().await.unwrap();
    hold_spend_events_partition_lock(&mut holder).await;
    let config = partition_retry_config(&fx, 2, "50ms");
    let mut server = fx.spawn("server_p2_partition_exhausted", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(4), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(str_field(&failed, "step"), Some("postgres"), "{failed}");
    assert_eq!(
        str_field(&failed, "error_kind"),
        Some("partition_ensure_failed"),
        "{failed}"
    );
    let retries = server
        .log_lines()
        .iter()
        .filter(|line| event(line) == Some("partition_ensure_retry"))
        .count();
    assert_eq!(
        retries,
        1,
        "two attempts retry once: {}",
        server.output_text()
    );
    release_spend_events_partition_lock(&mut holder).await;
    drop(holder);
    pool.close().await;
}
