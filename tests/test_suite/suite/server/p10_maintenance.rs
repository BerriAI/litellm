//! Maintenance mode (design §8.7, §13.1; plan P10 Task 46b): `billing.maintenance = true` refuses
//! new billable calls with 503 `maintenance` before any operation exists, reports readiness as
//! `maintenance`, pauses billing recovery, and leaves the instance serving again once the
//! switch is off.

use std::time::{Duration, Instant};

use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::billing::StopAfter;
use serial_test::serial;

use super::p3_wiring::{Live, Setup};
use super::{Fixture, STARTUP, is_step, readiness, set, str_field};
use crate::app::billing::crash::Probe;
use crate::infra_postgres::billing::Ledger;

fn maintenance_on(config: &mut toml::Table) {
    set(config, "billing.maintenance", toml::Value::Boolean(true));
}

fn maintenance_off(config: &mut toml::Table) {
    set(config, "billing.maintenance", toml::Value::Boolean(false));
}

async fn operation_count(pool: &sqlx::PgPool) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
        .fetch_one(pool)
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn maintenance_true_refuses_new_billable_calls_with_503_and_creates_no_operation() {
    let live = Live::open(
        "server_p10_maintenance_refuses",
        Setup {
            tune: maintenance_on,
            ..Setup::default()
        },
    )
    .await;
    let reply = live.chat().await;
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert_eq!(
        reply.json()["error"]["code"],
        "maintenance",
        "{}",
        reply.body
    );
    assert_eq!(operation_count(live.pool()).await, 0);
    assert_eq!(
        live.upstream.calls(),
        0,
        "a refused call reached the upstream"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ready_endpoint_reports_maintenance_and_not_ready() {
    let fx = Fixture::new("server_p10_maintenance_ready");
    let mut config = fx.config();
    maintenance_on(&mut config);
    let server = fx.spawn("server_p10_maintenance_ready", &config, &[]);
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (status, body) = readiness(&server).await;
        if body["status"] == "maintenance" {
            assert_eq!(status, 503, "{body}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "readiness never said maintenance: {body}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert!(
        server
            .log_lines()
            .iter()
            .any(|line| str_field(line, "event") == Some("maintenance_mode_on")),
        "the switch is logged at startup"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn billing_recovery_replay_is_paused_in_maintenance() {
    let l = Ledger::open("server_p10_maintenance_recovery", 2).await;
    let deployment = l.deployment().await;
    // Its lease (3 s) has expired by the time the server's recovery would run.
    let (op, _) = Probe::run(&l, deployment, StopAfter::Reserved).await.kill();
    let Ledger {
        db, pools, pool, ..
    } = l;
    pools.close().await.unwrap();
    let fx = Fixture::with_db("server_p10_maintenance_recovery", db);
    let mut config = fx.config();
    set(
        &mut config,
        "billing.recovery_interval",
        toml::Value::String("1s".to_owned()),
    );
    maintenance_on(&mut config);
    let server = fx.spawn(
        "server_p10_maintenance_recovery",
        &config,
        &["--role", "data-plane"],
    );
    server
        .wait_for_log(
            |line| str_field(line, "event") == Some("billing_recovery_paused"),
            STARTUP,
        )
        .await
        .unwrap();
    // Several recovery periods later the expired reservation is untouched.
    tokio::time::sleep(Duration::from_secs(6)).await;
    let state = sqlx::query_scalar!(
        "SELECT state FROM billing_operations WHERE id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(state, "reserved", "recovery moved {op} in maintenance mode");
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn leaving_maintenance_resumes_admission() {
    let mut live = Live::open(
        "server_p10_maintenance_leave",
        Setup {
            tune: maintenance_on,
            ..Setup::default()
        },
    )
    .await;
    let refused = live.chat().await;
    assert_eq!(refused.status, 503, "{}", refused.body);
    assert_eq!(operation_count(live.pool()).await, 0);

    live.gateway
        .restart("server_p10_maintenance_leave_off", maintenance_off)
        .await;
    live.server().wait_ready(STARTUP).await.unwrap();
    let admitted = live.chat().await;
    assert_eq!(admitted.status, 200, "{}", admitted.body);
    assert_eq!(live.upstream.calls(), 1);
    assert_eq!(
        readiness(live.server()).await.1["status"],
        "ready",
        "readiness leaves maintenance with the switch"
    );
    assert!(operation_count(live.pool()).await >= 1);
}
