//! Maintenance mode (design §8.7, §13.1; plan P10 Task 46b): `billing.maintenance = true` refuses
//! new billable calls with 503 `maintenance` before any operation exists, reports readiness as
//! `maintenance`, pauses billing recovery, and leaves the instance serving again once the
//! switch is off.

use std::path::{Path, PathBuf};
use std::process::Output;
use std::time::{Duration, Instant};

use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, OrgId, TeamId};
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_test_suite::billing::StopAfter;
use litellm_test_suite::dist_dir;
use litellm_test_suite::server::run;
use litellm_test_suite::tenant::TenantFixture;
use serial_test::serial;
use ulid::Ulid;

use super::p3_wiring::{Live, Setup};
use super::{Fixture, STARTUP, is_step, readiness, set, str_field};
use crate::app::admin::billing_import::contract_record;
use crate::app::billing::crash::Probe;
use crate::infra_postgres::billing::{Ledger, activate_embedded_catalog};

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

/// Writes the case's configuration and a one-record import file; their paths. The record is of
/// `tenant` under `price` when given, otherwise of rows this database does not have.
fn cli_files(
    case: &str,
    config: &toml::Table,
    tenant: Option<(OrgId, TeamId, PriceVersion)>,
) -> (PathBuf, PathBuf) {
    let dir = dist_dir(case).unwrap();
    let config_path = dir.join("litellm.toml");
    std::fs::write(&config_path, toml::to_string(config).unwrap()).unwrap();
    let (org, team, price) = tenant.unwrap_or_else(|| {
        (
            OrgId::new(Ulid::new()),
            TeamId::new(Ulid::new()),
            PriceVersion {
                catalog: CatalogVersionId::new(Ulid::new()),
                overrides: OverridesRevision(0),
            },
        )
    });
    let record = contract_record(org, team, price);
    let file = dir.join("import.jsonl");
    std::fs::write(
        &file,
        format!("{}\n", serde_json::to_string(&record).unwrap()),
    )
    .unwrap();
    (config_path, file)
}

fn run_cli(fx: &Fixture, config: &Path, file: &Path, actor: &str) -> Output {
    let env = fx.env();
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    run(
        &[
            "--config",
            config.to_str().unwrap(),
            "billing-import",
            "--file",
            file.to_str().unwrap(),
            "--actor",
            actor,
        ],
        &env,
    )
    .unwrap()
}

fn output_text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn cli_import_is_refused_outside_maintenance_mode() {
    let fx = Fixture::new("server_p10_import_cli_live");
    let (config, file) = cli_files("server_p10_import_cli_live", &fx.config(), None);
    let out = run_cli(&fx, &config, &file, "root@example.test");
    assert_eq!(out.status.code(), Some(2), "{}", output_text(&out));
    assert!(
        output_text(&out).contains("maintenance_required"),
        "{}",
        output_text(&out)
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn cli_requires_an_active_platform_admin_actor() {
    let fx = Fixture::new("server_p10_import_cli_actor");
    let pool = fx.db.pool().await.unwrap();
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, 'bill@example.test', 'billing_admin')",
        to_uuid(Ulid::new())
    )
    .execute(&pool)
    .await
    .unwrap();
    let mut config = fx.config();
    maintenance_on(&mut config);
    let (config, file) = cli_files("server_p10_import_cli_actor", &config, None);
    for actor in ["nobody@example.test", "bill@example.test"] {
        let out = run_cli(&fx, &config, &file, actor);
        assert_eq!(out.status.code(), Some(1), "{actor}: {}", output_text(&out));
        assert!(
            output_text(&out).contains("import_refused"),
            "{actor}: {}",
            output_text(&out)
        );
    }
    assert_eq!(operation_count(&pool).await, 0);
    pool.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn cli_imports_a_file_in_maintenance_and_a_second_run_changes_nothing() {
    let case = "server_p10_import_cli_twice";
    let fx = Fixture::new(case);
    let catalog = activate_embedded_catalog(&fx.db).await;
    let pool = fx.db.pool().await.unwrap();
    let tenant = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, 'root@example.test', 'platform_admin')",
        to_uuid(Ulid::new())
    )
    .execute(&pool)
    .await
    .unwrap();
    let mut config = fx.config();
    maintenance_on(&mut config);
    let price = PriceVersion {
        catalog: CatalogVersionId::new(from_uuid(catalog)),
        overrides: OverridesRevision(0),
    };
    let (config, file) = cli_files(
        case,
        &config,
        Some((OrgId::new(tenant.org), TeamId::new(tenant.team), price)),
    );

    let first = run_cli(&fx, &config, &file, "root@example.test");
    assert_eq!(first.status.code(), Some(0), "{}", output_text(&first));
    assert!(
        String::from_utf8_lossy(&first.stdout).contains(r#""status":"imported""#),
        "{}",
        output_text(&first)
    );
    assert_eq!(operation_count(&pool).await, 1);
    let spend = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    let outbox =
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = 'usage'"#)
            .fetch_one(&pool)
            .await
            .unwrap();
    let rollup_cost =
        sqlx::query_scalar!(r#"SELECT COALESCE(sum(cost), 0) AS "c!" FROM spend_rollups"#)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!((spend, outbox), (1, 1));

    let second = run_cli(&fx, &config, &file, "root@example.test");
    assert_eq!(second.status.code(), Some(0), "{}", output_text(&second));
    assert!(
        String::from_utf8_lossy(&second.stdout).contains(r#""status":"already_imported""#),
        "{}",
        output_text(&second)
    );
    assert_eq!(operation_count(&pool).await, 1);
    let spend_after = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
        .fetch_one(&pool)
        .await
        .unwrap();
    let outbox_after =
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = 'usage'"#)
            .fetch_one(&pool)
            .await
            .unwrap();
    let rollup_after =
        sqlx::query_scalar!(r#"SELECT COALESCE(sum(cost), 0) AS "c!" FROM spend_rollups"#)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!((spend_after, outbox_after), (1, 1));
    assert_eq!(rollup_after, rollup_cost);
    pool.close().await;
}
