//! Rollback inside the Rust system (design §11 "Rust 系统内回滚演练", §13, ADR-029): the previous
//! binary over the current database, and one capability switched off while the rest keeps
//! serving. Rolling back the configuration as a whole has no contract in the design (only the
//! catalog has a rollback route) and is listed in the live acceptance register.

use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

use litellm_test_suite::drill_probe::{ledger_check, parse_request_ids};
use litellm_test_suite::live::require;
use litellm_test_suite::server::run;
use litellm_test_suite::sql_checks::backlog;
use serial_test::serial;

use super::support::{chat, ledger_totals};
use crate::server::p3_wiring::{DEFAULT_UPSTREAM_MODEL, Gateway, Upstream};
use crate::server::{STARTUP, set};

/// Absolute path of the `litellm-server` binary of the previous Rust release.
const PREVIOUS_BIN: &str = "LITELLM_TEST_PREVIOUS_SERVER_BIN";
/// `Exit::Schema`: the schema hash of the database is not the one the binary was built for.
const EXIT_SCHEMA: i32 = 3;

fn schema_hash_of(binary: &std::path::Path) -> String {
    let out = Command::new(binary)
        .arg("schema-hash")
        .env_clear()
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{binary:?} schema-hash");
    String::from_utf8(out.stdout).unwrap().trim().to_owned()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn binary_swap_within_one_schema_version_keeps_the_ledger_consistent() {
    let test = "e2e::drills::binary_swap_within_one_schema_version_keeps_the_ledger_consistent";
    let Some(vars) = require(test, &[PREVIOUS_BIN]).unwrap() else {
        return;
    };
    let previous = PathBuf::from(&vars[PREVIOUS_BIN]);
    let upstream = Upstream::start(Duration::ZERO).await;
    let mut gateway = Gateway::open_configured(
        "e2e_drills_binary_swap",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    let key = gateway.key().to_owned();
    let mut acked = Vec::new();
    for call in 0..3 {
        let (status, request_id, body) = chat(gateway.port(), &key).await;
        assert_eq!(status, 200, "call {call} on the current binary: {body}");
        acked.push(request_id.unwrap());
    }
    gateway.server.sigterm().unwrap();
    let exit = gateway.server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(exit.code(), Some(0), "{}", gateway.server.output_text());

    let current_hash = String::from_utf8(run(&["schema-hash"], &[]).unwrap().stdout)
        .unwrap()
        .trim()
        .to_owned();
    let mut older = gateway.spawn_peer_binary(&previous, "e2e_drills_binary_swap_previous", |_| {});
    if schema_hash_of(&previous) != current_hash {
        // A different schema: the previous binary must refuse to start, not run on a database
        // it does not understand.
        let exit = older.wait_exit(STARTUP).await.unwrap();
        assert_eq!(exit.code(), Some(EXIT_SCHEMA), "{}", older.output_text());
        assert!(
            older.output_text().contains("schema_mismatch"),
            "{}",
            older.output_text()
        );
        return;
    }
    older.wait_ready(STARTUP).await.unwrap();
    gateway.wait_for_group(&older).await;
    let (status, request_id, body) = chat(older.port(), &key).await;
    assert_eq!(status, 200, "a call on the previous binary: {body}");
    acked.push(request_id.unwrap());
    let ids = parse_request_ids(&acked.join("\n")).unwrap();
    let findings = ledger_check(gateway.pool(), &ids, &[]).await.unwrap();
    assert!(findings.is_empty(), "{findings:?}");
    let counts = backlog(gateway.pool()).await.unwrap();
    assert_eq!((counts.uncertain, counts.old_non_terminal), (0, 0));
}

fn request_log_off(config: &mut toml::Table) {
    set(config, "request_log.enabled", toml::Value::Boolean(false));
}

async fn request_log_rows(gateway: &Gateway) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM request_logs"#)
        .fetch_one(gateway.pool())
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn disabling_one_capability_affects_only_that_capability() {
    let upstream = Upstream::start(Duration::ZERO).await;
    let mut gateway = Gateway::open_configured(
        "e2e_drills_capability_switch",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    let key = gateway.key().to_owned();
    let (status, _, body) = chat(gateway.port(), &key).await;
    assert_eq!(status, 200, "{body}");
    let deadline = Instant::now() + Duration::from_secs(20);
    while request_log_rows(&gateway).await == 0 {
        assert!(
            Instant::now() < deadline,
            "the request log never wrote the first call"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let logged = request_log_rows(&gateway).await;
    let settled = ledger_totals(gateway.pool()).await.spend_events;

    // The request log switched off through the bootstrap configuration and a restart.
    gateway
        .restart("e2e_drills_capability_switch_off", request_log_off)
        .await;
    let (status, _, body) = chat(gateway.port(), &key).await;
    assert_eq!(status, 200, "inference with the request log off: {body}");
    let deadline = Instant::now() + Duration::from_secs(20);
    while ledger_totals(gateway.pool()).await.spend_events <= settled {
        assert!(
            Instant::now() < deadline,
            "billing stopped with the request log off"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    // Longer than the writer's flush period: nothing is written for the call.
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(
        request_log_rows(&gateway).await,
        logged,
        "a call was logged with request_log.enabled = false"
    );
}
