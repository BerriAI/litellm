//! Backup and restore (design §13.1): a logical dump of a ledger restored into a fresh database
//! must hold the same operations, budget accounts, rollups and schema hash, and the restored
//! ledger must pass the drill ledger check. Point-in-time recovery is a runbook (isolated replica,
//! WAL and timeline kept, maintenance mode until the gate is checked), see `docs/release/dr-drills.md`;
//! its programmatic half is the maintenance switch and the idempotent import, covered by
//! `server::p10_maintenance`. The loss of a KEK is listed in the live acceptance register.

use std::process::Command;
use std::time::Duration;

use aes_gcm::KeyInit;
use aes_gcm::aead::Aead;
use base64::Engine;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::ids::{InstanceId, OperationId};
use litellm_domain::limits::ScopeKind;
use litellm_ports::billing::BillingRepo;
use litellm_test_suite::dist_dir;
use litellm_test_suite::drill_probe::{ledger_check, parse_request_ids};
use litellm_test_suite::http_fixture::LocalHttp;
use litellm_test_suite::pg::TestDb;
use rust_decimal::Decimal;
use serial_test::serial;
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use super::support::{
    assert_pg_clients_match_the_server, chat, ledger_totals, pg_tool, require_binary,
};
use crate::infra_postgres::billing::{Ledger, money, monthly, settle_item, settlement};
use crate::server::p3_wiring::{DEFAULT_UPSTREAM_MODEL, Gateway, Upstream};
use litellm_infra_postgres::revision::bump;
use litellm_ports::config::ConfigScope;

/// Admits one operation; when `settle` it is dispatched and settled too. The request id in the
/// form a client sees it.
async fn operation(l: &Ledger, settle: bool) -> String {
    let budgets = vec![l.budget(ScopeKind::Team, monthly("10.00"))];
    let batch = l.batch(budgets, "0.50");
    let request = batch.request_id.ulid();
    let op: OperationId = l.repo.admit(batch).await.unwrap().ops[0].id;
    if settle {
        let lease = l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        settle_item(
            l,
            Some(lease),
            settlement(l, op, money("0.20"), SettlementBasis::Authoritative),
        )
        .await
        .unwrap();
    }
    format!("req_{request}")
}

async fn operation_rows(pool: &PgPool) -> Vec<(Uuid, String, Option<Decimal>)> {
    sqlx::query!(
        r#"SELECT id AS "id!", state AS "state!", settled_amount FROM billing_operations ORDER BY id"#
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.id, row.state, row.settled_amount))
    .collect()
}

async fn schema_hashes(pool: &PgPool) -> Vec<String> {
    sqlx::query_scalar!(r#"SELECT schema_sha256 AS "hash!" FROM schema_meta"#)
        .fetch_all(pool)
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn dump_restore_into_a_fresh_database_preserves_the_ledger() {
    let test = "e2e::drills::dump_restore_into_a_fresh_database_preserves_the_ledger";
    if !require_binary(test, &pg_tool("pg_dump"), "--version")
        || !require_binary(test, &pg_tool("pg_restore"), "--version")
    {
        return;
    }
    let l = Ledger::open("e2e_drills_backup_source", 2).await;
    assert_pg_clients_match_the_server(&l.pool, &["pg_dump", "pg_restore"]).await;
    let first = operation(&l, true).await;
    let second = operation(&l, true).await;
    operation(&l, false).await;
    let totals = ledger_totals(&l.pool).await;
    assert_eq!(totals.operations, 3, "{totals:?}");
    let operations = operation_rows(&l.pool).await;
    let hashes = schema_hashes(&l.pool).await;

    let dump = dist_dir("e2e_drills_backup_files")
        .unwrap()
        .join("ledger.dump");
    let out = Command::new(pg_tool("pg_dump"))
        .args(["--format=custom", "--no-owner", "--file"])
        .arg(&dump)
        .arg(l.db.url())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pg_dump: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let target = TestDb::empty("e2e_drills_backup_target").unwrap();
    let out = Command::new(pg_tool("pg_restore"))
        .args(["--no-owner", "--exit-on-error", "--dbname"])
        .arg(target.url())
        .arg(&dump)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pg_restore: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let restored = target.pool().await.unwrap();
    assert_eq!(ledger_totals(&restored).await, totals);
    assert_eq!(operation_rows(&restored).await, operations);
    assert_eq!(schema_hashes(&restored).await, hashes);
    let acked = parse_request_ids(&format!("{first}\n{second}")).unwrap();
    let findings = ledger_check(&restored, &acked, &[]).await.unwrap();
    assert!(findings.is_empty(), "the restored ledger: {findings:?}");
    assert_eq!(
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations WHERE request_id = ANY($1)"#,
            &acked
        )
        .fetch_one(&restored)
        .await
        .unwrap(),
        2
    );
    restored.close().await;
    l.close().await;
}

/// A KEK lost without a backup (design 13.1): the instance can no longer unwrap what the active KEK
/// wrapped, so it must say so through readiness (`kek: active_not_loaded`) and stop being ready,
/// and the ledger, which holds no wrapped material, is untouched. Re-entering credentials and the
/// expiry of stored Responses are not asserted here.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn kek_loss_without_backup_makes_the_instance_not_ready_and_leaves_the_ledger() {
    let upstream = Upstream::start(std::time::Duration::ZERO).await;
    let gateway = Gateway::open_configured(
        "e2e_drills_kek_loss",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    let (status, request_id, body) = chat(gateway.port(), gateway.key()).await;
    assert_eq!(status, 200, "{body}");
    let acked = parse_request_ids(&request_id.unwrap()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while ledger_totals(gateway.pool()).await.spend_events < 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "the call never settled"
        );
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
    let before = ledger_totals(gateway.pool()).await;

    // The active KEK becomes one this instance does not hold.
    let changed = sqlx::query!("UPDATE kek_state SET active_kek_id = 'kek-lost' WHERE id = 1")
        .execute(gateway.pool())
        .await
        .unwrap()
        .rows_affected();
    assert_eq!(changed, 1, "the deployment has no kek_state row");
    let mut tx = gateway.pool().begin().await.unwrap();
    bump(&mut tx, &ConfigScope::Global).await.unwrap();
    tx.commit().await.unwrap();

    gateway
        .server()
        .wait_for_log(
            |line| line["message"] == "kek_active_not_loaded",
            std::time::Duration::from_secs(30),
        )
        .await
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let (status, body) = gateway.server().get("/health/ready").await.unwrap();
        if status == 503 && body.contains("active_not_loaded") {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "readiness never reported the lost KEK: {status} {body}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
    assert_eq!(ledger_totals(gateway.pool()).await, before);
    let findings = ledger_check(gateway.pool(), &acked, &[]).await.unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

/// The plaintext of a team data key is never stored or logged (design 5.3, 13.1): it is unwrapped
/// here with the test's own copy of the KEK, then looked for, in every encoding a dump or a log line
/// could hold, in the data of every table and in the output of the server.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_team_data_key_in_plaintext_is_in_no_table_and_no_log() {
    let test = "e2e::drills::a_team_data_key_in_plaintext_is_in_no_table_and_no_log";
    if !require_binary(test, &pg_tool("pg_dump"), "--version") {
        return;
    }
    let upstream = Upstream::start(std::time::Duration::ZERO).await;
    let gateway = Gateway::open_configured(
        "e2e_drills_dek_plaintext",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    // A stored Response is sealed under the team's data key, which creates it.
    let stored = LocalHttp::new(Duration::from_secs(60))
        .unwrap()
        .post(
            &format!("{}/v1/responses", gateway.server().base_url()),
            &[
                (
                    "authorization",
                    format!("Bearer {}", gateway.key()).as_str(),
                ),
                ("content-type", "application/json"),
            ],
            r#"{"model":"chat-main","input":"hi","store":true}"#,
        )
        .await
        .unwrap();
    assert_eq!(stored.status, 200, "{}", stored.text());
    let rows = sqlx::query!("SELECT wrapped_dek, kek_id FROM team_deks")
        .fetch_all(gateway.pool())
        .await
        .unwrap();
    assert!(!rows.is_empty(), "no team data key was created");

    let kek = base64::engine::general_purpose::STANDARD
        .decode(gateway.kek_material())
        .unwrap();
    let dump = Command::new(pg_tool("pg_dump"))
        .args(["--data-only", "--format=plain"])
        .arg(gateway.db().url())
        .output()
        .unwrap();
    assert!(
        dump.status.success(),
        "{}",
        String::from_utf8_lossy(&dump.stderr)
    );
    let dump = String::from_utf8_lossy(&dump.stdout).into_owned();
    let logs = gateway.server().output_text();
    for row in rows {
        // Control: the scan reads bytea content, the wrapped key is in the dump.
        assert!(
            dump.contains(&hex::encode(&row.wrapped_dek)),
            "the dump holds no bytea content"
        );
        let (nonce, body) = row.wrapped_dek.split_at(12);
        let cipher = aes_gcm::Aes256Gcm::new(aes_gcm::Key::<aes_gcm::Aes256Gcm>::from_slice(&kek));
        let dek = cipher
            .decrypt(
                aes_gcm::Nonce::from_slice(nonce),
                aes_gcm::aead::Payload {
                    msg: body,
                    aad: format!("litellm-dek-v1|{}", row.kek_id).as_bytes(),
                },
            )
            .unwrap();
        assert_eq!(dek.len(), 32);
        let forms = [
            hex::encode(&dek),
            hex::encode_upper(&dek),
            base64::engine::general_purpose::STANDARD.encode(&dek),
            base64::engine::general_purpose::STANDARD_NO_PAD.encode(&dek),
            base64::engine::general_purpose::URL_SAFE.encode(&dek),
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&dek),
        ];
        for form in forms {
            assert!(
                !dump.contains(&form),
                "a data key in plaintext is in the data of a table"
            );
            assert!(
                !logs.contains(&form),
                "a data key in plaintext is in the server output"
            );
        }
    }
}
