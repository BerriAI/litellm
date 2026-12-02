//! Backup and restore (design §13.1): a logical dump of a ledger restored into a fresh database
//! must hold the same operations, budget accounts, rollups and schema hash, and the restored
//! ledger must pass the drill ledger check. Point-in-time recovery is a runbook (isolated replica,
//! WAL and timeline kept, maintenance mode until the gate is checked), see `docs/release/dr-drills.md`;
//! its programmatic half is the maintenance switch and the idempotent import, covered by
//! `server::p10_maintenance`. The loss of a KEK is listed in the live acceptance register.

use std::process::Command;

use litellm_domain::billing::SettlementBasis;
use litellm_domain::ids::{InstanceId, OperationId};
use litellm_domain::limits::ScopeKind;
use litellm_ports::billing::BillingRepo;
use litellm_test_suite::dist_dir;
use litellm_test_suite::drill_probe::{ledger_check, parse_request_ids};
use litellm_test_suite::pg::TestDb;
use rust_decimal::Decimal;
use serial_test::serial;
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use super::support::{ledger_totals, require_binary};
use crate::infra_postgres::billing::{Ledger, money, monthly, settle_item, settlement};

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
    if !require_binary(test, "pg_dump", "--version")
        || !require_binary(test, "pg_restore", "--version")
    {
        return;
    }
    let l = Ledger::open("e2e_drills_backup_source", 2).await;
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
    let out = Command::new("pg_dump")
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
    let out = Command::new("pg_restore")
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
