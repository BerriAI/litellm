//! `drill_probe ledger-check` over real ledgers: it must stay quiet on a consistent ledger and
//! name each way the RPO and reservation promises can be broken.

use litellm_domain::billing::SettlementBasis;
use litellm_domain::ids::{InstanceId, OperationId};
use litellm_domain::limits::ScopeKind;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::BillingRepo;
use litellm_test_suite::drill_probe::{LedgerFinding, ledger_check, parse_request_ids};
use serial_test::serial;
use ulid::Ulid;
use uuid::Uuid;

use crate::infra_postgres::billing::{Ledger, money, monthly, settle_item, settlement};

/// Admits one operation of the fixture tenant; its id and request id.
async fn admit(l: &Ledger) -> (OperationId, Uuid) {
    let budgets = vec![l.budget(ScopeKind::Team, monthly("10.00"))];
    let batch = l.batch(budgets, "0.50");
    let request = to_uuid(batch.request_id.ulid());
    let op = l.repo.admit(batch).await.unwrap().ops[0].id;
    (op, request)
}

/// Admits, dispatches and settles one operation; its id and request id.
async fn settled(l: &Ledger) -> (OperationId, Uuid) {
    let (op, request) = admit(l).await;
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
    (op, request)
}

#[test]
fn request_ids_are_parsed_from_the_response_header_form() {
    let id = Ulid::new();
    let text = format!("\nreq_{id}\n  \nreq_{id}\n");
    assert_eq!(
        parse_request_ids(&text).unwrap(),
        [to_uuid(id), to_uuid(id)]
    );
    assert!(parse_request_ids("req_not-a-ulid").is_err());
    assert!(
        parse_request_ids(&id.to_string()).is_err(),
        "no req_ prefix"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_consistent_ledger_has_no_findings() {
    let l = Ledger::open("drill_ledger_clean", 2).await;
    let (_, done) = settled(&l).await;
    // A reserved operation holds its reservation: the account total matches the held rows.
    admit(&l).await;
    assert_eq!(ledger_check(&l.pool, &[done], &[]).await.unwrap(), []);
    l.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ledger_check_flags_an_acked_request_without_a_ledger_row() {
    let l = Ledger::open("drill_ledger_missing", 2).await;
    let lost = to_uuid(Ulid::new());
    assert_eq!(
        ledger_check(&l.pool, &[lost], &[]).await.unwrap(),
        [LedgerFinding::AckedWithoutOperation { request_id: lost }]
    );
    l.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ledger_check_flags_an_acked_request_whose_operation_never_settled() {
    let l = Ledger::open("drill_ledger_open", 2).await;
    let (_, request) = admit(&l).await;
    assert_eq!(
        ledger_check(&l.pool, &[request], &[]).await.unwrap(),
        [LedgerFinding::AckedNotSettled {
            request_id: request,
            states: vec!["reserved".to_owned()],
        }]
    );
    l.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ledger_check_flags_a_double_settlement() {
    let l = Ledger::open("drill_ledger_double", 2).await;
    let (op, request) = settled(&l).await;
    sqlx::query!(
        "INSERT INTO spend_events (event_at, event_id, operation_id, request_id, attempt_index,
                part_index, slot, role, origin, org_id, team_id, resource_kind, resource_id,
                charge_policy, status, catalog_version_id, overrides_revision, cost, price_missing,
                detail, cost_breakdown)
         SELECT event_at, gen_random_uuid(), operation_id, request_id, attempt_index, part_index,
                slot, role, origin, org_id, team_id, resource_kind, resource_id, charge_policy,
                status, catalog_version_id, overrides_revision, cost, price_missing, detail,
                cost_breakdown
           FROM spend_events WHERE operation_id = $1",
        to_uuid(op.ulid())
    )
    .execute(&l.pool)
    .await
    .unwrap();
    let findings = ledger_check(&l.pool, &[request], &[]).await.unwrap();
    assert!(
        findings.contains(&LedgerFinding::DoubleSettlement {
            operation_id: to_uuid(op.ulid()),
            events: 2,
        }),
        "{findings:?}"
    );
    l.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ledger_check_flags_reservation_totals_that_disagree_with_the_held_rows() {
    let l = Ledger::open("drill_ledger_reserved", 2).await;
    let (op, _) = admit(&l).await;
    let account = sqlx::query_scalar!(
        "SELECT account_id FROM budget_reservations WHERE operation_id = $1 LIMIT 1",
        to_uuid(op.ulid())
    )
    .fetch_one(&l.pool)
    .await
    .unwrap();
    sqlx::query!(
        "UPDATE budget_accounts SET reserved = reserved + 1 WHERE id = $1",
        account
    )
    .execute(&l.pool)
    .await
    .unwrap();
    let findings = ledger_check(&l.pool, &[], &[]).await.unwrap();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        matches!(
            &findings[0],
            LedgerFinding::ReservedMismatch { account_id, .. } if *account_id == account
        ),
        "{findings:?}"
    );
    l.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ledger_check_flags_a_reservation_held_for_a_settled_operation() {
    let l = Ledger::open("drill_ledger_held", 2).await;
    let (op, _) = settled(&l).await;
    sqlx::query!(
        "UPDATE budget_reservations SET state = 'held', settled_amount = NULL WHERE operation_id = $1",
        to_uuid(op.ulid())
    )
    .execute(&l.pool)
    .await
    .unwrap();
    let findings = ledger_check(&l.pool, &[], &[]).await.unwrap();
    assert!(
        findings.contains(&LedgerFinding::HeldOnTerminalOperation {
            operation_id: to_uuid(op.ulid()),
            state: "settled".to_owned(),
        }),
        "{findings:?}"
    );
    l.close().await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn ledger_check_flags_only_the_uncertain_operations_the_drill_did_not_expect() {
    let l = Ledger::open("drill_ledger_uncertain", 2).await;
    let (op, request) = admit(&l).await;
    sqlx::query!(
        "UPDATE billing_operations
            SET state = 'uncertain', dispatched_at = clock_timestamp(), lease_owner = NULL, lease_until = NULL
          WHERE id = $1",
        to_uuid(op.ulid())
    )
    .execute(&l.pool)
    .await
    .unwrap();
    let unexpected = ledger_check(&l.pool, &[], &[]).await.unwrap();
    assert!(
        unexpected.contains(&LedgerFinding::UnexpectedUncertain {
            operation_id: to_uuid(op.ulid()),
            request_id: request,
        }),
        "{unexpected:?}"
    );
    let expected = ledger_check(&l.pool, &[request], &[request]).await.unwrap();
    assert!(
        expected
            .iter()
            .all(|finding| !matches!(finding, LedgerFinding::UnexpectedUncertain { .. })),
        "an expected uncertain operation is not a finding: {expected:?}"
    );
    l.close().await;
}
