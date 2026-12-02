//! The turn-boundary transaction of a realtime session on real PostgreSQL (design §4.2 Session
//! shape, §8.18.5.2; plan P4 Task 10): turn N settles, turn N + 1 is admitted and dispatched, or
//! nothing happens at all.

use litellm_domain::billing::{BillingOpState, ChargePolicy, SettlementBasis};
use litellm_domain::ids::{InstanceId, OperationId, RequestId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::Money;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, ArmedTurn, BillingError, BillingRepo, BudgetScope, Lease,
    PeriodAnchor, SettlementBatch,
};
use litellm_test_suite::spans::SpanCapture;
use ulid::Ulid;

use super::{Ledger, Table, bounded, dec, monthly, settlement};

fn team_budget(l: &Ledger, hard: &str) -> Vec<BudgetScope> {
    vec![l.budget(ScopeKind::Team, monthly(hard))]
}

fn nothing() -> SettlementBatch {
    SettlementBatch {
        lease: None,
        items: Vec::new(),
        release: Vec::new(),
        effects: Vec::new(),
    }
}

/// The turn `part` of the session `request`.
fn turn(l: &Ledger, request: RequestId, part: u32, bound: &str, hard: &str) -> AdmissionBatch {
    let mut op = l.op(request, 0, bound, ChargePolicy::Billable);
    op.key.part_index = part;
    AdmissionBatch {
        request_id: request,
        anchor: PeriodAnchor::Transaction,
        attribution: l.attribution(l.tenant),
        budgets: team_budget(l, hard),
        ops: vec![op],
        effects: Vec::new(),
    }
}

fn session() -> RequestId {
    RequestId::from_ulid(Ulid::new())
}

fn owner() -> InstanceId {
    InstanceId::new(Ulid::new())
}

async fn arm(l: &Ledger, batch: AdmissionBatch) -> ArmedTurn {
    l.repo
        .settle_and_arm(nothing(), batch, owner())
        .await
        .unwrap()
}

fn settle_turn(l: &Ledger, op: OperationId, lease: Lease, cost: &str) -> SettlementBatch {
    SettlementBatch {
        lease: Some(lease),
        items: vec![settlement(
            l,
            op,
            Money::new(dec(cost)),
            SettlementBasis::Authoritative,
        )],
        release: Vec::new(),
        effects: Vec::new(),
    }
}

/// The transaction id that wrote the current version of `op`'s row.
async fn writer(l: &Ledger, op: OperationId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT xmin::text::bigint AS "xid!" FROM billing_operations WHERE id = $1"#,
        to_uuid(op.ulid())
    )
    .fetch_one(&l.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn settle_and_arm_is_one_pg_transaction() {
    bounded(async {
        let l = Ledger::open("billing_settle_and_arm_one", 2).await;
        let request = session();
        let first = arm(&l, turn(&l, request, 0, "0.40", "10.00")).await;
        let op0 = first.admitted.ops[0].id;
        assert_eq!(l.state(op0).await, "dispatched");
        assert!(first.settled.items.is_empty());

        let second = l
            .repo
            .settle_and_arm(
                settle_turn(&l, op0, first.dispatched.lease, "0.25"),
                turn(&l, request, 1, "0.40", "10.00"),
                owner(),
            )
            .await
            .unwrap();
        let op1 = second.admitted.ops[0].id;
        assert_eq!(l.state(op0).await, "settled");
        assert_eq!(l.state(op1).await, "dispatched");
        assert_eq!(second.settled.items.len(), 1);
        assert_eq!(
            writer(&l, op0).await,
            writer(&l, op1).await,
            "the settlement of turn 0 and the armed turn 1 are written by one transaction"
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn separate_settle_and_admit_are_separate_transactions() {
    bounded(async {
        let l = Ledger::open("billing_settle_and_arm_control", 2).await;
        let request = session();
        let first = arm(&l, turn(&l, request, 0, "0.40", "10.00")).await;
        let op0 = first.admitted.ops[0].id;
        l.repo
            .settle(settle_turn(&l, op0, first.dispatched.lease, "0.25"))
            .await
            .unwrap();
        let next = l
            .repo
            .admit(turn(&l, request, 1, "0.40", "10.00"))
            .await
            .unwrap();
        assert_ne!(
            writer(&l, op0).await,
            writer(&l, next.ops[0].id).await,
            "the control: two calls are two transactions, so the xmin comparison can tell"
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn settle_and_arm_rolls_back_settlement_when_next_admission_fails() {
    bounded(async {
        let l = Ledger::open("billing_settle_and_arm_rollback", 2).await;
        let request = session();
        let first = arm(&l, turn(&l, request, 0, "4.00", "10.00")).await;
        let op0 = first.admitted.ops[0].id;
        let operations = l.count(Table::Operations).await;
        let events = l.count(Table::SpendEvents).await;
        let reserved = l.reserved(ScopeKind::Team).await;

        let refused = l
            .repo
            .settle_and_arm(
                settle_turn(&l, op0, first.dispatched.lease, "1.00"),
                turn(&l, request, 1, "100.00", "10.00"),
                owner(),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(refused, AdmitError::BudgetExceeded { .. }),
            "{refused:?}"
        );
        assert_eq!(l.state(op0).await, "dispatched", "turn 0 is not settled");
        assert_eq!(
            l.count(Table::Operations).await,
            operations,
            "turn 1 does not exist"
        );
        assert_eq!(
            l.count(Table::SpendEvents).await,
            events,
            "no spend event was written"
        );
        assert_eq!(
            l.reserved(ScopeKind::Team).await,
            reserved,
            "the reservation is unchanged"
        );
        let state: BillingOpState = l.state(op0).await.parse().unwrap();
        assert_eq!(state, BillingOpState::Dispatched);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn settle_and_arm_rolls_back_admission_when_settlement_fails() {
    bounded(async {
        let l = Ledger::open("billing_settle_and_arm_stale", 2).await;
        let request = session();
        let first = arm(&l, turn(&l, request, 0, "0.40", "10.00")).await;
        let op0 = first.admitted.ops[0].id;
        let stale = Lease {
            owner: first.dispatched.lease.owner,
            generation: first.dispatched.lease.generation + 7,
        };
        let operations = l.count(Table::Operations).await;
        let refused = l
            .repo
            .settle_and_arm(
                settle_turn(&l, op0, stale, "0.25"),
                turn(&l, request, 1, "0.40", "10.00"),
                owner(),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(
                refused,
                AdmitError::Billing(BillingError::StaleGeneration { .. })
            ),
            "{refused:?}"
        );
        assert_eq!(l.state(op0).await, "dispatched");
        assert_eq!(
            l.count(Table::Operations).await,
            operations,
            "turn 1 does not exist"
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_settlement_frees_the_budget_the_next_turn_needs() {
    bounded(async {
        let l = Ledger::open("billing_settle_and_arm_frees", 2).await;
        let request = session();
        let first = arm(&l, turn(&l, request, 0, "0.80", "1.00")).await;
        let op0 = first.admitted.ops[0].id;
        let alone = l
            .repo
            .admit(turn(&l, session(), 0, "0.80", "1.00"))
            .await
            .unwrap_err();
        assert!(
            matches!(alone, AdmitError::BudgetExceeded { .. }),
            "{alone:?}"
        );

        let second = l
            .repo
            .settle_and_arm(
                settle_turn(&l, op0, first.dispatched.lease, "0.10"),
                turn(&l, request, 1, "0.80", "1.00"),
                owner(),
            )
            .await
            .unwrap();
        assert_eq!(l.state(second.admitted.ops[0].id).await, "dispatched");
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.80"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_turn_to_arm_needs_an_operation() {
    bounded(async {
        let l = Ledger::open("billing_settle_and_arm_empty", 2).await;
        let mut batch = turn(&l, session(), 0, "0.10", "1.00");
        batch.ops.clear();
        let refused = l
            .repo
            .settle_and_arm(nothing(), batch, owner())
            .await
            .unwrap_err();
        assert!(
            matches!(refused, AdmitError::InvalidBatch(_)),
            "{refused:?}"
        );
        l.close().await;
    })
    .await;
}

/// adr_007 §5 measures G4 from the raw `billing.session_turn_txn` spans: the turn boundary ends
/// exactly one such span and no span of the separate settle or admit transactions.
#[tokio::test]
async fn settle_and_arm_ends_one_session_turn_span_with_statement_counts() {
    bounded(async {
        let l = Ledger::open("billing_settle_and_arm_span", 2).await;
        let request = session();
        let first = arm(&l, turn(&l, request, 0, "0.40", "10.00")).await;
        let op0 = first.admitted.ops[0].id;
        let cap = SpanCapture::install();
        l.repo
            .settle_and_arm(
                settle_turn(&l, op0, first.dispatched.lease, "0.25"),
                turn(&l, request, 1, "0.40", "10.00"),
                owner(),
            )
            .await
            .unwrap();
        let spans = cap.closed("billing.session_turn_txn");
        assert_eq!(spans.len(), 1);
        assert!(spans[0].contains_key("db.statements"), "{spans:?}");
        assert!(cap.closed("billing.admit_txn").is_empty());
        assert!(cap.closed("billing.settle_txn").is_empty());
        l.close().await;
    })
    .await;
}
