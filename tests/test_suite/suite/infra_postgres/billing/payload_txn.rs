//! The settlement transaction with a sealed event body (§8.19.8, D28): the body costs exactly
//! one more statement, written ahead of the account lock.

use jiff::{SignedDuration, Timestamp};
use litellm_domain::billing::SettlementBasis;
use litellm_domain::ids::{OperationId, TeamId};
use litellm_domain::limits::ScopeKind;
use litellm_ports::billing::{BillingRepo, Lease, SettleOutcome, SettlementBatch};
use litellm_ports::event_payloads::{PayloadRef, SealedPayload};
use litellm_test_suite::spans::SpanCapture;
use ulid::Ulid;

use super::{Ledger, Table, bounded, money, monthly, settlement, statement_counts};

/// A payload of opaque `bytes` bytes for the fixture team: the ledger never opens it.
pub(crate) fn sealed_for(l: &Ledger, bytes: usize) -> SealedPayload {
    SealedPayload {
        payload_ref: PayloadRef::new(Ulid::new()),
        team: TeamId::new(l.tenant.team),
        sealed: vec![7; bytes],
        redaction_version: 1,
        expires_at: Timestamp::now()
            .checked_add(SignedDuration::from_hours(7 * 24))
            .unwrap(),
    }
}

/// Admits and dispatches `count` operations of the fixture team under one lease.
pub(crate) async fn dispatched(l: &Ledger, count: usize) -> (Vec<OperationId>, Lease) {
    let mut ops = Vec::new();
    for _ in 0..count {
        let batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.30");
        ops.push(l.repo.admit(batch).await.unwrap().ops[0].id);
    }
    let lease = l
        .repo
        .dispatch(&ops, litellm_domain::ids::InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (ops, lease)
}

/// Settles each of `ops` authoritatively with its `payloads` entry attached.
pub(crate) async fn settle_with(
    l: &Ledger,
    ops: &[OperationId],
    lease: Lease,
    payloads: Vec<Option<SealedPayload>>,
) -> Result<Vec<SettleOutcome>, litellm_ports::billing::BillingError> {
    let items = ops
        .iter()
        .zip(payloads)
        .map(|(op, payload)| {
            let mut item = settlement(l, *op, money("0.10"), SettlementBasis::Authoritative);
            item.meta.payload = payload;
            item
        })
        .collect();
    let settled = l
        .repo
        .settle(SettlementBatch {
            release: Vec::new(),
            lease: Some(lease),
            items,
            effects: Vec::new(),
        })
        .await?;
    Ok(settled.items.into_iter().map(|i| i.outcome).collect())
}

fn parsed(counts: &(String, String)) -> (u64, u64) {
    (counts.0.parse().unwrap(), counts.1.parse().unwrap())
}

#[tokio::test]
async fn content_on_adds_exactly_one_statement_to_settlement() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("payload_txn_one_statement", 2).await;

        let (ops, lease) = dispatched(&l, 3).await;
        settle_with(&l, &ops, lease, vec![None, None, None])
            .await
            .unwrap();
        assert_eq!(l.count(Table::Outbox).await, 3);

        let (ops, lease) = dispatched(&l, 3).await;
        let payloads = ops.iter().map(|_| Some(sealed_for(&l, 512))).collect();
        settle_with(&l, &ops, lease, payloads).await.unwrap();

        let counts = statement_counts(&cap, "billing.settle_txn");
        assert_eq!(counts.len(), 2);
        let (off_total, off_after_lock) = parsed(&counts[0]);
        let (on_total, on_after_lock) = parsed(&counts[1]);
        assert_eq!(
            on_total,
            off_total + 1,
            "three payloads must be one statement"
        );
        assert_eq!(
            on_after_lock, off_after_lock,
            "the payload statement runs before the account lock"
        );

        let stored = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_payloads"#)
            .fetch_one(&l.pool)
            .await
            .unwrap();
        let referenced = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox o
                JOIN event_payloads p ON p.payload_ref = o.payload_ref
               WHERE o.kind = 'usage'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!((stored, referenced), (3, 3));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_settlement_without_content_writes_no_payload_and_no_reference() {
    bounded(async {
        let l = Ledger::open("payload_txn_none", 2).await;
        let (ops, lease) = dispatched(&l, 1).await;
        settle_with(&l, &ops, lease, vec![None]).await.unwrap();
        let stored = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_payloads"#)
            .fetch_one(&l.pool)
            .await
            .unwrap();
        let referenced = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE payload_ref IS NOT NULL"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!((stored, referenced), (0, 0));
        l.close().await;
    })
    .await;
}
