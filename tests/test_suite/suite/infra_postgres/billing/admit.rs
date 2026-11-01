//! Admission, dispatch and settlement transactions (§8.2, §8.7, D3–D6, D22; adr_007 §1).

use jiff::Timestamp;
use litellm_app::billing::Billing;
use litellm_domain::billing::{BillingEvent, BillingOpState, ChargePolicy, SettlementBasis};
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::ids::{DeploymentId, InstanceId, OperationId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::Money;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::billing::refresh_limit_copies;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{
    AdmitError, BillingError, BillingRepo, Lease, SettleItem, SettleOutcome, SettlementBatch,
};
use litellm_test_suite::spans::SpanCapture;
use litellm_test_suite::tenant::TenantFixture;
use ulid::Ulid;

use super::{LEASE_TTL, Ledger, Table, bounded, dec, money, monthly};

/// `(db.statements, db.statements_after_lock)` of every closed span `name`, in closing order.
fn statement_counts(cap: &SpanCapture, name: &str) -> Vec<(String, String)> {
    cap.closed(name)
        .into_iter()
        .map(|fields| {
            (
                fields["db.statements"].clone(),
                fields["db.statements_after_lock"].clone(),
            )
        })
        .collect()
}

/// An authoritative settlement of `gpt-4o` with 1000 uncached input and 100 output tokens,
/// priced by the domain `apply` against the real embedded catalog entry.
fn gpt4o_settlement(l: &Ledger, op: OperationId, event_at: Timestamp) -> SettleItem {
    let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    let entry = doc.entry("gpt-4o").unwrap();
    let usage = Usage {
        input_uncached: 1000,
        output_text: 100,
        ..Usage::default()
    };
    let cost = apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &usage,
        &PricingContext {
            at: event_at,
            explicit_cache: false,
            price_version: l.price,
        },
    )
    .unwrap();
    assert!(cost.is_complete() && cost.total > Money::ZERO);
    SettleItem {
        op,
        event: BillingEvent::Settle {
            basis: SettlementBasis::Authoritative,
        },
        usage_detail: UsageDetail::Llm {
            requested_group: l.group,
            served_group: l.group,
            deployment: DeploymentId::new(Ulid::new()),
            provider: "openai".to_owned(),
            usage,
            cache_hit: false,
        },
        cost,
        evidence: None,
    }
}

#[tokio::test]
async fn admit_creates_reserved_operation_and_reservations() {
    bounded(async {
        let l = Ledger::open("billing_admit_creates", 2).await;
        let batch = l.batch(
            vec![
                l.budget(ScopeKind::Key, monthly("10.00")),
                l.budget(ScopeKind::Team, monthly("10.00")),
            ],
            "0.50",
        );
        let admitted = l.repo.admit(batch).await.unwrap();
        assert_eq!(admitted.ops.len(), 1);
        let op = &admitted.ops[0];
        assert!(!op.replayed);
        let month = l.current_month().await;
        for kind in [ScopeKind::Key, ScopeKind::Team] {
            let accounts = l.accounts(kind, &l.scope(kind).id).await;
            assert_eq!(accounts.len(), 1);
            assert_eq!(accounts[0].0, month);
            assert_eq!(accounts[0].1, dec("0.50"));
            assert_eq!(accounts[0].2, dec("0"));
            assert_eq!(accounts[0].3, Some(dec("10.00")));
        }
        let held = sqlx::query!(
            "SELECT amount, state FROM budget_reservations WHERE operation_id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(held.len(), 2);
        assert!(
            held.iter()
                .all(|r| r.state == "held" && r.amount == dec("0.50"))
        );
        let row = sqlx::query!(
            r#"SELECT state, event_at = period_anchor AS "same!",
                      (extract(epoch FROM event_at) * 1000000)::bigint AS "event_at_us!"
                 FROM billing_operations WHERE id = $1"#,
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(row.state, "reserved");
        assert!(row.same);
        assert_eq!(row.event_at_us, op.event_at.as_microsecond());
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn admit_statement_counts_match_adr_007() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_statement_counts", 2).await;
        let budgets = vec![
            l.budget(ScopeKind::Key, monthly("10.00")),
            l.budget(ScopeKind::Team, monthly("10.00")),
        ];
        let admitted = l.repo.admit(l.batch(budgets, "0.50")).await.unwrap();
        l.repo.admit(l.batch(Vec::new(), "0.50")).await.unwrap();
        let op = &admitted.ops[0];
        let dispatched = l
            .repo
            .dispatch(&[op.id], InstanceId::new(Ulid::new()))
            .await
            .unwrap();
        l.repo
            .settle(SettlementBatch {
                lease: Some(dispatched.lease),
                items: vec![gpt4o_settlement(&l, op.id, op.event_at)],
            })
            .await
            .unwrap();
        let pair = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(
            statement_counts(&cap, "billing.admit_txn"),
            vec![pair("5", "1"), pair("2", "0")]
        );
        assert_eq!(
            statement_counts(&cap, "billing.dispatch_txn"),
            vec![pair("2", "0")]
        );
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn"),
            vec![pair("5", "2")]
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn replayed_admission_reserves_nothing() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_replayed_admission", 2).await;
        let batch = l.batch(
            vec![
                l.budget(ScopeKind::Key, monthly("10.00")),
                l.budget(ScopeKind::Team, monthly("10.00")),
            ],
            "0.50",
        );
        let first = l.repo.admit(batch.clone()).await.unwrap();
        let again = l.repo.admit(batch).await.unwrap();
        assert_eq!(again.ops.len(), 1);
        assert!(again.ops[0].replayed);
        assert_eq!(again.ops[0].id, first.ops[0].id);
        assert_eq!(again.ops[0].event_at, first.ops[0].event_at);
        assert_eq!(l.reserved(ScopeKind::Key).await, dec("0.50"));
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.50"));
        assert_eq!(l.count(Table::Operations).await, 1);
        assert_eq!(l.count(Table::Reservations).await, 2);
        assert_eq!(
            statement_counts(&cap, "billing.admit_txn")[1],
            ("2".to_owned(), "0".to_owned())
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn budget_exceeded_rolls_back_everything() {
    bounded(async {
        let l = Ledger::open("billing_budget_exceeded", 2).await;
        l.repo
            .admit(l.batch(vec![l.budget(ScopeKind::Key, monthly("10.00"))], "0.20"))
            .await
            .unwrap();
        let err = l
            .repo
            .admit(l.batch(
                vec![
                    l.budget(ScopeKind::Key, monthly("10.00")),
                    l.budget(ScopeKind::Team, monthly("0.30")),
                ],
                "0.50",
            ))
            .await
            .unwrap_err();
        assert_eq!(
            err,
            AdmitError::BudgetExceeded {
                scope: l.scope(ScopeKind::Team),
                available: money("0.30"),
            }
        );
        assert_eq!(l.count(Table::Operations).await, 1);
        assert_eq!(l.count(Table::Reservations).await, 1);
        assert_eq!(l.reserved(ScopeKind::Key).await, dec("0.20"));
        assert!(
            l.accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
                .await
                .is_empty()
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn metered_only_does_not_touch_accounts() {
    bounded(async {
        let l = Ledger::open("billing_metered_only", 2).await;
        let mut batch = l.batch(
            vec![
                l.budget(ScopeKind::Key, monthly("10.00")),
                l.budget(ScopeKind::Team, monthly("10.00")),
            ],
            "0.50",
        );
        batch.ops[0].charge = ChargePolicy::MeteredOnly;
        let admitted = l.repo.admit(batch).await.unwrap();
        assert!(!admitted.ops[0].replayed);
        assert_eq!(l.count(Table::Reservations).await, 0);
        assert_eq!(l.count(Table::Accounts).await, 0);
        let charge = sqlx::query_scalar!(
            "SELECT charge_policy FROM billing_operations WHERE id = $1",
            to_uuid(admitted.ops[0].id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(charge, "metered_only");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn refresh_limit_copies_updates_current_period_accounts() {
    bounded(async {
        let l = Ledger::open("billing_refresh_limit_copies", 2).await;
        let team = l.scope(ScopeKind::Team);
        l.repo
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("1.00"))], "0.10"))
            .await
            .unwrap();
        let other = TenantFixture::insert_org_team_key(&l.pool).await.unwrap();
        let other_team = super::scope_of(other, ScopeKind::Team);
        let mut batch = l.batch(Vec::new(), "0.10");
        batch.attribution = l.attribution(other);
        batch.budgets = vec![litellm_ports::billing::BudgetScope {
            scope: other_team.clone(),
            budget: monthly("1.00"),
            policy_version: 1,
        }];
        l.repo.admit(batch).await.unwrap();

        let mut tx = l.pool.begin().await.unwrap();
        let updated = refresh_limit_copies(&mut tx, &team, Some(monthly("0.50")), 2)
            .await
            .unwrap();
        tx.commit().await.unwrap();
        assert_eq!(updated, 1);
        let mine = l.accounts(ScopeKind::Team, &team.id).await;
        assert_eq!((mine[0].3, mine[0].4), (Some(dec("0.50")), 2));
        assert_eq!(mine[0].1, dec("0.10"));
        let theirs = l.accounts(ScopeKind::Team, &other_team.id).await;
        assert_eq!((theirs[0].3, theirs[0].4), (Some(dec("1.00")), 1));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn dispatch_then_settle_authoritative() {
    bounded(async {
        let l = Ledger::open("billing_dispatch_settle", 2).await;
        let billing = Billing::new(l.repo.clone());
        let admitted = billing
            .admit(l.batch(
                vec![
                    l.budget(ScopeKind::Key, monthly("10.00")),
                    l.budget(ScopeKind::Team, monthly("10.00")),
                ],
                "0.50",
            ))
            .await
            .unwrap();
        let op = &admitted.ops[0];
        let owner = InstanceId::new(Ulid::new());
        let dispatched = billing.dispatch(&[op.id], owner).await.unwrap();
        assert_eq!(
            dispatched.lease,
            Lease {
                owner,
                generation: 1
            }
        );
        let lease = sqlx::query!(
            r#"SELECT state, lease_generation, lease_owner,
                      (extract(epoch FROM lease_until - dispatched_at) * 1000000)::bigint
                        AS "ttl_us!",
                      (extract(epoch FROM lease_until) * 1000000)::bigint AS "until_us!"
                 FROM billing_operations WHERE id = $1"#,
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(lease.state, "dispatched");
        assert_eq!(lease.lease_generation, 1);
        assert_eq!(lease.lease_owner, Some(to_uuid(owner.ulid())));
        assert_eq!(
            lease.ttl_us,
            i64::try_from(LEASE_TTL.as_micros()).unwrap()
        );
        assert_eq!(lease.until_us, dispatched.lease_until.as_microsecond());

        let item = gpt4o_settlement(&l, op.id, op.event_at);
        let a = item.cost.total;
        let outcome = billing
            .settle_one(Some(dispatched.lease), item)
            .await
            .unwrap();
        assert_eq!(
            outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: a
            }
        );
        for kind in [ScopeKind::Key, ScopeKind::Team] {
            let accounts = l.accounts(kind, &l.scope(kind).id).await;
            assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), a.amount()));
        }
        let ev = sqlx::query!(
            r#"SELECT e.cost, e.status, e.settlement_basis, e.event_at = o.event_at AS "same!",
                      e.event_id = o.event_id AS "same_id!"
                 FROM spend_events e JOIN billing_operations o ON o.id = e.operation_id"#
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(ev.len(), 1);
        assert!(ev[0].same && ev[0].same_id);
        assert_eq!(ev[0].cost, a.amount());
        assert_eq!(ev[0].settlement_basis.as_deref(), Some("authoritative"));
        let op_row = sqlx::query!(
            "SELECT state, settlement_basis, settled_amount FROM billing_operations WHERE id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(op_row.state, "settled");
        assert_eq!(op_row.settled_amount, Some(a.amount()));
        let held = sqlx::query_scalar!(
            "SELECT count(*) FROM budget_reservations WHERE state = 'settled' AND settled_amount = $1",
            a.amount()
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(held, Some(2));

        assert_eq!(l.count(Table::Rollups).await, 3 * 2);
        let org_month = sqlx::query!(
            "SELECT cost, input_tokens, output_tokens, requests, provider FROM spend_rollups
              WHERE scope_type = 'org' AND scope_id = $1 AND period_type = 'month'",
            l.tenant.org.to_string()
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(org_month.cost, a.amount());
        assert_eq!(org_month.input_tokens, 1000);
        assert_eq!(org_month.output_tokens, 100);
        assert_eq!(org_month.requests, 1);
        assert_eq!(org_month.provider, "openai");
        let outbox = sqlx::query!("SELECT kind, metadata FROM event_outbox")
            .fetch_all(&l.pool)
            .await
            .unwrap();
        assert_eq!(outbox.len(), 1);
        assert_eq!(outbox[0].kind, "usage");
        assert_eq!(
            outbox[0].metadata["operation_id"],
            serde_json::json!(op.id.to_string())
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn duplicate_settle_is_existing() {
    bounded(async {
        let l = Ledger::open("billing_duplicate_settle", 2).await;
        let billing = Billing::new(l.repo.clone());
        let admitted = billing
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.50"))
            .await
            .unwrap();
        let op = &admitted.ops[0];
        let lease = billing
            .dispatch(&[op.id], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        let item = gpt4o_settlement(&l, op.id, op.event_at);
        let a = item.cost.total;
        billing.settle_one(Some(lease), item.clone()).await.unwrap();
        let counts = [
            l.count(Table::SpendEvents).await,
            l.count(Table::Rollups).await,
            l.count(Table::Outbox).await,
        ];
        let again = billing.settle_one(Some(lease), item).await.unwrap();
        assert_eq!(
            again,
            SettleOutcome::Existing {
                state: BillingOpState::Settled,
                amount: Some(a)
            }
        );
        assert_eq!(
            [
                l.count(Table::SpendEvents).await,
                l.count(Table::Rollups).await,
                l.count(Table::Outbox).await,
            ],
            counts
        );
        assert_eq!(counts, [1, 3 * 2, 1]);
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), a.amount()));
        let org_month = sqlx::query_scalar!(
            "SELECT cost FROM spend_rollups
              WHERE scope_type = 'org' AND scope_id = $1 AND period_type = 'month'",
            l.tenant.org.to_string()
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(org_month, a.amount());
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn stale_generation_is_rejected() {
    bounded(async {
        let l = Ledger::open("billing_stale_generation", 2).await;
        let admitted = l
            .repo
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.50"))
            .await
            .unwrap();
        let op = &admitted.ops[0];
        let owner = InstanceId::new(Ulid::new());
        l.repo.dispatch(&[op.id], owner).await.unwrap();
        let err = l
            .repo
            .settle(SettlementBatch {
                lease: Some(Lease {
                    owner,
                    generation: 0,
                }),
                items: vec![gpt4o_settlement(&l, op.id, op.event_at)],
            })
            .await
            .unwrap_err();
        assert_eq!(
            err,
            BillingError::StaleGeneration {
                presented: 0,
                current: 1
            }
        );
        let state = sqlx::query_scalar!(
            "SELECT state FROM billing_operations WHERE id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(state, "dispatched");
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        assert_eq!(l.count(Table::Outbox).await, 0);
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.50"));
        l.close().await;
    })
    .await;
}
