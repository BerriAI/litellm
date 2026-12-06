//! Every P2 `BillingRepo` transition (§8.7.1), the soft-budget alerts (D21), contract overage
//! (R8), budget adjustments (§8.11.3) and the period rules of admission and settlement (D6).

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use futures_util::future::join_all;
use jiff::Timestamp;
use jiff::civil::Date;
use litellm_domain::billing::{
    AttachedRole, BillingEvent, BillingOpState, ChargePolicy, OperationRole, SettlementBasis,
    SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::{CostBreakdown, CostLine};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::meter::{Meter, OutputUnit, TokenKind};
use litellm_domain::ids::{
    ContainerId, DeploymentId, GuardrailId, InstanceId, OperationId, RequestId, UserId,
};
use litellm_domain::limits::account::AccountKey;
use litellm_domain::limits::{Budget, BudgetPeriod, ScopeKind};
use litellm_domain::money::{Money, Quantity, UnitPrice};
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_postgres::billing::{LimitCopy, refresh_limit_copies};
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_ports::billing::{
    Accrual, AdmitError, AdmittedOp, BillingError, BillingRepo, BudgetScope, Lease, PeriodAnchor,
    ReservationReason, SettleItem, SettleOutcome, SettledItem, SettlementBatch,
};
use litellm_test_suite::billing::backdate_admitted_operation;
use litellm_test_suite::spans::SpanCapture;
use rust_decimal::Decimal;
use ulid::Ulid;

use super::{
    Ledger, Table, bounded, counted, dec, gpt4o_cost, llm_detail, money, monthly, settlement,
    statement_counts,
};

/// Admits a one-operation batch of a new request and returns its operation.
async fn admit_one(l: &Ledger, budgets: Vec<BudgetScope>, bound: &str) -> AdmittedOp {
    let admitted = l.repo.admit(l.batch(budgets, bound)).await.unwrap();
    admitted.ops[0].clone()
}

async fn dispatch(l: &Ledger, op: OperationId) -> Lease {
    l.repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease
}

async fn settle_one(l: &Ledger, lease: Option<Lease>, item: SettleItem) -> SettleOutcome {
    let settled = l
        .repo
        .settle(SettlementBatch {
            effects: Vec::new(),
            release: Vec::new(),
            lease,
            items: vec![item],
        })
        .await
        .unwrap();
    settled.items[0].outcome
}

/// Admits `amount` on `budgets`, dispatches it and settles exactly `amount` (authoritative).
async fn spend(l: &Ledger, budgets: Vec<BudgetScope>, amount: &str) -> OperationId {
    let op = admit_one(l, budgets, amount).await;
    let lease = dispatch(l, op.id).await;
    let outcome = settle_one(
        l,
        Some(lease),
        settlement(l, op.id, money(amount), SettlementBasis::Authoritative),
    )
    .await;
    assert_eq!(
        outcome,
        SettleOutcome::Applied {
            state: BillingOpState::Settled,
            amount: money(amount)
        }
    );
    op.id
}

/// A dispatched operation of `deployment` settled as `Unknown`: uncertain, reservation kept.
async fn uncertain_op(
    l: &Ledger,
    budgets: Vec<BudgetScope>,
    bound: &str,
    deployment: DeploymentId,
) -> (OperationId, Lease) {
    let mut batch = l.batch(budgets, bound);
    batch.ops[0].deployment = Some(deployment);
    let op = l.repo.admit(batch).await.unwrap().ops[0].id;
    let lease = dispatch(l, op).await;
    let mut item = settlement(l, op, Money::ZERO, SettlementBasis::Unknown);
    item.usage_detail = llm_detail(l, deployment, Usage::default());
    assert_eq!(
        settle_one(l, Some(lease), item).await,
        SettleOutcome::Applied {
            state: BillingOpState::Uncertain,
            amount: Money::ZERO
        }
    );
    (op, lease)
}

async fn backlog(l: &Ledger, deployment: DeploymentId) -> Option<i64> {
    sqlx::query_scalar!(
        "SELECT uncertain_count FROM billing_backlog WHERE org_id = $1 AND deployment_id = $2",
        to_uuid(l.tenant.org),
        to_uuid(deployment.ulid())
    )
    .fetch_optional(&l.pool)
    .await
    .unwrap()
}

/// `(state, amount)` of every reservation of `op`.
async fn reservations(l: &Ledger, op: OperationId) -> Vec<(String, Decimal)> {
    sqlx::query!(
        "SELECT state, amount FROM budget_reservations WHERE operation_id = $1 ORDER BY account_id",
        to_uuid(op.ulid())
    )
    .fetch_all(&l.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| (r.state, r.amount))
    .collect()
}

fn team_budget(l: &Ledger, hard: &str) -> Vec<BudgetScope> {
    vec![l.budget(ScopeKind::Team, monthly(hard))]
}

/// The first instant of PostgreSQL's previous UTC month minus one second (its last second).
async fn last_second_of_previous_month(l: &Ledger) -> Timestamp {
    let us = sqlx::query_scalar!(
        r#"SELECT (extract(epoch FROM date_trunc('month', now() AT TIME ZONE 'UTC')
                                      AT TIME ZONE 'UTC') * 1000000)::bigint - 1000000
             AS "us!""#
    )
    .fetch_one(&l.pool)
    .await
    .unwrap();
    ts_from_micros(us).unwrap()
}

#[tokio::test]
async fn rebound_increases_reservation_or_fails_unchanged() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_rebound", 2).await;
        let op = admit_one(&l, team_budget(&l, "1.00"), "0.10").await;
        let mut bound = l.op(
            RequestId::from_ulid(Ulid::new()),
            0,
            "0.30",
            ChargePolicy::Billable,
        );
        l.repo
            .rebound(op.id, bound.bound.clone(), None)
            .await
            .unwrap();
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.30"));
        assert_eq!(
            reservations(&l, op.id).await,
            vec![("held".to_owned(), dec("0.30"))]
        );
        admit_one(&l, team_budget(&l, "1.00"), "0.60").await;
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.90"));

        bound.bound.amount = money("0.50");
        let err = l
            .repo
            .rebound(op.id, bound.bound.clone(), None)
            .await
            .unwrap_err();
        assert_eq!(
            err,
            AdmitError::BudgetExceeded {
                scope: l.scope(ScopeKind::Team),
                available: money("0.10"),
            }
        );
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.90"));
        assert_eq!(
            reservations(&l, op.id).await,
            vec![("held".to_owned(), dec("0.30"))]
        );
        let upper = sqlx::query_scalar!(
            "SELECT upper_bound FROM billing_operations WHERE id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(upper, dec("0.30"));
        assert_eq!(l.state(op.id).await, "reserved");
        assert_eq!(
            statement_counts(&cap, "billing.rebound_txn"),
            vec![counted(4, 1), counted(3, 0)]
        );

        // A final operation cannot be rebound.
        let lease = dispatch(&l, op.id).await;
        settle_one(
            &l,
            Some(lease),
            settlement(&l, op.id, money("0.10"), SettlementBasis::Authoritative),
        )
        .await;
        bound.bound.amount = money("0.40");
        assert_eq!(
            l.repo
                .rebound(op.id, bound.bound, Some(lease))
                .await
                .unwrap_err(),
            AdmitError::Billing(BillingError::InvalidTransition {
                from: "settled",
                event: "rebound"
            })
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn cache_hit_settles_zero_proven() {
    bounded(async {
        let l = Ledger::open("billing_cache_hit", 2).await;
        let op = admit_one(&l, team_budget(&l, "1.00"), "0.40").await;
        let mut item = settlement(&l, op.id, Money::ZERO, SettlementBasis::Authoritative);
        item.event = BillingEvent::CacheHitSettle;
        assert_eq!(
            settle_one(&l, None, item).await,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: Money::ZERO
            }
        );
        let row = sqlx::query!(
            "SELECT state, settlement_basis, settled_amount FROM billing_operations WHERE id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(row.state, "settled");
        assert_eq!(row.settlement_basis.as_deref(), Some("proven_zero"));
        assert_eq!(row.settled_amount, Some(dec("0")));
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0"));
        assert_eq!(
            reservations(&l, op.id).await,
            vec![("settled".to_owned(), dec("0.40"))]
        );
        let cost = sqlx::query_scalar!(
            "SELECT cost FROM spend_events WHERE operation_id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(cost, dec("0"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn abort_before_dispatch_releases() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_abort_before_dispatch", 2).await;
        let a = admit_one(&l, team_budget(&l, "1.00"), "0.30").await;
        let b = admit_one(&l, team_budget(&l, "1.00"), "0.20").await;
        let aborted = l.repo.abort_before_dispatch(&[a.id, b.id]).await.unwrap();
        let cancelled = SettleOutcome::Applied {
            state: BillingOpState::Cancelled,
            amount: Money::ZERO,
        };
        assert_eq!(
            aborted.items,
            vec![
                SettledItem {
                    op: a.id,
                    outcome: cancelled
                },
                SettledItem {
                    op: b.id,
                    outcome: cancelled
                }
            ]
        );
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0"));
        for op in [a.id, b.id] {
            assert_eq!(l.state(op).await, "cancelled");
            assert!(
                reservations(&l, op)
                    .await
                    .iter()
                    .all(|(state, _)| state == "released")
            );
        }
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        assert_eq!(l.count(Table::Outbox).await, 0);
        assert_eq!(
            statement_counts(&cap, "billing.abort_txn"),
            vec![counted(4, 1)]
        );

        let again = l.repo.abort_before_dispatch(&[a.id]).await.unwrap();
        assert_eq!(
            again.items[0].outcome,
            SettleOutcome::Existing {
                state: BillingOpState::Cancelled,
                amount: None
            }
        );
        let c = admit_one(&l, team_budget(&l, "1.00"), "0.10").await;
        dispatch(&l, c.id).await;
        assert_eq!(
            l.repo.abort_before_dispatch(&[c.id]).await.unwrap_err(),
            BillingError::InvalidTransition {
                from: "dispatched",
                event: "abort_before_dispatch"
            }
        );
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.10"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn settle_not_invoked_for_attached() {
    bounded(async {
        let l = Ledger::open("billing_settle_not_invoked", 2).await;
        let guardrail = GuardrailId::new(Ulid::new());
        let mut batch = l.batch(team_budget(&l, "1.00"), "0.30");
        let mut post = l.op(batch.request_id, 0, "0.05", ChargePolicy::Billable);
        post.key.slot = Slot(1);
        post.role = OperationRole::Attached(AttachedRole::GuardrailPost);
        post.resource = ResourceRef::Guardrail(guardrail);
        batch.ops.push(post);
        let admitted = l.repo.admit(batch).await.unwrap();
        let ids = [admitted.ops[0].id, admitted.ops[1].id];
        let lease = l
            .repo
            .dispatch(&ids, InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        let mut item = settlement(&l, ids[1], Money::ZERO, SettlementBasis::Authoritative);
        item.event = BillingEvent::SettleNotInvoked;
        assert_eq!(
            settle_one(&l, Some(lease), item).await,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: Money::ZERO
            }
        );
        let basis = sqlx::query_scalar!(
            "SELECT settlement_basis FROM billing_operations WHERE id = $1",
            to_uuid(ids[1].ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(basis.as_deref(), Some("proven_zero"));
        // The primary operation keeps its reservation.
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.30"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn price_contract_unknown_settles_authoritative() {
    bounded(async {
        let l = Ledger::open("billing_price_contract_unknown", 2).await;
        let mut batch = l.batch(team_budget(&l, "1.00"), "0.25");
        batch.ops[0].contract = SettlementContract::PriceContract;
        let op = l.repo.admit(batch).await.unwrap().ops[0].id;
        let lease = dispatch(&l, op).await;
        assert_eq!(
            settle_one(
                &l,
                Some(lease),
                settlement(&l, op, money("0.25"), SettlementBasis::Unknown)
            )
            .await,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("0.25")
            }
        );
        let basis = sqlx::query_scalar!(
            "SELECT settlement_basis FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(basis.as_deref(), Some("authoritative"));
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), dec("0.25")));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn uncertain_keeps_reservation_and_counts_backlog() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_uncertain_backlog", 2).await;
        let deployment = l.deployment().await;
        let (op, _) = uncertain_op(&l, team_budget(&l, "1.00"), "0.50", deployment).await;
        assert_eq!(l.state(op).await, "uncertain");
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.50"));
        assert_eq!(
            reservations(&l, op).await,
            vec![("held".to_owned(), dec("0.50"))]
        );
        assert_eq!(backlog(&l, deployment).await, Some(1));
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        assert_eq!(l.count(Table::Outbox).await, 0);
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn"),
            vec![counted(3, 0)]
        );

        let usage = Usage {
            input_uncached: 1000,
            output_text: 100,
            ..Usage::default()
        };
        let cost = gpt4o_cost(&l, &usage, Timestamp::now());
        let amount = cost.total;
        let outcome = l
            .repo
            .submit_evidence(
                op,
                SettlementBasis::Authoritative,
                llm_detail(&l, deployment, usage),
                cost,
                serde_json::json!({"upstream_request_id": "req-1"}),
            )
            .await
            .unwrap();
        assert_eq!(
            outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount
            }
        );
        assert_eq!(backlog(&l, deployment).await, Some(0));
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), amount.amount()));
        let row = sqlx::query!(
            "SELECT settlement_basis, evidence FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(row.settlement_basis.as_deref(), Some("authoritative"));
        assert_eq!(
            row.evidence,
            Some(serde_json::json!({"upstream_request_id": "req-1"}))
        );
        assert_eq!(l.count(Table::SpendEvents).await, 1);
        assert_eq!(
            statement_counts(&cap, "billing.evidence_txn"),
            vec![counted(5, 2)]
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn resolve_writes_resolution_and_releases() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_resolve", 2).await;
        let deployment = l.deployment().await;
        let actor = UserId::new(l.tenant.user);
        let (op, dispatch_lease) =
            uncertain_op(&l, team_budget(&l, "1.00"), "0.50", deployment).await;
        let lease = l
            .repo
            .take_over(op, InstanceId::new(Ulid::new()))
            .await
            .unwrap();
        assert_eq!(lease.generation, dispatch_lease.generation + 1);
        let evidence = serde_json::json!({"invoice": "inv-7"});
        assert_eq!(
            l.repo
                .resolve(op, dispatch_lease, money("0.20"), evidence.clone(), actor)
                .await
                .unwrap_err(),
            BillingError::StaleGeneration {
                presented: dispatch_lease.generation,
                current: lease.generation
            }
        );
        assert!(matches!(
            l.repo
                .resolve(op, lease, money("-0.01"), evidence.clone(), actor)
                .await
                .unwrap_err(),
            BillingError::InvalidBatch(_)
        ));
        assert_eq!(
            l.repo
                .resolve(op, lease, money("0.20"), evidence.clone(), actor)
                .await
                .unwrap(),
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("0.20")
            }
        );
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), dec("0.20")));
        let resolution = sqlx::query!(
            "SELECT decision, verified_amount, amount_before, amount_after, actor_user_id, evidence
               FROM billing_resolutions WHERE operation_id = $1",
            to_uuid(op.ulid())
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(resolution.len(), 1);
        assert_eq!(resolution[0].decision, "settled");
        assert_eq!(resolution[0].verified_amount, Some(dec("0.20")));
        assert_eq!(resolution[0].amount_before, dec("0.50"));
        assert_eq!(resolution[0].amount_after, dec("0.20"));
        assert_eq!(resolution[0].actor_user_id, to_uuid(l.tenant.user));
        assert_eq!(resolution[0].evidence, evidence);
        let row = sqlx::query!(
            "SELECT state, settlement_basis, resolved_by_resolution, settled_amount
               FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(row.state, "settled");
        assert!(row.settlement_basis.is_none());
        assert!(row.resolved_by_resolution);
        assert_eq!(row.settled_amount, Some(dec("0.20")));
        let event = sqlx::query!(
            "SELECT status, cost FROM spend_events WHERE operation_id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(
            (event.status.as_str(), event.cost),
            ("resolved", dec("0.20"))
        );
        assert_eq!(backlog(&l, deployment).await, Some(0));

        // Not executed: the reservation is released and nothing is billed.
        let (other, _) = uncertain_op(&l, team_budget(&l, "1.00"), "0.30", deployment).await;
        let lease = l
            .repo
            .take_over(other, InstanceId::new(Ulid::new()))
            .await
            .unwrap();
        assert_eq!(
            l.repo
                .resolve_not_executed(other, lease, evidence, actor)
                .await
                .unwrap(),
            SettleOutcome::Applied {
                state: BillingOpState::Cancelled,
                amount: Money::ZERO
            }
        );
        assert_eq!(l.state(other).await, "cancelled");
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0"));
        let not_executed = sqlx::query!(
            "SELECT decision, verified_amount, amount_before, amount_after
               FROM billing_resolutions WHERE operation_id = $1",
            to_uuid(other.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(not_executed.decision, "not_executed");
        assert_eq!(not_executed.verified_amount, None);
        assert_eq!(
            (not_executed.amount_before, not_executed.amount_after),
            (dec("0.30"), dec("0"))
        );
        assert_eq!(backlog(&l, deployment).await, Some(0));
        assert_eq!(l.count(Table::SpendEvents).await, 1);
        // Stale and negative attempts stop after S1; then the settled and the not-executed
        // resolutions.
        assert_eq!(
            statement_counts(&cap, "billing.resolve_txn"),
            vec![counted(2, 0), counted(2, 0), counted(5, 2), counted(4, 1)]
        );
        assert_eq!(
            statement_counts(&cap, "billing.take_over_txn"),
            vec![counted(3, 0), counted(3, 0)]
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn accrue_is_idempotent_and_skips_hard_budget() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_accrue", 2).await;
        spend(&l, team_budget(&l, "1.00"), "1.00").await;
        let mut spec = l.op(
            RequestId::from_ulid(Ulid::new()),
            0,
            "1.00",
            ChargePolicy::Billable,
        );
        let container = ContainerId::new(Ulid::new());
        spec.role = OperationRole::StorageAccrual;
        spec.origin = UsageOrigin::System;
        spec.resource = ResourceRef::Container(container);
        let accrual = Accrual {
            attribution: l.attribution(l.tenant),
            budgets: team_budget(&l, "1.00"),
            spec,
            detail: UsageDetail::Storage {
                resource: container,
                day: Date::constant(2026, 11, 1),
                usage: Usage::estimated(),
            },
            cost: CostBreakdown {
                total: money("1.00"),
                lines: Vec::new(),
                price_missing: BTreeSet::new(),
                price_tier_fallback: BTreeSet::new(),
                price_version: l.price,
            },
            period_anchor: today_start(),
        };
        let first = l.repo.accrue(accrual.clone()).await.unwrap();
        assert_eq!(
            first.items[0].outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("1.00")
            }
        );
        let again = l.repo.accrue(accrual).await.unwrap();
        assert_eq!(again.items[0].op, first.items[0].op);
        assert_eq!(
            again.items[0].outcome,
            SettleOutcome::Existing {
                state: BillingOpState::Settled,
                amount: Some(money("1.00"))
            }
        );
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), dec("2.00")));
        let row = sqlx::query!(
            "SELECT state, settlement_basis, role FROM billing_operations WHERE id = $1",
            to_uuid(first.items[0].op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(row.state, "settled");
        assert_eq!(row.settlement_basis.as_deref(), Some("contract_estimated"));
        assert_eq!(row.role, "storage_accrual");
        assert_eq!(l.count(Table::SpendEvents).await, 2);
        assert_eq!(
            statement_counts(&cap, "billing.accrue_txn"),
            vec![counted(6, 2), counted(2, 0)]
        );
        l.close().await;
    })
    .await;
}

/// `(threshold, count)` of the `budget_alert` rows in the outbox.
async fn alerts(l: &Ledger) -> Vec<(String, i64)> {
    sqlx::query!(
        r#"SELECT metadata->>'threshold' AS "threshold!", count(*) AS "n!"
             FROM event_outbox WHERE kind = 'budget_alert'
            GROUP BY 1 ORDER BY 1"#
    )
    .fetch_all(&l.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| (r.threshold, r.n))
    .collect()
}

#[tokio::test]
async fn soft_budget_alert_on_threshold_crossing() {
    bounded(async {
        let l = Ledger::open("billing_soft_budget_alert", 2).await;
        let budget = || {
            vec![l.budget(
                ScopeKind::Team,
                Budget {
                    hard_limit: Some(money("10.00")),
                    soft_limit: Some(money("5.00")),
                    period: BudgetPeriod::Month,
                },
            )]
        };
        let month = l.current_month().await;
        spend(&l, budget(), "4.90").await;
        assert!(alerts(&l).await.is_empty());
        spend(&l, budget(), "0.20").await;
        let dedup =
            sqlx::query_scalar!("SELECT dedup_key FROM event_outbox WHERE kind = 'budget_alert'")
                .fetch_all(&l.pool)
                .await
                .unwrap();
        assert_eq!(dedup.len(), 1);
        assert!(
            dedup[0]
                .as_deref()
                .is_some_and(|key| key.starts_with("budget_alerts:"))
        );
        spend(&l, budget(), "3.50").await;
        assert_eq!(
            alerts(&l).await,
            vec![("pct85".to_owned(), 1), ("soft_limit".to_owned(), 1)]
        );
        // The limits did not move: settling further below the next line alerts nothing.
        spend(&l, budget(), "0.10").await;
        assert_eq!(
            alerts(&l).await,
            vec![("pct85".to_owned(), 1), ("soft_limit".to_owned(), 1)]
        );
        // An adjustment moves the 85% line to 10.20; the sequencer (P8) moved the old row out.
        let account = AccountKey {
            scope: l.scope(ScopeKind::Team),
            period: BudgetPeriod::Month,
            period_start: month.parse().unwrap(),
        };
        l.repo
            .adjust_budget(
                account,
                money("2.00"),
                "quarter-end headroom".to_owned(),
                UserId::new(l.tenant.user),
                None,
            )
            .await
            .unwrap();
        spend(&l, budget(), "1.60").await;
        assert_eq!(
            alerts(&l).await,
            vec![("pct85".to_owned(), 2), ("soft_limit".to_owned(), 1)]
        );
        let keys = sqlx::query_scalar!(
            r#"SELECT dedup_key AS "key!" FROM event_outbox
                WHERE kind = 'budget_alert' AND metadata->>'threshold' = 'pct85'"#
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(keys.len(), 2);
        assert_ne!(keys[0], keys[1]);
        let settled = sqlx::query_scalar!(
            r#"SELECT metadata->>'settled_after' AS "after!" FROM event_outbox
                WHERE kind = 'budget_alert' AND metadata->>'threshold' = 'pct85'
                ORDER BY created_seq DESC LIMIT 1"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(settled, "10.30");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn lowering_hard_limit_blocks_new_admissions_but_keeps_reservations() {
    bounded(async {
        let l = Ledger::open("billing_lowering_hard_limit", 4).await;
        let held = admit_one(&l, team_budget(&l, "1.00"), "0.80").await;
        let team = l.scope(ScopeKind::Team);
        let mut tx = l.pool.begin().await.unwrap();
        let updated = refresh_limit_copies(
            &mut tx,
            &[LimitCopy {
                scope: &team,
                budget: Some(monthly("0.50")),
            }],
            2,
        )
        .await
        .unwrap();
        assert_eq!(updated, 1);
        let admissions =
            join_all((0..16).map(|_| l.repo.admit(l.batch(team_budget(&l, "1.00"), "0.01"))));
        let commit = async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            tx.commit().await.unwrap();
        };
        let (results, ()) = tokio::join!(admissions, commit);
        for result in results {
            assert_eq!(
                result.unwrap_err(),
                AdmitError::BudgetExceeded {
                    scope: team.clone(),
                    available: Money::ZERO
                }
            );
        }
        let accounts = l.accounts(ScopeKind::Team, &team.id).await;
        assert_eq!(accounts.len(), 1);
        assert_eq!(accounts[0].1, dec("0.80"));
        assert_eq!((accounts[0].3, accounts[0].4), (Some(dec("0.50")), 2));
        assert_eq!(
            reservations(&l, held.id).await,
            vec![("held".to_owned(), dec("0.80"))]
        );
        assert_eq!(l.count(Table::Operations).await, 1);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn admission_period_comes_from_transaction_time() {
    bounded(async {
        let l = Ledger::open("billing_admission_period", 2).await;
        let op = admit_one(&l, team_budget(&l, "1.00"), "0.10").await;
        let pg_month = sqlx::query_scalar!(
            r#"SELECT (date_trunc('month', now() AT TIME ZONE 'UTC'))::date::text AS "m!""#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!(accounts.len(), 1);
        assert_eq!(accounts[0].0, pg_month);
        let anchor_month = sqlx::query_scalar!(
            r#"SELECT date_trunc('month', period_anchor AT TIME ZONE 'UTC')::date::text AS "m!"
                 FROM billing_operations WHERE id = $1"#,
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(anchor_month, pg_month);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn settle_never_rederives_period_or_partition() {
    bounded(async {
        let l = Ledger::open("billing_settle_keeps_period", 2).await;
        let budgets = vec![
            l.budget(ScopeKind::Key, monthly("10.00")),
            l.budget(ScopeKind::Team, monthly("10.00")),
        ];
        let op = admit_one(&l, budgets, "0.50").await;
        let lease = dispatch(&l, op.id).await;
        // The settling worker's clock already reads the next month.
        let next_month = sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM date_trunc('month', now() AT TIME ZONE 'UTC')
                                          AT TIME ZONE 'UTC' + interval '1 month')
                       * 1000000)::bigint + 5000000 AS "us!""#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        let at = ts_from_micros(next_month).unwrap();
        let usage = Usage {
            input_uncached: 1000,
            output_text: 100,
            ..Usage::default()
        };
        let mut item = settlement(&l, op.id, Money::ZERO, SettlementBasis::Authoritative);
        item.cost = gpt4o_cost(&l, &usage, at);
        let amount = item.cost.total;
        settle_one(&l, Some(lease), item).await;
        let month = l.current_month().await;
        for kind in [ScopeKind::Key, ScopeKind::Team] {
            let accounts = l.accounts(kind, &l.scope(kind).id).await;
            assert_eq!(accounts.len(), 1, "{kind} accounts");
            assert_eq!(accounts[0].0, month);
            assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), amount.amount()));
        }
        let event_at = sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM event_at) * 1000000)::bigint AS "us!"
                 FROM spend_events WHERE operation_id = $1"#,
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(event_at, op.event_at.as_microsecond());
        let rollup_months = sqlx::query_scalar!(
            r#"SELECT DISTINCT period_start::text AS "m!" FROM spend_rollups
                WHERE period_type = 'month'"#
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(rollup_months, vec![month]);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn later_attempt_uses_root_anchor() {
    bounded(async {
        let l = Ledger::open("billing_root_anchor", 2).await;
        let root = l.batch(team_budget(&l, "1.00"), "0.20");
        let request = root.request_id;
        let op0 = l.repo.admit(root).await.unwrap().ops[0].id;
        let previous = last_second_of_previous_month(&l).await;
        backdate_admitted_operation(&l.pool, op0, previous)
            .await
            .unwrap();
        let mut retry = l.batch(team_budget(&l, "1.00"), "0.10");
        retry.request_id = request;
        retry.anchor = PeriodAnchor::Root;
        retry.ops = vec![l.op(request, 1, "0.10", ChargePolicy::Billable)];
        let op1 = l.repo.admit(retry).await.unwrap().ops[0].id;
        let start = sqlx::query_scalar!(
            r#"SELECT a.period_start::text AS "m!"
                 FROM budget_reservations r JOIN budget_accounts a ON a.id = r.account_id
                WHERE r.operation_id = $1"#,
            to_uuid(op1.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        let previous_month = sqlx::query_scalar!(
            r#"SELECT (date_trunc('month', now() AT TIME ZONE 'UTC') - interval '1 month')::date::text
                 AS "m!""#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(start, previous_month);
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!(accounts.len(), 2);
        assert_eq!(accounts[1], (previous_month, dec("0.30"), dec("0"), Some(dec("1.00")), 1));

        let mut orphan = l.batch(team_budget(&l, "1.00"), "0.10");
        orphan.anchor = PeriodAnchor::Root;
        assert_eq!(
            l.repo.admit(orphan).await.unwrap_err(),
            AdmitError::RootMissing
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn contract_overage_is_recorded_alerted_and_pauses_deployment() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_contract_overage", 2).await;
        let deployment = l.deployment().await;
        let output = Meter::Output(OutputUnit::Token(TokenKind::Text));
        let bound_usage = Usage {
            input_uncached: 1000,
            output_text: 256,
            ..Usage::default()
        };
        let bound = UpperBound {
            amount: gpt4o_cost(&l, &bound_usage, Timestamp::now()).total,
            units: BTreeMap::from([
                (Meter::TEXT_INPUT, Quantity::from_u64(1000)),
                (output.clone(), Quantity::from_u64(256)),
            ]),
            price_version: l.price,
        };
        let mut batch = l.batch(team_budget(&l, "10.00"), "0");
        batch.ops[0].deployment = Some(deployment);
        batch.ops[0].bound = bound.clone();
        let op = l.repo.admit(batch).await.unwrap().ops[0].id;
        let lease = dispatch(&l, op).await;
        let usage = Usage {
            input_uncached: 1000,
            output_text: 400,
            ..Usage::default()
        };
        let mut item = settlement(&l, op, Money::ZERO, SettlementBasis::Authoritative);
        item.cost = gpt4o_cost(&l, &usage, Timestamp::now());
        item.usage_detail = llm_detail(&l, deployment, usage);
        let actual = item.cost.total;
        assert!(actual > bound.amount);
        settle_one(&l, Some(lease), item.clone()).await;
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn"),
            vec![counted(5, 2)]
        );
        let cost = sqlx::query_scalar!(
            "SELECT cost FROM spend_events WHERE operation_id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(cost, actual.amount());
        let overage = || async {
            sqlx::query!(
                "SELECT dedup_key, metadata FROM event_outbox WHERE kind = 'contract_overage'"
            )
            .fetch_all(&l.pool)
            .await
            .unwrap()
        };
        let rows = overage().await;
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].dedup_key,
            Some(format!("contract_overage:{deployment}:{op}"))
        );
        assert_eq!(
            rows[0].metadata["meters"],
            serde_json::to_value(vec![output]).unwrap()
        );
        let paused = sqlx::query_scalar!(
            "SELECT operation_id FROM deployment_contract_pauses WHERE deployment_id = $1",
            to_uuid(deployment.ulid())
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(paused, vec![to_uuid(op.ulid())]);

        // A replay settles nothing again and alerts nothing again.
        assert_eq!(
            settle_one(&l, Some(lease), item).await,
            SettleOutcome::Existing {
                state: BillingOpState::Settled,
                amount: Some(actual)
            }
        );
        assert_eq!(overage().await.len(), 1);
        assert_eq!(
            l.repo.contract_pauses().await.unwrap(),
            BTreeSet::from([deployment])
        );

        l.repo
            .clear_contract_pause(deployment, UserId::new(l.tenant.user))
            .await
            .unwrap();
        assert!(l.repo.contract_pauses().await.unwrap().is_empty());
        let audit = sqlx::query!("SELECT action, target_kind, target_id, actor_id FROM audit_log")
            .fetch_all(&l.pool)
            .await
            .unwrap();
        assert_eq!(audit.len(), 1);
        assert_eq!(audit[0].action, "contract_pause.clear");
        assert_eq!(audit[0].target_id, deployment.to_string());
        assert_eq!(audit[0].actor_id, l.tenant.user.to_string());
        let audit_events = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = 'admin_audit'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(audit_events, 1);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn archived_operations_replay_from_tombstones() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_tombstone_replay", 2).await;
        let archived = OperationId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO billing_operation_tombstones
               (operation_id, request_month, final_state, settled_amount)
             VALUES ($1, date_trunc('month', now() AT TIME ZONE 'UTC')::date, 'settled', 0.40)",
            to_uuid(archived.ulid())
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let replay = settlement(&l, archived, money("0.40"), SettlementBasis::Authoritative);
        assert_eq!(
            settle_one(&l, None, replay.clone()).await,
            SettleOutcome::Existing {
                state: BillingOpState::Settled,
                amount: Some(money("0.40"))
            }
        );
        let live = admit_one(&l, team_budget(&l, "1.00"), "0.30").await;
        let lease = dispatch(&l, live.id).await;
        let mixed = l
            .repo
            .settle(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(lease),
                items: vec![
                    replay,
                    settlement(&l, live.id, money("0.30"), SettlementBasis::Authoritative),
                ],
            })
            .await
            .unwrap();
        assert_eq!(
            mixed.items[1].outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("0.30")
            }
        );
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn"),
            vec![counted(3, 0), counted(6, 2)]
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn evidence_needs_an_uncertain_operation_and_estimates_need_estimated_usage() {
    bounded(async {
        let l = Ledger::open("billing_evidence_rules", 2).await;
        let op = admit_one(&l, team_budget(&l, "1.00"), "0.20").await;
        let lease = dispatch(&l, op.id).await;
        let item = settlement(&l, op.id, money("0.10"), SettlementBasis::Authoritative);
        assert_eq!(
            l.repo
                .submit_evidence(
                    op.id,
                    SettlementBasis::Authoritative,
                    item.usage_detail.clone(),
                    item.cost.clone(),
                    serde_json::json!({}),
                )
                .await
                .unwrap_err(),
            BillingError::InvalidTransition {
                from: "dispatched",
                event: "submit_evidence"
            }
        );
        // M7: a contract estimate carries `usage_source = estimated`.
        let upstream = settlement(&l, op.id, money("0.10"), SettlementBasis::ContractEstimated);
        assert!(matches!(
            l.repo
                .settle(SettlementBatch {
                    effects: Vec::new(),
                    release: Vec::new(),
                    lease: Some(lease),
                    items: vec![upstream],
                })
                .await
                .unwrap_err(),
            BillingError::InvalidBatch(_)
        ));
        let mut resolve_event =
            settlement(&l, op.id, money("0.10"), SettlementBasis::Authoritative);
        resolve_event.event = BillingEvent::Resolve;
        assert!(matches!(
            l.repo
                .settle(SettlementBatch {
                    effects: Vec::new(),
                    release: Vec::new(),
                    lease: Some(lease),
                    items: vec![resolve_event],
                })
                .await
                .unwrap_err(),
            BillingError::InvalidBatch(_)
        ));
        let unknown = OperationId::new(Ulid::new());
        assert_eq!(
            l.repo
                .take_over(unknown, InstanceId::new(Ulid::new()))
                .await
                .unwrap_err(),
            BillingError::NotFound(unknown)
        );
        // A reserved operation has no lease to take over.
        let reserved = admit_one(&l, team_budget(&l, "1.00"), "0.10").await;
        assert_eq!(
            l.repo
                .take_over(reserved.id, InstanceId::new(Ulid::new()))
                .await
                .unwrap_err(),
            BillingError::InvalidTransition {
                from: "reserved",
                event: "take_over"
            }
        );
        // A dispatched call stays with its gateway: the refusal bumps no generation.
        assert_eq!(
            l.repo
                .take_over(op.id, InstanceId::new(Ulid::new()))
                .await
                .unwrap_err(),
            BillingError::InvalidTransition {
                from: "dispatched",
                event: "take_over"
            }
        );
        let generation = sqlx::query_scalar!(
            "SELECT lease_generation FROM billing_operations WHERE id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(u64::try_from(generation).unwrap(), lease.generation);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn metered_only_settlement_locks_no_account() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_metered_only_settle", 2).await;
        let mut batch = l.batch(team_budget(&l, "1.00"), "0.20");
        batch.ops[0].charge = ChargePolicy::MeteredOnly;
        let op = l.repo.admit(batch).await.unwrap().ops[0].id;
        let lease = dispatch(&l, op).await;
        settle_one(
            &l,
            Some(lease),
            settlement(&l, op, money("0.20"), SettlementBasis::Authoritative),
        )
        .await;
        // BEGIN + S1 + S3 + S4: no billable reservation moves, so no account is locked.
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn"),
            vec![counted(4, 0)]
        );
        assert_eq!(l.state(op).await, "settled");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn racing_accrual_of_one_key_is_a_retryable_conflict() {
    bounded(async {
        let l = Ledger::open("billing_accrue_conflict", 2).await;
        let request = RequestId::from_ulid(Ulid::new());
        let mut spec = l.op(request, 0, "0.10", ChargePolicy::Billable);
        let container = ContainerId::new(Ulid::new());
        spec.role = OperationRole::StorageAccrual;
        spec.origin = UsageOrigin::System;
        spec.resource = ResourceRef::Container(container);
        let accrual = Accrual {
            attribution: l.attribution(l.tenant),
            budgets: Vec::new(),
            spec,
            detail: UsageDetail::Storage {
                resource: container,
                day: Date::constant(2026, 11, 1),
                usage: Usage::estimated(),
            },
            cost: CostBreakdown {
                total: money("0.10"),
                lines: Vec::new(),
                price_missing: BTreeSet::new(),
                price_tier_fallback: BTreeSet::new(),
                price_version: l.price,
            },
            period_anchor: today_start(),
        };
        // Another transaction holds an uncommitted operation of the same key.
        let mut rival = l.pool.begin().await.unwrap();
        sqlx::query!(
            "INSERT INTO billing_operations
               (id, request_id, attempt_index, part_index, slot, role, charge_policy, origin,
                settlement_contract, state, org_id, team_id, resource_kind, resource_id,
                catalog_version_id, overrides_revision, upper_bound, bound_units, period_anchor,
                event_id, event_at)
             VALUES ($1, $2, 0, 0, 0, 'storage_accrual', 'billable', 'system', 'metered',
                     'reserved', $3, $4, 'container', $5, $6, 0, 0.10, '{}'::jsonb, now(), $7,
                     now())",
            to_uuid(Ulid::new()),
            to_uuid(request.ulid()),
            to_uuid(l.tenant.org),
            to_uuid(l.tenant.team),
            to_uuid(container.ulid()),
            to_uuid(l.price.catalog.ulid()),
            to_uuid(Ulid::new())
        )
        .execute(&mut *rival)
        .await
        .unwrap();
        let commit = async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            rival.commit().await.unwrap();
        };
        let (result, ()) = tokio::join!(l.repo.accrue(accrual), commit);
        assert_eq!(result.unwrap_err(), BillingError::Conflict);
        assert_eq!(l.count(Table::Operations).await, 1);
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn adjust_budget_rejects_a_malformed_owner_id() {
    bounded(async {
        let l = Ledger::open("billing_adjust_malformed_owner", 2).await;
        let month: Date = l.current_month().await.parse().unwrap();
        let account = AccountKey {
            scope: litellm_domain::limits::LimitScope::owner(ScopeKind::Team, "not-a-ulid"),
            period: BudgetPeriod::Month,
            period_start: month,
        };
        assert_eq!(
            l.repo
                .adjust_budget(
                    account,
                    money("1.00"),
                    "headroom".to_owned(),
                    UserId::new(l.tenant.user),
                    None,
                )
                .await
                .unwrap_err(),
            BillingError::InvalidBatch("the account's owner id is not an entity id")
        );
        assert_eq!(l.count(Table::Outbox).await, 0);
        l.close().await;
    })
    .await;
}

/// Start of the current UTC day: an accrual anchor inside every test repository's window.
fn today_start() -> jiff::Timestamp {
    jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .start_of_day()
        .unwrap()
        .timestamp()
}

#[tokio::test]
async fn a_settlement_waits_for_a_hot_account_lock_past_the_admission_timeout() {
    bounded(async {
        let l = Ledger::open_with("billing_settle_lock_wait", 2, Duration::from_millis(400)).await;
        let op = admit_one(&l, team_budget(&l, "1.00"), "0.40").await;
        let lease = dispatch(&l, op.id).await;

        let mut holder = l.pool.begin().await.unwrap();
        sqlx::query!("SELECT scope_id FROM budget_accounts FOR UPDATE")
            .fetch_all(&mut *holder)
            .await
            .unwrap();
        let release = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(1_200)).await;
            holder.commit().await.unwrap();
        });
        let item = settlement(&l, op.id, money("0.40"), SettlementBasis::Authoritative);
        let outcome = settle_one(&l, Some(lease), item).await;
        release.await.unwrap();
        assert!(
            matches!(outcome, SettleOutcome::Applied { .. }),
            "{outcome:?}"
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn contract_overage_pauses_hard_budget_admission_and_flags_the_attestation() {
    use litellm_app::providers::attestation::flag_breached_attestations;
    use litellm_infra_postgres::spec_attestations::PgSpecAttestationRepo;
    use litellm_ports::spec_attestation::{NewAttestation, SpecAttestationRepo};

    bounded(async {
        let l = Ledger::open("billing_overage_flags_attestation", 2).await;
        let deployment = l.deployment().await;
        let output = Meter::Output(OutputUnit::Token(TokenKind::Text));
        let bound_usage = Usage {
            input_uncached: 1000,
            output_text: 256,
            ..Usage::default()
        };
        let bound = UpperBound {
            amount: gpt4o_cost(&l, &bound_usage, Timestamp::now()).total,
            units: BTreeMap::from([
                (Meter::TEXT_INPUT, Quantity::from_u64(1000)),
                (output, Quantity::from_u64(256)),
            ]),
            price_version: l.price,
        };
        let mut batch = l.batch(team_budget(&l, "10.00"), "0");
        batch.ops[0].deployment = Some(deployment);
        batch.ops[0].bound = bound;
        let op = l.repo.admit(batch).await.unwrap().ops[0].id;
        let lease = dispatch(&l, op).await;
        let usage = Usage {
            input_uncached: 1000,
            output_text: 400,
            ..Usage::default()
        };
        let mut item = settlement(&l, op, Money::ZERO, SettlementBasis::Authoritative);
        item.cost = gpt4o_cost(&l, &usage, Timestamp::now());
        item.usage_detail = llm_detail(&l, deployment, usage);
        settle_one(&l, Some(lease), item).await;

        let paused = l.repo.contract_pauses().await.unwrap();
        assert_eq!(paused, BTreeSet::from([deployment]));

        let attestations = PgSpecAttestationRepo::new(&l.pools);
        let hash = [9u8; 32];
        attestations
            .attest(NewAttestation {
                spec_id: "acme_ai".to_owned(),
                spec_hash: hash,
                attested_by: UserId::new(l.tenant.user),
                contract_evidence: serde_json::json!([{ "url": "https://docs.acme.test" }]),
            })
            .await
            .unwrap();
        let mut running =
            crate::infra_providers::wire::Target::new("acme_ai", "https://api.acme.test/v1", "m");
        running.row.id = deployment;
        let bystander =
            crate::infra_providers::wire::Target::new("other_ai", "https://api.acme.test/v1", "m");
        let attested = |name: &str| (name == "acme_ai").then(|| ("acme_ai".to_owned(), hash));
        let review = litellm_ports::jobs::LeaderLease {
            job: litellm_ports::jobs::JobName("provider_spec_review"),
            epoch: litellm_ports::jobs::LeaderEpoch(0),
            instance: litellm_domain::ids::InstanceId::new(ulid::Ulid::new()),
            last_started: None,
        };
        let flagged = flag_breached_attestations(
            &attestations,
            &review,
            &paused,
            &[running.row, bystander.row],
            &attested,
        )
        .await
        .unwrap();
        assert_eq!(flagged, ["acme_ai"]);
        assert!(!attestations.is_attested("acme_ai", &hash).await.unwrap());
        assert_eq!(l.repo.contract_pauses().await.unwrap(), paused);
        l.close().await;
    })
    .await;
}

/// The cost, `price_missing` flag and `settled_by` evidence of the spend event of `op`.
async fn spend_event_of(l: &Ledger, op: OperationId) -> (Decimal, bool, Option<String>) {
    let row = sqlx::query!(
        r#"SELECT cost, price_missing, evidence ->> 'settled_by' AS settled_by
             FROM spend_events WHERE operation_id = $1"#,
        to_uuid(op.ulid())
    )
    .fetch_one(&l.pool)
    .await
    .unwrap();
    (row.cost, row.price_missing, row.settled_by)
}

/// Admits `bound` on a team budget of 1.00, dispatches it and settles a reported cost of `total`,
/// with `TEXT_INPUT` unpriced when `unpriced`; the outcome of the settlement.
async fn settle_reported(
    l: &Ledger,
    bound: &str,
    total: &str,
    unpriced: bool,
) -> (OperationId, SettleOutcome) {
    let op = admit_one(l, team_budget(l, "1.00"), bound).await;
    let lease = dispatch(l, op.id).await;
    let mut item = settlement(l, op.id, money(total), SettlementBasis::Authoritative);
    if unpriced {
        item.cost.price_missing.insert(Meter::TEXT_INPUT);
    }
    (op.id, settle_one(l, Some(lease), item).await)
}

/// User ruling 2026-12-05: a reported meter the admission bound did not price settles at the
/// operation's reservation, never at the zero its missing price adds.
#[tokio::test]
async fn reported_unpriced_meter_settles_at_the_reservation_never_zero() {
    bounded(async {
        let l = Ledger::open("billing_unpriced_meter_reserved", 2).await;
        let (op, outcome) = settle_reported(&l, "0.40", "0", true).await;
        assert_eq!(
            outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("0.40")
            }
        );
        assert_eq!(
            spend_event_of(&l, op).await,
            (dec("0.40"), true, Some("price_missing_reserved".to_owned())),
            "the bill line keeps the unpriced flag and says why it is the reservation"
        );
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), dec("0.40")));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn fully_priced_report_settles_at_its_exact_cost() {
    bounded(async {
        let l = Ledger::open("billing_priced_report_exact", 2).await;
        let (op, outcome) = settle_reported(&l, "0.40", "0.15", false).await;
        assert_eq!(
            outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("0.15")
            }
        );
        assert_eq!(spend_event_of(&l, op).await, (dec("0.15"), false, None));
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), dec("0.15")));
        l.close().await;
    })
    .await;
}

/// The priced lines of a report with an unpriced meter can sum above the reservation; the
/// settlement is still the reservation.
#[tokio::test]
async fn settled_amount_with_an_unpriced_meter_never_exceeds_the_reservation() {
    bounded(async {
        let l = Ledger::open("billing_unpriced_meter_capped", 2).await;
        let (op, outcome) = settle_reported(&l, "0.40", "0.90", true).await;
        assert_eq!(
            outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("0.40")
            }
        );
        assert_eq!(spend_event_of(&l, op).await.0, dec("0.40"));
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!(accounts[0].2, dec("0.40"));
        l.close().await;
    })
    .await;
}

/// User ruling 2026-12-05 (one settlement at the reservation): a fully priced item that asks for
/// the reservation, because its usage could not all be read, settles at the reservation through
/// the same path as an unpriced meter, never at its priced cost, and the bill line says why.
#[tokio::test]
async fn an_item_with_unreadable_usage_settles_at_the_reservation_with_its_reason() {
    bounded(async {
        let l = Ledger::open("billing_unreadable_usage_reserved", 2).await;
        let op = admit_one(&l, team_budget(&l, "1.00"), "0.40").await;
        let lease = dispatch(&l, op.id).await;
        let mut item = settlement(&l, op.id, money("0.15"), SettlementBasis::Authoritative);
        item.settle_at_reservation = Some(ReservationReason::UnreadableUsage);
        assert_eq!(
            settle_one(&l, Some(lease), item).await,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("0.40")
            }
        );
        assert_eq!(
            spend_event_of(&l, op.id).await,
            (
                dec("0.40"),
                false,
                Some("unreadable_usage_reserved".to_owned())
            ),
            "the bill line is the reservation and names unreadable usage"
        );
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), dec("0.40")));
        l.close().await;
    })
    .await;
}

/// A breakdown settled at the reservation has no lines (user ruling 2026-12-05): its total is the
/// reservation, so the priced lines of the report are not kept beside it; the unpriced meter is.
#[tokio::test]
async fn a_settlement_at_the_reservation_keeps_no_priced_lines() {
    bounded(async {
        let l = Ledger::open("billing_reserved_no_lines", 2).await;
        let op = admit_one(&l, team_budget(&l, "1.00"), "0.40").await;
        let lease = dispatch(&l, op.id).await;
        let mut item = settlement(&l, op.id, money("0.15"), SettlementBasis::Authoritative);
        item.cost.lines.push(CostLine {
            meter: Meter::Output(OutputUnit::Token(TokenKind::Text)),
            quantity: Quantity::from_u64(1000),
            unit_price: UnitPrice::new(dec("0.00015")).unwrap(),
            amount: money("0.15"),
        });
        item.cost.price_missing.insert(Meter::TEXT_INPUT);
        assert_eq!(
            settle_one(&l, Some(lease), item).await,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("0.40")
            }
        );
        let stored = sqlx::query!(
            r#"SELECT cost_breakdown -> 'lines' AS "lines!",
                      cost_breakdown -> 'price_missing' AS "price_missing!"
                 FROM spend_events WHERE operation_id = $1"#,
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(stored.lines, serde_json::json!([]));
        assert_eq!(
            stored.price_missing,
            serde_json::to_value([Meter::TEXT_INPUT]).unwrap()
        );
        l.close().await;
    })
    .await;
}

/// A priced cost above the reservation that asks for the reservation still settles at it.
#[tokio::test]
async fn an_item_with_unreadable_usage_never_settles_above_the_reservation() {
    bounded(async {
        let l = Ledger::open("billing_unreadable_usage_capped", 2).await;
        let op = admit_one(&l, team_budget(&l, "1.00"), "0.40").await;
        let lease = dispatch(&l, op.id).await;
        let mut item = settlement(&l, op.id, money("0.90"), SettlementBasis::Authoritative);
        item.settle_at_reservation = Some(ReservationReason::UnreadableUsage);
        assert_eq!(
            settle_one(&l, Some(lease), item).await,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: money("0.40")
            }
        );
        l.close().await;
    })
    .await;
}

/// A proven-zero settlement that asks for the reservation contradicts itself and is refused.
#[tokio::test]
async fn a_proven_zero_item_asking_for_the_reservation_is_refused() {
    bounded(async {
        let l = Ledger::open("billing_proven_zero_reserved", 2).await;
        let op = admit_one(&l, team_budget(&l, "1.00"), "0.40").await;
        let lease = dispatch(&l, op.id).await;
        let mut item = settlement(&l, op.id, Money::ZERO, SettlementBasis::ProvenZero);
        item.settle_at_reservation = Some(ReservationReason::UnreadableUsage);
        let refused = l
            .repo
            .settle(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(lease),
                items: vec![item],
            })
            .await
            .unwrap_err();
        assert!(
            matches!(refused, BillingError::InvalidBatch(_)),
            "{refused:?}"
        );
        l.close().await;
    })
    .await;
}
