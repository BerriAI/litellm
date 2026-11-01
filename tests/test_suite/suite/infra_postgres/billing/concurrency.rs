//! Concurrent admissions and settlements on shared accounts (§8.2 lock order, §11, Review
//! Focus 1, R10).

use futures_util::future::join_all;
use jiff::Timestamp;
use litellm_domain::billing::{ChargePolicy, SettlementBasis};
use litellm_domain::ids::InstanceId;
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::Money;
use litellm_infra_postgres::ids::ts_from_micros;
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, BillingError, BillingRepo, PeriodAnchor, SettlementBatch,
};
use litellm_test_suite::billing::backdate_admitted_operation;
use std::collections::BTreeSet;
use ulid::Ulid;

use super::{Ledger, Table, bounded, dec, monthly, settlement};

/// Admission pool of the concurrency cases: enough connections to contend on the locks.
const POOL: u32 = 8;

/// `(admitted, budget exceeded)`; any other outcome fails the test.
fn tally(results: &[Result<litellm_ports::billing::Admitted, AdmitError>]) -> (usize, usize) {
    let mut admitted = 0;
    let mut exceeded = 0;
    for result in results {
        match result {
            Ok(_) => admitted += 1,
            Err(AdmitError::BudgetExceeded { .. }) => exceeded += 1,
            Err(other) => panic!("unexpected admission outcome: {other:?}"),
        }
    }
    (admitted, exceeded)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn last_budget_race_never_overcommits() {
    bounded(async {
        let l = Ledger::open("billing_last_budget_race", POOL).await;
        let batches: Vec<AdmissionBatch> = (0..64)
            .map(|_| l.batch(vec![l.budget(ScopeKind::Team, monthly("1.00"))], "0.05"))
            .collect();
        let results = join_all(batches.into_iter().map(|b| l.repo.admit(b))).await;
        assert_eq!(tally(&results), (20, 44));
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("1.00"));
        assert_eq!(l.count(Table::Operations).await, 20);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cross_period_last_budget_race() {
    bounded(async {
        let l = Ledger::open("billing_cross_period_race", POOL).await;
        let team = || vec![l.budget(ScopeKind::Team, monthly("0.50"))];
        let root = l.batch(team(), "0.20");
        let root_request = root.request_id;
        let admitted = l.repo.admit(root).await.unwrap();
        let last_second_of_previous_month = sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM date_trunc('month', now() AT TIME ZONE 'UTC')
                                          AT TIME ZONE 'UTC') * 1000000)::bigint - 1000000
                 AS "us!""#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        let previous: Timestamp = ts_from_micros(last_second_of_previous_month).unwrap();
        backdate_admitted_operation(&l.pool, admitted.ops[0].id, previous)
            .await
            .unwrap();
        let team_id = l.scope(ScopeKind::Team).id;
        let before = l.accounts(ScopeKind::Team, &team_id).await;
        assert_eq!(before.len(), 2);
        assert_eq!((before[0].1, before[1].1), (dec("0"), dec("0.20")));

        let mut batches = Vec::new();
        for attempt in 1..=16u16 {
            let mut b = l.batch(team(), "0.05");
            b.request_id = root_request;
            b.anchor = PeriodAnchor::Root;
            b.ops = vec![l.op(root_request, attempt, "0.05", ChargePolicy::Billable)];
            batches.push(b);
        }
        batches.extend((0..16).map(|_| l.batch(team(), "0.05")));
        let roots: Vec<bool> = batches
            .iter()
            .map(|b| b.anchor == PeriodAnchor::Root)
            .collect();
        let results = join_all(batches.into_iter().map(|b| l.repo.admit(b))).await;
        let (root_results, current_results): (Vec<_>, Vec<_>) =
            results.into_iter().zip(roots).partition(|(_, root)| *root);
        let strip =
            |v: Vec<(Result<_, _>, bool)>| v.into_iter().map(|(r, _)| r).collect::<Vec<_>>();
        assert_eq!(tally(&strip(root_results)), (6, 10));
        assert_eq!(tally(&strip(current_results)), (10, 6));
        let after = l.accounts(ScopeKind::Team, &team_id).await;
        assert_eq!(after.len(), 2);
        assert_eq!(after[0].0, l.current_month().await);
        assert_eq!((after[0].1, after[1].1), (dec("0.50"), dec("0.50")));
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn first_admissions_of_a_new_period_never_deadlock() {
    bounded(async {
        let l = Ledger::open("billing_first_admissions", POOL).await;
        let scopes = || {
            vec![
                l.budget(ScopeKind::Key, monthly("1000.00")),
                l.budget(ScopeKind::Team, monthly("1000.00")),
                l.budget(ScopeKind::Org, monthly("1000.00")),
            ]
        };
        let batches: Vec<AdmissionBatch> = (0..64).map(|_| l.batch(scopes(), "0.05")).collect();
        let results = join_all(batches.into_iter().map(|b| l.repo.admit(b))).await;
        let errors: Vec<_> = results.iter().filter_map(|r| r.as_ref().err()).collect();
        assert!(errors.is_empty(), "admission errors: {errors:?}");
        assert_eq!(l.count(Table::Accounts).await, 3);
        assert_eq!(l.reserved(ScopeKind::Org).await, dec("3.20"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn settle_and_admit_interleave_without_deadlock() {
    bounded(async {
        let l = Ledger::open("billing_settle_admit_interleave", POOL).await;
        let scopes = || {
            vec![
                l.budget(ScopeKind::Key, monthly("1000.00")),
                l.budget(ScopeKind::Team, monthly("1000.00")),
                l.budget(ScopeKind::Org, monthly("1000.00")),
            ]
        };
        let owner = InstanceId::new(Ulid::new());
        let mut settlements = Vec::new();
        for _ in 0..32 {
            let op = l.repo.admit(l.batch(scopes(), "0.05")).await.unwrap().ops[0].clone();
            let lease = l.repo.dispatch(&[op.id], owner).await.unwrap().lease;
            settlements.push(SettlementBatch {
                lease: Some(lease),
                items: vec![settlement(
                    &l,
                    op.id,
                    Money::ZERO,
                    SettlementBasis::Authoritative,
                )],
            });
        }
        let admissions: Vec<AdmissionBatch> = (0..32).map(|_| l.batch(scopes(), "0.05")).collect();
        let settled = join_all(settlements.into_iter().map(|b| l.repo.settle(b)));
        let admitted = join_all(admissions.into_iter().map(|b| l.repo.admit(b)));
        let (settled, admitted) = tokio::join!(settled, admitted);
        let settle_errors: Vec<_> = settled.iter().filter_map(|r| r.as_ref().err()).collect();
        let admit_errors: Vec<_> = admitted.iter().filter_map(|r| r.as_ref().err()).collect();
        assert!(
            settle_errors.is_empty(),
            "settlement errors: {settle_errors:?}"
        );
        assert!(
            admit_errors.is_empty(),
            "admission errors: {admit_errors:?}"
        );
        assert_eq!(l.count(Table::SpendEvents).await, 32);
        assert_eq!(l.reserved(ScopeKind::Org).await, dec("1.60"));
        let distinct: BTreeSet<_> = admitted
            .iter()
            .flat_map(|r| r.as_ref().unwrap().ops.iter().map(|op| op.id))
            .collect();
        assert_eq!(distinct.len(), 32);
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn identical_concurrent_batches_never_deadlock() {
    bounded(async {
        let l = Ledger::open("billing_identical_batches", POOL).await;
        for _ in 0..8 {
            // 64 parts admitted by 4 transactions at once: rows must be inserted in one order.
            let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("1000.00"))], "0.05");
            let first = batch.ops[0].clone();
            batch.ops = (0..64u32)
                .map(|part| {
                    let mut op = first.clone();
                    op.key.part_index = part;
                    op
                })
                .collect();
            let results = join_all((0..4).map(|_| l.repo.admit(batch.clone()))).await;
            let mut created = 0;
            for result in results {
                match result {
                    Ok(admitted) if admitted.ops.iter().all(|op| !op.replayed) => created += 1,
                    Ok(admitted) => assert!(admitted.ops.iter().all(|op| op.replayed)),
                    Err(AdmitError::Conflict) => {}
                    Err(other) => panic!("identical batch failed: {other:?}"),
                }
            }
            assert_eq!(created, 1);
        }
        assert_eq!(l.count(Table::Operations).await, 8 * 64);
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("25.60"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_dispatch_reports_the_committed_state() {
    bounded(async {
        let l = Ledger::open("billing_concurrent_dispatch", POOL).await;
        for _ in 0..8 {
            let ops = [l.repo.admit(l.batch(Vec::new(), "0.05")).await.unwrap().ops[0].id];
            let (x, y) = tokio::join!(
                l.repo.dispatch(&ops, InstanceId::new(Ulid::new())),
                l.repo.dispatch(&ops, InstanceId::new(Ulid::new()))
            );
            let (won, lost): (Vec<_>, Vec<_>) = [x, y].into_iter().partition(Result::is_ok);
            assert_eq!(won.len(), 1);
            assert_eq!(
                lost.into_iter().map(Result::unwrap_err).collect::<Vec<_>>(),
                vec![BillingError::InvalidTransition {
                    from: "dispatched",
                    event: "dispatch"
                }]
            );
        }
        l.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn long_input_fallback_and_unknown_cost_cannot_bypass_budget() {
    bounded(async {
        let l = Ledger::open("billing_fallback_cannot_bypass", POOL).await;
        let team = || vec![l.budget(ScopeKind::Team, monthly("1.00"))];
        let first = l.batch(team(), "0.90");
        let request = first.request_id;
        let a = l.repo.admit(first).await.unwrap().ops[0].id;
        let lease = l
            .repo
            .dispatch(&[a], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        l.repo
            .settle(SettlementBatch {
                lease: Some(lease),
                items: vec![settlement(&l, a, Money::ZERO, SettlementBasis::Unknown)],
            })
            .await
            .unwrap();
        assert_eq!(l.state(a).await, "uncertain");
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.90"));

        let attempt = |index: u16, bound: &str| {
            let mut b = l.batch(team(), bound);
            b.request_id = request;
            b.anchor = PeriodAnchor::Root;
            b.ops = vec![l.op(request, index, bound, ChargePolicy::Billable)];
            b
        };
        let fallbacks = join_all((1..=8u16).map(|i| l.repo.admit(attempt(i, "0.20")))).await;
        assert_eq!(tally(&fallbacks), (0, 8));
        let small = l.repo.admit(attempt(9, "0.05")).await.unwrap().ops[0].id;
        let mut grown = l.op(request, 9, "0.20", ChargePolicy::Billable).bound;
        grown.amount = Money::new(dec("0.20"));
        assert_eq!(
            l.repo.rebound(small, grown, None).await.unwrap_err(),
            AdmitError::BudgetExceeded {
                scope: l.scope(ScopeKind::Team),
                available: Money::new(dec("0.05")),
            }
        );
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.95"));
        l.close().await;
    })
    .await;
}
