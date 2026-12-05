use futures_util::future::join_all;
use jiff::Timestamp;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::apply::CostLine;
use litellm_domain::cost::free_quota::FreeQuotaClaim;
use litellm_domain::cost::meter::Meter;
use litellm_domain::ids::{CredentialId, InstanceId, OperationId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::{Quantity, UnitPrice};
use litellm_domain::usage::SearchTier;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{
    BillingRepo, ReservationReason, SettleItem, SettleOutcome, SettlementBatch,
};
use rust_decimal::Decimal;
use ulid::Ulid;

use super::billing::{Ledger, Table, dec, money, monthly, settle_item, settlement};
use crate::support::bounded;

const POOL: u32 = 8;
const GROUP: &str = "grounding";
const SEARCH: Meter = Meter::WebSearch(SearchTier::Medium);

fn at(text: &str) -> Timestamp {
    text.parse().unwrap()
}

async fn credential(l: &Ledger) -> CredentialId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, $2, 'api_key', '\\x00'::bytea, '\\x00'::bytea, 'kek-test')",
        to_uuid(id),
        format!("cred-{id}")
    )
    .execute(&l.pool)
    .await
    .unwrap();
    CredentialId::new(id)
}

fn claim(credential: CredentialId, period: &str, allowance: u64, units: u64) -> FreeQuotaClaim {
    FreeQuotaClaim {
        credential,
        group: GROUP.to_owned(),
        period_start: at(period),
        allowance,
        units,
        meter: SEARCH,
    }
}

/// A settlement of `op` whose only priced line is `claim.units` searches at 1.00 each.
fn searched(l: &Ledger, op: OperationId, claim: Option<FreeQuotaClaim>) -> SettleItem {
    let units = claim.as_ref().map_or(1, |claim| claim.units);
    let quantity = Quantity::from_u64(units);
    let unit_price = UnitPrice::new(dec("1.00")).unwrap();
    let amount = unit_price.times(quantity).unwrap();
    let mut item = settlement(l, op, amount, SettlementBasis::Authoritative);
    item.cost.lines = vec![CostLine {
        meter: SEARCH,
        quantity,
        unit_price,
        amount,
    }];
    item.free_quota = claim;
    item
}

/// An admitted and dispatched operation, ready to settle.
async fn dispatched(l: &Ledger) -> (OperationId, litellm_ports::billing::Lease) {
    let admitted = l
        .repo
        .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("1000.00"))], "5.00"))
        .await
        .unwrap();
    let op = admitted.ops[0].id;
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (op, lease)
}

async fn used(l: &Ledger, credential: CredentialId) -> Vec<i64> {
    sqlx::query_scalar!(
        r#"SELECT used FROM free_quota_counters WHERE credential_id = $1 ORDER BY period_start"#,
        to_uuid(credential.ulid())
    )
    .fetch_all(&l.pool)
    .await
    .unwrap()
}

async fn freed_and_cost(l: &Ledger) -> Vec<(i64, Decimal)> {
    sqlx::query!("SELECT free_units, cost FROM spend_events ORDER BY event_at, event_id")
        .fetch_all(&l.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|row| (row.free_units, row.cost))
        .collect()
}

#[tokio::test]
async fn spend_event_records_free_units_and_discounted_cost() {
    bounded(async {
        let l = Ledger::open("p5_quota_event", POOL).await;
        let credential = credential(&l).await;
        let (op, lease) = dispatched(&l).await;
        let item = searched(
            &l,
            op,
            Some(claim(credential, "2026-11-01T00:00:00Z", 2, 3)),
        );
        let outcome = settle_item(&l, Some(lease), item).await.unwrap();
        let SettleOutcome::Applied { amount, .. } = outcome else {
            panic!("{outcome:?}");
        };
        assert_eq!(amount, money("1.00"));
        assert_eq!(used(&l, credential).await, vec![3]);
        assert_eq!(freed_and_cost(&l).await, vec![(2, dec("1.00"))]);
        let team = l.scope(ScopeKind::Team).id;
        assert_eq!(l.accounts(ScopeKind::Team, &team).await[0].2, dec("1.00"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn free_units_are_never_deducted_twice_for_one_operation() {
    bounded(async {
        let l = Ledger::open("p5_quota_twice", POOL).await;
        let credential = credential(&l).await;
        let (op, lease) = dispatched(&l).await;
        let item = searched(
            &l,
            op,
            Some(claim(credential, "2026-11-01T00:00:00Z", 10, 3)),
        );
        settle_item(&l, Some(lease), item.clone()).await.unwrap();
        let again = settle_item(&l, Some(lease), item).await.unwrap();
        assert!(matches!(again, SettleOutcome::Existing { .. }), "{again:?}");
        assert_eq!(used(&l, credential).await, vec![3]);
        assert_eq!(l.count(Table::SpendEvents).await, 1);
        assert_eq!(freed_and_cost(&l).await, vec![(3, dec("0"))]);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_settlements_never_free_more_than_the_allowance() {
    bounded(async {
        let l = Ledger::open("p5_quota_concurrent", POOL).await;
        let credential = credential(&l).await;
        let mut batches = Vec::new();
        for _ in 0..24 {
            let (op, lease) = dispatched(&l).await;
            batches.push(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(lease),
                items: vec![searched(
                    &l,
                    op,
                    Some(claim(credential, "2026-11-01T00:00:00Z", 10, 1)),
                )],
            });
        }
        let results = join_all(batches.into_iter().map(|b| l.repo.settle(b))).await;
        assert!(results.iter().all(Result::is_ok), "{results:?}");
        let events = freed_and_cost(&l).await;
        assert_eq!(events.len(), 24);
        assert_eq!(events.iter().map(|(freed, _)| freed).sum::<i64>(), 10);
        assert_eq!(
            events.iter().map(|(_, cost)| *cost).sum::<Decimal>(),
            dec("14.00")
        );
        assert_eq!(used(&l, credential).await, vec![24]);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn period_rollover_starts_a_new_counter_row() {
    bounded(async {
        let l = Ledger::open("p5_quota_rollover", POOL).await;
        let credential = credential(&l).await;
        for period in ["2026-10-01T00:00:00Z", "2026-11-01T00:00:00Z"] {
            let (op, lease) = dispatched(&l).await;
            let item = searched(&l, op, Some(claim(credential, period, 1, 1)));
            settle_item(&l, Some(lease), item).await.unwrap();
        }
        assert_eq!(used(&l, credential).await, vec![1, 1]);
        assert_eq!(freed_and_cost(&l).await, vec![(1, dec("0")), (1, dec("0"))]);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn claim_and_plain_settlements_interleave_without_deadlock_on_the_same_budget_account() {
    bounded(async {
        let l = Ledger::open("p5_quota_interleave", POOL).await;
        let credential = credential(&l).await;
        let mut batches = Vec::new();
        for round in 0..32 {
            let (op, lease) = dispatched(&l).await;
            let claim = (round % 2 == 0).then(|| claim(credential, "2026-11-01T00:00:00Z", 8, 1));
            batches.push(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(lease),
                items: vec![searched(&l, op, claim)],
            });
        }
        let admissions = (0..32)
            .map(|_| l.batch(vec![l.budget(ScopeKind::Team, monthly("1000.00"))], "0.05"))
            .collect::<Vec<_>>();
        let settled = join_all(batches.into_iter().map(|b| l.repo.settle(b)));
        let admitted = join_all(admissions.into_iter().map(|b| l.repo.admit(b)));
        let (settled, admitted) = tokio::join!(settled, admitted);
        assert!(settled.iter().all(Result::is_ok), "{settled:?}");
        assert!(admitted.iter().all(Result::is_ok), "{admitted:?}");
        assert_eq!(used(&l, credential).await, vec![16]);
        let events = freed_and_cost(&l).await;
        assert_eq!(events.iter().map(|(freed, _)| freed).sum::<i64>(), 8);
        l.close().await;
    })
    .await;
}

/// Ruling 39: a settlement with an unpriced meter settles at the reservation (5.00), so its free
/// quota claim neither counts units nor discounts the amount.
#[tokio::test]
async fn reserved_settlement_takes_no_free_quota_count_or_discount_and_stays_at_the_reservation() {
    bounded(async {
        let l = Ledger::open("p5_quota_reserved", POOL).await;
        let credential = credential(&l).await;
        let (op, lease) = dispatched(&l).await;
        let mut item = searched(
            &l,
            op,
            Some(claim(credential, "2026-11-01T00:00:00Z", 10, 3)),
        );
        item.cost.price_missing.insert(Meter::TEXT_INPUT);
        let outcome = settle_item(&l, Some(lease), item).await.unwrap();
        let SettleOutcome::Applied { amount, .. } = outcome else {
            panic!("{outcome:?}");
        };
        assert_eq!(amount, money("5.00"));
        assert!(
            used(&l, credential).await.is_empty(),
            "no counter row: the claim counted nothing"
        );
        assert_eq!(freed_and_cost(&l).await, vec![(0, dec("5.00"))]);
        let team = l.scope(ScopeKind::Team).id;
        assert_eq!(l.accounts(ScopeKind::Team, &team).await[0].2, dec("5.00"));
        l.close().await;
    })
    .await;
}

/// User ruling 2026-12-05: a fully priced settlement that asks for the reservation (unreadable usage)
/// settles there through the same path, so its free quota claim neither counts nor discounts.
#[tokio::test]
async fn unreadable_usage_settlement_takes_no_free_quota_count_or_discount() {
    bounded(async {
        let l = Ledger::open("p5_quota_unreadable_reserved", POOL).await;
        let credential = credential(&l).await;
        let (op, lease) = dispatched(&l).await;
        let mut item = searched(
            &l,
            op,
            Some(claim(credential, "2026-11-01T00:00:00Z", 10, 3)),
        );
        item.settle_at_reservation = Some(ReservationReason::UnreadableUsage);
        let outcome = settle_item(&l, Some(lease), item).await.unwrap();
        let SettleOutcome::Applied { amount, .. } = outcome else {
            panic!("{outcome:?}");
        };
        assert_eq!(amount, money("5.00"));
        assert!(
            used(&l, credential).await.is_empty(),
            "no counter row: the claim counted nothing"
        );
        assert_eq!(freed_and_cost(&l).await, vec![(0, dec("5.00"))]);
        l.close().await;
    })
    .await;
}
