//! The window counters of provider budget routing on Redis (design §8.24.8).

use std::time::Duration;

use litellm_domain::router::budget_window::{BudgetKind, CounterKey};
use litellm_infra_redis::{KeySpace, RedisBudgetWindow};
use litellm_ports::budget_window::BudgetWindow;
use litellm_test_suite::redis::TestRedis;
use rust_decimal::Decimal;

use super::limiter::connect;

fn key(kind: BudgetKind, id: &str, start: i64) -> CounterKey {
    CounterKey {
        kind,
        id: id.to_owned(),
        window_start: start,
    }
}

async fn counters(t: &TestRedis) -> RedisBudgetWindow {
    RedisBudgetWindow::new(connect(t).await, KeySpace::new(t.prefix()))
}

#[tokio::test]
async fn additions_from_two_instances_sum_exactly_and_read_in_one_batch() {
    let t = TestRedis::new("bw_sum").unwrap();
    let (a, b) = (counters(&t).await, counters(&t).await);
    let k = key(BudgetKind::Provider, "global:openai", 1_000);
    let ttl = Duration::from_secs(60);
    a.add(&k, Decimal::new(125, 3), ttl).await.unwrap();
    b.add(&k, Decimal::new(375, 3), ttl).await.unwrap();
    let missing = key(BudgetKind::Deployment, "none", 1_000);
    assert_eq!(
        a.read_many(&[k, missing]).await.unwrap(),
        vec![Decimal::new(5, 1), Decimal::ZERO]
    );
}

#[tokio::test]
async fn window_counters_are_isolated_per_provider_budget_scope() {
    let t = TestRedis::new("bw_scopes").unwrap();
    let c = counters(&t).await;
    let ttl = Duration::from_secs(60);
    let global = key(BudgetKind::Provider, "global:openai", 5);
    let org_a = key(BudgetKind::Provider, "01ARZ3NDEKTSV4RRFFQ69G5FAV:openai", 5);
    let org_b = key(BudgetKind::Provider, "01BX5ZZKBKACTAV9WEVGEMMVRZ:openai", 5);
    let next_window = key(BudgetKind::Provider, "global:openai", 6);
    c.add(&global, Decimal::new(7, 0), ttl).await.unwrap();
    c.add(&org_a, Decimal::new(2, 0), ttl).await.unwrap();
    assert_eq!(
        c.read_many(&[global, org_a, org_b, next_window])
            .await
            .unwrap(),
        vec![
            Decimal::new(7, 0),
            Decimal::new(2, 0),
            Decimal::ZERO,
            Decimal::ZERO
        ]
    );
}

#[tokio::test]
async fn a_counter_expires_with_its_window_and_a_zero_addition_stores_nothing() {
    let t = TestRedis::new("bw_ttl").unwrap();
    let c = counters(&t).await;
    let k = key(BudgetKind::Deployment, "dep", 9);
    c.add(&k, Decimal::new(1, 0), Duration::from_millis(150))
        .await
        .unwrap();
    c.add(
        &key(BudgetKind::Deployment, "zero", 9),
        Decimal::ZERO,
        Duration::from_secs(60),
    )
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(
        c.read_many(&[k, key(BudgetKind::Deployment, "zero", 9)])
            .await
            .unwrap(),
        vec![Decimal::ZERO, Decimal::ZERO]
    );
}
