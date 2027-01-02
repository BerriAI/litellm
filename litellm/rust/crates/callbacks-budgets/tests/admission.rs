use std::{sync::Arc, time::Duration};

use litellm_callbacks::{BudgetPlan, BudgetPlanCounter, BudgetReservation};
use litellm_callbacks_budgets::{
    Admission, BudgetCounterSpend, Budgets, EngineError, Settle, Settlement,
};
use litellm_redis_client::{
    Credentials, Namespace, RedisClient, RedisConfig, RedisUrl, Target, Timeouts, commands,
};
use litellm_redis_store::{
    Number, Remote,
    spend_counters::{SpendCounter, SpendCounters},
};
use litellm_redis_testing::RedisServer;
use rstest::rstest;
use serde_json::json;

fn counter(key: &str, max_budget: f64, entity_type: &str, entity_id: &str) -> BudgetPlanCounter {
    BudgetPlanCounter {
        counter_key: Some(key.to_owned()),
        max_budget: Some(max_budget),
        fallback_spend: Some(0.0),
        entity_type: Some(entity_type.to_owned()),
        entity_id: Some(entity_id.to_owned()),
        spend_log_entity_id: None,
    }
}

fn plan(counters: Vec<BudgetPlanCounter>, cost: f64) -> BudgetPlan {
    BudgetPlan {
        counters: Some(counters),
        reservation_cost: Some(cost),
        input_cost: Some(cost / 4.0),
        input_tokens: Some(12),
        throttle_counter: None,
        fail_closed: Some(false),
        status_code: Some(400),
        reservation_id: Some("reservation-1".to_owned()),
        ..BudgetPlan::default()
    }
}

fn store(seed: &[(&str, f64)]) -> Arc<SpendCounters> {
    let store = Arc::new(SpendCounters::new(None));
    for (key, value) in seed {
        store
            .set_local(
                &SpendCounter::parse(key).unwrap(),
                Number::Float(*value),
                None,
            )
            .unwrap();
    }
    store
}

fn value(store: &SpendCounters, key: &str) -> Option<f64> {
    store
        .get_local(&SpendCounter::parse(key).unwrap())
        .unwrap()
        .map(Number::as_f64)
}

const KEY: &str = "spend:key:hashed";

fn observed(spends: &[(&str, f64)]) -> Vec<BudgetCounterSpend> {
    spends
        .iter()
        .map(|(key, spend)| BudgetCounterSpend {
            counter_key: Some((*key).to_owned()),
            spend: Some(*spend),
        })
        .collect()
}

async fn admit(budgets: &Budgets, plan: &BudgetPlan, spends: &[(&str, f64)]) -> Admission {
    budgets
        .admit(plan.clone(), &observed(spends))
        .await
        .unwrap()
}

async fn held(budgets: &Budgets, plan: &BudgetPlan) -> BudgetReservation {
    let Admission::Held { reservation } = admit(budgets, plan, &[]).await else {
        panic!("expected a reservation");
    };
    reservation
}

fn stamp(record: &mut BudgetReservation, adjustments: &[Option<f64>]) {
    for (entry, target) in record.entries.iter_mut().flatten().zip(adjustments) {
        if let (Some(entry), Some(target)) = (entry, target) {
            entry.applied_adjustment = Some(*target);
        }
    }
}

async fn settle(
    budgets: &Budgets,
    store: &SpendCounters,
    record: &BudgetReservation,
    actual: f64,
) -> Settlement {
    try_settle(budgets, store, record, actual, true)
        .await
        .unwrap()
}

async fn try_settle(
    budgets: &Budgets,
    store: &SpendCounters,
    record: &BudgetReservation,
    actual: f64,
    apply_consistent: bool,
) -> Result<Settlement, EngineError> {
    let mut observed = Vec::new();
    for entry in record.entries.iter().flatten().flatten() {
        let counter = SpendCounter::parse(entry.counter_key.as_deref().unwrap()).unwrap();
        observed.push(
            store
                .read(&counter)
                .await
                .unwrap()
                .value()
                .map(Number::as_f64),
        );
    }
    budgets
        .settle(&Settle {
            reservation: record,
            window_resets: &[],
            observed: &observed,
            actual,
            apply_consistent,
        })
        .await
}

#[rstest]
#[tokio::test]
async fn an_admission_holds_and_returns_the_hold_as_the_reservation() {
    let store = store(&[(KEY, 1.0)]);
    let budgets = Budgets::new(Arc::clone(&store));
    let plan = plan(vec![counter(KEY, 10.0, "Key", "hashed")], 2.0);
    let mut record = held(&budgets, &plan).await;
    assert_eq!(value(&store, KEY), Some(3.0));
    assert_eq!(record.reserved_cost, Some(2.0));
    assert_eq!(record.input_cost, Some(0.5));
    assert_eq!(record.input_tokens, Some(12));
    assert_eq!(record.finalized, None);
    let settled = settle(&budgets, &store, &record, 0.5).await;
    assert_eq!(settled.adjustments, vec![Some(-1.5)]);
    assert!(settled.reseed.is_empty());
    assert_eq!(value(&store, KEY), Some(1.5));
    stamp(&mut record, &settled.adjustments);
    let again = settle(&budgets, &store, &record, 0.5).await;
    assert_eq!(again.adjustments, vec![None]);
    assert_eq!(value(&store, KEY), Some(1.5));
}

#[rstest]
#[case::no_counters(BudgetPlan { counters: None, ..plan(vec![], 2.0) })]
#[case::no_status_code(BudgetPlan { status_code: None, ..plan(vec![counter(KEY, 10.0, "Key", "hashed")], 2.0) })]
#[tokio::test]
async fn a_plan_missing_a_required_member_fails_without_holding(#[case] plan: BudgetPlan) {
    let store = store(&[(KEY, 1.0)]);
    let budgets = Budgets::new(Arc::clone(&store));
    assert!(budgets.admit(plan, &[]).await.is_err());
    assert_eq!(value(&store, KEY), Some(1.0));
}

#[rstest]
#[case::once(&[0.25])]
#[case::twice_on_the_same_cost(&[0.25, 0.25])]
#[case::grown_then_shrunk(&[0.75, 0.25])]
#[tokio::test]
async fn a_settlement_through_the_reservation_dict_lands_on_the_last_cost(#[case] costs: &[f64]) {
    let store = store(&[(KEY, 1.0)]);
    let budgets = Budgets::new(Arc::clone(&store));
    let plan = plan(vec![counter(KEY, 10.0, "Key", "hashed")], 2.0);
    let mut record = held(&budgets, &plan).await;
    for cost in costs {
        let settled = settle(&budgets, &store, &record, *cost).await;
        stamp(&mut record, &settled.adjustments);
    }
    assert_eq!(value(&store, KEY), Some(1.0 + costs[costs.len() - 1]));
    assert_eq!(record.finalized, None);
}

#[rstest]
#[tokio::test]
async fn a_refusal_returns_the_typed_budget_error() {
    let store = store(&[(KEY, 10.0)]);
    let budgets = Budgets::new(Arc::clone(&store));
    let plan = plan(vec![counter(KEY, 10.0, "Key", "hashed")], 2.0);
    let Admission::Refused { kind, fields } = admit(&budgets, &plan, &[]).await else {
        panic!("expected a refusal");
    };
    assert_eq!(kind, "budget_exceeded");
    assert_eq!(
        serde_json::Value::Object(fields),
        json!({
            "counter_key": KEY,
            "observed_spend": 10.0,
            "estimate_only": false,
            "current_cost": 12.0,
            "max_budget": 10.0,
            "message": "Budget has been exceeded! Key=hashed Current cost: 12.0, Max budget: 10.0",
            "entity_type": "key",
            "entity_id": "hashed",
        })
    );
    assert_eq!(value(&store, KEY), Some(10.0));
}

#[rstest]
#[case::observed(&[(KEY, 1.0)])]
#[case::not_observed(&[])]
#[tokio::test]
async fn a_counter_python_observed_is_charged_on_the_store(#[case] observed: &[(&str, f64)]) {
    let store = store(&[(KEY, 1.0)]);
    let budgets = Budgets::new(Arc::clone(&store));
    let plan = plan(vec![counter(KEY, 10.0, "Key", "hashed")], 2.0);
    let Admission::Held { .. } = admit(&budgets, &plan, observed).await else {
        panic!("expected the reservation");
    };
    assert_eq!(value(&store, KEY), Some(3.0));
}

#[rstest]
#[tokio::test]
async fn an_observed_spend_with_no_room_charges_counters_one_at_a_time_and_refuses_the_full_one() {
    const TEAM: &str = "spend:team:team-1";
    let store = store(&[(KEY, 10.0), (TEAM, 0.0)]);
    let budgets = Budgets::new(Arc::clone(&store));
    let plan = plan(
        vec![
            counter(TEAM, 10.0, "Team", "team-1"),
            counter(KEY, 10.0, "Key", "hashed"),
        ],
        2.0,
    );
    let Admission::Refused { kind, .. } = admit(&budgets, &plan, &[(KEY, 10.0), (TEAM, 0.0)]).await
    else {
        panic!("expected the refusal");
    };
    assert_eq!(kind, "budget_exceeded");
    assert_eq!(value(&store, KEY), Some(10.0));
    assert_eq!(value(&store, TEAM), Some(0.0));
}

const HOLD_TTL: Duration = Duration::from_secs(1);

fn expiring_store(server: &RedisServer) -> Arc<SpendCounters> {
    Arc::new(SpendCounters::new(Some(Remote {
        client: connect(server),
        default_ttl: HOLD_TTL,
    })))
}

fn connect(server: &RedisServer) -> RedisClient {
    RedisClient::new(RedisConfig {
        target: Target::Url(RedisUrl {
            url: litellm_secret_value::SecretValue::new(server.url().to_owned()),
            tls: None,
            db: None,
            username: None,
            password: None,
        }),
        credentials: Credentials::NONE,
        namespace: Namespace::default(),
        timeouts: Timeouts::new(Duration::from_millis(500), None),
        breaker: None,
        events: None,
        health_check: None,
        keepalive: true,
    })
    .unwrap()
}

async fn spend(store: &SpendCounters) -> Option<f64> {
    let counter = SpendCounter::parse(KEY).unwrap();
    store
        .read(&counter)
        .await
        .unwrap()
        .value()
        .map(Number::as_f64)
}

fn request(id: &str, cost: f64) -> BudgetPlan {
    BudgetPlan {
        reservation_id: Some(id.to_owned()),
        ..plan(vec![counter(KEY, 10.0, "Key", "hashed")], cost)
    }
}

/// Charges nothing to the counter for longer than a hold lives, so only its TTL moves.
async fn outlive_a_hold(store: &SpendCounters) {
    let counter = SpendCounter::parse(KEY).unwrap();
    for _ in 0..5 {
        tokio::time::sleep(HOLD_TTL * 13 / 50).await;
        store.increment(&counter, Number::Float(0.0)).await.unwrap();
    }
}

#[tokio::test]
async fn a_request_whose_process_died_stops_blocking_its_budget_while_traffic_continues() {
    let server = RedisServer::start().await.unwrap();
    let store = expiring_store(&server);
    let budgets = Budgets::new(Arc::clone(&store));
    held(&budgets, &request("crashed", 10.0)).await;
    assert!(matches!(
        admit(&budgets, &request("blocked", 10.0), &[]).await,
        Admission::Refused { .. }
    ));
    assert_eq!(spend(&store).await, Some(10.0));

    outlive_a_hold(&store).await;

    held(&budgets, &request("next", 10.0)).await;
    assert_eq!(spend(&store).await, Some(10.0));
}

#[rstest]
#[case::charged(2.0)]
#[case::charged_what_it_held(6.0)]
#[case::released(0.0)]
#[tokio::test]
async fn a_request_that_settles_after_its_hold_expired_keeps_the_other_holds(#[case] actual: f64) {
    let server = RedisServer::start().await.unwrap();
    let store = expiring_store(&server);
    let budgets = Budgets::new(Arc::clone(&store));
    let mut slow = held(&budgets, &request("slow", 6.0)).await;
    outlive_a_hold(&store).await;
    let other = held(&budgets, &request("other", 6.0)).await;
    assert_eq!(spend(&store).await, Some(6.0));

    let settled = settle(&budgets, &store, &slow, actual).await;
    stamp(&mut slow, &settled.adjustments);
    assert_eq!(spend(&store).await, Some(6.0 + actual));
    settle(&budgets, &store, &slow, actual).await;
    assert_eq!(spend(&store).await, Some(6.0 + actual));

    settle(&budgets, &store, &other, 1.0).await;
    assert_eq!(spend(&store).await, Some(actual + 1.0));
}

#[rstest]
#[case::charged(2.0)]
#[case::charged_what_it_held(6.0)]
#[case::released(0.0)]
#[tokio::test]
async fn settling_before_and_after_the_spend_is_stored_gives_an_expired_hold_back_once(
    #[case] actual: f64,
) {
    let server = RedisServer::start().await.unwrap();
    let store = expiring_store(&server);
    let budgets = Budgets::new(Arc::clone(&store));
    let mut slow = held(&budgets, &request("slow", 6.0)).await;
    outlive_a_hold(&store).await;
    held(&budgets, &request("other", 6.0)).await;
    assert_eq!(spend(&store).await, Some(6.0));

    let before = try_settle(&budgets, &store, &slow, actual, false)
        .await
        .unwrap();
    stamp(&mut slow, &before.adjustments);
    assert_eq!(spend(&store).await, Some(6.0));
    let after = try_settle(&budgets, &store, &slow, actual, false)
        .await
        .unwrap();
    for pending in &after.pending {
        let counter = SpendCounter::parse(&pending.counter_key).unwrap();
        store
            .increment(&counter, Number::Float(pending.increment))
            .await
            .unwrap();
    }

    assert_eq!(spend(&store).await, Some(6.0 + actual));
}

#[rstest]
#[tokio::test]
async fn a_counter_whose_expired_hold_cannot_be_read_is_dropped_to_be_seeded_again(
    #[values(true, false)] apply_consistent: bool,
) {
    let server = RedisServer::start().await.unwrap();
    let store = expiring_store(&server);
    let budgets = Budgets::new(Arc::clone(&store));
    let reservation = held(&budgets, &request("slow", 6.0)).await;
    let client = connect(&server);
    let amounts = client.sibling_key(KEY, "hold_amounts").unwrap();
    client
        .send(commands::set(&amounts, "not a hash", HOLD_TTL))
        .await
        .unwrap();

    let settled = try_settle(&budgets, &store, &reservation, 2.0, apply_consistent).await;

    assert!(settled.is_err());
    assert_eq!(spend(&store).await, None);
}
