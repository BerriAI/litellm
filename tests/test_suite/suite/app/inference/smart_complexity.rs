//! The complexity router with the local heuristic classifier in the call pipeline (design
//! §8.24.3): the tier of the newest user text picks the tier's target, and a tier whose target the
//! caller may not use goes to the profile's fallback tier.

use std::collections::BTreeMap;
use std::sync::Arc;

use litellm_app::router::smart::complexity::ComplexityStrategy;
use litellm_app::router::smart::hook::{SmartRuntime, SmartStrategy};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, chat, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

async fn open(case: &str, profile: Value, granted: &[(&str, bool)]) -> Rig {
    let rig = Rig::open(case, Setup::default()).await;
    for (name, granted) in granted {
        let group = rig
            .group_granted(
                name,
                ModelGroupKind::Exact,
                GroupPolicy::default(),
                *granted,
            )
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
    }
    rig.smart_router_group_of("auto", "complexity", profile)
        .await;
    rig.publish().await;
    rig.smart.set(Arc::new(SmartRuntime::new(BTreeMap::from([(
        RouterKind::Complexity,
        Arc::new(ComplexityStrategy::new()) as Arc<dyn SmartStrategy>,
    )]))));
    rig
}

async fn decision(rig: &Rig) -> Value {
    sqlx::query!(
        r#"SELECT routing_decision AS "decision!" FROM spend_events
           WHERE kind = 'usage' AND origin = 'user'"#
    )
    .fetch_one(&rig.stack.fx.h.pool)
    .await
    .unwrap()
    .decision
}

fn hello() -> Value {
    json!({ "model": "auto", "messages": [{ "role": "user", "content": "hello" }] })
}

#[tokio::test]
async fn a_short_greeting_is_simple_and_goes_to_the_simple_tier_target() {
    bounded(async {
        let rig = open(
            "inf_complexity_simple",
            json!({"tiers": {
                "SIMPLE": "cheap", "MEDIUM": "mid", "COMPLEX": "mid", "REASONING": "mid"
            }}),
            &[("cheap", true), ("mid", true)],
        )
        .await;

        let response = rig.call(hello(), &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "cheap");
        let decided = decision(&rig).await;
        assert_eq!(decided["cause"], "heuristic_scorer");
        assert_eq!(decided["tier"], "SIMPLE");
        assert_eq!(decided["router_type"], "complexity");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_tier_target_the_caller_may_not_use_goes_to_the_fallback_tier() {
    bounded(async {
        let rig = open(
            "inf_complexity_fallback_tier",
            json!({
                "tiers": {
                    "SIMPLE": "locked", "MEDIUM": "mid", "COMPLEX": "mid", "REASONING": "mid"
                },
                "fallback_tier": "MEDIUM"
            }),
            &[("locked", false), ("mid", true)],
        )
        .await;

        let response = rig.call(hello(), &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "mid");
        assert_eq!(decision(&rig).await["tier"], "MEDIUM");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_pool_tier_serves_from_its_first_model_the_caller_may_use() {
    bounded(async {
        let rig = open(
            "inf_complexity_pool",
            json!({"tiers": {
                "SIMPLE": ["locked", "second"], "MEDIUM": "second",
                "COMPLEX": "second", "REASONING": "second"
            }}),
            &[("locked", false), ("second", true)],
        )
        .await;

        let response = rig.call(hello(), &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "second");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_profile_with_a_classifier_this_strategy_does_not_run_is_unavailable() {
    bounded(async {
        let rig = open(
            "inf_complexity_other_classifier",
            json!({
                "tiers": {
                    "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "cheap", "REASONING": "cheap"
                },
                "classifier_type": "heuristic_v2"
            }),
            &[("cheap", true)],
        )
        .await;

        let outcome = rig.call(hello(), &[]).await;

        assert!(outcome.is_err(), "{outcome:?}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_decision_records_the_savings_baseline_of_the_hardest_tier() {
    bounded(async {
        let rig = open(
            "inf_complexity_savings_baseline",
            json!({"tiers": {
                "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "mid", "REASONING": "mid"
            }}),
            &[("cheap", true), ("mid", true)],
        )
        .await;

        rig.call(hello(), &[]).await.unwrap();

        let decided = decision(&rig).await;
        assert_eq!(
            decided["savings_baseline_model"],
            format!("{STUB}/{PRICED_MODEL}")
        );
        assert!(
            decided["savings_baseline_deployment_id"].is_string(),
            "{decided}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_smart_routed_request_total_equals_the_sum_of_its_events_and_counts_one_request() {
    bounded(async {
        let rig = open(
            "inf_complexity_aggregate",
            json!({"tiers": {
                "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "cheap", "REASONING": "cheap"
            }}),
            &[("cheap", true)],
        )
        .await;

        rig.call(hello(), &[]).await.unwrap();

        let pool = &rig.stack.fx.h.pool;
        let event_cost = sqlx::query_scalar!(
            r#"SELECT coalesce(sum(cost), 0) AS "cost!" FROM spend_events WHERE kind = 'usage'"#
        )
        .fetch_one(pool)
        .await
        .unwrap();
        let rolled_up = sqlx::query_scalar!(
            r#"SELECT coalesce(sum(cost), 0) AS "cost!" FROM spend_rollups
               WHERE scope_type = 'team' AND period_type = 'month'"#
        )
        .fetch_one(pool)
        .await
        .unwrap();
        assert_eq!(
            rolled_up, event_cost,
            "the team total is the sum of its events"
        );
        assert!(!event_cost.is_zero(), "the routed group is priced");
        let requests = sqlx::query_scalar!(
            r#"SELECT coalesce(sum(requests), 0)::bigint AS "n!" FROM spend_rollups
               WHERE scope_type = 'team' AND period_type = 'month'"#
        )
        .fetch_one(pool)
        .await
        .unwrap();
        assert_eq!(requests, 1);
        rig.close().await;
    })
    .await;
}
