//! The complexity router with the local heuristic classifier in the call pipeline (design
//! §8.24.3): the tier of the newest user text picks the tier's target, and a tier whose target the
//! caller may not use goes to the profile's fallback tier.

use std::collections::BTreeMap;
use std::sync::Arc;

use litellm_app::error::AppError;
use litellm_app::router::smart::complexity::ComplexityStrategy;
use litellm_app::router::smart::hook::{SmartRuntime, SmartStrategy};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

async fn open(case: &str, profile: Value, granted: &[(&str, bool)]) -> Rig {
    let groups: Vec<(&str, bool, &str)> = granted
        .iter()
        .map(|(name, granted)| (*name, *granted, PRICED_MODEL))
        .collect();
    open_on(case, profile, &groups).await
}

/// [`open`] with each group's deployment on its own catalog model.
async fn open_on(case: &str, profile: Value, groups: &[(&str, bool, &str)]) -> Rig {
    let mut rig = Rig::open(case, Setup::default()).await;
    for (name, granted, model) in groups {
        let group = rig
            .group_granted(
                name,
                ModelGroupKind::Exact,
                GroupPolicy::default(),
                *granted,
            )
            .await;
        rig.deployment(group, STUB, closed_base(), model).await;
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
async fn a_tier_target_the_caller_may_not_use_goes_to_the_default_target() {
    bounded(async {
        let mut rig = open(
            "inf_complexity_default_target",
            json!({"tiers": {
                "SIMPLE": "locked", "MEDIUM": "mid", "COMPLEX": "mid", "REASONING": "mid"
            }}),
            &[("locked", false), ("mid", true)],
        )
        .await;
        rig.set_default_target("auto", "mid").await;
        rig.publish().await;

        let response = rig.call(hello(), &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "mid");
        assert_eq!(decision(&rig).await["cause"], "default_model_fallback");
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
async fn a_model_classifier_profile_on_a_strategy_without_classifier_calls_is_unavailable() {
    bounded(async {
        let rig = open(
            "inf_complexity_other_classifier",
            json!({
                "tiers": {
                    "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "cheap", "REASONING": "cheap"
                },
                "classifier_type": "llm",
                "classifier_llm_config": { "model": "cheap" }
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

const FOUR_TIERS_SPLIT: &str = r#"{
    "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "cheap", "REASONING": "strong"
}"#;

fn split_tiers() -> Value {
    serde_json::from_str(FOUR_TIERS_SPLIT).unwrap()
}

#[tokio::test]
async fn a_keyword_tier_rule_forces_its_tier_before_the_scorer_is_asked() {
    bounded(async {
        let rig = open(
            "inf_complexity_keyword_rule",
            json!({
                "tiers": split_tiers(),
                "keyword_tier_rules": [{ "keywords": ["audit-trail"], "tier": "REASONING" }]
            }),
            &[("cheap", true), ("strong", true)],
        )
        .await;
        let body = json!({
            "model": "auto",
            "messages": [{ "role": "user", "content": "audit-trail hello" }]
        });

        let response = rig.call(body, &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "strong");
        let decided = decision(&rig).await;
        assert_eq!(decided["cause"], "literal_keyword_match");
        assert_eq!(decided["tier"], "REASONING");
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
async fn a_housekeeping_ask_goes_to_the_cheapest_configured_tier() {
    bounded(async {
        let rig = open(
            "inf_complexity_housekeeping",
            json!({
                "tiers": split_tiers(),
                "route_housekeeping_to_cheapest_tier": true,
                "housekeeping_patterns": ["generate-title"],
                "keyword_tier_rules": [{ "keywords": ["never-matches-here"], "tier": "REASONING" }]
            }),
            &[("cheap", true), ("strong", true)],
        )
        .await;
        let body = json!({
            "model": "auto",
            "messages": [{ "role": "user", "content": "generate-title for this chat" }]
        });

        let response = rig.call(body, &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "cheap");
        assert_eq!(decision(&rig).await["cause"], "housekeeping");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_plan_mode_floor_raises_the_tier_when_nothing_outranks_it() {
    bounded(async {
        let rig = open(
            "inf_complexity_plan_floor",
            json!({
                "tiers": split_tiers(),
                "plan_mode_min_tier": "REASONING"
            }),
            &[("cheap", true), ("strong", true)],
        )
        .await;
        let mut body = hello();
        body["tools"] = json!([{ "type": "function", "function": { "name": "exit_plan_mode" } }]);

        let response = rig.call(body, &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "strong");
        assert_eq!(decision(&rig).await["cause"], "plan_mode");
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

fn output_cap(raw: &[u8]) -> Option<u64> {
    let body: Value = serde_json::from_slice(raw).unwrap();
    ["max_tokens", "max_completion_tokens"]
        .iter()
        .find_map(|key| body.get(*key).and_then(Value::as_u64))
}

async fn capped_call(
    case: &str,
    profile: Value,
    asked: impl Fn(u64) -> Option<u64>,
) -> (u64, Option<u64>, Vec<u8>, Option<u64>) {
    let rig = open(case, profile, &[("cheap", true)]).await;
    let ceiling = rig
        .stack
        .running
        .handle
        .load()
        .catalog
        .as_deref()
        .and_then(|catalog| catalog.entry(PRICED_MODEL))
        .and_then(|entry| entry.capabilities.max_output_tokens)
        .unwrap();
    let asked = asked(ceiling);
    let mut body = json!({ "model": "auto",
                           "messages": [{ "role": "user", "content": "hello" }] });
    if let Some(asked) = asked {
        body["max_tokens"] = json!(asked);
    }
    rig.call(body, &[]).await.unwrap();
    let sent = rig.stub.seen.lock().unwrap()[0].max_tokens;
    let reserved = rig.stub.raws.lock().unwrap()[0].to_vec();
    rig.close().await;
    (ceiling, sent, reserved, asked)
}

fn from_tier_model(policy: bool) -> Value {
    json!({"tiers": {
        "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "cheap", "REASONING": "cheap"
    }, "max_tokens_from_tier_model": policy})
}

/// User ruling 2026-12-06 (ruling 97): only the tiers whose models can produce the caller's output
/// cap are eligible; with none eligible the call is refused with 400 naming the limit, never
/// routed at a lower cap (it used to be lowered to the tier's ceiling).
#[tokio::test]
async fn a_caller_cap_above_every_tier_capacity_is_refused_with_the_limit_named() {
    bounded(async {
        let rig = open(
            "inf_complexity_cap_refused",
            from_tier_model(true),
            &[("cheap", true)],
        )
        .await;
        let ceiling = rig
            .stack
            .running
            .handle
            .load()
            .catalog
            .as_deref()
            .and_then(|catalog| catalog.entry(PRICED_MODEL))
            .and_then(|entry| entry.capabilities.max_output_tokens)
            .unwrap();
        let refused = rig
            .call(
                json!({ "model": "auto", "max_tokens": ceiling + 1000,
                        "messages": [{ "role": "user", "content": "hello" }] }),
                &[],
            )
            .await;
        assert!(
            matches!(&refused, Err(AppError::InvalidRequest { reason })
                if reason.contains(&ceiling.to_string())),
            "{refused:?}"
        );
        assert!(
            rig.stub.seen.lock().unwrap().is_empty(),
            "nothing was routed"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_caller_cap_below_the_tier_cap_is_kept_and_reserved_as_it_is() {
    bounded(async {
        let (ceiling, sent, reserved, asked) =
            capped_call("inf_complexity_cap_kept_low", from_tier_model(true), |_| {
                Some(100)
            })
            .await;

        assert!(ceiling > 100);
        assert_eq!(sent, asked);
        assert_eq!(output_cap(&reserved), asked);
    })
    .await;
}

#[tokio::test]
async fn without_a_caller_cap_the_tier_cap_is_used_and_reserved() {
    bounded(async {
        let (ceiling, sent, reserved, asked) =
            capped_call("inf_complexity_cap_filled", from_tier_model(true), |_| None).await;

        assert_eq!(asked, None);
        assert_eq!(sent, Some(ceiling));
        assert_eq!(
            output_cap(&reserved),
            Some(ceiling),
            "the bound the reservation is taken from covers the cap the tier sets"
        );
    })
    .await;
}

#[tokio::test]
async fn without_tier_caps_the_reservation_stays_at_the_callers_cap() {
    bounded(async {
        let (_, sent, reserved, asked) =
            capped_call("inf_complexity_cap_off", from_tier_model(false), |_| {
                Some(100)
            })
            .await;

        assert_eq!(sent, asked);
        assert_eq!(output_cap(&reserved), asked);
    })
    .await;
}

/// User ruling 97, coordinator ruling 100: the strategy chooses among the tiers whose models can
/// produce the caller's output cap. A SIMPLE pool of a small model (gpt-3.5-turbo, 4096 output
/// tokens) and a big one (gpt-4.1, 32768) serves a caller asking 8000 from the big one with the cap
/// unchanged; without a cap the small one, first in the pool, serves.
#[tokio::test]
async fn a_tier_too_small_for_the_caller_cap_is_skipped_and_the_big_one_serves_it_unchanged() {
    bounded(async {
        let rig = open_on(
            "inf_complexity_cap_eligible",
            json!({"tiers": {
                "SIMPLE": ["small", "big"], "MEDIUM": "small",
                "COMPLEX": "small", "REASONING": "small"
            }}),
            &[("small", true, "gpt-3.5-turbo"), ("big", true, "gpt-4.1")],
        )
        .await;
        let mut capped = hello();
        capped["max_tokens"] = json!(8000);

        let served = rig.call(capped, &[]).await.unwrap();

        assert_eq!(
            served.headers.model_group, "big",
            "the small tier is skipped"
        );
        assert_eq!(
            rig.stub.seen.lock().unwrap()[0].max_tokens,
            Some(8000),
            "the big tier receives the caller's cap unchanged"
        );

        let uncapped = rig.call(hello(), &[]).await.unwrap();
        assert_eq!(
            uncapped.headers.model_group, "small",
            "no cap: the pool's first tier"
        );
        rig.close().await;
    })
    .await;
}
