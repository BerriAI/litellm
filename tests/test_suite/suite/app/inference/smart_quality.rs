//! The quality router in the call pipeline (design §8.24.5): the model is picked among the
//! profile's models the caller may use, from what each group declares in `routing_preferences`,
//! and the response carries label-only router headers.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use litellm_app::router::smart::hook::{SmartRuntime, SmartStrategy};
use litellm_app::router::smart::quality::{
    CAUSE_HEADER, KEYWORD_HEADER, MODEL_HEADER, QualityStrategy,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

async fn model(rig: &Rig, name: &str, granted: bool, prefs: Value) -> ModelGroupId {
    let group = rig
        .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), granted)
        .await;
    rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    sqlx::query!(
        "UPDATE model_groups SET routing_preferences = $2 WHERE id = $1",
        to_uuid(group.ulid()),
        prefs
    )
    .execute(&rig.stack.fx.h.pool)
    .await
    .unwrap();
    group
}

async fn open(case: &str, big_granted: bool) -> Rig {
    let mut rig = Rig::open(case, Setup::default()).await;
    model(&rig, "small", true, json!({"quality_tier": 1})).await;
    model(
        &rig,
        "big",
        big_granted,
        json!({"quality_tier": 3, "keywords": ["kubernetes"]}),
    )
    .await;
    rig.smart_router_group_of(
        "auto",
        "quality",
        json!({"available_models": ["small", "big"]}),
    )
    .await;
    rig.publish().await;
    rig.smart.set(Arc::new(SmartRuntime::new(BTreeMap::from([(
        RouterKind::Quality,
        Arc::new(QualityStrategy::new().unwrap()) as Arc<dyn SmartStrategy>,
    )]))));
    rig
}

fn ask(text: &str) -> Value {
    json!({ "model": "auto", "messages": [{ "role": "user", "content": text }] })
}

fn header<'a>(extra: &'a [(String, String)], name: &str) -> Option<&'a str> {
    extra
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

#[tokio::test]
async fn a_keyword_a_group_declares_picks_that_group_and_the_headers_name_only_labels() {
    bounded(async {
        let rig = open("inf_quality_keyword", true).await;

        let response = rig
            .call(ask("how do I scale kubernetes pods"), &[])
            .await
            .unwrap();

        assert_eq!(response.headers.model_group, "big");
        let extra = &response.headers.extra;
        assert_eq!(header(extra, MODEL_HEADER), Some("big"));
        assert_eq!(header(extra, CAUSE_HEADER), Some("keyword"));
        assert_eq!(header(extra, KEYWORD_HEADER), Some("kubernetes"));
        assert!(
            extra.iter().all(|(_, value)| !value.contains("scale")),
            "{extra:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_short_request_goes_to_the_lowest_tier_model() {
    bounded(async {
        let rig = open("inf_quality_simple", true).await;

        let response = rig.call(ask("hi"), &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "small");
        assert_eq!(
            header(&response.headers.extra, CAUSE_HEADER),
            Some("quality_tier")
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_keyword_of_a_group_the_caller_may_not_use_never_routes_there() {
    bounded(async {
        let rig = open("inf_quality_keyword_ungranted", false).await;

        let response = rig
            .call(ask("how do I scale kubernetes pods"), &[])
            .await
            .unwrap();

        assert_eq!(response.headers.model_group, "small");
        assert_eq!(header(&response.headers.extra, KEYWORD_HEADER), None);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_tie_between_a_priced_and_an_unpriced_group_goes_to_the_priced_one() {
    bounded(async {
        let mut rig = Rig::open("inf_quality_price_view", Setup::default()).await;
        for (name, upstream) in [
            ("a_unpriced", "model-the-catalog-lacks"),
            ("z_priced", PRICED_MODEL),
        ] {
            let group = rig
                .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), true)
                .await;
            rig.deployment(group, STUB, closed_base(), upstream).await;
        }
        rig.smart_router_group_of(
            "auto",
            "quality",
            json!({"available_models": ["a_unpriced", "z_priced"]}),
        )
        .await;
        rig.publish().await;
        rig.smart.set(Arc::new(SmartRuntime::new(BTreeMap::from([(
            RouterKind::Quality,
            Arc::new(QualityStrategy::new().unwrap()) as Arc<dyn SmartStrategy>,
        )]))));

        let response = rig.call(ask("hello"), &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "z_priced");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_price_view_prices_a_catalog_model_and_leaves_an_unknown_one_unpriced() {
    use litellm_app::router::smart::savings::input_cost_per_token;
    bounded(async {
        let mut rig = Rig::open("inf_price_view", Setup::default()).await;
        let priced = rig
            .group_granted(
                "priced",
                ModelGroupKind::Exact,
                GroupPolicy::default(),
                true,
            )
            .await;
        rig.deployment(priced, STUB, closed_base(), PRICED_MODEL)
            .await;
        let unknown = rig
            .group_granted(
                "unknown",
                ModelGroupKind::Exact,
                GroupPolicy::default(),
                true,
            )
            .await;
        rig.deployment(unknown, STUB, closed_base(), "model-the-catalog-lacks")
            .await;
        rig.publish().await;
        let snapshot = rig.services().snapshot.load();
        let principal = rig.principal().await;
        let rows = |group| litellm_app::router::group_deployments(&snapshot, &principal, group);

        let priced_cost = input_cost_per_token(&snapshot, &rows(priced));

        assert!(
            priced_cost.is_some_and(|cost| cost > 0.0),
            "{priced_cost:?}"
        );
        assert_eq!(input_cost_per_token(&snapshot, &rows(unknown)), None);
        assert_eq!(input_cost_per_token(&snapshot, &[]), None);
        rig.close().await;
    })
    .await;
}
