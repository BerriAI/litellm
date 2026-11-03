//! The success path of the pipeline: settlement arithmetic, response headers, the cache write
//! after commit, a cache hit, `post_call` plugins and the settlement retry loop.
//!
//! D2 exception (plan E-T21-1, control-side ruling): the upstream here is a typed `ChatProvider`
//! stub (`rig::StubChat`) injected through the provider port. Its usage numbers are chosen by the
//! tests and serve only to check this repository's arithmetic and control flow; the stub imitates
//! no provider's bytes. Real-byte success replays arrive with Task 33.

use std::sync::atomic::Ordering;

use litellm_app::error::AppError;
use litellm_app::inference::ResponseBody;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::money::Money;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::Value;

use super::rig::{Edit, Rig, STUB, base_of, binding, chat, closed_base};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const PRICED_MODEL: &str = "gpt-4o";

fn quick(edit: impl FnOnce(&mut RoutingPolicy)) -> GroupPolicy {
    let mut routing = RoutingPolicy::default();
    routing.retry.base_ms = 1;
    routing.retry.max_ms = 1;
    edit(&mut routing);
    GroupPolicy {
        routing,
        ..GroupPolicy::default()
    }
}

/// What the stub's usage costs under the catalog row of the priced model.
fn expected_cost(rig: &Rig) -> Money {
    let snapshot = rig.stack.running.handle.load();
    let entry = snapshot
        .catalog
        .as_deref()
        .unwrap()
        .entry(PRICED_MODEL)
        .unwrap();
    let version = PriceVersion {
        catalog: snapshot.global.active_catalog.as_ref().unwrap().id,
        overrides: OverridesRevision(0),
    };
    apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &rig.stub.usage,
        &PricingContext {
            at: jiff::Timestamp::now(),
            explicit_cache: false,
            price_version: version,
        },
    )
    .unwrap()
    .total
}

fn answer(body: &ResponseBody<litellm_app::inference::ChatEndpoint>) -> Value {
    let ResponseBody::Complete(response) = body;
    serde_json::to_value(response).unwrap()["choices"][0]["message"]["content"].clone()
}

async fn stubbed(rig: &mut Rig, name: &str) -> litellm_domain::ids::DeploymentId {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    let deployment = rig
        .deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
    deployment
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn success_settles_at_the_priced_amount_and_sets_the_headers() {
    bounded(async {
        let mut rig = Rig::open("inf_ok", Setup::default()).await;
        let deployment = stubbed(&mut rig, "stubbed").await;
        let response = rig.call(chat("stubbed"), &[]).await.unwrap();
        let cost = expected_cost(&rig);
        assert!(cost > Money::ZERO);
        assert_eq!(response.status, 200);
        assert_eq!(response.headers.response_cost, cost);
        assert_eq!(response.headers.model_group, "stubbed");
        assert_eq!(response.headers.deployment, Some(deployment));
        assert!(!response.headers.fallback);
        assert_eq!(answer(&response.body), "original");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(rig.stack.in_state("settled").await, 1);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        let text = rig.metrics.render();
        assert!(
            text.contains(r#"provider="stubchat",status_class="2xx"} 1"#),
            "{text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_fallback_success_is_marked_and_names_the_serving_group() {
    bounded(async {
        let mut rig = Rig::open("inf_ok_fallback", Setup::default()).await;
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(backup, STUB, closed_base(), PRICED_MODEL)
            .await;
        let primary = rig
            .group(
                "primary",
                ModelGroupKind::Exact,
                quick(|r| r.fallbacks.generic = vec![backup]),
            )
            .await;
        rig.deployment(
            primary,
            "mistral",
            base_of("127.0.0.1:1".parse().unwrap()),
            "mistral-small-latest",
        )
        .await;
        rig.publish().await;
        let response = rig.call(chat("primary"), &[]).await.unwrap();
        assert!(response.headers.fallback);
        assert_eq!(response.headers.model_group, "backup");
        assert_eq!(response.headers.response_cost, expected_cost(&rig));
        assert_eq!(
            rig.stack.in_state("settled").await,
            2,
            "the failed attempt and the served one"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_cache_hit_settles_at_zero_without_calling_the_provider() {
    bounded(async {
        let mut rig = Rig::open("inf_ok_cache", Setup::default()).await;
        stubbed(&mut rig, "cached").await;
        rig.call(chat("cached"), &[]).await.unwrap();
        assert!(
            rig.cache_slot.lock().unwrap().is_some(),
            "written after the commit"
        );
        rig.cache_reuse.store(true, Ordering::SeqCst);
        let hit = rig.call(chat("cached"), &[]).await.unwrap();
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(hit.headers.response_cost, Money::ZERO);
        assert_eq!(answer(&hit.body), "original");
        assert_eq!(rig.stack.in_state("settled").await, 2);
        let events = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
            .fetch_one(&rig.stack.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(events, 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn post_call_plugins_rewrite_the_answer_but_not_the_cached_result() {
    bounded(async {
        let mut rig = Rig::open_full(
            "inf_ok_post",
            Setup::default(),
            false,
            vec![binding(Edit::RewriteAnswer)],
        )
        .await;
        stubbed(&mut rig, "plugged").await;
        let response = rig.call(chat("plugged"), &[]).await.unwrap();
        assert_eq!(answer(&response.body), "rewritten");
        let stored = rig.cache_slot.lock().unwrap().clone().unwrap();
        assert_eq!(stored.body["choices"][0]["message"]["content"], "original");
        assert!(stored.complete);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unconfirmed_settlements_are_retried_three_times_then_refused() {
    bounded(async {
        let mut rig = Rig::open("inf_ok_retry", Setup::default()).await;
        stubbed(&mut rig, "retried").await;
        rig.settle_retries.store(3, Ordering::SeqCst);
        let settled = rig.call(chat("retried"), &[]).await;
        assert!(
            settled.is_ok(),
            "the third retry reaches the ledger: {settled:?}"
        );
        assert_eq!(rig.stack.in_state("settled").await, 1);
        rig.settle_retries.store(4, Ordering::SeqCst);
        let refused = rig.call(chat("retried"), &[]).await;
        assert!(
            matches!(refused, Err(AppError::SettlementUnavailable)),
            "{refused:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_unauthorized_fallback_target_is_skipped() {
    bounded(async {
        let mut rig = Rig::open("inf_ok_skip", Setup::default()).await;
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(backup, STUB, closed_base(), PRICED_MODEL)
            .await;
        let forbidden = rig
            .group_granted("forbidden", ModelGroupKind::Exact, quick(|_| {}), false)
            .await;
        rig.deployment(forbidden, STUB, closed_base(), PRICED_MODEL)
            .await;
        let primary = rig
            .group(
                "primary",
                ModelGroupKind::Exact,
                quick(|r| r.fallbacks.generic = vec![forbidden, backup]),
            )
            .await;
        rig.deployment(
            primary,
            "mistral",
            base_of("127.0.0.1:1".parse().unwrap()),
            "mistral-small-latest",
        )
        .await;
        rig.publish().await;
        let response = rig.call(chat("primary"), &[]).await.unwrap();
        assert_eq!(response.headers.model_group, "backup");
        assert!(
            rig.plans
                .lock()
                .unwrap()
                .iter()
                .all(|plan| plan.served_group != forbidden),
            "the caller may not use that group, so no attempt was admitted on it"
        );
        rig.close().await;
    })
    .await;
}
