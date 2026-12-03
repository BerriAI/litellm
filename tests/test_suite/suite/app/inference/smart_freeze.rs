//! Step 0 in the call pipeline (design §8.24.1): a smart router group is admitted at the bound
//! over the candidates the caller may use, the strategy picks the group that serves the call, the
//! target is authorized again, and the usage event names the router and the target.
//!
//! The strategy here is a fixed-target stub of this repository's own seam (`SmartStrategy`): the
//! cases check the pipeline's freeze, authorization and provenance, not a classifier. The upstream
//! is the rig's typed `StubChat` (plan E-T21-1).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use futures_util::future::BoxFuture;
use litellm_app::error::AppError;
use litellm_app::platform::error::PlatformError;
use litellm_app::router::smart::hook::{
    SmartCtx, SmartError, SmartRouting, SmartRuntime, SmartStrategy, StrategyDecision,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_domain::smart_routing::tiers::TierParams;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::config::RouterProfileRow;
use litellm_test_suite::tenant::GroupPolicy;

use super::rig::{Rig, STUB, chat, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

pub(crate) struct FixedTarget {
    pub(crate) candidates: Vec<String>,
    pub(crate) target: String,
    pub(crate) params: TierParams,
}

impl SmartStrategy for FixedTarget {
    fn candidate_groups(&self, _: &RouterProfileRow) -> Vec<String> {
        self.candidates.clone()
    }

    fn route<'a>(
        &'a self,
        _: &'a SmartCtx<'a>,
    ) -> BoxFuture<'a, Result<StrategyDecision, SmartError>> {
        Box::pin(async move {
            let mut decision = StrategyDecision::to(self.target.clone(), Cause::QualityTier);
            decision.params = self.params;
            Ok(decision)
        })
    }
}

pub(crate) fn runtime(strategy: FixedTarget) -> Arc<SmartRuntime> {
    Arc::new(SmartRuntime::new(BTreeMap::from([(
        RouterKind::Quality,
        Arc::new(strategy) as Arc<dyn SmartStrategy>,
    )])))
}

fn to(target: &str) -> FixedTarget {
    FixedTarget {
        candidates: vec![target.to_owned()],
        target: target.to_owned(),
        params: TierParams::default(),
    }
}

async fn stubbed(rig: &Rig, name: &str, granted: bool) -> ModelGroupId {
    let group = rig
        .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), granted)
        .await;
    rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    group
}

#[tokio::test]
async fn a_routed_call_is_served_by_the_target_and_the_event_names_the_router_and_the_target() {
    bounded(async {
        let mut rig = Rig::open("inf_smart_routed", Setup::default()).await;
        let target = stubbed(&rig, "stubbed", true).await;
        let router = rig.smart_router_group("auto").await;
        rig.publish().await;
        rig.smart.set(runtime(to("stubbed")));

        let response = rig.call(chat("auto"), &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "stubbed");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        let pool = &rig.stack.fx.h.pool;
        let row = sqlx::query!(
            r#"SELECT requested_group_id AS "requested!", served_group_id AS "served!",
                      routing_decision AS "decision!"
               FROM spend_events WHERE kind = 'usage' AND origin = 'user'"#
        )
        .fetch_one(pool)
        .await
        .unwrap();
        assert_eq!(row.requested, to_uuid(router.ulid()));
        assert_eq!(row.served, to_uuid(target.ulid()));
        assert_eq!(row.decision["router_type"], "quality");
        assert_eq!(row.decision["cause"], "quality_tier");
        assert_eq!(row.decision["router_group_id"], router.to_string());
        let text = rig.metrics.render();
        assert!(
            text.contains(
                r#"litellm_smart_route_total{cause="quality_tier",router_type="quality"} 1"#
            ),
            "{text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_target_the_caller_may_not_use_is_403_and_no_upstream_is_called() {
    bounded(async {
        let mut rig = Rig::open("inf_smart_forbidden", Setup::default()).await;
        stubbed(&rig, "open", true).await;
        stubbed(&rig, "closed", false).await;
        rig.smart_router_group("auto").await;
        rig.publish().await;
        rig.smart.set(runtime(FixedTarget {
            candidates: vec!["open".to_owned()],
            target: "closed".to_owned(),
            params: TierParams::default(),
        }));

        let outcome = rig.call(chat("auto"), &[]).await;

        assert!(
            matches!(
                outcome,
                Err(AppError::Platform(PlatformError::SmartRouteTargetForbidden))
            ),
            "{outcome:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_router_with_no_candidate_the_caller_may_use_is_refused_before_admission() {
    bounded(async {
        let mut rig = Rig::open("inf_smart_no_candidate", Setup::default()).await;
        stubbed(&rig, "closed", false).await;
        rig.smart_router_group("auto").await;
        rig.publish().await;
        rig.smart.set(runtime(to("closed")));

        let outcome = rig.call(chat("auto"), &[]).await;

        assert!(
            matches!(
                outcome,
                Err(AppError::Platform(PlatformError::SmartRouteTargetForbidden))
            ),
            "{outcome:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn candidates_leave_out_groups_the_caller_may_not_use_and_router_groups() {
    bounded(async {
        let mut rig = Rig::open("inf_smart_candidates", Setup::default()).await;
        let open = stubbed(&rig, "open", true).await;
        stubbed(&rig, "closed", false).await;
        let router = rig.smart_router_group("auto").await;
        rig.smart_router_group("other-router").await;
        rig.publish().await;
        let smart = runtime(FixedTarget {
            candidates: vec![
                "open".to_owned(),
                "closed".to_owned(),
                "other-router".to_owned(),
                "open".to_owned(),
            ],
            target: "open".to_owned(),
            params: TierParams::default(),
        });

        let snapshot = rig.stack.running.handle.load();
        let principal = rig.principal().await;
        let router_row = litellm_app::router::group_row(&snapshot, &principal, router)
            .unwrap()
            .clone();
        let candidates = smart
            .candidates(&snapshot, &principal, &router_row)
            .unwrap();

        assert_eq!(candidates, vec![open]);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_router_group_cannot_route_into_another_router_group() {
    bounded(async {
        let mut rig = Rig::open("inf_smart_nested", Setup::default()).await;
        stubbed(&rig, "open", true).await;
        rig.smart_router_group("auto").await;
        rig.smart_router_group("inner").await;
        rig.publish().await;
        rig.smart.set(runtime(FixedTarget {
            candidates: vec!["open".to_owned()],
            target: "inner".to_owned(),
            params: TierParams::default(),
        }));

        let outcome = rig.call(chat("auto"), &[]).await;

        assert!(
            matches!(
                outcome,
                Err(AppError::Platform(PlatformError::SmartRouteTargetForbidden))
            ),
            "{outcome:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_router_group_is_unavailable_while_no_strategy_serves_its_profile_kind() {
    bounded(async {
        let mut rig = Rig::open("inf_smart_unavailable", Setup::default()).await;
        let router = rig.smart_router_group("auto").await;
        rig.publish().await;
        rig.smart.set(Arc::new(SmartRuntime::new(BTreeMap::new())));

        let outcome = rig.call(chat("auto"), &[]).await;

        assert!(
            matches!(outcome, Err(AppError::ModelUnavailable { group }) if group == router),
            "{outcome:?}"
        );
        rig.close().await;
    })
    .await;
}
