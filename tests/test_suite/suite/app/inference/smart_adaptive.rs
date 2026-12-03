//! The adaptive router in the call pipeline (design §8.24.4). Which model a Thompson draw picks
//! is random, so these cases fix the eligible set (the caller's tier floor, the caller's grants)
//! to one model and check the rest around the draw: eligibility, the refusal when nothing is
//! eligible, the cells being read once per refresh, and a failing store leaving the priors.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use litellm_app::error::AppError;
use litellm_app::platform::error::PlatformError;
use litellm_app::router::smart::adaptive::{AdaptiveStrategy, MIN_TIER_HEADER, MODEL_HEADER};
use litellm_app::router::smart::hook::{SmartRuntime, SmartStrategy};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::RouterProfileId;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::adaptive::{
    AdaptiveStore, AdaptiveStoreError, CellDelta, FlushReport, SessionTotals, SessionWrite,
    StoredCell,
};
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, chat, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

#[derive(Default)]
struct Cells {
    reads: AtomicUsize,
    failing: AtomicBool,
}

#[derive(Clone, Default)]
struct CountingStore(Arc<Cells>);

impl AdaptiveStore for CountingStore {
    async fn flush_cells(&self, deltas: &[CellDelta]) -> Result<FlushReport, AdaptiveStoreError> {
        Ok(FlushReport {
            applied: deltas.len() as u64,
            ..FlushReport::default()
        })
    }

    async fn cells(&self, _: RouterProfileId) -> Result<Vec<StoredCell>, AdaptiveStoreError> {
        self.0.reads.fetch_add(1, Ordering::SeqCst);
        if self.0.failing.load(Ordering::SeqCst) {
            return Err(AdaptiveStoreError::Db("down".to_owned()));
        }
        Ok(Vec::new())
    }

    async fn session_totals(
        &self,
        _: RouterProfileId,
    ) -> Result<Vec<SessionTotals>, AdaptiveStoreError> {
        Ok(Vec::new())
    }

    async fn record_session(&self, _: &SessionWrite) -> Result<bool, AdaptiveStoreError> {
        Ok(false)
    }
}

async fn model(rig: &Rig, name: &str, granted: bool, tier: u32) {
    let group = rig
        .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), granted)
        .await;
    rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    sqlx::query!(
        "UPDATE model_groups SET routing_preferences = $2 WHERE id = $1",
        to_uuid(group.ulid()),
        json!({ "quality_tier": tier })
    )
    .execute(&rig.stack.fx.h.pool)
    .await
    .unwrap();
}

async fn open(case: &str, weak_granted: bool, store: CountingStore) -> Rig {
    let mut rig = Rig::open(case, Setup::default()).await;
    model(&rig, "weak", weak_granted, 1).await;
    model(&rig, "strong", true, 3).await;
    rig.smart_router_group_of(
        "auto",
        "adaptive",
        json!({"available_models": ["weak", "strong"]}),
    )
    .await;
    rig.publish().await;
    rig.smart.set(Arc::new(SmartRuntime::new(BTreeMap::from([(
        RouterKind::Adaptive,
        Arc::new(AdaptiveStrategy::new(store, Duration::from_secs(60))) as Arc<dyn SmartStrategy>,
    )]))));
    rig
}

fn header<'a>(extra: &'a [(String, String)], name: &str) -> Option<&'a str> {
    extra
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

async fn cause(rig: &Rig) -> Value {
    sqlx::query!(
        r#"SELECT routing_decision AS "decision!" FROM spend_events
           WHERE kind = 'usage' AND origin = 'user'"#
    )
    .fetch_one(&rig.stack.fx.h.pool)
    .await
    .unwrap()
    .decision["cause"]
        .clone()
}

#[tokio::test]
async fn the_callers_tier_floor_leaves_only_the_models_that_reach_it() {
    bounded(async {
        let rig = open("inf_adaptive_floor", true, CountingStore::default()).await;

        let response = rig
            .call(chat("auto"), &[(MIN_TIER_HEADER, "3")])
            .await
            .unwrap();

        assert_eq!(response.headers.model_group, "strong");
        assert_eq!(
            header(&response.headers.extra, MODEL_HEADER),
            Some("strong")
        );
        assert_eq!(cause(&rig).await, "bandit");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_floor_no_model_reaches_is_refused_without_an_upstream_call() {
    bounded(async {
        let rig = open(
            "inf_adaptive_floor_too_high",
            true,
            CountingStore::default(),
        )
        .await;

        let outcome = rig.call(chat("auto"), &[(MIN_TIER_HEADER, "4")]).await;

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
async fn a_model_the_caller_may_not_use_is_never_a_candidate() {
    bounded(async {
        let rig = open("inf_adaptive_ungranted", false, CountingStore::default()).await;

        for _ in 0..4 {
            let response = rig.call(chat("auto"), &[]).await.unwrap();
            assert_eq!(response.headers.model_group, "strong");
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn cells_are_read_once_per_refresh_and_a_failing_store_leaves_the_priors() {
    bounded(async {
        let store = CountingStore::default();
        store.0.failing.store(true, Ordering::SeqCst);
        let rig = open("inf_adaptive_cells", true, store.clone()).await;

        for _ in 0..2 {
            let response = rig
                .call(chat("auto"), &[(MIN_TIER_HEADER, "3")])
                .await
                .unwrap();
            assert_eq!(response.headers.model_group, "strong");
        }

        // A failed read is not remembered: each call asks again until one succeeds.
        assert_eq!(store.0.reads.load(Ordering::SeqCst), 2);
        store.0.failing.store(false, Ordering::SeqCst);
        for _ in 0..3 {
            rig.call(chat("auto"), &[(MIN_TIER_HEADER, "3")])
                .await
                .unwrap();
        }
        assert_eq!(store.0.reads.load(Ordering::SeqCst), 3);
        rig.close().await;
    })
    .await;
}
