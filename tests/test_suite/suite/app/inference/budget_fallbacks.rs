//! The budget chain of a model group (`budget_fallbacks`; design §8.3 and appendix A.3.3
//! `model_max_budget_limiter`, ruling 126) over the real admission stack: a per-model budget that
//! refuses the request's first admission hands the call to the group's budget chain, each target
//! authorized again and admitted at its own price; anything else stays the 402 it was.
//!
//! The serving upstream is the typed `ChatProvider` stub (`rig::StubChat`, the D2 exception of
//! `success.rs`); the refused groups point at a `FaultProxy` that records any request, so a case
//! shows that nothing reached them.

use std::sync::atomic::Ordering;

use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cost::bound::PRICE_MISSING;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::limits::LimitPolicy;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::json;

use super::rig::{Rig, STUB, base_of, chat, closed_base, closed_port};
use super::success::{PRICED_MODEL, expected_cost};
use crate::app::admission::e2e::{Setup, policy};
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;

/// A budget no call fits in.
const TINY: &str = "0.0000001";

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

async fn recorder() -> FaultProxy {
    FaultProxy::start(
        format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
        Fault::CaptureThenReset,
    )
    .await
    .unwrap()
}

/// Gives the caller's key a per-model budget no call fits in on each of `groups`.
async fn exhaust(rig: &mut Rig, groups: &[ModelGroupId]) {
    let limited = LimitPolicy {
        resource_budgets: groups
            .iter()
            .map(|group| (ResourceRef::ModelGroup(*group), monthly(TINY)))
            .collect(),
        ..LimitPolicy::default()
    };
    sqlx::query!(
        "UPDATE api_keys SET limit_policy = $2 WHERE id = $1",
        to_uuid(rig.stack.key.key.ulid()),
        serde_json::to_value(&limited).unwrap()
    )
    .execute(rig.pg())
    .await
    .unwrap();
    rig.publish().await;
}

/// A priced group whose only deployment is the recorder: a call admitted on it would be seen.
async fn refused_group(
    rig: &Rig,
    name: &str,
    proxy: &FaultProxy,
    edit: impl FnOnce(&mut RoutingPolicy),
) -> ModelGroupId {
    let group = rig.group(name, ModelGroupKind::Exact, quick(edit)).await;
    rig.deployment(
        group,
        "mistral",
        base_of(proxy.addr()),
        "mistral-large-latest",
    )
    .await;
    group
}

/// The groups of the plans the call put to admission, in order.
fn admitted_groups(rig: &Rig) -> Vec<ModelGroupId> {
    rig.plans
        .lock()
        .unwrap()
        .iter()
        .map(|plan| plan.served_group)
        .collect()
}

#[tokio::test]
async fn a_model_budget_breach_is_served_by_the_budget_fallback_at_its_own_price() {
    bounded(async {
        let mut rig = Rig::open("bfb_served", Setup::default()).await;
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(backup, STUB, closed_base(), PRICED_MODEL)
            .await;
        let proxy = recorder().await;
        let primary = refused_group(&rig, "primary", &proxy, |r| {
            r.fallbacks.budget = vec![backup];
        })
        .await;
        rig.publish().await;
        exhaust(&mut rig, &[primary]).await;

        let response = rig.call(chat("primary"), &[]).await.unwrap();

        assert_eq!(response.status, 200);
        assert!(response.headers.fallback, "a budget fallback is a fallback");
        assert_eq!(response.headers.model_group, "backup");
        assert_eq!(
            response.headers.response_cost,
            Some(expected_cost(&rig)),
            "billed at the fallback's own price"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert!(
            proxy.captured_requests().is_empty(),
            "the refused group is never called"
        );
        let groups = admitted_groups(&rig);
        assert_eq!(groups[0], primary, "the first admission was the request's");
        assert!(
            groups[1..].iter().all(|group| *group == backup),
            "{groups:?}"
        );
        assert_eq!(
            rig.stack.operations().await,
            1,
            "the refused admission wrote nothing; only the fallback's operation exists"
        );
        assert_eq!(rig.stack.in_state("settled").await, 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_unpriced_budget_fallback_is_refused_price_missing_and_nothing_is_sent() {
    bounded(async {
        let mut rig = Rig::open("bfb_unpriced", Setup::default()).await;
        let proxy = recorder().await;
        let backup = rig
            .group("unpriced-backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(
            backup,
            "mistral",
            base_of(proxy.addr()),
            "model-nobody-prices",
        )
        .await;
        let primary = refused_group(&rig, "primary", &proxy, |r| {
            r.fallbacks.budget = vec![backup];
        })
        .await;
        rig.publish().await;
        exhaust(&mut rig, &[primary]).await;

        let body = json!({"model": "primary", "max_tokens": 5,
                          "messages": [{"role": "user", "content": "hi"}]});
        let refused = rig.call(body, &[]).await;

        assert!(
            matches!(
                &refused,
                Err(AppError::Admission(AdmissionFailure::Unboundable(refusal)))
                    if refusal.reason == PRICE_MISSING
            ),
            "an unpriced fallback is refused, never admitted on a zero bound: {refused:?}"
        );
        assert_eq!(admitted_groups(&rig), [primary, backup]);
        assert!(proxy.captured_requests().is_empty());
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_model_budget_breach_without_a_budget_fallback_is_402_and_nothing_is_written() {
    bounded(async {
        let mut rig = Rig::open("bfb_none", Setup::default()).await;
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(backup, STUB, closed_base(), PRICED_MODEL)
            .await;
        let proxy = recorder().await;
        // A generic chain is not a budget chain: it answers upstream errors only.
        let primary = refused_group(&rig, "primary", &proxy, |r| {
            r.fallbacks.generic = vec![backup];
        })
        .await;
        rig.publish().await;
        exhaust(&mut rig, &[primary]).await;

        let refused = rig.call(chat("primary"), &[]).await;

        let Err(AppError::Admission(AdmissionFailure::BudgetExceeded { scope })) = refused else {
            panic!("402 as before: {refused:?}");
        };
        assert_eq!(scope.resource, Some(ResourceRef::ModelGroup(primary)));
        assert_eq!(admitted_groups(&rig), [primary]);
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        assert!(proxy.captured_requests().is_empty());
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_budget_fallback_the_caller_cannot_see_is_not_used_and_the_breach_is_402() {
    bounded(async {
        let mut rig = Rig::open("bfb_hidden", Setup::default()).await;
        let hidden = rig
            .group_granted("hidden", ModelGroupKind::Exact, quick(|_| {}), false)
            .await;
        rig.deployment(hidden, STUB, closed_base(), PRICED_MODEL)
            .await;
        let proxy = recorder().await;
        let primary = refused_group(&rig, "primary", &proxy, |r| {
            r.fallbacks.budget = vec![hidden];
        })
        .await;
        rig.publish().await;
        exhaust(&mut rig, &[primary]).await;

        let refused = rig.call(chat("primary"), &[]).await;

        let Err(AppError::Admission(AdmissionFailure::BudgetExceeded { scope })) = refused else {
            panic!("the original 402 stands: {refused:?}");
        };
        assert_eq!(scope.resource, Some(ResourceRef::ModelGroup(primary)));
        assert_eq!(
            admitted_groups(&rig),
            [primary],
            "the caller may not use the hidden group, so nothing was admitted on it"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_owner_budget_breach_does_not_open_the_budget_chain() {
    bounded(async {
        let mut rig = Rig::open(
            "bfb_owner",
            Setup {
                key_policy: Some(policy(Some(monthly(TINY)), None)),
                ..Setup::default()
            },
        )
        .await;
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(backup, STUB, closed_base(), PRICED_MODEL)
            .await;
        let proxy = recorder().await;
        let primary = refused_group(&rig, "primary", &proxy, |r| {
            r.fallbacks.budget = vec![backup];
        })
        .await;
        rig.publish().await;

        let refused = rig.call(chat("primary"), &[]).await;

        let Err(AppError::Admission(AdmissionFailure::BudgetExceeded { scope })) = refused else {
            panic!("the key's whole budget refuses: {refused:?}");
        };
        assert_eq!(scope.resource, None, "the owner's own budget");
        assert_eq!(
            admitted_groups(&rig),
            [primary],
            "every target would spend from the same budget, so none is tried"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rig.stack.operations().await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_budget_fallback_over_its_own_budget_is_passed_over_for_the_next() {
    bounded(async {
        let mut rig = Rig::open("bfb_next", Setup::default()).await;
        let proxy = recorder().await;
        let spent = refused_group(&rig, "spent", &proxy, |_| {}).await;
        let backup = rig
            .group("backup", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(backup, STUB, closed_base(), PRICED_MODEL)
            .await;
        let primary = refused_group(&rig, "primary", &proxy, |r| {
            r.fallbacks.budget = vec![spent, backup];
        })
        .await;
        rig.publish().await;
        exhaust(&mut rig, &[primary, spent]).await;

        let response = rig.call(chat("primary"), &[]).await.unwrap();

        assert_eq!(response.headers.model_group, "backup");
        assert_eq!(response.headers.response_cost, Some(expected_cost(&rig)));
        let groups = admitted_groups(&rig);
        assert_eq!(groups[..2], [primary, spent], "{groups:?}");
        assert!(
            groups[2..].iter().all(|group| *group == backup),
            "{groups:?}"
        );
        assert!(proxy.captured_requests().is_empty());
        assert_eq!(rig.stack.operations().await, 1);
        rig.close().await;
    })
    .await;
}
