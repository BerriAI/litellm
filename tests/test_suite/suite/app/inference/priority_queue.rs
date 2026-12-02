//! The priority queue inside the pipeline (design §8.24.8): the class admission of a call runs
//! first, then the call waits in the group's queue, and the response says so. The tag routing
//! User-Agent rule works without any request log.

use std::num::NonZeroU64;
use std::time::Duration;

use litellm_app::error::AppError;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::{DeploymentParams, RoutingPolicy};
use litellm_domain::router::priority_queue::QueueLimits;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::json;

use super::rig::{Rig, STUB, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

fn limits() -> QueueLimits {
    QueueLimits {
        max_len: 10,
        max_per_principal: 10,
        member_ttl: Duration::from_secs(30),
        poll: Duration::from_millis(50),
        default_priority: 5,
    }
}

fn cooling_for(ms: u64) -> GroupPolicy {
    let mut routing = RoutingPolicy::default();
    routing.retry.base_ms = 1;
    routing.retry.max_ms = 1;
    routing.cooldown.cooldown_ms = NonZeroU64::new(ms).unwrap();
    // A group with one deployment is never cooled by a bare 429 (§8.3 rule 2 needs a non-single
    // group); a per-class allowance of zero makes the first rate limit trip it.
    routing
        .cooldown
        .allowed_fails_per_class
        .insert(UpstreamErrorClass::RateLimited, 0);
    GroupPolicy {
        routing,
        ..GroupPolicy::default()
    }
}

fn once(model: &str) -> serde_json::Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}],
           "litellm": {"num_retries": 0}})
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn both_class_admission_and_priority_queue_apply_in_that_order() {
    bounded(async {
        let mut rig = Rig::open_queued("inf_queue_order", Setup::default(), limits()).await;
        let group = rig
            .group("queued", ModelGroupKind::Exact, cooling_for(900))
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;

        // A rate limit from the only deployment cools it down.
        *rig.stub.fail.lock().unwrap() = Some(litellm_ports::provider::UpstreamError {
            class: UpstreamErrorClass::RateLimited,
            status: Some(429),
            provider_code: None,
            retry_after: None,
            sent: true,
        });
        assert!(matches!(
            rig.call(once("queued"), &[]).await,
            Err(AppError::Upstream(_))
        ));
        *rig.stub.fail.lock().unwrap() = None;
        rig.health.flush().await;
        tokio::time::sleep(Duration::from_millis(150)).await;

        let admitted_before = rig.plans.lock().unwrap().len();
        let call = rig.call(once("queued"), &[]);
        let watch = async {
            tokio::time::sleep(Duration::from_millis(400)).await;
            rig.plans.lock().unwrap().len()
        };
        let (response, admitted_while_waiting) = tokio::join!(call, watch);
        // The call was admitted (its class share judged) before it queued: its plan is
        // recorded while it still waits for the cooling deployment.
        assert_eq!(admitted_while_waiting, admitted_before + 1);
        let response = response.expect("served once the deployment recovered");
        assert!(response.headers.prioritized);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_user_agent_regex_rule_matches_with_no_request_log() {
    bounded(async {
        let mut rig = Rig::open(
            "inf_tag_user_agent",
            Setup {
                key_allowed_tags: vec!["platinum".to_owned()],
                tags: vec![("platinum".to_owned(), None)],
                ..Setup::default()
            },
        )
        .await;
        let group = rig
            .group("agents", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        let by_agent = DeploymentParams {
            tag_routing: litellm_domain::router::policy::DeploymentTagRouting {
                tag_regex: vec!["curl/.*".to_owned()],
                ..Default::default()
            },
            ..DeploymentParams::default()
        };
        let curl_only = rig
            .deployment_with(group, STUB, closed_base(), PRICED_MODEL, &by_agent)
            .await;
        rig.publish().await;
        let body = json!({"model": "agents", "messages": [{"role": "user", "content": "hi"}],
                          "litellm": {"tags": ["platinum"]}});
        // The rig has no request log; the header alone reaches the routing rule.
        let response = rig
            .call(body.clone(), &[("user-agent", "curl/8.1")])
            .await
            .expect("the pattern matched the User-Agent");
        assert_eq!(response.headers.deployment, Some(curl_only));
        let refused = rig.call(body, &[("user-agent", "firefox")]).await;
        assert!(refused.is_err(), "no tag, no pattern match, no default");
        rig.close().await;
    })
    .await;
}
