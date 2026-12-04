//! Cache-aware routing of the complexity router in the call pipeline (design §8.24.3): a model of
//! an equal or higher tier whose prompt cache is already warm for the caller's prefix replaces the
//! placed model when the request is strictly cheaper there. The observations are the real Redis
//! store of the rig, written by the same writer the pipeline uses; the prices are the catalog's;
//! only the Anthropic vendor boundary is stubbed.

use std::collections::BTreeMap;
use std::sync::Arc;

use litellm_app::inference::{MessagesEndpoint, ResponseBody};
use litellm_app::router::smart::complexity::ComplexityStrategy;
use litellm_app::router::smart::complexity::facts::RouteEnv;
use litellm_app::router::smart::hook::{SmartRuntime, SmartStrategy};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cache::prefix::ObservedUsage;
use litellm_domain::ids::DeploymentId;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::prompt_cache::ObservationScope;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::rig::{ANTHROPIC_STUB, Rig, Scripted, closed_base};
use super::stream::{all_frames, delta_event, start_event};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const DEAR: &str = "claude-opus-4-5";
const MID: &str = "claude-sonnet-4-6";

fn shared() -> String {
    "the long shared context of the conversation ".repeat(100)
}

fn body() -> Value {
    json!({
        "model": "auto", "max_tokens": 64, "stream": true,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": shared(), "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "and the question"},
        ]}],
    })
}

fn script() -> Vec<Scripted> {
    vec![
        start_event("m1"),
        delta_event("hello"),
        Scripted::Chunk(json!({"type": "message_stop"})),
        Scripted::Usage(Usage {
            input_uncached: 200,
            output_text: 5,
            usage_source: UsageSource::Upstream,
            ..Usage::default()
        }),
    ]
}

/// The two Anthropic models, `dear` (Opus) and `mid` (Sonnet), each alone in its group, the tiers
/// as given, and the router group `auto` with cache-aware routing on unless `extra` says otherwise.
async fn open(case: &str, tiers: Value, extra: Value) -> (Rig, DeploymentId, DeploymentId) {
    let mut rig = Rig::open_messages_native_anthropic(case, Setup::default()).await;
    let dear = rig
        .group_granted("dear", ModelGroupKind::Exact, GroupPolicy::default(), true)
        .await;
    let dear_deployment = rig
        .deployment(dear, ANTHROPIC_STUB, closed_base(), DEAR)
        .await;
    let mid = rig
        .group_granted("mid", ModelGroupKind::Exact, GroupPolicy::default(), true)
        .await;
    let mid_deployment = rig
        .deployment(mid, ANTHROPIC_STUB, closed_base(), MID)
        .await;
    let mut config = json!({
        "tiers": tiers,
        "cache_aware_routing": true,
        "max_tokens_from_tier_model": false,
    });
    config
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().cloned().unwrap_or_default());
    rig.smart_router_group_of("auto", "complexity", config)
        .await;
    rig.publish().await;
    let env = RouteEnv {
        health: rig.health_view(),
        tokenizer: rig.services().tokenizers.get("o200k_base").cloned(),
    };
    let strategy = ComplexityStrategy::new().with_env(env).with_prompt_cache(
        rig.services()
            .prompt_cache
            .clone()
            .expect("the rig keeps prompt-cache observations"),
    );
    rig.smart.set(Arc::new(SmartRuntime::new(BTreeMap::from([(
        RouterKind::Complexity,
        Arc::new(strategy) as Arc<dyn SmartStrategy>,
    )]))));
    (rig, dear_deployment, mid_deployment)
}

/// What the provider reported for the shared prefix on `deployment`: all of it cached.
async fn warm(rig: &Rig, deployment: DeploymentId) {
    warm_by(rig, deployment, 5000).await;
}

/// What the provider reported for the shared prefix on `deployment`: `cached` tokens of it.
async fn warm_by(rig: &Rig, deployment: DeploymentId, cached: u64) {
    let now = jiff::Timestamp::now().as_millisecond();
    let scope = ObservationScope {
        org: rig.stack.fx.org,
        team: rig.stack.fx.team,
        deployment,
    };
    rig.services()
        .prompt_cache
        .as_ref()
        .unwrap()
        .record(
            &scope,
            &body(),
            ObservedUsage {
                input_total: 5100,
                cache_read: 0,
                cache_write_5m: cached,
                cache_write_1h: 0,
            },
            (now - 1000, now),
        )
        .await
        .unwrap();
}

/// The upstream model the one call of the case went to.
async fn served(rig: &Rig) -> String {
    rig.stub_messages_anthropic
        .scripts
        .lock()
        .unwrap()
        .push_back(script());
    let response = rig
        .pipeline::<MessagesEndpoint>()
        .run(rig.inbound(body(), &[]))
        .await
        .unwrap();
    match response.body {
        ResponseBody::Stream(stream) => {
            all_frames(stream).await;
        }
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
    rig.stub_messages_anthropic.served.lock().unwrap()[0].clone()
}

/// Every tier but the top on the dear model, the top on the cheaper one.
fn dear_below_mid() -> Value {
    json!({"SIMPLE": "dear", "MEDIUM": "dear", "COMPLEX": "dear", "REASONING": "mid"})
}

#[tokio::test]
async fn a_cheaper_model_of_a_higher_tier_with_a_warm_cache_replaces_the_placed_one() {
    bounded(async {
        let (rig, _dear, mid) = open("cache_aware_switch", dear_below_mid(), json!({})).await;
        warm(&rig, mid).await;

        assert_eq!(served(&rig).await, MID);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn without_a_warm_cache_the_placement_stands() {
    bounded(async {
        let (rig, _dear, _mid) = open("cache_aware_cold", dear_below_mid(), json!({})).await;

        assert_eq!(served(&rig).await, DEAR);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn another_teams_observation_is_not_read() {
    bounded(async {
        let (rig, _dear, mid) = open("cache_aware_other_team", dear_below_mid(), json!({})).await;
        let scope = ObservationScope {
            org: rig.stack.fx.org,
            team: litellm_domain::ids::TeamId::new(ulid::Ulid::new()),
            deployment: mid,
        };
        let now = jiff::Timestamp::now().as_millisecond();
        rig.services()
            .prompt_cache
            .as_ref()
            .unwrap()
            .record(
                &scope,
                &body(),
                ObservedUsage {
                    input_total: 5100,
                    cache_read: 0,
                    cache_write_5m: 5000,
                    cache_write_1h: 0,
                },
                (now - 1000, now),
            )
            .await
            .unwrap();

        assert_eq!(served(&rig).await, DEAR);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_warm_model_that_is_not_cheaper_does_not_replace_the_placed_one() {
    bounded(async {
        // The placed model is the cheaper one; the dear one is warm for only a few tokens of the
        // prefix, so the rest would be written at its higher write rate. (Fully warm, the dear
        // model is the cheaper one at the catalog's rates: a read is 5e-7 against a 3.75e-6 write.)
        let (rig, dear, _mid) = open(
            "cache_aware_not_cheaper",
            json!({"SIMPLE": "mid", "MEDIUM": "mid", "COMPLEX": "mid", "REASONING": "dear"}),
            json!({}),
        )
        .await;
        warm_by(&rig, dear, 10).await;

        assert_eq!(served(&rig).await, MID);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_profile_without_cache_aware_routing_keeps_the_placement() {
    bounded(async {
        let (rig, _dear, mid) = open(
            "cache_aware_off",
            dear_below_mid(),
            json!({"cache_aware_routing": false}),
        )
        .await;
        warm(&rig, mid).await;

        assert_eq!(served(&rig).await, DEAR);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_request_that_is_not_a_single_prefix_keeps_the_placement() {
    bounded(async {
        let (rig, _dear, mid) = open("cache_aware_no_prefix", dear_below_mid(), json!({})).await;
        warm(&rig, mid).await;
        // No breakpoint: nothing the observations can describe.
        let mut plain = body();
        plain["messages"][0]["content"][0]
            .as_object_mut()
            .unwrap()
            .remove("cache_control");
        rig.stub_messages_anthropic
            .scripts
            .lock()
            .unwrap()
            .push_back(script());
        let response = rig
            .pipeline::<MessagesEndpoint>()
            .run(rig.inbound(plain, &[]))
            .await
            .unwrap();
        if let ResponseBody::Stream(stream) = response.body {
            all_frames(stream).await;
        }
        let first = rig.stub_messages_anthropic.served.lock().unwrap()[0].clone();
        assert_eq!(first, DEAR);
        rig.close().await;
    })
    .await;
}
