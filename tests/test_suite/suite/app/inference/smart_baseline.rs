//! The recorder of the autorouter baseline comparison (design §8.24.7) over a real PostgreSQL
//! store and the rig's snapshot. The only fake is the provider's `count_tokens`, which is the
//! vendor boundary: these cases pin which calls are covered, what is stored (an outcome, digests
//! and counts, never message content) and how the token counting is bounded.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::{BoxFuture, join_all};
use litellm_app::router::smart::baseline_recorder::{
    AutorouterBaselineRecorder, BaselineCounter, CountFailure,
};
use litellm_app::router::smart::hook::{SmartFeedback, SmartTurn};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_domain::smart_routing::baseline::capture_parameters;
use litellm_domain::smart_routing::decision::{Cause, RoutingDecision};
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_infra_postgres::autorouter_baseline::PgAutorouterBaselineStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::config::{DeploymentRow, ModelGroupRow};
use litellm_ports::provider::Protocol;
use litellm_protocol::messages::CountTokensRequest;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};
use ulid::Ulid;
use zeroize::Zeroizing;

use super::rig::{ANTHROPIC_STUB, Rig, STUB, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const SECRET: &str = "TOPSECRET-PROMPT-TEXT";

/// Answers by what is asked.
type CountRule = fn(&CountTokensRequest) -> Result<u64, CountFailure>;

/// Answers the count the test chooses, remembers what it was asked and how many asks ran at once.
struct Counting {
    answer: Mutex<Result<u64, CountFailure>>,
    /// Answers by what is asked instead of `answer` when set.
    rule: Option<CountRule>,
    delay: Duration,
    calls: AtomicUsize,
    running: AtomicUsize,
    most_running: AtomicUsize,
    asked: Mutex<Vec<CountTokensRequest>>,
}

impl Counting {
    fn new(answer: Result<u64, CountFailure>, delay: Duration) -> Arc<Counting> {
        Arc::new(Counting {
            answer: Mutex::new(answer),
            rule: None,
            delay,
            calls: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            most_running: AtomicUsize::new(0),
            asked: Mutex::new(Vec::new()),
        })
    }

    fn by_rule(rule: CountRule, delay: Duration) -> Arc<Counting> {
        Arc::new(Counting {
            answer: Mutex::new(Ok(0)),
            rule: Some(rule),
            delay,
            calls: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            most_running: AtomicUsize::new(0),
            asked: Mutex::new(Vec::new()),
        })
    }
}

impl BaselineCounter for Counting {
    fn input_tokens<'a>(
        &'a self,
        _: &'a DeploymentRow,
        request: CountTokensRequest,
    ) -> BoxFuture<'a, Result<u64, CountFailure>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let ruled = self.rule.map(|rule| rule(&request));
            self.asked
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(request);
            let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
            self.most_running.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(self.delay).await;
            self.running.fetch_sub(1, Ordering::SeqCst);
            ruled.unwrap_or_else(|| *self.answer.lock().unwrap_or_else(PoisonError::into_inner))
        })
    }
}

struct World {
    rig: Rig,
    baseline: DeploymentId,
    served: DeploymentId,
    other_provider: DeploymentId,
}

async fn open(case: &str) -> World {
    let mut rig = Rig::open(case, Setup::default()).await;
    let cheap = rig
        .group("cheap", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let served = rig
        .deployment(cheap, ANTHROPIC_STUB, closed_base(), PRICED_MODEL)
        .await;
    let hard = rig
        .group("hard", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let baseline = rig
        .deployment(hard, ANTHROPIC_STUB, closed_base(), PRICED_MODEL)
        .await;
    let chat_only = rig
        .group("chatty", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let other_provider = rig
        .deployment(chat_only, STUB, closed_base(), PRICED_MODEL)
        .await;
    rig.smart_router_group_of(
        "auto",
        "complexity",
        json!({"tiers": {
            "SIMPLE": "cheap", "MEDIUM": "cheap", "COMPLEX": "hard", "REASONING": "hard"
        }}),
    )
    .await;
    rig.publish().await;
    World {
        rig,
        baseline,
        served,
        other_provider,
    }
}

fn recorder(
    world: &World,
    counter: &Arc<Counting>,
) -> AutorouterBaselineRecorder<PgAutorouterBaselineStore> {
    AutorouterBaselineRecorder::new(
        PgAutorouterBaselineStore::new(world.rig.pools()),
        world.rig.services().snapshot.clone(),
        Arc::clone(counter) as Arc<dyn BaselineCounter>,
        Some(Zeroizing::new([7u8; 32])),
    )
}

fn messages_body(text: &str) -> Value {
    json!({
        "model": "auto", "max_tokens": 64, "temperature": 0.2,
        "system": "be brief",
        "messages": [{"role": "user", "content": text}],
    })
}

fn answer() -> Value {
    json!({
        "id": "msg_1", "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": "hello"}],
        "usage": {
            "input_tokens": 11, "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 3, "output_tokens": 5
        }
    })
}

async fn turn(world: &World, text: &str) -> SmartTurn {
    let principal = world.rig.principal().await;
    let snapshot = world.rig.services().snapshot.load();
    let router: ModelGroupRow = snapshot
        .global
        .model_groups
        .iter()
        .find(|row| row.name == "auto")
        .cloned()
        .unwrap();
    let body = messages_body(text);
    SmartTurn {
        principal,
        decision: RoutingDecision {
            router_group_id: router.id,
            router_type: RouterKind::Complexity,
            profile_version: 1,
            cause: Cause::HeuristicScorer,
            tier: Some("SIMPLE".to_owned()),
            classifier_model: None,
            classifier_cost: None,
            classifier_failure: None,
            savings_baseline_model: Some(format!("{ANTHROPIC_STUB}/{PRICED_MODEL}")),
            savings_baseline_deployment_id: Some(world.baseline),
        },
        router,
        served_group: "cheap".to_owned(),
        session_id: Some("baseline-session".to_owned()),
        caller_parameters: capture_parameters(body.as_object().unwrap(), true),
        body,
        response: Some(answer()),
        status: 200,
        request_id: RequestId::from_ulid(Ulid::new()),
        protocol: Protocol::Messages,
        started_at: jiff::Timestamp::now(),
        served_deployment: Some(world.served),
    }
}

async fn stored(world: &World, request: RequestId) -> Option<(String, Value)> {
    sqlx::query!(
        "SELECT scope, data FROM autorouter_baseline_observations WHERE request_id = $1",
        to_uuid(request.ulid())
    )
    .fetch_optional(world.rig.pg())
    .await
    .unwrap()
    .map(|row| (row.scope, serde_json::from_str(&row.data).unwrap()))
}

async fn stored_rows(world: &World) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM autorouter_baseline_observations"#)
        .fetch_one(world.rig.pg())
        .await
        .unwrap()
}

#[tokio::test]
async fn a_complete_anthropic_answer_records_the_baseline_input_tokens_usage_and_digests() {
    bounded(async {
        let world = open("baseline_complete").await;
        let counter = Counting::new(Ok(123), Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let call = turn(&world, "hello").await;
        let request = call.request_id;

        recorder.learn(call).await;

        let (scope, data) = stored(&world, request).await.unwrap();
        assert!(scope.starts_with("autorouter-baseline:v3:"), "{scope}");
        assert_eq!(data["outcome"], "complete");
        assert_eq!(data["baseline_input_tokens"], 123);
        assert_eq!(data["usage"]["input"], 11);
        assert_eq!(data["usage"]["cache_read"], 7);
        assert_eq!(data["usage"]["cache_write"], 3);
        assert_eq!(data["usage"]["output"], 5);
        assert!(data["selected_digest"].is_string(), "{data}");
        assert!(data["baseline_digest"].is_string(), "{data}");
        assert_eq!(data["reason"], Value::Null);
        assert_eq!(counter.calls.load(Ordering::SeqCst), 1);
        {
            let asked = counter.asked.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(asked[0].model, PRICED_MODEL);
        }
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_baseline_that_is_not_the_serving_deployment_is_not_equivalent() {
    bounded(async {
        let world = open("baseline_not_equivalent").await;
        let counter = Counting::new(Ok(1), Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let different = turn(&world, "hello").await;
        let mut same = turn(&world, "hello again").await;
        same.served_deployment = Some(world.baseline);
        let (different_id, same_id) = (different.request_id, same.request_id);

        recorder.learn(different).await;
        recorder.learn(same).await;

        assert_eq!(
            stored(&world, different_id).await.unwrap().1["baseline_equivalent"],
            false
        );
        assert_eq!(
            stored(&world, same_id).await.unwrap().1["baseline_equivalent"],
            true
        );
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_observation_holds_digests_and_counts_and_never_message_content() {
    bounded(async {
        let world = open("baseline_no_content").await;
        let counter = Counting::new(Ok(9), Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let call = turn(&world, SECRET).await;
        let request = call.request_id;

        recorder.learn(call).await;

        let row = sqlx::query!(
            "SELECT scope, data FROM autorouter_baseline_observations WHERE request_id = $1",
            to_uuid(request.ulid())
        )
        .fetch_one(world.rig.pg())
        .await
        .unwrap();
        assert!(!row.data.contains(SECRET), "{}", row.data);
        assert!(!row.data.contains("be brief"), "{}", row.data);
        assert!(!row.scope.contains(SECRET));
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_stream_or_non_anthropic_call_is_recorded_uncertain_without_counting() {
    bounded(async {
        let world = open("baseline_uncertain").await;
        let counter = Counting::new(Ok(9), Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let mut refused = turn(&world, "one").await;
        refused.status = 500;
        let mut streamed = turn(&world, "two").await;
        streamed.response = None;
        let mut other = turn(&world, "three").await;
        other.served_deployment = Some(world.other_provider);
        let ids = [refused.request_id, streamed.request_id, other.request_id];

        for call in [refused, streamed, other] {
            recorder.learn(call).await;
        }

        for id in ids {
            let data = stored(&world, id).await.unwrap().1;
            assert_eq!(data["outcome"], "uncertain", "{data}");
            assert_eq!(data["reason"], "incomplete_response", "{data}");
            assert_eq!(data["baseline_input_tokens"], Value::Null);
        }
        assert_eq!(counter.calls.load(Ordering::SeqCst), 0);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_call_the_comparison_does_not_cover_records_nothing() {
    bounded(async {
        let world = open("baseline_not_covered").await;
        let counter = Counting::new(Ok(9), Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let mut chat = turn(&world, "a").await;
        chat.protocol = Protocol::Chat;
        let mut sessionless = turn(&world, "b").await;
        sessionless.session_id = None;
        let mut long_session = turn(&world, "c").await;
        long_session.session_id = Some("s".repeat(257));
        let mut no_baseline = turn(&world, "d").await;
        no_baseline.decision.savings_baseline_deployment_id = None;

        for call in [chat, sessionless, long_session, no_baseline] {
            recorder.learn(call).await;
        }

        assert_eq!(stored_rows(&world).await, 0);
        assert_eq!(counter.calls.load(Ordering::SeqCst), 0);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_retried_request_is_recorded_once() {
    bounded(async {
        let world = open("baseline_retry").await;
        let counter = Counting::new(Ok(9), Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let call = turn(&world, "hello").await;

        recorder.learn(call.clone()).await;
        recorder.learn(call).await;

        assert_eq!(stored_rows(&world).await, 1);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_same_baseline_request_is_counted_once_within_the_hour() {
    bounded(async {
        let world = open("baseline_count_cache").await;
        let counter = Counting::new(Ok(77), Duration::ZERO);
        let recorder = recorder(&world, &counter);

        recorder.learn(turn(&world, "same text").await).await;
        recorder.learn(turn(&world, "same text").await).await;

        assert_eq!(counter.calls.load(Ordering::SeqCst), 1);
        assert_eq!(stored_rows(&world).await, 2);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn token_counting_runs_at_most_eight_at_a_time() {
    bounded(async {
        let world = open("baseline_count_concurrency").await;
        let counter = Counting::new(Ok(5), Duration::from_millis(150));
        let recorder = recorder(&world, &counter);
        let mut calls = Vec::new();
        for index in 0..12 {
            calls.push(turn(&world, &format!("text {index}")).await);
        }

        join_all(calls.into_iter().map(|call| recorder.learn(call))).await;

        assert_eq!(counter.calls.load(Ordering::SeqCst), 12);
        assert_eq!(counter.most_running.load(Ordering::SeqCst), 8);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_count_that_outlasts_its_deadline_is_a_timeout_and_a_failed_count_is_unavailable() {
    bounded(async {
        let world = open("baseline_count_failure").await;
        let slow = Counting::new(Ok(5), Duration::from_secs(30));
        let slow_call = turn(&world, "slow").await;
        let slow_id = slow_call.request_id;
        recorder(&world, &slow).learn(slow_call).await;

        let broken = Counting::new(Err(CountFailure::Unavailable), Duration::ZERO);
        let broken_call = turn(&world, "broken").await;
        let broken_id = broken_call.request_id;
        recorder(&world, &broken).learn(broken_call).await;

        let slow_data = stored(&world, slow_id).await.unwrap().1;
        assert_eq!(slow_data["reason"], "token_count_timeout", "{slow_data}");
        assert_eq!(slow_data["baseline_input_tokens"], Value::Null);
        assert_eq!(slow_data["outcome"], "uncertain");
        let broken_data = stored(&world, broken_id).await.unwrap().1;
        assert_eq!(broken_data["reason"], "token_count_unavailable");
        world.rig.close().await;
    })
    .await;
}

/// What a count of a request asks for: its size, so a longer prompt counts more tokens.
fn by_size(request: &CountTokensRequest) -> Result<u64, CountFailure> {
    Ok(serde_json::to_string(request).map_or(0, |text| text.len() as u64))
}

/// Counts the whole request and refuses a prefix that stops before the tail block.
fn total_only(request: &CountTokensRequest) -> Result<u64, CountFailure> {
    match serde_json::to_string(request) {
        Ok(text) if text.contains("tail-block") => Ok(text.len() as u64),
        _ => Err(CountFailure::Unavailable),
    }
}

fn marked(text: &str) -> Value {
    json!({"type": "text", "text": text, "cache_control": {"type": "ephemeral"}})
}

/// A turn whose request carries `blocks` as the content of its one user message.
async fn turn_with_blocks(world: &World, text: &str, blocks: Vec<Value>) -> SmartTurn {
    let mut call = turn(world, text).await;
    call.body["messages"] = json!([{"role": "user", "content": blocks}]);
    call
}

#[tokio::test]
async fn a_cache_plan_is_counted_and_stored_with_the_total_and_every_prefix() {
    bounded(async {
        let world = open("baseline_plan_counted").await;
        let counter = Counting::by_rule(by_size, Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let call = turn_with_blocks(
            &world,
            "x",
            vec![
                marked("head-block"),
                json!({"type": "text", "text": "tail-block"}),
            ],
        )
        .await;
        let request = call.request_id;

        recorder.learn(call).await;

        let data = stored(&world, request).await.unwrap().1;
        assert_eq!(data["outcome"], "complete", "{data}");
        let plan = &data["cache_plan"];
        let breakpoints = plan["breakpoints"].as_array().unwrap();
        assert_eq!(breakpoints.len(), 1, "{data}");
        let total = plan["total_tokens"].as_u64().unwrap();
        let prefix = breakpoints[0]["prefix_tokens"].as_u64().unwrap();
        assert!(0 < prefix && prefix < total, "{data}");
        assert_eq!(breakpoints[0]["ttl_seconds"], 300);
        assert!(breakpoints[0]["fingerprint"].is_string());
        assert_eq!(data["baseline_input_tokens"], total);
        assert_eq!(counter.calls.load(Ordering::SeqCst), 2);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_request_whose_cache_plan_is_refused_is_uncertain_and_never_counted() {
    bounded(async {
        let world = open("baseline_plan_refused").await;
        let counter = Counting::by_rule(by_size, Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let five = (0..5).map(|n| marked(&format!("block {n}"))).collect();
        let call = turn_with_blocks(&world, "x", five).await;
        let request = call.request_id;

        recorder.learn(call).await;

        let data = stored(&world, request).await.unwrap().1;
        assert_eq!(data["outcome"], "uncertain", "{data}");
        assert_eq!(data["reason"], "too_many_cache_breakpoints");
        assert_eq!(data["cache_plan"], Value::Null);
        assert_eq!(data["baseline_input_tokens"], Value::Null);
        assert_eq!(counter.calls.load(Ordering::SeqCst), 0);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_prefix_the_provider_cannot_count_makes_the_comparison_uncertain_not_zero() {
    bounded(async {
        let world = open("baseline_plan_prefix_failed").await;
        let counter = Counting::by_rule(total_only, Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let call = turn_with_blocks(
            &world,
            "x",
            vec![
                marked("head-block"),
                json!({"type": "text", "text": "tail-block"}),
            ],
        )
        .await;
        let request = call.request_id;

        recorder.learn(call).await;

        let data = stored(&world, request).await.unwrap().1;
        assert_eq!(data["outcome"], "uncertain", "{data}");
        assert_eq!(data["reason"], "token_count_unavailable");
        assert_eq!(data["cache_plan"], Value::Null);
        assert_eq!(data["baseline_input_tokens"], Value::Null);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_total_and_the_prefix_counts_share_the_eight_slots() {
    bounded(async {
        let world = open("baseline_plan_concurrency").await;
        let counter = Counting::by_rule(by_size, Duration::from_millis(150));
        let recorder = recorder(&world, &counter);
        let mut calls = Vec::new();
        for index in 0..4 {
            let blocks = (0..4)
                .map(|n| marked(&format!("comparison {index} block {n}")))
                .collect();
            calls.push(turn_with_blocks(&world, "x", blocks).await);
        }

        join_all(calls.into_iter().map(|call| recorder.learn(call))).await;

        assert_eq!(counter.calls.load(Ordering::SeqCst), 20);
        assert_eq!(counter.most_running.load(Ordering::SeqCst), 8);
        world.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn thinking_blocks_on_a_model_the_catalog_does_not_vouch_for_make_the_comparison_uncertain() {
    bounded(async {
        let world = open("baseline_plan_thinking").await;
        world.rig.swap_catalog_without(PRICED_MODEL).await;
        let counter = Counting::by_rule(by_size, Duration::ZERO);
        let recorder = recorder(&world, &counter);
        let mut call = turn(&world, "x").await;
        call.body["messages"] = json!([
            {"role": "user", "content": [marked("question")]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "answer"},
                {"type": "thinking", "thinking": "hm", "signature": "sig"}
            ]},
        ]);
        let request = call.request_id;

        recorder.learn(call).await;

        let data = stored(&world, request).await.unwrap().1;
        assert_eq!(data["outcome"], "uncertain", "{data}");
        assert_eq!(data["reason"], "unsupported_thinking_cache_semantics");
        assert_eq!(counter.calls.load(Ordering::SeqCst), 0);
        world.rig.close().await;
    })
    .await;
}
