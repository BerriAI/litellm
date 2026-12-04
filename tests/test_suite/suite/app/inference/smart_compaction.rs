//! Router-level context compaction of the complexity router in the call pipeline (design §8.24.3):
//! a Messages history over the placed group's input budget is summarised once by a compactor the
//! caller may use and the target is called with the summary in place of the older history. The
//! compactor model is the vendor boundary: a scripted caller answers the native compaction
//! request, and everything around it (routing, counting, the rewritten request through the
//! pipeline) is the real one.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::inference::{MessagesEndpoint, ResponseBody};
use litellm_app::router::smart::complexity::ComplexityStrategy;
use litellm_app::router::smart::complexity::classifier::{
    ClassifierCaller, ClassifierReply, ClassifierRequest, Classifiers, SummaryReply, SummaryRequest,
};
use litellm_app::router::smart::complexity::facts::RouteEnv;
use litellm_app::router::smart::hook::{SmartRuntime, SmartStrategy};
use litellm_app::subcall::{SubCallError, SubCallParent};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::money::Money;
use litellm_domain::smart_routing::complexity::compaction::SUMMARY_PREFIX;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_infra_redis::{KeySpace, RedisSmartBreaker};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::rig::{ANTHROPIC_STUB, Rig, STUB, Scripted, closed_base};
use super::stream::{all_frames, delta_event, start_event};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

/// A model the catalog declares able to compact natively.
const COMPACTOR_MODEL: &str = "claude-sonnet-4-6";
const GIST: &str = "the user greeted and said nothing else";
/// The summary's output cap: the smallest a profile may set (`context_compaction.max_tokens` >= 512).
const SUMMARY_MAX_TOKENS: u32 = 512;

/// A native compaction provider that answers by script and keeps what it was asked. It answers
/// no chat completion.
struct ScriptedCompactor {
    answer: Mutex<Result<Value, ()>>,
    asked: Mutex<Vec<SummaryRequest>>,
    calls: AtomicUsize,
}

impl ScriptedCompactor {
    fn answering(response: Value) -> Arc<ScriptedCompactor> {
        Arc::new(ScriptedCompactor {
            answer: Mutex::new(Ok(response)),
            asked: Mutex::new(Vec::new()),
            calls: AtomicUsize::new(0),
        })
    }

    fn summarizing() -> Arc<ScriptedCompactor> {
        ScriptedCompactor::answering(json!({
            "stop_reason": "compaction",
            "content": [{"type": "compaction", "signature": "sig", "content": GIST}]
        }))
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn asked(&self) -> Vec<SummaryRequest> {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ClassifierCaller for ScriptedCompactor {
    fn call<'a>(
        &'a self,
        _: &'a SubCallParent,
        _: &'a ClassifierRequest,
    ) -> BoxFuture<'a, Result<ClassifierReply, SubCallError>> {
        Box::pin(std::future::ready(Err(SubCallError::Internal(
            "chat_unsupported",
        ))))
    }

    fn summarize<'a>(
        &'a self,
        _: &'a SubCallParent,
        request: &'a SummaryRequest,
    ) -> BoxFuture<'a, Result<SummaryReply, SubCallError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.clone());
        let answer = self
            .answer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        Box::pin(std::future::ready(
            answer
                .map(|response| SummaryReply {
                    response,
                    cost: Some(Money::new(Decimal::new(3, 6))),
                })
                .map_err(|()| SubCallError::Timeout),
        ))
    }
}

async fn open(case: &str, compaction: Value, caller: &Arc<ScriptedCompactor>) -> (Rig, TestRedis) {
    open_with(case, compaction, caller, Target::Chat).await
}

/// Where the router's one tier group `big` is served.
#[derive(Clone, Copy, PartialEq)]
enum Target {
    /// The chat stub: a Messages request is bridged to it.
    Chat,
    /// The Messages-native Anthropic stub: a Messages request reaches it as it is.
    NativeMessages,
}

async fn open_with(
    case: &str,
    compaction: Value,
    caller: &Arc<ScriptedCompactor>,
    target: Target,
) -> (Rig, TestRedis) {
    let mut rig = match target {
        Target::Chat => Rig::open(case, Setup::default()).await,
        Target::NativeMessages => Rig::open_messages_native_anthropic(case, Setup::default()).await,
    };
    let big = rig
        .group_granted("big", ModelGroupKind::Exact, GroupPolicy::default(), true)
        .await;
    let (provider, model) = match target {
        Target::Chat => (STUB, PRICED_MODEL),
        Target::NativeMessages => (ANTHROPIC_STUB, COMPACTOR_MODEL),
    };
    rig.deployment(big, provider, closed_base(), model).await;
    let compactor = rig
        .group_granted(
            "compactor",
            ModelGroupKind::Exact,
            GroupPolicy::default(),
            true,
        )
        .await;
    rig.deployment(compactor, ANTHROPIC_STUB, closed_base(), COMPACTOR_MODEL)
        .await;
    rig.smart_router_group_of(
        "auto",
        "complexity",
        json!({
            "tiers": {"SIMPLE": "big", "MEDIUM": "big", "COMPLEX": "big", "REASONING": "big"},
            "max_tokens_from_tier_model": false,
            "context_compaction": compaction,
        }),
    )
    .await;
    rig.publish().await;
    let redis = TestRedis::new(case).unwrap();
    let breaker = RedisSmartBreaker::new(connect(&redis).await, KeySpace::new(redis.prefix()));
    let classifiers = Classifiers::new(
        Arc::clone(caller) as Arc<dyn ClassifierCaller>,
        Arc::new(breaker),
    );
    let env = RouteEnv {
        health: rig.health_view(),
        tokenizer: rig.services().tokenizers.get("o200k_base").cloned(),
    };
    rig.smart.set(Arc::new(SmartRuntime::new(BTreeMap::from([(
        RouterKind::Complexity,
        Arc::new(
            ComplexityStrategy::new()
                .with_classifiers(classifiers)
                .with_env(env),
        ) as Arc<dyn SmartStrategy>,
    )]))));
    (rig, redis)
}

/// Fits a 128000-token window only below `0.001 * 128000 - 64 = 64` input tokens.
fn tight() -> Value {
    json!({"model": "compactor", "trigger_ratio": 0.001, "max_tokens": SUMMARY_MAX_TOKENS})
}

fn old() -> String {
    "OLDTEXT ".repeat(200)
}

fn history(extra: Value) -> Value {
    let mut body = json!({
        "model": "auto", "max_tokens": 64,
        "messages": [
            {"role": "user", "content": old()},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "what is the capital of France"},
        ],
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().cloned().unwrap_or_default());
    body
}

async fn send(rig: &Rig, body: Value) -> String {
    rig.pipeline::<MessagesEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
        .unwrap();
    let seen = rig.stub.seen.lock().unwrap();
    serde_json::to_string(&seen[0]).unwrap()
}

#[tokio::test]
async fn a_history_over_the_budget_is_summarised_once_and_the_target_gets_the_summary() {
    bounded(async {
        let caller = ScriptedCompactor::summarizing();
        let (rig, _redis) = open("cx_compaction_applied", tight(), &caller).await;

        let sent = send(&rig, history(json!({}))).await;

        assert_eq!(caller.calls(), 1, "one attempt per request");
        let asked = &caller.asked()[0];
        assert_eq!(asked.group, "compactor");
        assert_eq!(asked.body["max_tokens"], SUMMARY_MAX_TOKENS);
        let older = asked.body["messages"].as_array().unwrap();
        assert_eq!(older.len(), 2, "the closed history before the latest ask");
        assert!(older[0]["content"].as_str().unwrap().contains("OLDTEXT"));
        assert!(sent.contains(GIST) && sent.contains("Summary of earlier conversation"));
        assert!(
            !sent.contains("OLDTEXT"),
            "the older history is replaced: {sent}"
        );
        assert!(sent.contains("what is the capital of France"));
        assert!(SUMMARY_PREFIX.starts_with("Summary of earlier conversation"));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_history_within_the_budget_is_not_compacted() {
    bounded(async {
        let caller = ScriptedCompactor::summarizing();
        let (rig, _redis) = open(
            "cx_compaction_fits",
            json!({"model": "compactor", "max_tokens": SUMMARY_MAX_TOKENS}),
            &caller,
        )
        .await;

        let sent = send(&rig, history(json!({}))).await;

        assert_eq!(caller.calls(), 0);
        assert!(sent.contains("OLDTEXT"));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_answer_that_is_not_a_native_compaction_leaves_the_request_as_it_came() {
    bounded(async {
        let caller = ScriptedCompactor::answering(json!({
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": GIST}]
        }));
        let (rig, _redis) = open("cx_compaction_plain_answer", tight(), &caller).await;

        let sent = send(&rig, history(json!({}))).await;

        assert_eq!(caller.calls(), 1);
        assert!(sent.contains("OLDTEXT") && !sent.contains(GIST), "{sent}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_compaction_call_leaves_the_request_as_it_came() {
    bounded(async {
        let caller = ScriptedCompactor::summarizing();
        *caller.answer.lock().unwrap() = Err(());
        let (rig, _redis) = open("cx_compaction_failed", tight(), &caller).await;

        let sent = send(&rig, history(json!({}))).await;

        assert_eq!(caller.calls(), 1);
        assert!(sent.contains("OLDTEXT"));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_request_that_manages_its_own_context_is_never_compacted() {
    bounded(async {
        let caller = ScriptedCompactor::summarizing();
        // `context_management` cannot be bridged to chat, so the target speaks Messages natively.
        let (rig, _redis) = open_with(
            "cx_compaction_client_managed",
            tight(),
            &caller,
            Target::NativeMessages,
        )
        .await;

        rig.stub_messages_anthropic
            .scripts
            .lock()
            .unwrap()
            .push_back(vec![
                start_event("m1"),
                delta_event("Paris"),
                Scripted::Chunk(json!({"type": "message_stop"})),
            ]);
        let body = history(json!({"context_management": {"edits": []}, "stream": true}));
        let response = rig
            .pipeline::<MessagesEndpoint>()
            .run(rig.inbound(body, &[]))
            .await
            .unwrap();
        if let ResponseBody::Stream(stream) = response.body {
            all_frames(stream).await;
        }
        let sent =
            serde_json::to_string(&rig.stub_messages_anthropic.seen.lock().unwrap()[0]).unwrap();

        assert_eq!(caller.calls(), 0);
        assert!(sent.contains("OLDTEXT"));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_compactor_the_deployments_of_which_do_not_compact_natively_is_not_asked() {
    bounded(async {
        let caller = ScriptedCompactor::summarizing();
        let (rig, _redis) = open(
            "cx_compaction_not_native",
            json!({"model": "big", "trigger_ratio": 0.001, "max_tokens": SUMMARY_MAX_TOKENS}),
            &caller,
        )
        .await;

        let sent = send(&rig, history(json!({}))).await;

        assert_eq!(caller.calls(), 0, "the target is no native compactor");
        assert!(sent.contains("OLDTEXT"));
        rig.close().await;
    })
    .await;
}
