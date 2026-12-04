//! The model classifiers of the complexity router in the call pipeline (design §8.24.3): which
//! local verdicts skip the model, how an answer becomes a tier, and what each failed classifier
//! means. The classifier model is the vendor boundary: a scripted caller stands in for the
//! upstream, and the breaker is the real Redis one.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::router::smart::complexity::ComplexityStrategy;
use litellm_app::router::smart::complexity::classifier::{
    BreakerSetting, ClassifierCaller, ClassifierFailure, ClassifierReply, ClassifierRequest,
    Classifiers, DecisionReply, DecisionRequest,
};
use litellm_app::router::smart::hook::{SmartRuntime, SmartStrategy};
use litellm_app::subcall::{SubCallError, SubCallParent};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::money::Money;
use litellm_domain::smart_routing::profile::RouterKind;
use litellm_infra_redis::{KeySpace, RedisSmartBreaker};
use litellm_ports::smart_state::{BreakerKey, ClassifierBreakers, SmartStateError};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, closed_base};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

type Script =
    Box<dyn Fn(&ClassifierRequest) -> Result<ClassifierReply, SubCallError> + Send + Sync>;

/// A classifier model that answers by script and keeps what it was asked.
struct Scripted {
    script: Script,
    asked: Mutex<Vec<ClassifierRequest>>,
    calls: AtomicUsize,
}

impl Scripted {
    fn new(script: Script) -> Arc<Scripted> {
        Arc::new(Scripted {
            script,
            asked: Mutex::new(Vec::new()),
            calls: AtomicUsize::new(0),
        })
    }

    fn answering(text: &'static str) -> Arc<Scripted> {
        Scripted::new(Box::new(move |_| {
            Ok(ClassifierReply {
                text: text.to_owned(),
                cost: None,
            })
        }))
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn asked(&self) -> Vec<ClassifierRequest> {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ClassifierCaller for Scripted {
    fn call<'a>(
        &'a self,
        _: &'a SubCallParent,
        request: &'a ClassifierRequest,
    ) -> BoxFuture<'a, Result<ClassifierReply, SubCallError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.clone());
        Box::pin(std::future::ready((self.script)(request)))
    }
}

/// A breaker store that is down.
struct DownBreakers;

impl ClassifierBreakers for DownBreakers {
    fn acquire<'a>(
        &'a self,
        _: &'a BreakerKey,
        _: u64,
    ) -> BoxFuture<
        'a,
        Result<Option<litellm_domain::smart_routing::complexity::breaker::Permit>, SmartStateError>,
    > {
        Box::pin(std::future::ready(Err(SmartStateError::Unavailable)))
    }

    fn record_success<'a>(
        &'a self,
        _: &'a BreakerKey,
        _: litellm_domain::smart_routing::complexity::breaker::Permit,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(std::future::ready(Err(SmartStateError::Unavailable)))
    }

    fn record_failure<'a>(
        &'a self,
        _: &'a BreakerKey,
        _: litellm_domain::smart_routing::complexity::breaker::Permit,
        _: bool,
        _: u64,
        _: u64,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(std::future::ready(Err(SmartStateError::Unavailable)))
    }

    fn release<'a>(
        &'a self,
        _: &'a BreakerKey,
        _: litellm_domain::smart_routing::complexity::breaker::Permit,
    ) -> BoxFuture<'a, Result<(), SmartStateError>> {
        Box::pin(std::future::ready(Err(SmartStateError::Unavailable)))
    }
}

const TIERS: &str =
    r#"{"SIMPLE": "cheap", "MEDIUM": "mid", "COMPLEX": "strong", "REASONING": "strong"}"#;

fn profile(extra: Value) -> Value {
    let mut profile = json!({
        "tiers": serde_json::from_str::<Value>(TIERS).unwrap(),
        "classifier_llm_config": { "model": "cls" },
    });
    if let (Some(base), Some(extra)) = (profile.as_object_mut(), extra.as_object()) {
        base.extend(extra.clone());
    }
    profile
}

async fn open(case: &str, profile: Value, classifiers: Option<Classifiers>) -> Rig {
    let mut rig = Rig::open(case, Setup::default()).await;
    for name in ["cheap", "mid", "strong"] {
        let group = rig
            .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), true)
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
    }
    rig.smart_router_group_of("auto", "complexity", profile)
        .await;
    rig.publish().await;
    let mut strategy = ComplexityStrategy::new();
    if let Some(classifiers) = classifiers {
        strategy = strategy.with_classifiers(classifiers);
    }
    rig.smart.set(Arc::new(SmartRuntime::new(BTreeMap::from([(
        RouterKind::Complexity,
        Arc::new(strategy) as Arc<dyn SmartStrategy>,
    )]))));
    rig
}

async fn classifiers(case: &str, caller: &Arc<Scripted>) -> (Classifiers, TestRedis) {
    let redis = TestRedis::new(case).unwrap();
    let breaker = RedisSmartBreaker::new(connect(&redis).await, KeySpace::new(redis.prefix()));
    (
        Classifiers::new(
            Arc::clone(caller) as Arc<dyn ClassifierCaller>,
            Arc::new(breaker),
        ),
        redis,
    )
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

fn ask(text: &str) -> Value {
    json!({ "model": "auto", "messages": [{ "role": "user", "content": text }] })
}

const SIMPLE_WITH_SIGNAL: &str = "what is the capital of France";
/// Neither short (under 15 estimated tokens) nor long, and no keyword of any dimension: the
/// scorer has no signal to base a verdict on.
const NO_SIGNAL: &str = "zzz qqq xxx www vvv uuu ttt sss rrr ppp ooo nnn mmm lll kkk jjj iii hhh";
const REASONING: &str = "think through this step by step, break down the proof, analyze this carefully and explain your reasoning";

#[tokio::test]
async fn heuristic_first_returns_locally_only_below_the_max_tier_with_a_signal_hit() {
    bounded(async {
        let caller = Scripted::answering(r#"{"tier": "COMPLEX"}"#);
        let (classifiers, _redis) = classifiers("cx_heuristic_first", &caller).await;
        let rig = open(
            "inf_cx_heuristic_first",
            profile(json!({
                "classifier_type": "heuristic_first",
                "heuristic_first_max_tier": "MEDIUM"
            })),
            Some(classifiers),
        )
        .await;

        let local = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();
        assert_eq!(local.headers.model_group, "cheap");
        assert_eq!(caller.calls(), 0);

        rig.call(ask(NO_SIGNAL), &[]).await.unwrap();
        assert_eq!(caller.calls(), 1, "no signal hit asks the model");
        rig.call(ask(REASONING), &[]).await.unwrap();
        assert_eq!(caller.calls(), 2, "a tier above the maximum asks the model");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn hybrid_calls_the_llm_only_inside_the_boundary_margin_or_without_signals() {
    bounded(async {
        let caller = Scripted::answering(r#"{"tier": "MEDIUM"}"#);
        let (classifiers, _redis) = classifiers("cx_hybrid", &caller).await;
        let rig = open(
            "inf_cx_hybrid",
            profile(json!({ "classifier_type": "hybrid", "hybrid_boundary_margin": 0.02 })),
            Some(classifiers),
        )
        .await;

        rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();
        assert_eq!(caller.calls(), 0, "a clearly decided verdict is local");

        let routed = rig.call(ask(NO_SIGNAL), &[]).await.unwrap();
        assert_eq!(caller.calls(), 1, "without signals the model decides");
        assert_eq!(routed.headers.model_group, "mid");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn llm_failure_follows_classifier_fallback_heuristic_or_default_model() {
    bounded(async {
        for (fallback, expected_cause, expected_group) in [
            ("heuristic", "classifier_fallback", "cheap"),
            ("default_model", "default_model_fallback", "mid"),
        ] {
            let caller = Scripted::new(Box::new(|_| Err(SubCallError::Timeout)));
            let (classifiers, _redis) =
                classifiers(&format!("cx_fallback_{fallback}"), &caller).await;
            let profile = profile(json!({
                "classifier_type": "llm",
                "classifier_fallback": fallback
            }));
            let mut rig = open(
                &format!("inf_cx_fallback_{fallback}"),
                profile,
                Some(classifiers),
            )
            .await;
            rig.set_default_target("auto", "mid").await;
            rig.publish().await;

            let routed = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

            assert_eq!(routed.headers.model_group, expected_group, "{fallback}");
            assert_eq!(decision(&rig).await["cause"], expected_cause, "{fallback}");
            rig.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn capability_failure_is_fail_closed_to_capable_tier() {
    bounded(async {
        let caller = Scripted::new(Box::new(|_| Err(SubCallError::Internal("failed"))));
        let (classifiers, _redis) = classifiers("cx_capability", &caller).await;
        let rig = open(
            "inf_cx_capability",
            profile(json!({
                "classifier_type": "capability",
                "capability_classifier_config": {
                    "efficient_tier": "SIMPLE", "capable_tier": "COMPLEX", "base_threshold": 0.5
                }
            })),
            Some(classifiers),
        )
        .await;

        let routed = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        assert_eq!(routed.headers.model_group, "strong");
        assert_eq!(
            decision(&rig).await["cause"],
            "capability_classifier_fallback"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn fuse_failure_is_fail_closed_to_the_strong_solver() {
    bounded(async {
        let caller = Scripted::answering("not a verdict");
        let (classifiers, _redis) = classifiers("cx_fuse", &caller).await;
        let rig = open(
            "inf_cx_fuse",
            profile(json!({
                "classifier_type": "llm_v2",
                "tiers": { "SIMPLE": "cheap", "REASONING": "strong" },
                "llm_v2_config": {
                    "efficient_tier": "SIMPLE", "capable_tier": "REASONING",
                    "efficient_profile_preset": "claude-haiku-4-5-v1", "capable_profile_preset": "claude-opus-5-v1",
                    "harness_preset": "claude-code-v1", "max_quality_gap": 0.1
                }
            })),
            Some(classifiers),
        )
        .await;

        let routed = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        assert_eq!(routed.headers.model_group, "strong");
        assert_eq!(decision(&rig).await["cause"], "llm_v2_fallback");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn classifier_output_must_parse_to_a_tier_or_it_is_a_failure_never_a_guess() {
    bounded(async {
        let caller = Scripted::answering(r#"{"tier": "ENORMOUS"}"#);
        let (classifiers, _redis) = classifiers("cx_unparsed", &caller).await;
        let rig = open(
            "inf_cx_unparsed",
            profile(json!({ "classifier_type": "llm", "classifier_fallback": "heuristic" })),
            Some(classifiers),
        )
        .await;

        rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        assert_eq!(caller.calls(), 1);
        assert_eq!(decision(&rig).await["cause"], "classifier_fallback");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn classifier_cost_is_recorded_on_the_routing_decision() {
    bounded(async {
        let caller = Scripted::new(Box::new(|_| {
            Ok(ClassifierReply {
                text: r#"{"tier": "MEDIUM"}"#.to_owned(),
                cost: Some(Money::new(Decimal::new(25, 6))),
            })
        }));
        let (classifiers, _redis) = classifiers("cx_cost", &caller).await;
        let rig = open(
            "inf_cx_cost",
            profile(json!({ "classifier_type": "llm" })),
            Some(classifiers),
        )
        .await;

        rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        let decided = decision(&rig).await;
        assert_eq!(decided["cause"], "llm_classifier");
        assert_eq!(decided["classifier_model"], "cls");
        assert!(!decided["classifier_cost"].is_null(), "{decided}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn classifier_prompt_never_includes_system_prompt_or_tool_results_beyond_the_context_budget()
{
    bounded(async {
        let caller = Scripted::answering(r#"{"tier": "SIMPLE"}"#);
        let (classifiers, _redis) = classifiers("cx_payload", &caller).await;
        let rig = open(
            "inf_cx_payload",
            profile(json!({
                "classifier_type": "llm",
                "classifier_context_budget_chars": 200,
                "classifier_context_window_size": 3
            })),
            Some(classifiers),
        )
        .await;
        let body = json!({ "model": "auto", "messages": [
            { "role": "system", "content": "S".repeat(5000) },
            { "role": "user", "content": "first ask" },
            { "role": "assistant", "content": [
                { "type": "tool_use", "id": "t1", "name": "read", "input": {} }
            ] },
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "t1", "content": "SECRET-TOOL-OUTPUT" }
            ] },
            { "role": "user", "content": "what is the capital of France" },
        ] });

        rig.call(body, &[]).await.unwrap();

        let asked = caller.asked();
        let payload = asked[0].user.as_str().unwrap_or_default().to_owned();
        assert!(!payload.contains("SECRET-TOOL-OUTPUT"), "{payload}");
        assert!(payload.chars().count() <= 200 + 64, "{payload}");
        assert!(payload.contains("what is the capital of France"));
        assert!(!asked[0].system.contains(&"S".repeat(100)));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_open_breaker_skips_the_model_and_routes_by_the_fallback() {
    bounded(async {
        let caller = Scripted::new(Box::new(|_| Err(SubCallError::Timeout)));
        let (classifiers, _redis) = classifiers("cx_breaker_open", &caller).await;
        let rig = open(
            "inf_cx_breaker_open",
            profile(json!({ "classifier_type": "llm", "classifier_fallback": "heuristic" })),
            Some(classifiers),
        )
        .await;

        rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();
        let second = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        assert_eq!(caller.calls(), 1, "the timeout opened the breaker");
        assert_eq!(second.headers.model_group, "cheap");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn redis_breaker_state_failure_treats_the_breaker_as_closed_with_a_warning() {
    bounded(async {
        let caller = Scripted::answering(r#"{"tier": "MEDIUM"}"#);
        let classifiers = Classifiers::new(
            Arc::clone(&caller) as Arc<dyn ClassifierCaller>,
            Arc::new(DownBreakers),
        );
        let rig = open(
            "inf_cx_breaker_down",
            profile(json!({ "classifier_type": "llm" })),
            Some(classifiers),
        )
        .await;

        let routed = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        assert_eq!(caller.calls(), 1);
        assert_eq!(routed.headers.model_group, "mid");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_model_classifier_without_classifier_calls_wired_is_unavailable() {
    bounded(async {
        let rig = open(
            "inf_cx_unwired",
            profile(json!({ "classifier_type": "llm" })),
            None,
        )
        .await;

        let outcome = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await;

        assert!(outcome.is_err(), "{outcome:?}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn classifier_subcall_is_booked_as_router_classifier_with_one_attempt() {
    bounded(async {
        let mut rig = open(
            "inf_cx_real_subcall",
            profile(json!({ "classifier_type": "llm", "classifier_fallback": "heuristic" })),
            None,
        )
        .await;
        let classifier_group = rig
            .group_granted("cls", ModelGroupKind::Exact, GroupPolicy::default(), true)
            .await;
        rig.deployment(classifier_group, STUB, closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;
        let redis = TestRedis::new("cx_real_subcall").unwrap();
        let breaker = RedisSmartBreaker::new(connect(&redis).await, KeySpace::new(redis.prefix()));
        let runner = crate::app::subcall::runner(&rig);
        let classifiers = Classifiers::new(Arc::new(runner), Arc::new(breaker));
        rig.smart.set(Arc::new(SmartRuntime::new(BTreeMap::from([(
            RouterKind::Complexity,
            Arc::new(ComplexityStrategy::new().with_classifiers(classifiers))
                as Arc<dyn SmartStrategy>,
        )]))));

        rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        let booked = sqlx::query!(
            r#"SELECT count(*) AS "n!" FROM spend_events
               WHERE kind = 'usage' AND origin = 'router_classifier'"#
        )
        .fetch_one(rig.pg())
        .await
        .unwrap()
        .n;
        assert_eq!(booked, 1, "one attempt, never retried");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn budget_denied_classifier_is_a_classifier_failure() {
    bounded(async {
        let caller = Scripted::new(Box::new(|_| {
            Err(SubCallError::BudgetDenied(
                litellm_app::admission::AdmissionFailure::NotReady,
            ))
        }));
        let (classifiers, _redis) = classifiers("cx_budget_denied", &caller).await;
        let rig = open(
            "inf_cx_budget_denied",
            profile(json!({ "classifier_type": "llm", "classifier_fallback": "heuristic" })),
            Some(classifiers),
        )
        .await;

        let routed = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        assert_eq!(
            routed.headers.model_group, "cheap",
            "the parent request is served"
        );
        let decided = decision(&rig).await;
        assert_eq!(decided["cause"], "classifier_fallback");
        assert_eq!(decided["classifier_failure"], "budget_denied");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn unused_classifier_attached_slot_settles_not_invoked() {
    bounded(async {
        let caller = Scripted::answering(r#"{"tier": "COMPLEX"}"#);
        let (classifiers, _redis) = classifiers("cx_unused", &caller).await;
        let rig = open(
            "inf_cx_unused",
            profile(json!({
                "classifier_type": "heuristic_first",
                "heuristic_first_max_tier": "MEDIUM"
            })),
            Some(classifiers),
        )
        .await;

        rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        assert_eq!(caller.calls(), 0);
        let booked = sqlx::query!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE origin = 'router_classifier'"#
        )
        .fetch_one(rig.pg())
        .await
        .unwrap()
        .n;
        assert_eq!(booked, 0, "a classifier that was not asked books nothing");
        assert_eq!(rig.stack.in_state("reserved").await, 0);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

fn classifier_request() -> ClassifierRequest {
    ClassifierRequest {
        group: "chat".to_owned(),
        system: "classify".to_owned(),
        user: json!("hello"),
        response_format: None,
        max_tokens: Some(16),
        reasoning_effort: None,
        timeout: std::time::Duration::from_secs(30),
    }
}

fn breaker_key() -> BreakerKey {
    BreakerKey {
        org: "org".to_owned(),
        profile: "profile".to_owned(),
        classifier_group: "chat".to_owned(),
    }
}

#[tokio::test]
async fn classifier_subcall_never_retries() {
    bounded(async {
        let rig = crate::app::subcall::stocked("cx_no_retry", Setup::default()).await;
        let parent = crate::app::subcall::parent_of(
            &rig,
            litellm_domain::billing::UsageOrigin::RouterClassifier,
        )
        .await;
        *rig.stub.fail.lock().unwrap() = Some(crate::app::subcall::server_failure());
        let redis = TestRedis::new("cx_no_retry_breaker").unwrap();
        let breaker = RedisSmartBreaker::new(connect(&redis).await, KeySpace::new(redis.prefix()));
        let classifiers = Classifiers::new(
            Arc::new(crate::app::subcall::runner(&rig)),
            Arc::new(breaker),
        );

        let outcome = classifiers.call(None, &parent, &classifier_request()).await;

        assert_eq!(outcome, Err(ClassifierFailure::Error));
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "one attempt, no retry and no fallback"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn parent_cancel_cancels_the_classifier_call() {
    bounded(async {
        let rig = crate::app::subcall::stocked("cx_cancel", Setup::default()).await;
        let parent = crate::app::subcall::parent_of(
            &rig,
            litellm_domain::billing::UsageOrigin::RouterClassifier,
        )
        .await;
        let redis = TestRedis::new("cx_cancel_breaker").unwrap();
        let breaker = Arc::new(RedisSmartBreaker::new(
            connect(&redis).await,
            KeySpace::new(redis.prefix()),
        ));
        let key = breaker_key();
        let permit = breaker.acquire(&key, 0).await.unwrap().unwrap();
        breaker
            .record_failure(&key, permit, true, 1_000, 30_000)
            .await
            .unwrap();
        let classifiers = Classifiers::new(
            Arc::new(crate::app::subcall::runner(&rig)),
            Arc::clone(&breaker) as Arc<dyn ClassifierBreakers>,
        )
        .with_clock(|| 40_000);
        let setting = BreakerSetting {
            key: key.clone(),
            cooldown_ms: 30_000,
        };
        rig.pause_next_call();

        let request = classifier_request();
        let call = classifiers.call(Some(&setting), &parent, &request);
        tokio::pin!(call);
        tokio::select! {
            _ = &mut call => panic!("the paused call cannot finish"),
            () = rig.call_entered() => {}
        }
        parent.cancel.cancel();
        let outcome = call.await;

        assert_eq!(outcome, Err(ClassifierFailure::Cancelled));
        rig.release_call();
        crate::app::subcall::drained(&rig).await;
        assert!(
            breaker.acquire(&key, 40_001).await.unwrap().is_some(),
            "a cancelled probe is handed back, not counted as a failure of the classifier"
        );
        rig.close().await;
    })
    .await;
}

type DecisionScript =
    Box<dyn Fn(&DecisionRequest) -> Result<DecisionReply, SubCallError> + Send + Sync>;

/// An `oss_classifier` provider that answers a SystemOne question by script and keeps what it
/// was asked. It answers no chat completion.
struct ScriptedDecisions {
    script: DecisionScript,
    asked: Mutex<Vec<DecisionRequest>>,
}

impl ScriptedDecisions {
    fn new(script: DecisionScript) -> Arc<ScriptedDecisions> {
        Arc::new(ScriptedDecisions {
            script,
            asked: Mutex::new(Vec::new()),
        })
    }

    fn choosing(label: &'static str) -> Arc<ScriptedDecisions> {
        ScriptedDecisions::new(Box::new(move |_| {
            Ok(DecisionReply {
                response: json!({"answers": {"tier": {
                    "type": "choice", "choice": label, "confidence": 0.9,
                    "probabilities": { label: 0.9 }
                }}}),
                cost: Some(Money::new(Decimal::new(7, 6))),
            })
        }))
    }

    fn asked(&self) -> Vec<DecisionRequest> {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ClassifierCaller for ScriptedDecisions {
    fn call<'a>(
        &'a self,
        _: &'a SubCallParent,
        _: &'a ClassifierRequest,
    ) -> BoxFuture<'a, Result<ClassifierReply, SubCallError>> {
        Box::pin(std::future::ready(Err(SubCallError::Internal(
            "chat_unsupported",
        ))))
    }

    fn decide<'a>(
        &'a self,
        _: &'a SubCallParent,
        request: &'a DecisionRequest,
    ) -> BoxFuture<'a, Result<DecisionReply, SubCallError>> {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.clone());
        Box::pin(std::future::ready((self.script)(request)))
    }
}

async fn oss_classifiers(case: &str, caller: &Arc<ScriptedDecisions>) -> (Classifiers, TestRedis) {
    let redis = TestRedis::new(case).unwrap();
    let breaker = RedisSmartBreaker::new(connect(&redis).await, KeySpace::new(redis.prefix()));
    (
        Classifiers::new(
            Arc::clone(caller) as Arc<dyn ClassifierCaller>,
            Arc::new(breaker),
        ),
        redis,
    )
}

fn oss_profile(extra: Value) -> Value {
    let mut profile = profile(json!({
        "classifier_type": "oss_classifier",
        "opensource_classifier_config": { "deployment_name": "cls" }
    }));
    if let (Some(base), Some(extra)) = (profile.as_object_mut(), extra.as_object()) {
        base.extend(extra.clone());
    }
    profile
}

#[tokio::test]
async fn an_oss_classifier_asks_one_tier_question_of_its_group_and_routes_by_the_answer() {
    bounded(async {
        let caller = ScriptedDecisions::choosing("COMPLEX");
        let (classifiers, _redis) = oss_classifiers("cx_oss_answer", &caller).await;
        let rig = open(
            "inf_cx_oss_answer",
            oss_profile(json!({})),
            Some(classifiers),
        )
        .await;

        let routed = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        assert_eq!(routed.headers.model_group, "strong");
        let asked = caller.asked();
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0].group, "cls");
        assert_eq!(asked[0].body["questions"]["tier"]["type"], "choice");
        assert!(
            asked[0].body["state"]
                .as_str()
                .is_some_and(|state| state.contains(SIMPLE_WITH_SIGNAL)),
            "{:?}",
            asked[0].body
        );
        let decided = decision(&rig).await;
        assert_eq!(decided["cause"], "jev_classifier");
        assert_eq!(decided["tier"], "COMPLEX");
        assert_eq!(decided["classifier_model"], "cls");
        assert!(!decided["classifier_cost"].is_null(), "{decided}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_oss_answer_naming_no_tier_follows_the_fallback_never_a_guess() {
    bounded(async {
        for (fallback, expected_cause, expected_group) in [
            ("heuristic", "classifier_fallback", "cheap"),
            ("default_model", "default_model_fallback", "mid"),
        ] {
            let caller = ScriptedDecisions::choosing("ENORMOUS");
            let (classifiers, _redis) =
                oss_classifiers(&format!("cx_oss_unknown_{fallback}"), &caller).await;
            let mut rig = open(
                &format!("inf_cx_oss_unknown_{fallback}"),
                oss_profile(json!({ "classifier_fallback": fallback })),
                Some(classifiers),
            )
            .await;
            rig.set_default_target("auto", "mid").await;
            rig.publish().await;

            let routed = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

            assert_eq!(caller.asked().len(), 1, "{fallback}");
            assert_eq!(routed.headers.model_group, expected_group, "{fallback}");
            assert_eq!(decision(&rig).await["cause"], expected_cause, "{fallback}");
            rig.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn an_open_breaker_skips_the_oss_provider_and_routes_by_the_fallback() {
    bounded(async {
        let caller = ScriptedDecisions::new(Box::new(|_| Err(SubCallError::Timeout)));
        let (classifiers, _redis) = oss_classifiers("cx_oss_breaker", &caller).await;
        let rig = open(
            "inf_cx_oss_breaker",
            oss_profile(json!({ "classifier_fallback": "heuristic" })),
            Some(classifiers),
        )
        .await;

        rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();
        let second = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await.unwrap();

        assert_eq!(caller.asked().len(), 1, "the timeout opened the breaker");
        assert_eq!(second.headers.model_group, "cheap");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_oss_classifier_without_a_deployment_name_is_unavailable_and_asks_nobody() {
    bounded(async {
        let caller = ScriptedDecisions::choosing("SIMPLE");
        let (classifiers, _redis) = oss_classifiers("cx_oss_no_deployment", &caller).await;
        let rig = open(
            "inf_cx_oss_no_deployment",
            oss_profile(json!({ "opensource_classifier_config": { "model": "m" } })),
            Some(classifiers),
        )
        .await;

        let outcome = rig.call(ask(SIMPLE_WITH_SIGNAL), &[]).await;

        assert!(outcome.is_err(), "{outcome:?}");
        assert!(caller.asked().is_empty());
        rig.close().await;
    })
    .await;
}
