//! `decision_model` (design §8.20.10) against a scripted decisions caller: when a check flags, how
//! the answers of several chunks and texts combine, what an unanswered check and a failed call
//! do, how many calls run at once, and what the driver refuses to be configured with.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, RequestFacts, TextPath, TextRef, ToolCall,
};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_guardrails_local::decision_model::DecisionModelDriver;
use litellm_ports::egress::EgressProvider;
use litellm_ports::guardrail::{
    DecideReply, GuardrailCx, GuardrailDriver, ModelCallError, ModelCallReply, ModelCallRequest,
    ModelCaller, PredicateQuestion, ResolvedGuardrail, UnitMeter,
};
use litellm_test_suite::fake_guardrail_vendor::{FakeGuardrailVendor, LoopbackEgressProvider};
use serde_json::{Value, json};
use ulid::Ulid;

type Answer = Result<Vec<Option<f64>>, ModelCallError>;
type AnswerFn = Box<dyn Fn(&str, &[PredicateQuestion]) -> Answer + Send + Sync>;
type Call = (String, String, Vec<PredicateQuestion>);

struct Decider {
    answer: AnswerFn,
    calls: Mutex<Vec<Call>>,
    in_flight: AtomicUsize,
    peak: AtomicUsize,
    hold: Duration,
}

impl Decider {
    fn answering(
        answer: impl Fn(&str, &[PredicateQuestion]) -> Answer + Send + Sync + 'static,
    ) -> Decider {
        Decider {
            answer: Box::new(answer),
            calls: Mutex::new(Vec::new()),
            in_flight: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            hold: Duration::ZERO,
        }
    }

    fn constant(probability: f64) -> Decider {
        Decider::answering(move |_, questions| Ok(vec![Some(probability); questions.len()]))
    }

    fn holding(mut self, hold: Duration) -> Decider {
        self.hold = hold;
        self
    }

    fn calls(&self) -> Vec<Call> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn texts(&self) -> Vec<String> {
        let mut texts: Vec<String> = self.calls().into_iter().map(|(_, text, _)| text).collect();
        texts.sort();
        texts
    }
}

impl ModelCaller for Decider {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }

    fn decide<'a>(
        &'a self,
        group: &'a str,
        text: String,
        questions: Vec<PredicateQuestion>,
    ) -> BoxFuture<'a, Result<DecideReply, ModelCallError>> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((group.to_owned(), text.clone(), questions.clone()));
        let answer = (self.answer)(&text, &questions);
        Box::pin(async move {
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(now, Ordering::SeqCst);
            if !self.hold.is_zero() {
                tokio::time::sleep(self.hold).await;
            }
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            answer.map(|probabilities| DecideReply {
                probabilities,
                tokens_in: 1,
                tokens_out: 1,
            })
        })
    }
}

fn guardrail(config: Value) -> ResolvedGuardrail {
    ResolvedGuardrail {
        id: GuardrailId::new(Ulid::from_parts(2, 2)),
        driver: "decision_model".to_owned(),
        config,
        secrets: BTreeMap::new(),
    }
}

fn config(extra: &Value) -> Value {
    let mut config = json!({
        "decision_model": "dec-group",
        "checks": [{ "name": "toxic", "instructions": "is it toxic?", "threshold": 0.7 }],
    });
    for (key, value) in extra.as_object().unwrap() {
        config[key] = value.clone();
    }
    config
}

fn input_of(texts: &[&str], tool_calls: Vec<ToolCall>) -> GuardrailInput {
    GuardrailInput {
        direction: Direction::Request,
        texts: texts
            .iter()
            .enumerate()
            .map(|(i, text)| TextRef {
                path: TextPath::new(format!("/messages/{i}/content")),
                text: (*text).to_owned(),
            })
            .collect(),
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls,
        structured_messages: None,
        mcp: None,
        model: ModelGroupId::new(Ulid::from_parts(2, 2)),
        stream_holdback_chars: None,
    }
}

async fn check_input(
    driver: &DecisionModelDriver,
    cfg: &ResolvedGuardrail,
    models: &Decider,
    input: &GuardrailInput,
) -> Result<Verdict, DriverFailure> {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let egress = LoopbackEgressProvider::new()
        .egress_for(&IntegrationScope::Global, &vendor.base().unwrap(), None)
        .unwrap();
    let cx = GuardrailCx {
        cfg,
        mode: Mode::PreCall,
        input,
        egress: egress.as_ref(),
        models,
        request: &RequestFacts::default(),
        now: jiff::Timestamp::now(),
        units: &UnitMeter::default(),
        vault: &litellm_ports::guardrail::PiiVault::default(),
    };
    driver.check(&cx).await
}

async fn check(
    cfg: &ResolvedGuardrail,
    models: &Decider,
    texts: &[&str],
) -> Result<Verdict, DriverFailure> {
    check_input(
        &DecisionModelDriver::new(),
        cfg,
        models,
        &input_of(texts, Vec::new()),
    )
    .await
}

fn word(verdict: &Verdict) -> &'static str {
    match verdict {
        Verdict::Allow => "allow",
        Verdict::Block(_) => "block",
        Verdict::Flag(_) => "flag",
        _ => "other",
    }
}

fn labels(verdict: &Verdict) -> Vec<String> {
    let categories = match verdict {
        Verdict::Block(blocked) => &blocked.categories,
        Verdict::Flag(detection) => &detection.categories,
        _ => return Vec::new(),
    };
    categories.iter().map(|c| c.as_str().to_owned()).collect()
}

#[tokio::test]
async fn a_check_flags_at_its_threshold_and_not_below_it() {
    for (probability, expect) in [(0.69, "allow"), (0.7, "block"), (0.95, "block")] {
        let models = Decider::constant(probability);
        let verdict = check(&guardrail(config(&json!({}))), &models, &["some text"])
            .await
            .unwrap();
        assert_eq!(word(&verdict), expect, "{probability}");
    }
}

#[tokio::test]
async fn block_checks_block_and_log_checks_only_flag() {
    let checks = json!({ "checks": [
        { "name": "toxic", "instructions": "toxic?", "threshold": 0.5, "action": "block" },
        { "name": "rude", "instructions": "rude?", "threshold": 0.5, "action": "log" },
    ]});
    let models = Decider::answering(|_, _| Ok(vec![Some(0.1), Some(0.9)]));
    let verdict = check(&guardrail(config(&checks)), &models, &["x"])
        .await
        .unwrap();
    assert_eq!(word(&verdict), "flag");
    assert_eq!(labels(&verdict), vec!["rude".to_owned()]);

    let both = Decider::answering(|_, _| Ok(vec![Some(0.9), Some(0.9)]));
    let verdict = check(&guardrail(config(&checks)), &both, &["x"])
        .await
        .unwrap();
    assert_eq!(word(&verdict), "block");
    assert_eq!(
        labels(&verdict),
        vec!["toxic".to_owned()],
        "the block names the block checks, not the log ones"
    );
}

#[tokio::test]
async fn an_unanswered_block_check_blocks_and_an_unanswered_log_check_does_not() {
    let checks = json!({ "checks": [
        { "name": "toxic", "instructions": "toxic?", "threshold": 0.5, "action": "block" },
        { "name": "rude", "instructions": "rude?", "threshold": 0.5, "action": "log" },
    ]});
    let silent_on_log = Decider::answering(|_, _| Ok(vec![Some(0.1), None]));
    let verdict = check(&guardrail(config(&checks)), &silent_on_log, &["x"])
        .await
        .unwrap();
    assert_eq!(word(&verdict), "allow");

    let silent_on_block = Decider::answering(|_, _| Ok(vec![None, Some(0.1)]));
    let verdict = check(&guardrail(config(&checks)), &silent_on_block, &["x"])
        .await
        .unwrap();
    assert_eq!(word(&verdict), "block");
    assert_eq!(labels(&verdict), vec!["toxic".to_owned()]);
}

#[tokio::test]
async fn a_long_text_is_cut_into_overlapping_chunks_that_cover_it_and_the_highest_answer_decides() {
    let text = "0123456789abcdefghijklmno";
    let models = Decider::answering(|chunk, questions| {
        let p = if chunk.contains("ghij") { 0.9 } else { 0.1 };
        Ok(vec![Some(p); questions.len()])
    });
    let cfg = guardrail(config(&json!({ "chunk_chars": 10 })));
    let verdict = check(&cfg, &models, &[text]).await.unwrap();
    assert_eq!(word(&verdict), "block", "one chunk is enough");
    assert_eq!(
        models.texts(),
        vec![
            "0123456789".to_owned(),
            "89abcdefgh".to_owned(),
            "ghijklmno".to_owned()
        ],
        "chunks of 10 overlapping by 2 and reaching the end"
    );

    let short = Decider::constant(0.1);
    check(&cfg, &short, &["0123456789"]).await.unwrap();
    assert_eq!(short.calls().len(), 1, "a text that fits is one call");
}

#[tokio::test]
async fn no_more_calls_run_at_once_than_the_instance_allows() {
    let text = "x".repeat(60);
    let models = Decider::constant(0.1).holding(Duration::from_millis(30));
    let cfg = guardrail(config(&json!({
        "chunk_chars": 10,
        "max_concurrent_decision_calls": 2,
    })));
    check(&cfg, &models, &[text.as_str()]).await.unwrap();
    assert!(models.calls().len() >= 6);
    assert_eq!(models.peak.load(Ordering::SeqCst), 2);

    let open = Decider::constant(0.1).holding(Duration::from_millis(30));
    let wide = guardrail(config(&json!({
        "chunk_chars": 10,
        "max_concurrent_decision_calls": 64,
    })));
    check(&wide, &open, &[text.as_str()]).await.unwrap();
    assert!(open.peak.load(Ordering::SeqCst) > 2);
}

#[tokio::test]
async fn the_screen_stops_at_the_first_text_that_blocks() {
    let models = Decider::answering(|text, questions| {
        let p = if text.contains("poison") { 0.9 } else { 0.1 };
        Ok(vec![Some(p); questions.len()])
    });
    let verdict = check(
        &guardrail(config(&json!({}))),
        &models,
        &["poison first", "never asked"],
    )
    .await
    .unwrap();
    assert_eq!(word(&verdict), "block");
    assert_eq!(models.texts(), vec!["poison first".to_owned()]);
}

#[tokio::test]
async fn a_failed_call_never_allows_unless_another_chunk_already_blocked() {
    let down = Decider::answering(|_, _| Err(ModelCallError::Unavailable));
    assert_eq!(
        check(&guardrail(config(&json!({}))), &down, &["x"]).await,
        Err(DriverFailure::Unreachable)
    );
    let refused = Decider::answering(|_, _| Err(ModelCallError::Rejected));
    assert_eq!(
        check(&guardrail(config(&json!({}))), &refused, &["x"]).await,
        Err(DriverFailure::Error)
    );

    let cfg = guardrail(config(&json!({ "chunk_chars": 10 })));
    let text = "0123456789abcdefghijklmno";
    let partial = Decider::answering(|chunk, questions| {
        if chunk.starts_with("89ab") {
            Err(ModelCallError::Timeout)
        } else {
            Ok(vec![Some(0.1); questions.len()])
        }
    });
    assert_eq!(
        check(&cfg, &partial, &[text]).await,
        Err(DriverFailure::Unreachable),
        "one lost chunk leaves part of the text unjudged"
    );

    let blocked_anyway = Decider::answering(|chunk, questions| {
        if chunk.starts_with("89ab") {
            Err(ModelCallError::Timeout)
        } else if chunk.starts_with("0123") {
            Ok(vec![Some(0.9); questions.len()])
        } else {
            Ok(vec![Some(0.1); questions.len()])
        }
    });
    let verdict = check(&cfg, &blocked_anyway, &[text]).await.unwrap();
    assert_eq!(word(&verdict), "block");
}

#[tokio::test]
async fn a_reply_that_does_not_answer_every_question_is_a_failure() {
    let short = Decider::answering(|_, _| Ok(Vec::new()));
    assert_eq!(
        check(&guardrail(config(&json!({}))), &short, &["x"]).await,
        Err(DriverFailure::Unreachable)
    );
}

#[tokio::test]
async fn tool_calls_are_screened_as_name_and_arguments_and_blank_ones_are_skipped() {
    let call = |name: &str, arguments: Value| ToolCall {
        id: None,
        name: name.to_owned(),
        arguments,
        kind: None,
        server: None,
        path: TextPath::new(format!("/tool_calls/{name}")),
    };
    let input = input_of(
        &["  ", "hello", "hello"],
        vec![
            call("lookup", json!("{\"q\":1}")),
            call("lookup", json!("{\"q\":1}")),
            call("quiet", json!("   ")),
            call("empty", Value::Null),
            call("object", json!({ "a": 2 })),
        ],
    );
    let models = Decider::constant(0.1);
    check_input(
        &DecisionModelDriver::new(),
        &guardrail(config(&json!({}))),
        &models,
        &input,
    )
    .await
    .unwrap();
    assert_eq!(
        models.texts(),
        vec![
            "hello".to_owned(),
            "lookup({\"q\":1})".to_owned(),
            "object({\"a\":2})".to_owned(),
        ]
    );
    let nothing = Decider::constant(0.9);
    let verdict = check(&guardrail(config(&json!({}))), &nothing, &["  ", ""])
        .await
        .unwrap();
    assert_eq!(word(&verdict), "allow");
    assert!(nothing.calls().is_empty(), "no text means no call");
}

#[tokio::test]
async fn every_check_is_asked_in_order_to_the_named_group() {
    let checks = json!({ "checks": [
        { "name": "b_second_alpha", "instructions": "first asked" },
        { "name": "a_first_alpha", "instructions": "second asked" },
    ]});
    let models = Decider::constant(0.1);
    check(&guardrail(config(&checks)), &models, &["x"])
        .await
        .unwrap();
    assert_eq!(
        models.calls(),
        vec![(
            "dec-group".to_owned(),
            "x".to_owned(),
            vec![
                PredicateQuestion {
                    name: "b_second_alpha".to_owned(),
                    instructions: "first asked".to_owned()
                },
                PredicateQuestion {
                    name: "a_first_alpha".to_owned(),
                    instructions: "second asked".to_owned()
                },
            ]
        )]
    );
}

#[tokio::test]
async fn invalid_configuration_is_refused_and_fail_open_is_not_offered() {
    let bad = [
        json!({ "checks": [] }),
        json!({ "checks": [
            { "name": "same", "instructions": "a" },
            { "name": "same", "instructions": "b" },
        ]}),
        json!({ "checks": [{ "name": "t", "instructions": "   " }] }),
        json!({ "checks": [{ "name": "t", "instructions": "x", "threshold": 1.5 }] }),
        json!({ "checks": [{ "name": "t<>", "instructions": "x" }] }),
        json!({ "checks": [{ "name": "t", "instructions": "x", "action": "allow" }] }),
        json!({ "chunk_chars": 0 }),
        json!({ "max_concurrent_decision_calls": 0 }),
        json!({ "decision_model": "" }),
        json!({ "unreachable_fallback": "fail_open" }),
    ];
    let driver = DecisionModelDriver::new();
    for extra in bad {
        assert!(
            driver.validate(&guardrail(config(&extra))).await.is_err(),
            "{extra}"
        );
    }
    let many: Vec<Value> = (0..129)
        .map(|i| json!({ "name": format!("c{i}"), "instructions": "x" }))
        .collect();
    assert!(
        driver
            .validate(&guardrail(config(&json!({ "checks": many }))))
            .await
            .is_err(),
        "more checks than a decisions call takes"
    );
    assert!(
        driver
            .validate(&guardrail(config(&json!({}))))
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn the_description_scan_switch_belongs_to_the_framework_not_the_driver() {
    let driver = DecisionModelDriver::new();
    let cfg = guardrail(config(&json!({ "scan_descriptions": true })));
    assert!(driver.validate(&cfg).await.is_ok());
}
