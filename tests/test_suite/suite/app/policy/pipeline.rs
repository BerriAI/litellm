//! The pipeline executor and its plugin (plan P9 Task 12, design §8.23.2): how step outcomes fold,
//! what a block carries, which data a step forwards, and that the steps scan what a standalone
//! guardrail scans. Guardrail checks are real `GuardrailPlugin`s over typed probe drivers; the
//! fold itself is also run over a scripted runner that only reports step outcomes.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::guardrails::plugin::{BLOCKED_CODE, GuardrailPlugin, GuardrailPluginSpec};
use litellm_app::guardrails::runner::{GuardrailInstance, GuardrailRunner, RequestModels};
use litellm_app::guardrails::stream::{
    AbortCause, PIPELINE_TOOL_REASON, StageSpec, StreamGuard, StreamGuardConfig, StreamLimits,
};
use litellm_app::plugins::{
    PluginBinding, PluginChain, PluginChainError, PluginRejection, PreCallEffect,
};
use litellm_app::policy::pipeline::{
    PIPELINE_ERROR_CODE, PipelineExecutor, PipelinePlugin, PipelineVerdict, StepRun, StepRunner,
};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{DriverFailure, FailurePolicy, OnFail};
use litellm_domain::guardrails::input::{RequestFacts, ScanScope};
use litellm_domain::guardrails::mounts::{FrozenMember, MountSource};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, GuardrailEdits, TextEdit, Verdict,
};
use litellm_domain::ids::{ApiKeyId, GuardrailId, ModelGroupId, OrgId, TeamId};
use litellm_domain::integrations::IntegrationScope;
use litellm_domain::platform::policy::block::StepResult;
use litellm_domain::platform::policy::pipeline::{
    Action, Pipeline, PipelineMode, Step, StepOutcome,
};
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ModelCallError,
    ModelCallReply, ModelCallRequest, ModelCaller, ResolvedGuardrail, Unmetered,
};
use litellm_ports::integration::ConfigError;
use litellm_ports::plugin::{CallContextView, PrincipalSummary, RejectDetail, ResponseView};
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::NoopServiceMetrics;
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::support::capture_logs;

const SECRET: &str = "secret-token";

fn gid(n: u64) -> GuardrailId {
    GuardrailId::new(Ulid::from_parts(n, u128::from(n)))
}

fn model() -> ModelGroupId {
    ModelGroupId::new(Ulid::from_parts(1, 1))
}

#[derive(Clone)]
enum Behavior {
    Allow,
    BlockOnSecret,
    Mask,
    Unreachable,
    Sleep(Duration),
}

struct ProbeDriver {
    name: &'static str,
    behavior: Behavior,
    calls: Arc<AtomicUsize>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl GuardrailDriver for ProbeDriver {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&Mode::ALL)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend(cx.input.texts.iter().map(|t| t.text.clone()));
            let found = cx.input.texts.iter().any(|t| t.text.contains(SECRET));
            match &self.behavior {
                Behavior::Allow => Ok(Verdict::Allow),
                Behavior::BlockOnSecret if found => Ok(Verdict::Block(Blocked {
                    guardrail: self.name.to_owned(),
                    reason: "secret".to_owned(),
                    categories: Vec::new(),
                    detection: None,
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                })),
                Behavior::BlockOnSecret => Ok(Verdict::Allow),
                Behavior::Unreachable => Err(DriverFailure::Unreachable),
                Behavior::Sleep(wait) => {
                    tokio::time::sleep(*wait).await;
                    Ok(Verdict::Allow)
                }
                Behavior::Mask => {
                    let texts: Vec<TextEdit> = cx
                        .input
                        .texts
                        .iter()
                        .filter(|t| t.text.contains(SECRET))
                        .map(|t| TextEdit {
                            path: t.path.clone(),
                            span: None,
                            replacement: t.text.replace(SECRET, "[REDACTED]"),
                        })
                        .collect();
                    if texts.is_empty() {
                        return Ok(Verdict::Allow);
                    }
                    Ok(Verdict::Modify(GuardrailEdits {
                        texts,
                        ..GuardrailEdits::default()
                    }))
                }
            }
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct NoModels;

impl ModelCaller for NoModels {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }
}

struct NoAlerts;

impl OpsAlertWriter for NoAlerts {
    fn emit<'a>(&'a self, _a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async { Ok(()) })
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(1_788_000_000_000_000).unwrap()
    }
}

struct Guard {
    plugin: Arc<GuardrailPlugin>,
    calls: Arc<AtomicUsize>,
    seen: Arc<Mutex<Vec<String>>>,
}

fn guard(
    n: u64,
    driver: &'static str,
    behavior: Behavior,
    modes: &[Mode],
    failure: FailurePolicy,
) -> Guard {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let registry = StaticGuardrailRegistry::new()
        .register(
            &[driver],
            Arc::new(ProbeDriver {
                name: driver,
                behavior,
                calls: Arc::clone(&calls),
                seen: Arc::clone(&seen),
            }),
        )
        .unwrap();
    let runner = GuardrailRunner::new(
        Arc::new(registry),
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(FixedClock),
    );
    let spec = GuardrailPluginSpec {
        name: format!("g{n}"),
        member: FrozenMember {
            guardrail: gid(n),
            sources: vec![MountSource::Policy],
            priority: 0,
            run_in_parallel: false,
            scan_raw_request: false,
        },
        instance: GuardrailInstance {
            cfg: ResolvedGuardrail {
                id: gid(n),
                driver: driver.to_owned(),
                config: json!({}),
                secrets: BTreeMap::new(),
            },
            scope: IntegrationScope::Global,
            endpoint: None,
            credential: None,
            failure,
            scan: ScanScope::default(),
            models: RequestModels(Arc::new(NoModels)),
            request: RequestFacts::default(),
            vault: litellm_ports::guardrail::PiiVault::default(),
        },
        modes: modes.iter().copied().collect::<BTreeSet<_>>(),
        protocol: Protocol::Chat,
        model: model(),
        streaming: false,
        pre_attached: false,
        metered: false,
    };
    Guard {
        plugin: Arc::new(GuardrailPlugin::new(Arc::new(runner), spec).unwrap()),
        calls,
        seen,
    }
}

fn open_guard(n: u64, driver: &'static str, behavior: Behavior) -> Guard {
    guard(n, driver, behavior, &Mode::ALL, FailurePolicy::default())
}

fn step(name: &str) -> Step {
    Step {
        guardrail: name.to_owned(),
        on_pass: Action::Next,
        on_fail: Action::Block,
        on_error: None,
        pass_data: false,
        modify_response_message: None,
    }
}

fn pipeline(mode: PipelineMode, steps: Vec<Step>) -> Pipeline {
    Pipeline { mode, steps }
}

fn plugin_of(pipeline: Pipeline, guards: &[(&str, &Guard)]) -> Arc<PipelinePlugin> {
    Arc::new(PipelinePlugin::new(
        "baseline".to_owned(),
        pipeline,
        guards
            .iter()
            .map(|(name, g)| ((*name).to_owned(), Arc::clone(&g.plugin)))
            .collect(),
        PipelineExecutor::new(Arc::new(NoopServiceMetrics)),
    ))
}

fn chain_of(plugin: &Arc<PipelinePlugin>) -> PluginChain {
    PluginChain::new(vec![plugin.binding()], false).unwrap()
}

fn context(text: &str) -> CallContextView {
    CallContextView {
        principal: PrincipalSummary {
            key_id: ApiKeyId::new(Ulid::from_parts(1, 1)),
            team_id: Some(TeamId::new(Ulid::from_parts(1, 2))),
            org_id: Some(OrgId::new(Ulid::from_parts(1, 3))),
        },
        group: "gpt-group".to_owned(),
        model: "gpt-4o".to_owned(),
        tags: Vec::new(),
        request: json!({
            "model": "gpt-group",
            "messages": [{ "role": "user", "content": text }],
        }),
    }
}

fn answer(text: &str) -> ResponseView {
    ResponseView {
        status: 200,
        body: json!({
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": text } }],
        }),
    }
}

fn rejection(
    result: Result<PreCallEffect, PluginRejection>,
) -> (u16, String, Option<RejectDetail>) {
    match result {
        Err(PluginRejection::Rejected {
            status,
            code,
            detail,
            ..
        }) => (status, code, detail),
        other => panic!("expected a rejection, got {other:?}"),
    }
}

fn request_text(ctx: &CallContextView) -> &str {
    ctx.request["messages"][0]["content"].as_str().unwrap()
}

struct Script {
    runs: Mutex<VecDeque<(StepOutcome, Option<String>)>>,
    seen: Mutex<Vec<String>>,
}

impl Script {
    fn of(runs: &[(StepOutcome, Option<&str>)]) -> Script {
        Script {
            runs: Mutex::new(
                runs.iter()
                    .map(|(outcome, rewrite)| (*outcome, rewrite.map(str::to_owned)))
                    .collect(),
            ),
            seen: Mutex::new(Vec::new()),
        }
    }

    fn seen(&self) -> Vec<String> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl StepRunner<String> for Script {
    fn run<'a>(&'a self, _step: &'a Step, data: &'a String) -> BoxFuture<'a, StepRun<String>> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(data.clone());
        let (outcome, rewrite) = self
            .runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap();
        Box::pin(async move {
            StepRun {
                outcome,
                rewrite,
                refusal: None,
            }
        })
    }
}

fn executor() -> PipelineExecutor {
    PipelineExecutor::new(Arc::new(NoopServiceMetrics))
}

#[tokio::test]
async fn step_error_follows_on_error_which_defaults_to_on_fail() {
    let blocking = pipeline(PipelineMode::PreCall, vec![step("a")]);
    let script = Script::of(&[(StepOutcome::Error, None)]);
    let run = executor()
        .run("p", &blocking, &"data".to_owned(), &script)
        .await;
    assert_eq!(run.verdict, PipelineVerdict::Block { refusal: None });
    assert_eq!(run.steps[0].result, StepResult::Failed);
    assert_eq!(run.failed_open, 0);

    let tolerant = pipeline(
        PipelineMode::PreCall,
        vec![
            Step {
                on_error: Some(Action::Next),
                ..step("a")
            },
            step("b"),
        ],
    );
    let script = Script::of(&[(StepOutcome::Error, None), (StepOutcome::Pass, None)]);
    let run = executor()
        .run("p", &tolerant, &"data".to_owned(), &script)
        .await;
    assert_eq!(run.verdict, PipelineVerdict::Allow);
    assert_eq!(
        run.steps.iter().map(|s| s.result).collect::<Vec<_>>(),
        [StepResult::Failed, StepResult::Allow]
    );
}

#[tokio::test]
async fn fail_open_step_error_is_counted_and_never_silent() {
    let (logs, _guard) = capture_logs();
    let open = pipeline(
        PipelineMode::PreCall,
        vec![Step {
            on_error: Some(Action::Allow),
            ..step("flaky")
        }],
    );
    let run = executor()
        .run(
            "baseline",
            &open,
            &"data".to_owned(),
            &Script::of(&[(StepOutcome::Error, None)]),
        )
        .await;
    assert_eq!(run.verdict, PipelineVerdict::Allow);
    assert_eq!(run.failed_open, 1);
    let text = logs.text();
    let line = text
        .lines()
        .find(|l| l.contains("pipeline_step_failed_open"))
        .unwrap();
    assert!(line.contains("WARN") && line.contains("flaky"), "{text}");

    let closed = pipeline(PipelineMode::PreCall, vec![step("flaky")]);
    let run = executor()
        .run(
            "baseline",
            &closed,
            &"data".to_owned(),
            &Script::of(&[(StepOutcome::Error, None)]),
        )
        .await;
    assert_eq!(run.failed_open, 0, "a step that blocked failed closed");
}

#[tokio::test]
async fn pass_data_forwards_masked_text_to_the_next_step() {
    let forwarding = pipeline(
        PipelineMode::PreCall,
        vec![
            Step {
                pass_data: true,
                ..step("mask")
            },
            step("scan"),
        ],
    );
    let script = Script::of(&[
        (StepOutcome::Pass, Some("masked")),
        (StepOutcome::Pass, None),
    ]);
    let run = executor()
        .run("p", &forwarding, &"original".to_owned(), &script)
        .await;
    assert_eq!(script.seen(), ["original", "masked"]);
    assert_eq!(run.data.as_deref(), Some("masked"));

    let keeping = pipeline(PipelineMode::PreCall, vec![step("mask"), step("scan")]);
    let script = Script::of(&[
        (StepOutcome::Pass, Some("masked")),
        (StepOutcome::Pass, None),
    ]);
    let run = executor()
        .run("p", &keeping, &"original".to_owned(), &script)
        .await;
    assert_eq!(script.seen(), ["original", "original"]);
    assert_eq!(
        run.data, None,
        "a rewrite that was not forwarded is dropped"
    );

    let after = pipeline(PipelineMode::PostCall, vec![step("mask"), step("scan")]);
    let script = Script::of(&[
        (StepOutcome::Pass, Some("masked")),
        (StepOutcome::Pass, None),
    ]);
    let run = executor()
        .run("p", &after, &"original".to_owned(), &script)
        .await;
    assert_eq!(script.seen(), ["original", "masked"]);
    assert_eq!(run.data.as_deref(), Some("masked"));
}

#[tokio::test]
async fn skip_result_follows_next() {
    let skipping = pipeline(
        PipelineMode::PreCall,
        vec![
            Step {
                on_pass: Action::Block,
                on_fail: Action::Block,
                ..step("not-here")
            },
            Step {
                on_pass: Action::Allow,
                ..step("scan")
            },
        ],
    );
    let script = Script::of(&[(StepOutcome::Skip, None), (StepOutcome::Pass, None)]);
    let run = executor()
        .run("p", &skipping, &"data".to_owned(), &script)
        .await;
    assert_eq!(run.verdict, PipelineVerdict::Allow);
    assert_eq!(
        run.steps.iter().map(|s| s.result).collect::<Vec<_>>(),
        [StepResult::Skipped, StepResult::Allow]
    );
}

#[tokio::test]
async fn block_without_original_error_is_400_guardrail_pipeline_error_with_step_results() {
    let g1 = open_guard(1, "probe_one", Behavior::Allow);
    let g2 = open_guard(2, "probe_two", Behavior::Allow);
    let blocking = plugin_of(
        pipeline(
            PipelineMode::PreCall,
            vec![
                step("one"),
                Step {
                    on_pass: Action::Block,
                    ..step("two")
                },
            ],
        ),
        &[("one", &g1), ("two", &g2)],
    );
    let mut ctx = context("hello");
    let (status, code, detail) = rejection(chain_of(&blocking).pre_call(&mut ctx).await);
    assert_eq!((status, code.as_str()), (400, PIPELINE_ERROR_CODE));
    let Some(RejectDetail::PipelineBlocked(blocked)) = detail else {
        panic!("a block of the pipeline's own carries its step results");
    };
    assert_eq!(blocked.policy, "baseline");
    assert_eq!(
        blocked
            .step_results
            .iter()
            .map(|s| (s.step.as_str(), s.result))
            .collect::<Vec<_>>(),
        [("one", StepResult::Allow), ("two", StepResult::Allow)]
    );
    assert_eq!(
        blocked.context()["step_results"][1],
        json!({"step": "two", "result": "allow"})
    );
}

#[tokio::test]
async fn a_failing_guardrail_rethrows_its_own_refusal() {
    let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let plugin = plugin_of(
        pipeline(PipelineMode::PreCall, vec![step("pii")]),
        &[("pii", &blocker)],
    );
    let mut ctx = context(&format!("my {SECRET}"));
    let (status, code, detail) = rejection(chain_of(&plugin).pre_call(&mut ctx).await);
    assert_eq!((status, code.as_str()), (400, BLOCKED_CODE));
    assert!(matches!(detail, Some(RejectDetail::GuardrailBlocked(b)) if b.guardrail.name == "g1"));

    let mut clean = context("hello");
    assert_eq!(
        chain_of(&plugin).pre_call(&mut clean).await.unwrap(),
        PreCallEffect::Unchanged
    );
}

#[tokio::test]
async fn an_unreachable_guardrail_is_a_step_error_that_keeps_its_refusal() {
    let down = open_guard(1, "probe_down", Behavior::Unreachable);
    let blocking = plugin_of(
        pipeline(PipelineMode::PreCall, vec![step("down")]),
        &[("down", &down)],
    );
    let mut ctx = context("hello");
    let (status, code, detail) = rejection(chain_of(&blocking).pre_call(&mut ctx).await);
    assert_eq!(status, 503);
    assert_eq!(code, "guardrail_unavailable");
    assert!(matches!(
        detail,
        Some(RejectDetail::GuardrailUnavailable(_))
    ));

    let tolerant = plugin_of(
        pipeline(
            PipelineMode::PreCall,
            vec![Step {
                on_error: Some(Action::Next),
                ..step("down")
            }],
        ),
        &[("down", &down)],
    );
    assert_eq!(
        chain_of(&tolerant).pre_call(&mut ctx).await.unwrap(),
        PreCallEffect::Unchanged
    );
}

#[tokio::test]
async fn a_step_naming_a_guardrail_that_is_not_mounted_is_a_step_error() {
    let plugin = plugin_of(pipeline(PipelineMode::PreCall, vec![step("ghost")]), &[]);
    let mut ctx = context("hello");
    let (status, code, _) = rejection(chain_of(&plugin).pre_call(&mut ctx).await);
    assert_eq!((status, code.as_str()), (400, PIPELINE_ERROR_CODE));
}

#[tokio::test]
async fn a_guardrail_that_does_not_check_in_the_pipeline_mode_is_skipped() {
    let post_only = guard(
        1,
        "probe_post",
        Behavior::BlockOnSecret,
        &[Mode::PostCall],
        FailurePolicy::default(),
    );
    let plugin = plugin_of(
        pipeline(PipelineMode::PreCall, vec![step("post-only")]),
        &[("post-only", &post_only)],
    );
    let mut ctx = context(&format!("my {SECRET}"));
    assert_eq!(
        chain_of(&plugin).pre_call(&mut ctx).await.unwrap(),
        PreCallEffect::Unchanged
    );
    assert_eq!(post_only.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn pass_data_through_the_plugin_rewrites_the_request_only_when_forwarded() {
    let masker = open_guard(1, "probe_mask", Behavior::Mask);
    let scanner = open_guard(2, "probe_scan", Behavior::Allow);
    let forwarding = plugin_of(
        pipeline(
            PipelineMode::PreCall,
            vec![
                Step {
                    pass_data: true,
                    ..step("mask")
                },
                step("scan"),
            ],
        ),
        &[("mask", &masker), ("scan", &scanner)],
    );
    let mut ctx = context(&format!("my {SECRET}"));
    assert_eq!(
        chain_of(&forwarding).pre_call(&mut ctx).await.unwrap(),
        PreCallEffect::RequestModified
    );
    assert_eq!(request_text(&ctx), "my [REDACTED]");
    assert_eq!(
        scanner.seen.lock().unwrap().clone(),
        ["my [REDACTED]"],
        "the next step scanned the masked text"
    );

    let masker = open_guard(1, "probe_mask", Behavior::Mask);
    let scanner = open_guard(2, "probe_scan", Behavior::Allow);
    let keeping = plugin_of(
        pipeline(PipelineMode::PreCall, vec![step("mask"), step("scan")]),
        &[("mask", &masker), ("scan", &scanner)],
    );
    let original = format!("my {SECRET}");
    let mut ctx = context(&original);
    assert_eq!(
        chain_of(&keeping).pre_call(&mut ctx).await.unwrap(),
        PreCallEffect::Unchanged
    );
    assert_eq!(request_text(&ctx), original);
    assert_eq!(scanner.seen.lock().unwrap().clone(), [original]);
}

#[tokio::test]
async fn modify_response_answers_in_place_of_the_model() {
    let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let plugin = plugin_of(
        pipeline(
            PipelineMode::PreCall,
            vec![Step {
                on_fail: Action::ModifyResponse,
                modify_response_message: Some("Sorry, I cannot help with that.".to_owned()),
                ..step("pii")
            }],
        ),
        &[("pii", &blocker)],
    );
    let mut ctx = context(&format!("my {SECRET}"));
    let (status, code, detail) = rejection(chain_of(&plugin).pre_call(&mut ctx).await);
    assert_eq!((status, code.as_str()), (400, BLOCKED_CODE));
    let Some(RejectDetail::GuardrailBlocked(blocked)) = detail else {
        panic!("the answer is a content-filter block");
    };
    assert_eq!(blocked.presentation, BlockPresentation::ContentFilter);
    assert_eq!(blocked.public_reason(), "Sorry, I cannot help with that.");

    let plain = plugin_of(
        pipeline(
            PipelineMode::PreCall,
            vec![Step {
                on_fail: Action::ModifyResponse,
                ..step("pii")
            }],
        ),
        &[("pii", &blocker)],
    );
    let (_, _, detail) = rejection(chain_of(&plain).pre_call(&mut ctx).await);
    let Some(RejectDetail::GuardrailBlocked(blocked)) = detail else {
        panic!("the answer is a content-filter block");
    };
    assert_eq!(
        blocked.public_reason(),
        "secret",
        "the failure's own reason"
    );
}

#[tokio::test]
async fn post_call_pipeline_on_a_stream_waits_for_the_full_response_by_default() {
    let g = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let post = plugin_of(
        pipeline(PipelineMode::PostCall, vec![step("pii")]),
        &[("pii", &g)],
    );
    let binding = post.binding();
    assert!(binding.requires_full_response);
    assert!(matches!(
        PluginChain::new(vec![binding], true),
        Err(PluginChainError::FullBufferRequired { .. })
    ));
    assert!(
        PluginChain::new(vec![post.binding()], false).is_ok(),
        "a response that is complete needs no buffer"
    );

    let pre = plugin_of(
        pipeline(PipelineMode::PreCall, vec![step("pii")]),
        &[("pii", &g)],
    );
    assert!(!pre.binding().requires_full_response);
    assert!(PluginChain::new(vec![pre.binding()], true).is_ok());
}

#[tokio::test]
async fn secret_split_across_chunks_is_blocked_in_buffered_mode() {
    let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let plugin = plugin_of(
        pipeline(PipelineMode::PostCall, vec![step("pii")]),
        &[("pii", &blocker)],
    );
    let buffered = PluginBinding {
        full_buffer_limit: Some(4096),
        ..plugin.binding()
    };
    let chain = PluginChain::new(vec![buffered], true)
        .expect("a stream with a buffer limit can run a post_call pipeline");
    let ctx = context("hi");

    let (head, tail) = SECRET.split_at(SECRET.len() / 2);
    let chunks = [format!("the {head}"), format!("{tail} is out")];
    for chunk in &chunks {
        assert!(
            chain.post_call(&ctx, answer(chunk)).await.is_ok(),
            "neither chunk holds the secret on its own: {chunk}"
        );
    }
    let whole = chunks.concat();
    match chain.post_call(&ctx, answer(&whole)).await {
        Err(PluginRejection::Rejected { code, .. }) => assert_eq!(code, BLOCKED_CODE),
        other => panic!("the buffered response must be blocked, got {other:?}"),
    }
}

#[tokio::test]
async fn buffered_post_call_modify_response_ends_the_call_with_a_content_filter_block() {
    let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let plugin = plugin_of(
        pipeline(
            PipelineMode::PostCall,
            vec![Step {
                on_fail: Action::ModifyResponse,
                modify_response_message: Some("Sorry, I cannot help with that.".to_owned()),
                ..step("pii")
            }],
        ),
        &[("pii", &blocker)],
    );
    let buffered = PluginBinding {
        full_buffer_limit: Some(4096),
        ..plugin.binding()
    };
    let chain = PluginChain::new(vec![buffered], true).unwrap();
    let ctx = context("hi");

    assert!(chain.post_call(&ctx, answer("all good")).await.is_ok());
    let refused = chain
        .post_call(&ctx, answer(&format!("the {SECRET}")))
        .await;
    let Err(PluginRejection::Rejected {
        status,
        code,
        detail: Some(RejectDetail::GuardrailBlocked(blocked)),
        ..
    }) = refused
    else {
        panic!("a modify_response verdict is a rejection, never a clean pass: {refused:?}");
    };
    assert_eq!((status, code.as_str()), (400, BLOCKED_CODE));
    assert_eq!(blocked.presentation, BlockPresentation::ContentFilter);
    assert_eq!(blocked.public_reason(), "Sorry, I cannot help with that.");
}

#[tokio::test]
async fn post_call_pipeline_checks_the_complete_response() {
    let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let plugin = plugin_of(
        pipeline(PipelineMode::PostCall, vec![step("pii")]),
        &[("pii", &blocker)],
    );
    let chain = chain_of(&plugin);
    let ctx = context("hi");
    assert!(chain.post_call(&ctx, answer("all good")).await.is_ok());
    match chain
        .post_call(&ctx, answer(&format!("the {SECRET}")))
        .await
    {
        Err(PluginRejection::Rejected { code, .. }) => assert_eq!(code, BLOCKED_CODE),
        other => panic!("expected a rejection, got {other:?}"),
    }
}

#[tokio::test]
async fn tool_arguments_and_nested_content_reach_pipeline_steps() {
    let requests = [
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": SECRET}]}]}),
        json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "lookup", "arguments": json!({"q": SECRET}).to_string()}
            }]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}
        ]}),
    ];
    for request in requests {
        let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
        let plugin = plugin_of(
            pipeline(PipelineMode::PreCall, vec![step("pii")]),
            &[("pii", &blocker)],
        );
        let mut ctx = CallContextView {
            request: request.clone(),
            ..context("")
        };
        let (_, code, _) = rejection(chain_of(&plugin).pre_call(&mut ctx).await);
        assert_eq!(code, BLOCKED_CODE, "{request}");
    }
}

#[tokio::test]
async fn pipeline_inspects_the_same_positions_as_a_standalone_guardrail() {
    let positions: Vec<Value> = vec![
        json!({"messages": [{"role": "user", "content": SECRET}]}),
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": SECRET}]}]}),
        json!({"messages": [
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "lookup", "arguments": json!({"q": SECRET}).to_string()}
            }]}
        ]}),
        json!({"messages": [{"role": "user", "content": "nothing to see"}]}),
    ];
    for request in positions {
        let standalone = open_guard(1, "probe_block", Behavior::BlockOnSecret);
        let standalone_chain = PluginChain::new(
            vec![
                standalone
                    .plugin
                    .binding(litellm_app::plugins::PluginMode::Blocking),
            ],
            false,
        )
        .unwrap();
        let in_pipeline = open_guard(1, "probe_block", Behavior::BlockOnSecret);
        let pipelined = plugin_of(
            pipeline(PipelineMode::PreCall, vec![step("pii")]),
            &[("pii", &in_pipeline)],
        );
        let mut a = CallContextView {
            request: request.clone(),
            ..context("")
        };
        let mut b = a.clone();
        let alone = standalone_chain.pre_call(&mut a).await;
        let piped = chain_of(&pipelined).pre_call(&mut b).await;
        match (alone, piped) {
            (Ok(_), Ok(_)) => {}
            (
                Err(PluginRejection::Rejected {
                    status: left_status,
                    code: left_code,
                    ..
                }),
                Err(PluginRejection::Rejected {
                    status: right_status,
                    code: right_code,
                    ..
                }),
            ) => assert_eq!(
                (left_status, left_code),
                (right_status, right_code),
                "{request}"
            ),
            (left, right) => panic!("diverged on {request}: {left:?} vs {right:?}"),
        }
    }
}

#[tokio::test]
async fn pipeline_step_timeout_is_a_step_error_not_a_hang() {
    let failure = FailurePolicy::new(
        OnFail::Closed,
        OnFail::Closed,
        Duration::from_millis(100),
        0,
    )
    .unwrap();
    let slow = guard(
        1,
        "probe_slow",
        Behavior::Sleep(Duration::from_secs(30)),
        &Mode::ALL,
        failure,
    );
    let plugin = plugin_of(
        pipeline(
            PipelineMode::PreCall,
            vec![Step {
                on_error: Some(Action::Next),
                ..step("slow")
            }],
        ),
        &[("slow", &slow)],
    );
    let started = Instant::now();
    let mut ctx = context("hello");
    assert_eq!(
        chain_of(&plugin).pre_call(&mut ctx).await.unwrap(),
        PreCallEffect::Unchanged
    );
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "the step ended at its timeout"
    );
}

fn stream_guard_of(plugin: &Arc<PipelinePlugin>, max_buffer: usize) -> StreamGuard {
    let runner = GuardrailRunner::new(
        Arc::new(StaticGuardrailRegistry::new()),
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(FixedClock),
    );
    StreamGuard::new(StreamGuardConfig {
        protocol: Protocol::Chat,
        runner: Arc::new(runner),
        instances: Arc::new(BTreeMap::new()),
        stages: vec![StageSpec::Pipeline {
            plugin: Arc::clone(plugin),
        }],
        model: model(),
        limits: StreamLimits { max_buffer },
        upstream: CancellationToken::new(),
    })
    .unwrap()
}

fn chat_chunk(delta: Value, finish: Option<&str>) -> Bytes {
    Bytes::from(
        json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
        })
        .to_string(),
    )
}

fn sent_text(frames: &[Bytes]) -> String {
    frames
        .iter()
        .filter_map(|frame| serde_json::from_slice::<Value>(frame).ok())
        .filter_map(|chunk| {
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect()
}

#[tokio::test]
async fn pipeline_stage_holds_the_whole_text_until_the_verdict_and_releases_it_rewritten() {
    let mask = open_guard(1, "probe_mask", Behavior::Mask);
    let plugin = plugin_of(
        pipeline(
            PipelineMode::PostCall,
            vec![Step {
                pass_data: true,
                ..step("mask")
            }],
        ),
        &[("mask", &mask)],
    );
    let mut guard = stream_guard_of(&plugin, 4096);
    let (head, tail) = SECRET.split_at(SECRET.len() / 2);
    let mut frames = Vec::new();
    for chunk in [
        chat_chunk(json!({"content": format!("the {head}")}), None),
        chat_chunk(json!({"content": format!("{tail} is out")}), None),
    ] {
        frames.extend(guard.push(chunk).await.unwrap());
    }
    assert_eq!(
        sent_text(&frames),
        "",
        "nothing is sent before the pipeline has seen the whole text"
    );
    assert_eq!(mask.calls.load(Ordering::SeqCst), 0);
    frames.extend(
        guard
            .push(chat_chunk(json!({}), Some("stop")))
            .await
            .unwrap(),
    );
    assert_eq!(
        mask.calls.load(Ordering::SeqCst),
        1,
        "one run, over the whole text"
    );
    assert_eq!(sent_text(&frames), "the [REDACTED] is out");
}

#[tokio::test]
async fn pipeline_stage_block_names_the_guardrail_and_sends_no_text() {
    let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let plugin = plugin_of(
        pipeline(PipelineMode::PostCall, vec![step("pii")]),
        &[("pii", &blocker)],
    );
    let mut guard = stream_guard_of(&plugin, 4096);
    let held = guard
        .push(chat_chunk(
            json!({"content": format!("the {SECRET}")}),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(sent_text(&held), "", "the text is held until the verdict");
    let abort = guard
        .push(chat_chunk(json!({}), Some("stop")))
        .await
        .unwrap_err();
    let AbortCause::Blocked(blocked) = abort.cause else {
        panic!("a guardrail's block is a block");
    };
    assert_eq!(blocked.reason, "secret");
    assert_eq!(abort.guardrail, Some(gid(1)));
    assert!(
        guard.finish().await.unwrap().is_empty(),
        "no frame follows an abort"
    );
}

#[tokio::test]
async fn pipeline_stage_over_the_buffer_limit_ends_the_stream_instead_of_skipping_the_pipeline() {
    let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let plugin = plugin_of(
        pipeline(PipelineMode::PostCall, vec![step("pii")]),
        &[("pii", &blocker)],
    );
    let mut guard = stream_guard_of(&plugin, 8);
    let abort = guard
        .push(chat_chunk(
            json!({"content": "a text longer than eight"}),
            None,
        ))
        .await
        .unwrap_err();
    let AbortCause::Unavailable(refusal) = abort.cause else {
        panic!("an unrunnable pipeline fails closed");
    };
    assert_eq!(refusal.error.cause, DriverFailure::ForcedClosed);
    assert_eq!(
        blocker.calls.load(Ordering::SeqCst),
        0,
        "the pipeline was not run on a part of the text"
    );
}

fn tool_chunk(arguments: &str) -> Bytes {
    chat_chunk(
        json!({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                               "function": {"name": "send", "arguments": arguments}}]}),
        None,
    )
}

#[tokio::test]
async fn pipeline_stage_ends_a_stream_with_a_tool_call_instead_of_letting_it_pass_unchecked() {
    let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let plugin = plugin_of(
        pipeline(PipelineMode::PostCall, vec![step("pii")]),
        &[("pii", &blocker)],
    );

    let mut with_text = stream_guard_of(&plugin, 4096);
    let held = with_text
        .push(chat_chunk(json!({"content": "calling a tool"}), None))
        .await
        .unwrap();
    assert_eq!(sent_text(&held), "");
    let abort = with_text
        .push(tool_chunk("{\"to\":\"x\"}"))
        .await
        .unwrap_err();
    let AbortCause::Blocked(blocked) = abort.cause else {
        panic!("a tool call the pipeline cannot read is refused");
    };
    assert_eq!(blocked.reason, PIPELINE_TOOL_REASON);
    assert!(
        !abort.emitted,
        "nothing was sent, so the request can still fail with a status; the first push handed over {held:?}"
    );
    assert_eq!(blocker.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn pipeline_stage_ends_a_stream_that_has_only_a_tool_call_and_no_text() {
    let blocker = open_guard(1, "probe_block", Behavior::BlockOnSecret);
    let plugin = plugin_of(
        pipeline(PipelineMode::PostCall, vec![step("pii")]),
        &[("pii", &blocker)],
    );
    let mut guard = stream_guard_of(&plugin, 4096);
    let abort = guard
        .push(tool_chunk(&format!("{{\"token\":\"{SECRET}\"}}")))
        .await
        .unwrap_err();
    let AbortCause::Blocked(blocked) = abort.cause else {
        panic!("a tool call the pipeline cannot read is refused");
    };
    assert_eq!(blocked.reason, PIPELINE_TOOL_REASON);
    assert!(!abort.emitted);
    assert!(
        guard.finish().await.unwrap().is_empty(),
        "no frame follows the abort"
    );
}

#[tokio::test]
async fn dry_run_reports_each_step_and_the_terminal_without_refusing() {
    let blocker = open_guard(1, "dry_blocker", Behavior::BlockOnSecret);
    let allower = open_guard(2, "dry_allower", Behavior::Allow);
    let both = pipeline(
        PipelineMode::PreCall,
        vec![step("allow"), step("block"), step("never")],
    );
    let plugin = plugin_of(
        both,
        &[
            ("allow", &allower),
            ("block", &blocker),
            ("never", &allower),
        ],
    );

    let clean = plugin.dry_run("nothing to see").await;
    assert_eq!(clean.terminal, "allow");
    assert_eq!(clean.steps.len(), 3);

    let secret = plugin.dry_run(&format!("a {SECRET} b")).await;
    assert_eq!(secret.terminal, "block");
    assert!(secret.message.is_some());
    assert_eq!(
        secret.steps.len(),
        2,
        "the steps after the one that blocked are not run"
    );
}

#[tokio::test]
async fn dry_run_of_a_step_whose_guardrail_is_not_mounted_is_an_error_step() {
    let allower = open_guard(1, "dry_allower_only", Behavior::Allow);
    let missing = pipeline(PipelineMode::PreCall, vec![step("allow"), step("gone")]);
    let plugin = plugin_of(missing, &[("allow", &allower)]);
    let run = plugin.dry_run("text").await;
    assert_eq!(run.terminal, "block");
    assert_eq!(run.steps.len(), 2);
}
