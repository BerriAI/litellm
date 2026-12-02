//! The pipeline executor (design §8.23.2): the steps of a policy's pipeline run one after another,
//! each step is one guardrail check, and the outcome of a step decides whether the pipeline goes on,
//! allows, blocks or answers in place of the model. The executor only folds outcomes; a
//! [`StepRunner`] knows how a step's guardrail is run on the data of the call, and
//! [`PipelinePlugin`] is the runner that puts a pipeline in the plugin chain.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::block::{GuardrailBlocked, GuardrailRef};
use litellm_domain::guardrails::failure::GuardrailStatus;
use litellm_domain::guardrails::verdict::{BlockPresentation, Blocked};
use litellm_domain::ids::GuardrailId;
use litellm_domain::platform::policy::block::{PipelineBlocked, PipelineStepResult, StepResult};
use litellm_domain::platform::policy::pipeline::{
    Flow, Pipeline, PipelineMode, Step, StepOutcome, forwards_data, next,
};
use litellm_ports::plugin::{
    CallContextView, HookSet, Plugin, PluginAction, PluginOutcome, PluginResult, RejectDetail,
    ResponseView,
};
use litellm_ports::telemetry::ServiceMetrics;
use tokio::time::error::Elapsed;

use crate::guardrails::plugin::{BLOCKED_CODE, GuardrailPlugin};
use super::preview::DryRun;
use crate::plugins::{DuringScope, FailureMode, PluginBinding, PluginMode};

pub const PIPELINE_ERROR_CODE: &str = "guardrail_pipeline_error";
const PIPELINE_ERROR_STATUS: u16 = 400;
const METRIC_DRIVER: &str = "policy_pipeline";
const REPLACED_MESSAGE: &str = "the response was replaced by a guardrail pipeline";
const BACKSTOP: Duration = Duration::from_secs(1);

/// What one step's guardrail did with the data it was given.
pub struct StepRun<D> {
    pub outcome: StepOutcome,
    /// The data the guardrail rewrote, whole.
    pub rewrite: Option<D>,
    /// The refusal the guardrail itself gave, which a block re-throws as it came.
    pub refusal: Option<PluginOutcome>,
}

impl<D> StepRun<D> {
    pub fn of(outcome: StepOutcome) -> StepRun<D> {
        StepRun {
            outcome,
            rewrite: None,
            refusal: None,
        }
    }
}

pub trait StepRunner<D>: Send + Sync {
    fn run<'a>(&'a self, step: &'a Step, data: &'a D) -> BoxFuture<'a, StepRun<D>>;
}

/// How a pipeline ended.
#[derive(Debug, Clone, PartialEq)]
pub enum PipelineVerdict {
    Allow,
    /// `refusal` is the refusal of the guardrail that failed, when it gave one; without it the
    /// block is the pipeline's own.
    Block {
        refusal: Option<PluginOutcome>,
    },
    /// The pipeline answers with `message` in place of the model, or, with none, with the reason of
    /// the failure that led to it. `step` is the index of the step that decided.
    ModifyResponse {
        message: Option<String>,
        step: usize,
    },
}

pub struct PipelineRun<D> {
    pub verdict: PipelineVerdict,
    /// The data after the steps that forwarded theirs; none when no step did.
    pub data: Option<D>,
    pub steps: Vec<PipelineStepResult>,
    /// The steps that failed technically and that `on_error` let through.
    pub failed_open: u32,
}

fn result_of<D>(run: &StepRun<D>) -> StepResult {
    match run.outcome {
        StepOutcome::Pass if run.rewrite.is_some() => StepResult::Modify,
        StepOutcome::Pass => StepResult::Allow,
        StepOutcome::Fail => StepResult::Block,
        StepOutcome::Error => StepResult::Failed,
        StepOutcome::Skip => StepResult::Skipped,
    }
}

fn refusal_message(refusal: Option<&PluginOutcome>) -> Option<String> {
    match &refusal?.action {
        PluginAction::Reject { message, .. } => Some(message.clone()),
        PluginAction::Continue | PluginAction::Modify => None,
    }
}

fn metric_mode(mode: PipelineMode) -> Mode {
    match mode {
        PipelineMode::PreCall => Mode::PreCall,
        PipelineMode::PostCall => Mode::PostCall,
    }
}

pub struct PipelineExecutor {
    metrics: Arc<dyn ServiceMetrics>,
}

impl PipelineExecutor {
    pub fn new(metrics: Arc<dyn ServiceMetrics>) -> PipelineExecutor {
        PipelineExecutor { metrics }
    }

    /// Runs `pipeline` over `data`. Each step sees the data the steps before it forwarded; the first
    /// step that does not go on decides, and steps that all go on mean allow.
    pub async fn run<D: Clone>(
        &self,
        policy: &str,
        pipeline: &Pipeline,
        data: &D,
        runner: &dyn StepRunner<D>,
    ) -> PipelineRun<D> {
        let mut forwarded: Option<D> = None;
        let mut steps = Vec::with_capacity(pipeline.steps.len());
        let mut failed_open = 0;
        for (index, step) in pipeline.steps.iter().enumerate() {
            let started = Instant::now();
            let run = runner.run(step, forwarded.as_ref().unwrap_or(data)).await;
            steps.push(PipelineStepResult {
                step: step.guardrail.clone(),
                result: result_of(&run),
            });
            let flow = next(step, run.outcome);
            if run.outcome == StepOutcome::Error && matches!(flow, Flow::Next | Flow::Allow) {
                failed_open += 1;
                tracing::warn!(
                    event = "pipeline_step_failed_open",
                    policy,
                    step = step.guardrail.as_str(),
                    "a pipeline step failed and its on_error action let the request through"
                );
                self.metrics.guardrail(
                    METRIC_DRIVER,
                    metric_mode(pipeline.mode),
                    GuardrailStatus::FailedOpen,
                    started.elapsed(),
                );
            }
            if let Some(rewrite) = run.rewrite
                && forwards_data(step, pipeline.mode)
            {
                forwarded = Some(rewrite);
            }
            let verdict = match flow {
                Flow::Next => continue,
                Flow::Allow => PipelineVerdict::Allow,
                Flow::Block => PipelineVerdict::Block {
                    refusal: run.refusal,
                },
                Flow::ModifyResponse(message) => PipelineVerdict::ModifyResponse {
                    message: message.or_else(|| refusal_message(run.refusal.as_ref())),
                    step: index,
                },
            };
            return PipelineRun {
                verdict,
                data: forwarded,
                steps,
                failed_open,
            };
        }
        PipelineRun {
            verdict: PipelineVerdict::Allow,
            data: forwarded,
            steps,
            failed_open,
        }
    }
}

/// The guardrail checks of one pipeline, by the name the steps use.
struct Steps<'a> {
    plugins: &'a BTreeMap<String, Arc<GuardrailPlugin>>,
}

impl<'a> Steps<'a> {
    /// The guardrail of `step`, or the outcome of a step that cannot run one: an unknown guardrail
    /// is an error, one that does not check in `mode` is skipped.
    fn plugin(&self, step: &Step, mode: Mode) -> Result<&'a Arc<GuardrailPlugin>, StepOutcome> {
        match self.plugins.get(&step.guardrail) {
            None => {
                tracing::warn!(
                    event = "pipeline_step_guardrail_missing",
                    step = step.guardrail.as_str(),
                    "a pipeline step names a guardrail that is not mounted"
                );
                Err(StepOutcome::Error)
            }
            Some(plugin) if !plugin.runs(mode) => Err(StepOutcome::Skip),
            Some(plugin) => Ok(plugin),
        }
    }
}

fn classify<D>(result: Result<PluginResult, Elapsed>, working: D) -> StepRun<D> {
    let Ok(Ok(outcome)) = result else {
        return StepRun::of(StepOutcome::Error);
    };
    let (step, rewritten) = match &outcome.action {
        PluginAction::Continue => (StepOutcome::Pass, false),
        PluginAction::Modify => (StepOutcome::Pass, true),
        PluginAction::Reject {
            detail: Some(RejectDetail::GuardrailUnavailable(_)),
            ..
        } => (StepOutcome::Error, false),
        PluginAction::Reject { .. } => (StepOutcome::Fail, false),
    };
    StepRun {
        outcome: step,
        rewrite: rewritten.then_some(working),
        refusal: matches!(step, StepOutcome::Error | StepOutcome::Fail).then_some(outcome),
    }
}

struct PreRunner<'a>(Steps<'a>);

impl StepRunner<CallContextView> for PreRunner<'_> {
    fn run<'b>(
        &'b self,
        step: &'b Step,
        data: &'b CallContextView,
    ) -> BoxFuture<'b, StepRun<CallContextView>> {
        Box::pin(async move {
            let plugin = match self.0.plugin(step, Mode::PreCall) {
                Ok(plugin) => plugin,
                Err(outcome) => return StepRun::of(outcome),
            };
            let mut working = data.clone();
            let limit = plugin.binding(PluginMode::Blocking).timeout;
            let result = tokio::time::timeout(limit, plugin.pre_call(&mut working)).await;
            classify(result, working)
        })
    }
}

struct PostRunner<'a> {
    steps: Steps<'a>,
    call: &'a CallContextView,
}

impl StepRunner<ResponseView> for PostRunner<'_> {
    fn run<'b>(
        &'b self,
        step: &'b Step,
        data: &'b ResponseView,
    ) -> BoxFuture<'b, StepRun<ResponseView>> {
        Box::pin(async move {
            let plugin = match self.steps.plugin(step, Mode::PostCall) {
                Ok(plugin) => plugin,
                Err(outcome) => return StepRun::of(outcome),
            };
            let mut working = data.clone();
            let limit = plugin.binding(PluginMode::Blocking).timeout;
            let result =
                tokio::time::timeout(limit, plugin.post_call(self.call, &mut working)).await;
            classify(result, working)
        })
    }
}

/// Runs the steps of a pipeline over a text with no protocol body: the complete text of a stream,
/// or the text of a dry run. The steps check in the mode of the pipeline.
struct TextRunner<'a>(Steps<'a>, Mode);

impl StepRunner<String> for TextRunner<'_> {
    fn run<'b>(&'b self, step: &'b Step, data: &'b String) -> BoxFuture<'b, StepRun<String>> {
        Box::pin(async move {
            let plugin = match self.0.plugin(step, self.1) {
                Ok(plugin) => plugin,
                Err(outcome) => return StepRun::of(outcome),
            };
            let mut working = data.clone();
            let limit = plugin.binding(PluginMode::Blocking).timeout;
            let result = tokio::time::timeout(limit, plugin.text_in(self.1, &mut working)).await;
            classify(result, working)
        })
    }
}

/// One policy's pipeline as a plugin of the chain: a `pre_call` pipeline runs in the `pre_call`
/// phase and a `post_call` one in the `post_call` phase. The guardrails its steps name are run by
/// it and by nothing else.
pub struct PipelinePlugin {
    id: String,
    policy: String,
    pipeline: Pipeline,
    steps: BTreeMap<String, Arc<GuardrailPlugin>>,
    executor: PipelineExecutor,
}

impl PipelinePlugin {
    pub fn new(
        policy: String,
        pipeline: Pipeline,
        steps: BTreeMap<String, Arc<GuardrailPlugin>>,
        executor: PipelineExecutor,
    ) -> PipelinePlugin {
        PipelinePlugin {
            id: format!("policy_pipeline:{policy}"),
            policy,
            pipeline,
            steps,
            executor,
        }
    }

    /// The binding the chain runs the pipeline under: a failure of the pipeline itself closes, the
    /// hook budget covers every step, and a `post_call` pipeline needs the whole response, so on a
    /// stream it runs only when the chain buffers one.
    pub fn binding(self: &Arc<Self>) -> PluginBinding {
        let timeout = self
            .pipeline
            .steps
            .iter()
            .filter_map(|step| self.steps.get(&step.guardrail))
            .map(|plugin| plugin.binding(PluginMode::Blocking).timeout)
            .fold(BACKSTOP, Duration::saturating_add);
        PluginBinding {
            plugin: Arc::clone(self) as Arc<dyn Plugin>,
            failure_mode: FailureMode::FailClosed,
            timeout,
            mode: PluginMode::Blocking,
            requires_full_response: self.pipeline.mode == PipelineMode::PostCall,
            full_buffer_limit: None,
            during: DuringScope::PerAttempt,
        }
    }

    /// Whether the pipeline checks the response, which a stream only has whole once it has ended.
    pub fn checks_response(&self) -> bool {
        self.pipeline.mode == PipelineMode::PostCall
    }

    pub fn policy(&self) -> &str {
        &self.policy
    }

    /// The guardrail of the first step that has one, which names the pipeline in a refusal no
    /// single guardrail gave.
    pub fn first_guardrail(&self) -> GuardrailId {
        (0..self.pipeline.steps.len())
            .find_map(|step| self.guardrail_of(step))
            .unwrap_or_else(|| GuardrailId::new(ulid::Ulid::nil()))
    }

    /// Runs the `post_call` pipeline over the complete text of a stream. The text to send, which a
    /// step that forwards its edit may have rewritten, or the refusal that ends the stream. A
    /// failure of the pipeline itself is a refusal too, never a pass.
    pub async fn check_text(&self, text: &str) -> Result<String, PluginOutcome> {
        let owned = text.to_owned();
        let run = self.run_text(&owned).await;
        Ok(self.conclude(run)?.unwrap_or(owned))
    }

    /// Runs the pipeline over `text` and reports how it ended, step by step, without refusing
    /// anything: the dry run of the policy preview.
    pub async fn dry_run(&self, text: &str) -> DryRun {
        let owned = text.to_owned();
        let run = self.run_text(&owned).await;
        let (terminal, message) = match run.verdict {
            PipelineVerdict::Allow => ("allow", None),
            PipelineVerdict::Block { refusal } => (
                "block",
                Some(refusal_message(refusal.as_ref()).unwrap_or_else(|| {
                    format!("Content blocked by guardrail pipeline '{}'", self.policy)
                })),
            ),
            PipelineVerdict::ModifyResponse { message, .. } => (
                "modify_response",
                Some(message.unwrap_or_else(|| REPLACED_MESSAGE.to_owned())),
            ),
        };
        DryRun {
            terminal,
            message,
            steps: run.steps,
        }
    }

    async fn run_text(&self, text: &String) -> PipelineRun<String> {
        let runner = TextRunner(
            Steps {
                plugins: &self.steps,
            },
            self.mode(),
        );
        self.executor
            .run(&self.policy, &self.pipeline, text, &runner)
            .await
    }

    fn guardrail_of(&self, step: usize) -> Option<GuardrailId> {
        let name = &self.pipeline.steps.get(step)?.guardrail;
        self.steps.get(name).map(|plugin| plugin.guardrail())
    }

    fn mode(&self) -> Mode {
        metric_mode(self.pipeline.mode)
    }

    /// The data to carry on with, or the refusal that ends the call.
    fn conclude<D>(&self, run: PipelineRun<D>) -> Result<Option<D>, PluginOutcome> {
        match run.verdict {
            PipelineVerdict::Allow => Ok(run.data),
            PipelineVerdict::Block {
                refusal: Some(refusal),
            } => Err(refusal),
            PipelineVerdict::Block { refusal: None } => Err(PluginOutcome::reject(
                PIPELINE_ERROR_STATUS,
                PIPELINE_ERROR_CODE.to_owned(),
                format!("Content blocked by guardrail pipeline '{}'", self.policy),
                Some(RejectDetail::PipelineBlocked(Box::new(PipelineBlocked {
                    pipeline: self.policy.clone(),
                    policy: self.policy.clone(),
                    step_results: run.steps,
                }))),
            )),
            PipelineVerdict::ModifyResponse { message, step } => {
                let reason = message.unwrap_or_else(|| REPLACED_MESSAGE.to_owned());
                let name = self
                    .pipeline
                    .steps
                    .get(step)
                    .map_or_else(String::new, |step| step.guardrail.clone());
                let blocked = GuardrailBlocked::new(
                    GuardrailRef {
                        id: self
                            .guardrail_of(step)
                            .unwrap_or_else(|| GuardrailId::new(ulid::Ulid::nil())),
                        name: name.clone(),
                        mode: self.mode(),
                    },
                    Blocked {
                        guardrail: name,
                        reason: reason.clone(),
                        categories: Vec::new(),
                        detection: None,
                        presentation: BlockPresentation::ContentFilter,
                    },
                );
                Err(PluginOutcome::reject(
                    PIPELINE_ERROR_STATUS,
                    BLOCKED_CODE.to_owned(),
                    reason,
                    Some(RejectDetail::GuardrailBlocked(Box::new(blocked))),
                ))
            }
        }
    }
}

impl Plugin for PipelinePlugin {
    fn id(&self) -> &str {
        &self.id
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            pre_call: self.pipeline.mode == PipelineMode::PreCall,
            during_call: false,
            post_call: self.pipeline.mode == PipelineMode::PostCall,
            on_stream_chunk: false,
        }
    }

    fn pre_call<'a>(&'a self, ctx: &'a mut CallContextView) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move {
            let runner = PreRunner(Steps {
                plugins: &self.steps,
            });
            let run = self
                .executor
                .run(&self.policy, &self.pipeline, &*ctx, &runner)
                .await;
            Ok(match self.conclude(run) {
                Err(refusal) => refusal,
                Ok(Some(rewritten)) => {
                    ctx.request = rewritten.request;
                    PluginOutcome::MODIFY
                }
                Ok(None) => PluginOutcome::CONTINUE,
            })
        })
    }

    fn post_call<'a>(
        &'a self,
        ctx: &'a CallContextView,
        out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move {
            let runner = PostRunner {
                steps: Steps {
                    plugins: &self.steps,
                },
                call: ctx,
            };
            let run = self
                .executor
                .run(&self.policy, &self.pipeline, &*out, &runner)
                .await;
            Ok(match self.conclude(run) {
                Err(refusal) => refusal,
                Ok(Some(rewritten)) => {
                    *out = rewritten;
                    PluginOutcome::MODIFY
                }
                Ok(None) => PluginOutcome::CONTINUE,
            })
        })
    }
}
