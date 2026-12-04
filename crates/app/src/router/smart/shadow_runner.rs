//! The replays of a shadow evaluation (design §8.24.7): each sampled request is repeated through
//! every arm of its leg, and a blind judge compares the real reply with the arm's. Every call is a
//! sub-call of the sampled request, run as its team, admitted like any call and also against the
//! hard budget of the leg, so a refused call is the budget speaking and is counted as withheld.
//! The runner holds at most `concurrency` replays per instance; the rest are shed.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::money::Money;
use litellm_domain::smart_routing::shadow::{
    Outcome, StagedTurn, Surface, conversation_text, judge_request, judge_user_prompt,
    parse_verdict, replay_request, reply_text, tool_definitions_text,
};
use litellm_ports::shadow_evals::{ActiveLeg, AttemptOutcome, NewAttempt, ShadowEvalRunRepo};
use litellm_protocol::chat;
use rust_decimal::Decimal;
use serde_json::Value;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use ulid::Ulid;

use super::shadow_jobs::{FunnelCounters, Stage};
use crate::admission::JobBudget;
use crate::auth::Principal;
use crate::identity::api_auth::ApiAuthentication;
use crate::plugins::runtime::Late;
use crate::subcall::{SubCallError, SubCallOpts, SubCallParent, SubCallRunner, SubCallShape};

/// The longest an attempt's error text is kept.
const MAX_ERROR_CHARS: usize = 500;

/// The one call a replay makes: a non-streamed chat completion under the leg's budget, with what
/// the ledger booked for it. `SubCallRunner` is the production implementation.
pub trait ReplayCalls: Send + Sync {
    fn complete<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: chat::Request,
        opts: SubCallOpts,
        budget: JobBudget,
    ) -> BoxFuture<'a, Result<(chat::Response, Option<Money>), SubCallError>>;
}

impl<A: ApiAuthentication + 'static> ReplayCalls for SubCallRunner<A> {
    fn complete<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: chat::Request,
        opts: SubCallOpts,
        budget: JobBudget,
    ) -> BoxFuture<'a, Result<(chat::Response, Option<Money>), SubCallError>> {
        Box::pin(self.priced_chat_completion(parent, request, opts, Some(budget)))
    }
}

/// Which reply the judge sees first.
pub trait SwapSource: Send + Sync {
    /// `true`: the arm's reply is shown as A.
    fn swapped(&self) -> bool;
}

/// A fair coin per judgement.
pub struct RandomSwap;

impl SwapSource for RandomSwap {
    fn swapped(&self) -> bool {
        Ulid::new().random() & 1 == 1
    }
}

/// One arm of a leg: the router (or the baseline's router) the attempt is recorded under, and the
/// model the replay is addressed to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arm {
    pub router: ModelGroupId,
    pub model: String,
}

/// A sampled request to replay through the arms of one leg.
pub struct ReplayWork {
    pub leg: ActiveLeg,
    pub request: RequestId,
    /// The sampled request's own billing principal: its team and the limits of its key.
    pub principal: Arc<Principal>,
    pub staged: StagedTurn,
    pub real_cost: Decimal,
    pub real_cache_hit: bool,
    pub arms: Vec<Arm>,
}

/// Replays sampled requests, at most `concurrency` at a time.
pub struct ShadowRunner<C, R> {
    ctx: Arc<RunCtx<C, R>>,
    permits: Arc<Semaphore>,
    tasks: TaskTracker,
}

struct RunCtx<C, R> {
    calls: Arc<C>,
    repo: Arc<R>,
    funnel: Arc<FunnelCounters>,
    swap: Arc<dyn SwapSource>,
    cancel: CancellationToken,
    call_timeout: Duration,
}

impl<C: ReplayCalls + 'static, R: ShadowEvalRunRepo + 'static> ShadowRunner<C, R> {
    pub fn new(
        (calls, repo, funnel): (Arc<C>, Arc<R>, Arc<FunnelCounters>),
        (swap, cancel, tasks): (Arc<dyn SwapSource>, CancellationToken, TaskTracker),
        (concurrency, call_timeout): (usize, Duration),
    ) -> ShadowRunner<C, R> {
        ShadowRunner {
            ctx: Arc::new(RunCtx {
                calls,
                repo,
                funnel,
                swap,
                cancel,
                call_timeout,
            }),
            permits: Arc::new(Semaphore::new(concurrency)),
            tasks,
        }
    }

    /// Starts the replay on a task of its own; with every permit taken the request is shed.
    pub fn submit(&self, work: ReplayWork) {
        let Ok(permit) = Arc::clone(&self.permits).try_acquire_owned() else {
            self.ctx.funnel.add(work.leg.id, Stage::Shed);
            return;
        };
        let ctx = Arc::clone(&self.ctx);
        self.tasks.spawn(async move {
            ctx.replay(&work).await;
            drop(permit);
        });
    }
}

/// What one arm came to.
enum ArmEnd {
    Attempt(Box<NewAttempt>),
    /// The budget or the platform refused a call: nothing is recorded, the funnel counts it.
    Withheld,
    /// Nothing to record (the arm already has its attempt, or the work was cancelled).
    Done,
}

fn failure_code(error: &SubCallError) -> String {
    match error {
        SubCallError::BudgetDenied(_) => "budget_denied".to_owned(),
        SubCallError::Timeout => "timeout".to_owned(),
        SubCallError::Upstream(_) => "upstream_error".to_owned(),
        SubCallError::Cancelled => "cancelled".to_owned(),
        SubCallError::Internal(reason) => (*reason).to_owned(),
    }
}

fn attempt(work: &ReplayWork, arm: &Arm, outcome: AttemptOutcome) -> NewAttempt {
    NewAttempt {
        leg: work.leg.id,
        request: work.request.ulid(),
        router: arm.router,
        outcome,
        tier: work.staged.tier.clone(),
        real_model: Some(work.staged.served_model.clone()),
        shadow_model: Some(arm.model.clone()),
        confidence: None,
        judge_cost: Decimal::ZERO,
        shadow_cost: Decimal::ZERO,
        real_cost: Some(work.real_cost),
        real_classifier_cost: work.staged.classifier_cost,
        shadow_classifier_cost: None,
        real_cache_hit: work.real_cache_hit,
        error: None,
    }
}

fn failed(work: &ReplayWork, arm: &Arm, error: impl Into<String>) -> NewAttempt {
    let mut failed = attempt(work, arm, AttemptOutcome::Error);
    failed.error = Some(error.into().chars().take(MAX_ERROR_CHARS).collect());
    failed
}

impl<C: ReplayCalls, R: ShadowEvalRunRepo> RunCtx<C, R> {
    async fn replay(&self, work: &ReplayWork) {
        for arm in &work.arms {
            match self.arm(work, arm).await {
                ArmEnd::Attempt(attempt) => {
                    if let Err(error) = self.repo.record_attempt(&attempt).await {
                        tracing::error!(event = "shadow_eval_attempt_not_recorded", %error);
                    }
                }
                ArmEnd::Withheld => self.funnel.add(work.leg.id, Stage::Withheld),
                ArmEnd::Done => {}
            }
        }
    }

    fn parent(&self, work: &ReplayWork, origin: UsageOrigin) -> SubCallParent {
        SubCallParent {
            principal: Arc::clone(&work.principal),
            request_id: Some(work.request),
            origin,
            cancel: self.cancel.child_token(),
            deadline: Instant::now() + self.call_timeout.saturating_mul(2),
        }
    }

    fn opts(&self) -> SubCallOpts {
        SubCallOpts {
            timeout: self.call_timeout,
            shape: SubCallShape::Independent,
        }
    }

    /// One call of the replay: the reply, its text and its cost, or how it ended.
    async fn call(
        &self,
        work: &ReplayWork,
        origin: UsageOrigin,
        request: Value,
    ) -> Result<(Value, String, Decimal), CallEnd> {
        let request: chat::Request = serde_json::from_value(request)
            .map_err(|_| CallEnd::Failed("unreplayable".to_owned()))?;
        let budget = JobBudget {
            leg: work.leg.id,
            hard_limit: Money::new(work.leg.max_budget),
        };
        let parent = self.parent(work, origin);
        let (response, cost) = match self
            .calls
            .complete(&parent, request, self.opts(), budget)
            .await
        {
            Ok(done) => done,
            Err(SubCallError::BudgetDenied(_)) => return Err(CallEnd::Withheld),
            Err(SubCallError::Cancelled) => return Err(CallEnd::Cancelled),
            Err(error) => return Err(CallEnd::Failed(failure_code(&error))),
        };
        let Some(cost) = cost else {
            return Err(CallEnd::Failed("cost_unreported".to_owned()));
        };
        let value = serde_json::to_value(response)
            .map_err(|_| CallEnd::Failed("unreadable_reply".to_owned()))?;
        let text = reply_text(Surface::Chat, &value);
        Ok((value, text, cost.amount()))
    }

    async fn arm(&self, work: &ReplayWork, arm: &Arm) -> ArmEnd {
        match self
            .repo
            .attempt_recorded(work.leg.id, work.request.ulid(), arm.router)
            .await
        {
            Ok(false) => {}
            Ok(true) => return ArmEnd::Done,
            Err(error) => {
                tracing::error!(event = "shadow_eval_attempt_unreadable", %error);
                return ArmEnd::Done;
            }
        }
        let request = replay_request(&work.staged.chat, &arm.model);
        let (reply, shadow_text, shadow_cost) =
            match self.call(work, UsageOrigin::ShadowEval, request).await {
                Ok(done) => done,
                Err(end) => return end.into_arm(work, arm),
            };
        if shadow_text.is_empty() {
            return ArmEnd::Attempt(Box::new(failed(
                work,
                arm,
                "shadow router returned an empty response",
            )));
        }
        let swapped = self.swap.swapped();
        let (a, b) = if swapped {
            (shadow_text.as_str(), work.staged.real_reply.as_str())
        } else {
            (work.staged.real_reply.as_str(), shadow_text.as_str())
        };
        let prompt = judge_user_prompt(
            &conversation_text(&work.staged.chat),
            a,
            b,
            &tool_definitions_text(&work.staged.chat),
        );
        let judged = self
            .call(
                work,
                UsageOrigin::Judge,
                judge_request(&work.leg.judge_model, &prompt),
            )
            .await;
        let mut attempt = attempt(work, arm, AttemptOutcome::Error);
        attempt.shadow_cost = shadow_cost;
        if let Some(model) = reply.get("model").and_then(Value::as_str) {
            attempt.shadow_model = Some(model.to_owned());
        }
        let (_, judge_text, judge_cost) = match judged {
            Ok(done) => done,
            Err(end) => {
                return match end {
                    CallEnd::Failed(code) => {
                        attempt.error = Some(code);
                        ArmEnd::Attempt(Box::new(attempt))
                    }
                    other => other.into_arm(work, arm),
                };
            }
        };
        attempt.judge_cost = judge_cost;
        match parse_verdict(&judge_text, swapped) {
            Ok(verdict) => {
                attempt.outcome = match verdict.outcome {
                    Outcome::Real => AttemptOutcome::Real,
                    Outcome::Shadow => AttemptOutcome::Shadow,
                    Outcome::Tie => AttemptOutcome::Tie,
                };
                attempt.confidence = Some(verdict.confidence);
            }
            Err(_) => attempt.error = Some("the judge's answer is not a verdict".to_owned()),
        }
        ArmEnd::Attempt(Box::new(attempt))
    }
}

/// How a call of a replay ended when it gave no reply.
enum CallEnd {
    Withheld,
    Cancelled,
    Failed(String),
}

impl CallEnd {
    fn into_arm(self, work: &ReplayWork, arm: &Arm) -> ArmEnd {
        match self {
            CallEnd::Withheld => ArmEnd::Withheld,
            CallEnd::Cancelled => ArmEnd::Done,
            CallEnd::Failed(code) => ArmEnd::Attempt(Box::new(failed(work, arm, code))),
        }
    }
}

/// The replay calls of a runner built before the pipeline exists: a call before it is bound is
/// refused, which a replay records as a failed arm.
impl ReplayCalls for Late<dyn ReplayCalls> {
    fn complete<'a>(
        &'a self,
        parent: &'a SubCallParent,
        request: chat::Request,
        opts: SubCallOpts,
        budget: JobBudget,
    ) -> BoxFuture<'a, Result<(chat::Response, Option<Money>), SubCallError>> {
        match self.get() {
            Some(inner) => inner.complete(parent, request, opts, budget),
            None => Box::pin(std::future::ready(Err(SubCallError::Internal("not_ready")))),
        }
    }
}
