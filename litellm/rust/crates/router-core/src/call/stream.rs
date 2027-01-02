//! Recovering a stream that failed after its attempt returned it. The host wraps every streamed
//! response; when the stream fails before the caller received content, the wrapper asks the core
//! what may still take over and hands the failure back here. Mirrors the decisions of the Python
//! router's stream wrappers: `_stream_can_fall_back`, `_refusal_fallback_available`,
//! `_anthropic_messages_stream_can_retry`, `_stream_retry_budget`, `_astream_retry_same_group`,
//! and the `async_function_with_fallbacks_common_utils` re-entry of the mid-stream fallback.

use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Map, Value};

use super::{
    Failed, FallbackChain, FallbackHop, Level, LevelFailures, Lists, Target, Tried,
    context_window_refusal, counting, ends_call, failed_in_order_levels, fallback_lookup,
    group_members, refused_by_provider, retry_deployment_count, retry_skips, union_of,
};
use crate::{
    Call, Router, RouterStateSnapshot,
    config::Op,
    error::{AttemptError, Error, FailureKind},
    fallback::FallbackTarget,
    health::should_retry_status,
    host::{Attempt, CallError, Raised, RouterEvent, RouterHost, RouterRequest, UncountedRetries},
    retry::RetryStep,
    select::{SelectInputs, skips_batch_only},
};

/// Where a streamed response came from: the level of the fallback chain its attempt served, as
/// the attempt held it. A take-over starts from that level whole, so the params a dict fallback
/// merged and the deployments a failover hop excluded ride with the stream.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(from = "Document")]
pub struct StreamOrigin {
    target: Target,
    /// `fallback_depth` of the attempt.
    depth: u32,
    level: u32,
    /// The deployment the attempt ran on.
    deployment_id: Option<String>,
    /// Same-group stream retries this request already spent (`attempted_retries_for_request`).
    attempted_retries: u32,
    /// The budget the first stream retry committed to (`committed_retry_budget_for_request`).
    committed_budget: Option<u32>,
    refused_ids: Vec<String>,
    /// The part of `attempted_retries` that took nothing from the budget, until one is committed.
    free_retries: u32,
    provider_refused_window: bool,
    /// The targets the fallback chain tried on the way to the stream, its own included.
    attempted_targets: Vec<FallbackTarget>,
    /// The request continues an answer the stream already sent part of.
    resumes_output: bool,
}

/// A [`StreamOrigin`] as the Python host hands it back. It carries the deployments
/// weighted failover leaves out, and not the ones the attempt's own pick left out.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Document {
    /// The name the attempt served: the requested group, or the fallback target.
    group: String,
    /// The `order` level an order fallback targeted.
    order: Option<i64>,
    /// The params the dict targets on the way to the attempt merged.
    params: Option<Map<String, Value>>,
    depth: u32,
    level: u32,
    deployment_id: Option<String>,
    attempted_retries: u32,
    committed_budget: Option<u32>,
    /// The group a pre-routing hook selected for `group`, which the fallback lookup keys on first.
    routed: Option<String>,
    refused_ids: Vec<String>,
    free_retries: u32,
    provider_refused_window: bool,
    failover_excluded: Vec<String>,
    attempted_targets: Vec<FallbackTarget>,
    resumes_output: bool,
}

impl From<Document> for StreamOrigin {
    fn from(document: Document) -> Self {
        Self {
            target: Target {
                group: document.group,
                order: document.order,
                params: document.params.map(Arc::new),
                routed: document.routed,
                failover_excluded: document.failover_excluded.into(),
                ..Target::default()
            },
            depth: document.depth,
            level: document.level,
            deployment_id: document.deployment_id,
            attempted_retries: document.attempted_retries,
            committed_budget: document.committed_budget,
            refused_ids: document.refused_ids,
            free_retries: document.free_retries,
            provider_refused_window: document.provider_refused_window,
            attempted_targets: document.attempted_targets,
            resumes_output: document.resumes_output,
        }
    }
}

/// What may still take over a stream that fails before content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamPolicy {
    /// `_anthropic_messages_stream_can_retry`.
    pub can_retry: bool,
    /// `_stream_can_fall_back`.
    pub can_fall_back: bool,
    /// `_refusal_fallback_available`.
    pub refusal_fallback: bool,
    /// Whether a fallback would answer in place of a content-filtered response
    /// (`_has_content_policy_fallback`).
    pub content_filter_fallback: bool,
    /// Whether a `context_window_fallbacks` chain still has a target for the stream's group.
    pub context_window_fallback: bool,
    /// Whether a fallback the walk runs for a context window error still has a target.
    pub context_window_takeover: bool,
    /// `_stream_retry_budget` for the failure kind asked about: the budget, and whether a retry
    /// policy governs the retry.
    pub retry_budget: Option<(u32, bool)>,
}

/// The take-over of a stream that failed before content, which the core found an attempt may
/// still run for. The failed stream is closed before it runs.
pub struct TakeOver<'a> {
    router: &'a Router,
    request: RouterRequest,
    origin: StreamOrigin,
    failure: AttemptError,
}

/// Stream retries that served nothing: the failure the fallbacks start from, and the budget the
/// group committed to, which the fallback that answers next reports as `x-litellm-max-retries`
/// (`record_retry_attempt`).
struct Spent {
    failed: Failed,
    committed_budget: Option<u32>,
    provider_refused_window: bool,
    failover_excluded: Arc<[String]>,
}

/// A take-over whose attempts served nothing. `raised` is the host's error of the attempt the
/// take-over ended on with the deployment that attempt ran on, `None` when it ends on the
/// stream's own failure.
#[derive(Debug, PartialEq)]
pub struct NoResponse<F> {
    pub raised: Option<Raised<F>>,
}

/// A same-group stream retry that served nothing, with the deployments the level's weighted
/// failover leaves out, which the host hands back in the origin its fallback starts from.
#[derive(Debug)]
pub struct StreamRetryError<F> {
    pub error: Box<CallError<F>>,
    pub failover_excluded: Arc<[String]>,
}

impl StreamOrigin {
    /// The origin of the response `attempt` of `target` returned.
    pub(super) fn of(target: Target, deployment_id: Option<String>, attempt: &Attempt) -> Self {
        Self {
            target: Target {
                failover_excluded: attempt.failover_excluded.clone(),
                ..target
            },
            depth: attempt.fallback_depth,
            level: attempt.fallback_level,
            deployment_id,
            attempted_retries: attempt.retry,
            committed_budget: None,
            refused_ids: attempt.refused_ids.clone(),
            free_retries: attempt.free_retries,
            provider_refused_window: attempt.provider_refused_window,
            attempted_targets: attempt.attempted_targets.clone(),
            resumes_output: false,
        }
    }

    /// The name the attempt served: the requested group, or the fallback target.
    pub fn group(&self) -> &str {
        &self.target.group
    }

    /// What the level has failed on so far: the deployment the stream ran on.
    fn failures(&self) -> LevelFailures {
        LevelFailures {
            first: self.deployment_id.clone(),
            ids: self.deployment_id.iter().cloned().collect(),
            unsupported: Vec::new(),
            model_refused: Vec::new(),
            free_retries: self.free_retries,
            resumes_output: self.resumes_output,
        }
    }

    fn at(&self) -> FallbackHop {
        FallbackHop {
            depth: self.depth,
            level: self.level,
            scope: 0,
        }
    }

    fn tried_targets(&self) -> Vec<Tried> {
        self.attempted_targets
            .iter()
            .cloned()
            .map(Tried::Target)
            .collect()
    }

    /// The stream's failure as its level's, on the deployment the stream ran on.
    fn to_failed(&self, failure: AttemptError) -> Failed {
        Failed {
            error: Box::new(failure.into()),
            deployment_id: self.deployment_id.clone(),
            routed: self.target.routed.clone(),
            served_as: None,
            raised_while_picking: false,
        }
    }

    /// `fallback_lookup_groups`: the served group, then the group the request was for.
    fn lookup<'a>(
        &'a self,
        snapshot: &'a RouterStateSnapshot,
        request: &'a RouterRequest,
    ) -> Vec<&'a str> {
        fallback_lookup(
            snapshot,
            self.target.routed.as_deref(),
            None,
            &self.target,
            request,
        )
    }

    /// `has_unattempted_fallback_target`. The first attempt carries no attempted targets, so any
    /// resolved chain counts; a fallback hop has already tried its own group and the original one.
    fn has_unattempted(&self, request: &RouterRequest, chain: Option<Vec<String>>) -> bool {
        let Some(chain) = chain else {
            return false;
        };
        if self.depth == 0 {
            return true;
        }
        chain
            .iter()
            .any(|target| *target != self.target.group && *target != request.model)
    }
}

/// The group names a chain targets (a dict target counts by its `model`).
fn names(chain: Option<Vec<FallbackTarget>>) -> Option<Vec<String>> {
    chain.map(|targets| {
        targets
            .iter()
            .filter_map(|target| target.model().map(str::to_owned))
            .collect()
    })
}

/// The `content_policy_fallbacks` chain for the lookup groups: the request's list where it
/// passed one, else the router's (`_has_content_policy_fallback`).
fn content_policy_targets(lists: &Lists<'_>, lookup: &[&str]) -> Option<Option<Vec<String>>> {
    lists
        .content_policy
        .map(|list| names(list.lookup_groups(lookup, &lists.keys)))
}

/// The router's `default_fallbacks`, which Python folds into its `fallbacks` as `{"*": [...]}`: a
/// request's own list replaces them.
fn folded_defaults<'a>(snapshot: &'a RouterStateSnapshot, request: &RouterRequest) -> &'a [String] {
    match request.fallbacks {
        Some(_) => &[],
        None => &snapshot.settings.dynamic.default_fallbacks,
    }
}

/// The regular fallback targets for the lookup groups, then the folded `default_fallbacks`.
fn regular_targets(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    lists: &Lists<'_>,
    lookup: &[&str],
) -> Option<Vec<String>> {
    let defaults = folded_defaults(snapshot, request);
    names(
        lists
            .fallbacks
            .and_then(|list| list.lookup_groups(lookup, &lists.keys)),
    )
    .or_else(|| (!defaults.is_empty()).then(|| defaults.to_vec()))
}

/// `_has_default_fallbacks`: the router's list, whatever the request passed.
fn has_default_fallbacks(snapshot: &RouterStateSnapshot) -> bool {
    let dynamic = &snapshot.settings.dynamic;
    dynamic.fallbacks.has_star() || !dynamic.default_fallbacks.is_empty()
}

impl Router {
    /// What may still take over a stream from `origin` that fails before content, and the retry
    /// budget for a failure of `kind`.
    pub fn stream_policy(
        &self,
        request: &RouterRequest,
        origin: &StreamOrigin,
        kind: Option<FailureKind>,
    ) -> StreamPolicy {
        let snapshot = self.core.snapshot.load_full();
        StreamPolicy {
            can_retry: stream_can_retry(&snapshot, request, origin),
            can_fall_back: stream_can_fall_back(&snapshot, request, origin),
            refusal_fallback: refusal_fallback_available(&snapshot, request, origin),
            content_filter_fallback: content_filter_fallback_available(&snapshot, request, origin),
            context_window_fallback: context_window_fallback_available(&snapshot, request, origin),
            context_window_takeover: context_window_takeover_available(&snapshot, request, origin),
            retry_budget: kind.map(|kind| stream_retry_budget(&snapshot, request, origin, kind)),
        }
    }

    /// Whether a retry or a fallback could still answer in place of a stream from `origin`, so
    /// its host holds the stream back until it sends content.
    pub fn may_take_over(&self, request: &RouterRequest, origin: &StreamOrigin) -> bool {
        let snapshot = self.core.snapshot.load_full();
        stream_can_retry(&snapshot, request, origin)
            || stream_can_fall_back(&snapshot, request, origin)
    }

    /// The fallback chain for a stream from `origin` that failed with `failure` before content:
    /// `async_function_with_fallbacks_common_utils` re-entered from the stream wrapper, so the
    /// group's own retry loop does not run again.
    pub async fn fallback_stream<H: RouterHost>(
        &self,
        host: &H,
        op: Op,
        request: RouterRequest,
        origin: StreamOrigin,
        failure: AttemptError,
    ) -> Result<super::RouterResponse<H::Response>, Box<CallError<H::Failure>>> {
        self.live()?;
        let call = Call::new(&self.core, host);
        let snapshot = self.core.snapshot.load_full();
        let failed = origin.to_failed(failure);
        call.fall_back_from(&snapshot, &op, &Arc::new(request), origin, failed, false)
            .await
            .map_err(|error| call.take_call_error(error))
    }

    /// `_astream_retry_same_group`: re-run the attempt in the stream's own group until a retry
    /// returns a response or the budget runs out. The failed result carries the newest failure.
    pub async fn retry_stream<H: RouterHost>(
        &self,
        host: &H,
        op: Op,
        request: RouterRequest,
        origin: StreamOrigin,
        failure: AttemptError,
    ) -> Result<super::RouterResponse<H::Response>, StreamRetryError<H::Failure>> {
        self.live().map_err(|error| StreamRetryError {
            error: error.into(),
            failover_excluded: origin.target.failover_excluded.clone(),
        })?;
        let call = Call::new(&self.core, host);
        let snapshot = self.core.snapshot.load_full();
        call.retry_in_group(&snapshot, &op, &Arc::new(request), &origin, failure)
            .await
            .map_err(|spent| StreamRetryError {
                error: call.take_call_error(*spent.failed.error),
                failover_excluded: spent.failover_excluded,
            })
    }

    /// The take-over of a stream from `origin` that failed with `failure` before content
    /// (`_anthropic_recover_stream_error`). `None` when no attempt may answer in the stream's
    /// place: no retry clears the failure, or neither a retry nor a fallback is left.
    pub fn take_over_stream(
        &self,
        request: &RouterRequest,
        origin: &StreamOrigin,
        failure: &AttemptError,
    ) -> Option<TakeOver<'_>> {
        if failure
            .status
            .is_some_and(|status| !should_retry_status(status))
        {
            return None;
        }
        let policy = self.stream_policy(request, origin, Some(failure.kind));
        let retries = policy
            .retry_budget
            .is_some_and(|(budget, _)| budget > origin.attempted_retries);
        (retries || policy.can_fall_back).then(|| TakeOver {
            router: self,
            request: request.clone(),
            origin: origin.clone(),
            failure: failure.clone(),
        })
    }
}

impl<H: RouterHost> Call<'_, H> {
    /// The fallbacks of the level a stream came from, after `failed`.
    async fn fall_back_from(
        &self,
        snapshot: &RouterStateSnapshot,
        op: &Op,
        request: &Arc<RouterRequest>,
        origin: StreamOrigin,
        failed: Failed,
        provider_refused_window: bool,
    ) -> Result<super::RouterResponse<H::Response>, Error> {
        // A prompt too long for a model stays too long for it, so the walk goes on from what the
        // chain tried. Any other failure may have cleared, so the walk starts over.
        let window_refused = refused_by_provider(&failed.error);
        let mut chain = FallbackChain {
            attempted: if window_refused {
                origin.tried_targets()
            } else {
                Vec::new()
            },
            provider_refused_window: provider_refused_window
                || origin.provider_refused_window
                || window_refused,
            may_have_cleared: (!window_refused)
                .then(|| {
                    origin
                        .target
                        .routed
                        .as_ref()
                        .unwrap_or(&origin.target.group)
                })
                .filter(|failed| **failed != request.model)
                .map(|failed| FallbackTarget::Name(failed.clone())),
            ..FallbackChain::default()
        };
        let requested = Tried::Target(FallbackTarget::Name(request.model.clone()));
        if request.model != origin.target.group && !chain.attempted.contains(&requested) {
            chain.attempted.push(requested);
        }
        let level = Level {
            snapshot,
            op,
            request,
            at: origin.at(),
            chain: &mut chain,
            failures: origin.failures(),
            target: origin.target,
        };
        self.fall_back(level, failed).await
    }

    /// The retries of the level a stream came from, which failed with `failure`. What they end
    /// on is what the level's fallbacks start from: the newest failed attempt, the stream's own
    /// when no retry ran, or the error of a retry the host ended the call from.
    async fn retry_in_group(
        &self,
        snapshot: &RouterStateSnapshot,
        op: &Op,
        request: &Arc<RouterRequest>,
        origin: &StreamOrigin,
        failure: AttemptError,
    ) -> Result<super::RouterResponse<H::Response>, Spent> {
        let mut chain = FallbackChain {
            attempted: origin.tried_targets(),
            provider_refused_window: origin.provider_refused_window
                || failure.is_a("ContextWindowExceededError"),
            ..FallbackChain::default()
        };
        let mut level = Level {
            snapshot,
            op,
            request,
            target: origin.target.clone(),
            at: origin.at(),
            chain: &mut chain,
            failures: origin.failures(),
        };
        let target = &level.target;
        let (healthy_deployments, all) = self
            .select_candidates(snapshot, op, request, &target.group, &counting())
            .await
            .map(|c| {
                let (healthy, all) = (
                    retry_deployment_count(&c, c.healthy.len()),
                    retry_deployment_count(&c, c.routable()),
                );
                (c.healthy.into_iter().take(healthy).collect::<Vec<_>>(), all)
            })
            .unwrap_or_default();
        let mut healthy = healthy_deployments.len();
        let mut inputs = SelectInputs {
            target_order: target.order,
            excluded_ids: target.excluded.clone(),
            requested: Some(target.group.clone()),
            fallback_hop: level.at.level > 0,
            failed_ids: origin.deployment_id.iter().cloned().collect(),
            refused_ids: origin.refused_ids.clone(),
            refuse_uncertain: level.refuses_uncertain(),
            ..SelectInputs::default()
        };
        let (mut budget, policy_applies) =
            stream_retry_budget(snapshot, request, origin, failure.kind);
        let refuses =
            |failure: &AttemptError| !policy_applies && failure.is_a("ContextWindowExceededError");
        let mut refusal = refuses(&failure).then(|| origin.to_failed(failure.clone()));
        let group = target.routed.as_deref().unwrap_or(target.group.as_str());
        let refused_by = failure
            .failed_deployment_id
            .as_deref()
            .or(origin.deployment_id.as_deref());
        let mut untried = match refused_by {
            Some(refused) if refusal.is_some() => {
                self.refuse(&level, group, refused, &mut inputs).await
            }
            _ => 0,
        };
        let mut benched_ids: Vec<String> = Vec::new();
        if let Some(id) = refused_by
            && self.pod_cooling(&failure).await
        {
            benched_ids.push(id.to_owned());
        }
        inputs.skipped_ids =
            retry_skips(&[], &benched_ids, &healthy_deployments, &inputs.failed_ids);
        let lookup = origin.lookup(snapshot, request);
        let mut newest = origin.to_failed(failure);
        let mut committed_budget = origin.committed_budget;
        for attempt in origin.attempted_retries.. {
            let Some(last) = newest.error.attempt() else {
                break;
            };
            if last.ends_retries() {
                break;
            }
            let step = level.retry_step(
                last,
                (budget, policy_applies),
                attempt,
                (healthy, untried),
                all,
                &lookup,
            );
            let RetryStep::Retry { backoff } = step else {
                break;
            };
            let delay = backoff.delay(|| self.rng.next_f64());
            self.host.sleep(delay).await;
            committed_budget = Some(budget);
            self.host.observe(&RouterEvent::Retry {
                model_group: target.group.clone(),
                retry: attempt + 1,
                delay,
            });
            let retried = self.attempt(&level, &inputs, (attempt + 1, budget)).await;
            let failed = match retried {
                Ok(mut response) => {
                    response.attempted_retries = attempt + 1;
                    response.max_retries = Some(budget);
                    response.origin.committed_budget = Some(budget);
                    return Ok(response);
                }
                Err(failed) => failed,
            };
            if ends_call(&failed.error) {
                return Err(Spent {
                    failover_excluded: failed_in_order_levels(
                        &level,
                        level.target.routed.as_deref(),
                    ),
                    failed,
                    committed_budget,
                    provider_refused_window: level.chain.provider_refused_window,
                });
            }
            // No deployment could be picked: the fallbacks start from the newest attempt.
            let Error::Attempt { failure, .. } = &*failed.error else {
                break;
            };
            level.chain.provider_refused_window |= refused_by_provider(&failed.error);
            inputs.refuse_uncertain |= level.chain.provider_refused_window;
            let failed_on = failure
                .failed_deployment_id
                .as_ref()
                .or(failed.deployment_id.as_ref());
            if let Some(id) = failed_on
                && !inputs.failed_ids.contains(id)
            {
                inputs.failed_ids.push(id.clone());
            }
            if let Some(id) = failed_on
                && !benched_ids.contains(id)
                && self.pod_cooling(failure).await
            {
                benched_ids.push(id.clone());
            }
            inputs.skipped_ids =
                retry_skips(&[], &benched_ids, &healthy_deployments, &inputs.failed_ids);
            level.failures.record(&failed);
            if failure.is_unsupported_openrouter_request() {
                let known = inputs.refused_ids.len();
                let refused = level.refused_for_the_request(&healthy_deployments);
                inputs.refused_ids = union_of(&inputs.refused_ids, &refused);
                if inputs.refused_ids.len() > known {
                    budget += 1;
                    level.failures.free_retries += 1;
                }
                healthy = healthy_deployments
                    .iter()
                    .filter(|d| !inputs.refused_ids.contains(&d.id))
                    .count();
                newest = failed;
                if healthy == 0 {
                    break;
                }
                continue;
            }
            let refused = refuses(failure);
            if refused {
                refusal = refusal.or_else(|| context_window_refusal(&failed));
                untried = match failed_on {
                    Some(id) => self.refuse(&level, group, id, &mut inputs).await,
                    None => 0,
                };
            }
            // `_stream_fallback_error_for_raised`: a status the pre-stream retry rule would not
            // retry ends the retries with that failure.
            let stop = !refused && failure.status.is_some_and(|s| !should_retry_status(s));
            newest = failed;
            if stop {
                break;
            }
        }
        Err(Spent {
            failover_excluded: failed_in_order_levels(&level, level.target.routed.as_deref()),
            failed: self.refused_or(level.at.level, refusal, newest),
            committed_budget,
            provider_refused_window: level.chain.provider_refused_window,
        })
    }
}

impl TakeOver<'_> {
    /// A retry in the stream's group while the failure's retry budget lasts, then the level's
    /// fallbacks, which start from what the retries ended on. The response that answers says
    /// where its own stream came from, so a take-over of that stream starts from its `origin`.
    pub async fn run<H: RouterHost>(
        self,
        host: &H,
        op: Op,
    ) -> Result<super::RouterResponse<H::Response>, NoResponse<H::Failure>> {
        let Self {
            router,
            request,
            origin,
            failure,
        } = self;
        router.live().map_err(|_| NoResponse { raised: None })?;
        let call = Call::new(&router.core, host);
        let snapshot = router.core.snapshot.load_full();
        let request = Arc::new(request);
        let Spent {
            failed,
            committed_budget,
            provider_refused_window,
            failover_excluded,
        } = match call
            .retry_in_group(&snapshot, &op, &request, &origin, failure)
            .await
        {
            Ok(response) => return Ok(response),
            Err(spent) => spent,
        };
        call.fall_back_from(
            &snapshot,
            &op,
            &request,
            StreamOrigin {
                target: Target {
                    failover_excluded,
                    ..origin.target
                },
                ..origin
            },
            failed,
            provider_refused_window,
        )
        .await
        .map(|response| super::RouterResponse {
            max_retries: response.max_retries.or(committed_budget),
            ..response
        })
        .map_err(|error| NoResponse {
            raised: call.take_call_error(error).raised,
        })
    }
}

/// The request's `num_retries`, then the routed deployment's, then the router's
/// (`_anthropic_messages_plain_retry_budget`).
fn plain_retry_budget(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
) -> u32 {
    if let Some(retries) = request.num_retries {
        return retries;
    }
    if request.uncounted_retries == Some(UncountedRetries::Negative) {
        return 0;
    }
    let deployment = origin
        .deployment_id
        .as_deref()
        .and_then(|id| snapshot.registry.deployment(id));
    deployment
        .and_then(|deployment| deployment.num_retries())
        .unwrap_or(snapshot.settings.num_retries)
}

/// The retry policy for the request's model group (`_anthropic_messages_resolved_retry_policy`),
/// unless the request opted out with `num_retries=0`. A policy that does not read as one governs
/// nothing here, with no fall through to the router's `retry_policy`.
fn retry_policy<'a>(
    snapshot: &'a RouterStateSnapshot,
    request: &'a RouterRequest,
    origin: &StreamOrigin,
) -> Option<&'a crate::config::RetryPolicy> {
    if request.num_retries == Some(0) || request.retry_policy_raises.contains(&origin.target.group)
    {
        return None;
    }
    let settings = &snapshot.settings;
    crate::retry::resolve_retry_policy(
        settings.retry_policy.as_ref(),
        &origin.target.group,
        Some(
            request
                .model_group_retry_policy
                .as_ref()
                .unwrap_or(&settings.model_group_retry_policy),
        ),
    )
}

fn stream_retry_budget(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
    kind: FailureKind,
) -> (u32, bool) {
    let failure = AttemptError::new(kind, None);
    let policy_retries =
        retry_policy(snapshot, request, origin).and_then(|p| p.retries_for(&failure));
    if origin.attempted_retries > 0
        && let Some(committed) = origin.committed_budget
    {
        return (committed, policy_retries.is_some());
    }
    match policy_retries {
        Some(retries) => (retries + origin.free_retries, true),
        None => (
            plain_retry_budget(snapshot, request, origin) + origin.free_retries,
            false,
        ),
    }
}

fn stream_can_retry(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
) -> bool {
    let attempted = origin.attempted_retries;
    if attempted > 0
        && let Some(committed) = origin.committed_budget
    {
        return committed > attempted;
    }
    let plain = plain_retry_budget(snapshot, request, origin);
    // `_retry_policy_ceiling`: every field the policy dumps.
    let ceiling = retry_policy(snapshot, request, origin).map_or(plain, |policy| {
        let granted = [
            policy.BadRequestErrorRetries,
            policy.AuthenticationErrorRetries,
            policy.TimeoutErrorRetries,
            policy.RateLimitErrorRetries,
            policy.ContentPolicyViolationErrorRetries,
            policy.InternalServerErrorRetries,
            policy.ServiceUnavailableErrorRetries,
            policy.NotFoundErrorRetries,
            policy.DefaultRetries,
        ];
        plain.max(granted.into_iter().flatten().max().unwrap_or(0))
    });
    ceiling + origin.free_retries > attempted
}

fn stream_can_fall_back(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
) -> bool {
    if request.disable_fallbacks {
        return false;
    }
    if snapshot.settings.enable_weighted_failover
        || has_higher_order_level(snapshot, request, origin)
    {
        return true;
    }
    let lists = Lists::of(snapshot, request);
    let lookup = origin.lookup(snapshot, request);
    if let Some(chain) = content_policy_targets(&lists, &lookup)
        && origin.has_unattempted(request, chain)
    {
        return true;
    }
    regular_fallback_available(snapshot, request, origin, &lists, &lookup)
}

/// `_stream_order_levels`: whether the fallback walk sees an order level above the stream's.
fn has_higher_order_level(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
) -> bool {
    let listing_team = request.listing_team_id.as_deref();
    let members: Vec<_> = group_members(snapshot, &origin.target.group, listing_team)
        .into_iter()
        .filter(|d| d.listed_for_team(listing_team))
        .collect();
    let skips_batch_only = skips_batch_only(request, &members);
    let mut orders: Vec<i64> = members
        .iter()
        .filter(|d| !skips_batch_only || !d.serves_only_batches())
        .filter_map(|d| d.order())
        .collect();
    orders.sort_unstable();
    orders.dedup();
    let current = origin.target.order.or(orders.first().copied());
    orders.len() > 1 && orders.iter().any(|order| Some(*order) > current)
}

fn regular_fallback_available(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
    lists: &Lists<'_>,
    lookup: &[&str],
) -> bool {
    if !lists.has_regular() && folded_defaults(snapshot, request).is_empty() {
        return false;
    }
    if lists
        .fallbacks
        .is_some_and(|list| list.is_client_side(&lists.keys))
    {
        return true;
    }
    origin.has_unattempted(request, regular_targets(snapshot, request, lists, lookup))
}

/// Whether the fallback walk would try a target of `chain` after a context window error: the
/// depth is under `max_fallbacks`, and a target is left that is neither the bare name of the
/// failed group nor one the chain already tried. A dict target that carries more than its `model`
/// is its own attempt, so it counts in the failed group too until it is tried.
fn chain_is_runnable(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
    chain: Vec<FallbackTarget>,
) -> bool {
    let max_fallbacks = request
        .max_fallbacks
        .unwrap_or(snapshot.settings.max_fallbacks);
    if origin.depth >= max_fallbacks {
        return false;
    }
    let failed = origin
        .target
        .routed
        .as_deref()
        .unwrap_or(&origin.target.group);
    let requested = (request.model != origin.target.group).then_some(request.model.as_str());
    chain
        .iter()
        .map(FallbackTarget::identity)
        .any(|target| match &target {
            FallbackTarget::Name(name) if name == failed || Some(name.as_str()) == requested => {
                false
            }
            _ => !origin.attempted_targets.contains(&target),
        })
}

/// The chain the group matched in `context_window_fallbacks` is the only one the walk runs for a
/// context window error, and without a match it runs the order levels and the regular fallbacks.
fn context_window_takeover_available(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
) -> bool {
    if request.disable_fallbacks {
        return false;
    }
    let lists = Lists::of(snapshot, request);
    let lookup = origin.lookup(snapshot, request);
    let matched = lists
        .context_window
        .and_then(|list| list.lookup_groups(&lookup, &lists.keys));
    let chain = match matched {
        Some(chain) => chain,
        None => {
            if has_higher_order_level(snapshot, request, origin) {
                return origin.depth
                    < request
                        .max_fallbacks
                        .unwrap_or(snapshot.settings.max_fallbacks);
            }
            match lists.fallbacks {
                Some(list) if list.is_client_side(&lists.keys) => list.as_chain(),
                Some(list) => list
                    .lookup_groups(&lookup, &lists.keys)
                    .unwrap_or_else(|| default_targets(snapshot, request)),
                None => default_targets(snapshot, request),
            }
        }
    };
    chain_is_runnable(snapshot, request, origin, chain)
}

fn default_targets(snapshot: &RouterStateSnapshot, request: &RouterRequest) -> Vec<FallbackTarget> {
    folded_defaults(snapshot, request)
        .iter()
        .cloned()
        .map(FallbackTarget::Name)
        .collect()
}

fn context_window_fallback_available(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
) -> bool {
    if request.disable_fallbacks {
        return false;
    }
    let lists = Lists::of(snapshot, request);
    let lookup = origin.lookup(snapshot, request);
    lists.context_window.is_some_and(|list| {
        origin.has_unattempted(request, names(list.lookup_groups(&lookup, &lists.keys)))
    })
}

fn content_filter_fallback_available(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
) -> bool {
    if request.disable_fallbacks {
        return false;
    }
    let lists = Lists::of(snapshot, request);
    let lookup = origin.lookup(snapshot, request);
    match lists.content_policy {
        Some(list) => list
            .lookup_groups(&lookup, &lists.keys)
            .is_some_and(|chain| chain_is_runnable(snapshot, request, origin, chain)),
        None => {
            has_default_fallbacks(snapshot)
                && origin.depth
                    < request
                        .max_fallbacks
                        .unwrap_or(snapshot.settings.max_fallbacks)
        }
    }
}

fn refusal_fallback_available(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    origin: &StreamOrigin,
) -> bool {
    if request.disable_fallbacks {
        return false;
    }
    let lists = Lists::of(snapshot, request);
    let lookup = origin.lookup(snapshot, request);
    if let Some(chain) = content_policy_targets(&lists, &lookup) {
        return origin.has_unattempted(request, chain);
    }
    if has_default_fallbacks(snapshot) {
        return true;
    }
    origin.has_unattempted(request, regular_targets(snapshot, request, &lists, &lookup))
}
