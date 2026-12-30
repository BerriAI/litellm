//! The call loop: select, run the attempt, then retry in the same group or fall back to another
//! until it succeeds or the policy is exhausted. Mirrors `Router.async_function_with_fallbacks`,
//! `async_function_with_fallbacks_common_utils`, `async_function_with_retries`,
//! `should_retry_this_error` and `_time_to_sleep_before_retry` in `litellm/router.py`, and
//! `run_async_fallback` in `router_utils/fallback_event_handlers.py`.

use std::{borrow::Cow, collections::BTreeSet, future::Future, pin::Pin, sync::Arc};

use serde_json::{Map, Value};

use tracing::warn;

use crate::{
    Call, FailureReport, RouterStateSnapshot,
    config::Op,
    error::{AttemptError, Error, FailureKind, RaisedBy},
    fallback::{FallbackKeys, FallbackTarget, Fallbacks, fallback_lookup_groups},
    health::{Cooled, GroupShape, should_retry_status, team_model_has_alternatives},
    health_routing::WhenAllUnhealthy,
    host::{
        Attempt, Blocked, PickError, RetryCause, RouterEvent, RouterHost, RouterRequest, Served,
        UncountedRetries,
    },
    host_index::id_text,
    lookup::Lookup,
    mock::MockFailure,
    model_info::provider_model_id,
    outcome::{OutcomeCallbacks, OutcomeWrite},
    pre_call_checks::Settled,
    precall::{PreCallFacts, named_model},
    prerouting::{PreRoute, PreRouted},
    registry::{Deployment, ResolveKind, ResolveScope},
    retry::{RetryContext, RetryState, RetryStep, resolve_retry_policy, retry_step},
    select::{Candidates, SelectInputs, skips_batch_only},
};

mod stream;

pub use self::stream::{NoResponse, StreamOrigin, StreamPolicy, TakeOver};

#[derive(Clone, Debug)]
pub struct RouterResponse<R> {
    pub output: Served<R>,
    pub deployment_id: String,
    /// The name the serving attempt ran under: the requested name as written, an alias included,
    /// or a fallback target.
    pub name: String,
    pub model_group: String,
    pub attempted_retries: u32,
    /// The retry budget of the loop a retry succeeded in (`x-litellm-max-retries`); `None`
    /// when the first attempt succeeded.
    pub max_retries: Option<u32>,
    pub attempted_fallbacks: u32,
    /// Where a stream this response carries came from, which the take-over of that stream
    /// starts from ([`Router::take_over_stream`]).
    pub origin: StreamOrigin,
}

/// A failed attempt with the deployment it ran on, when one was picked.
struct Failed {
    error: Box<Error>,
    deployment_id: Option<String>,
    /// The group a pre-routing hook rewrote the level's name to for the failed attempt (an auto
    /// router's tier), which its order fallbacks and fallback lookup key off
    /// (`get_pre_routing_selection`).
    routed: Option<String>,
    /// The group the host stamped that attempt as served for ([`Candidates::served_as`]).
    served_as: Option<String>,
    /// The pick raised it, so the host never ran this attempt on a deployment.
    raised_while_picking: bool,
}

impl Failed {
    fn reached_a_deployment(&self) -> bool {
        !self.raised_while_picking && matches!(*self.error, Error::Attempt { .. })
    }
}

impl From<Error> for Failed {
    fn from(error: Error) -> Self {
        Self {
            error: Box::new(error),
            deployment_id: None,
            routed: None,
            served_as: None,
            raised_while_picking: false,
        }
    }
}

/// Where a level of the fallback chain sits: `depth` is `run_async_fallback`'s counter, one more
/// for every target tried, `level` how many fallbacks deep the chain is, and `scope` the level's
/// own copy of the request metadata (every hop copies its parent's).
#[derive(Clone, Copy, Debug, Default)]
struct FallbackHop {
    depth: u32,
    level: u32,
    scope: u32,
}

/// What the whole chain shares: the attempts made (`attempted_targets`) and the scopes handed out.
#[derive(Debug, Default)]
struct FallbackChain {
    attempted: Vec<Tried>,
    scopes: u32,
    provider_refused_window: bool,
    reached_a_deployment: bool,
    /// A guardrail blocked a retry: the block is the caller's answer, whichever hop it came on.
    guardrail_blocked_a_retry: bool,
    /// A deployment of the chain failed with a status a retry is due for, or with none.
    a_retry_is_due: bool,
    /// The routing strategy refused every candidate of one of the chain's tiers, each at its rpm
    /// or tpm limit: that tier is out only for now.
    strategy_refused_a_tier: bool,
    /// The order tier the chain's latest hop serves, of whichever group walked it, unset when
    /// that hop is a fallback group.
    last_hop_tier: Option<(String, i64)>,
    /// The target a stream failed on for a reason that may have cleared: the walk does not fall
    /// back to it, and a stream the walk opens may.
    may_have_cleared: Option<FallbackTarget>,
}

impl FallbackChain {
    fn record(&mut self, failed: &Failed) {
        let reached = failed.reached_a_deployment();
        self.reached_a_deployment |= reached;
        self.a_retry_is_due |= reached
            && !matches!(&*failed.error, Error::Attempt { failure, .. }
                if failure.status.is_some_and(|status| !should_retry_status(status)));
        self.strategy_refused_a_tier |= matches!(
            &*failed.error,
            Error::NoHealthyDeployments {
                request_ids: None,
                ..
            }
        );
    }

    fn attempted_targets(&self) -> Vec<FallbackTarget> {
        self.attempted
            .iter()
            .filter_map(|tried| match tried {
                Tried::Target(target) => Some(target.clone()),
                Tried::Order(..) | Tried::Failover(..) => None,
            })
            .filter(|target| self.may_have_cleared.as_ref() != Some(target))
            .collect()
    }
}

/// What one level of the chain serves: a group, or the same group at a later `order`, with the
/// request params the chain's dict targets merged so far (`kwargs.update(target)`).
#[derive(Clone, Debug, Default, PartialEq)]
struct Target {
    group: String,
    order: Option<i64>,
    params: Option<Arc<Map<String, Value>>>,
    /// `_excluded_deployment_ids` a weighted failover hop put on the request: never picked.
    excluded: Arc<[String]>,
    /// `_failover_excluded_ids` in the level's metadata: the deployments weighted failover
    /// already excluded on the way here.
    failover_excluded: Arc<[String]>,
    /// The group a pre-routing hook selected for the level's failed attempt, if it rewrote it.
    routed: Option<String>,
    /// The group a session binding served the level's failed attempt as.
    served_as: Option<String>,
    /// What the hook picked for an earlier level of the request, which a re-pick or order walk
    /// over one deployment's itpm resolves without running the hook again.
    hook_pick: Option<HookPick>,
    /// The order tier a re-pick over one deployment's itpm picks from.
    re_pick_tier: Option<i64>,
    /// The name the level's attempts are logged under when it is not `group`.
    logged_as: Option<String>,
    last_resort: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct HookPick {
    group: String,
    served_as: Option<String>,
}

/// One level of the fallback chain as every step of it sees it: the call it belongs to, the
/// target it serves, where it sits and what the chain has tried so far.
struct Level<'a> {
    snapshot: &'a RouterStateSnapshot,
    op: &'a Op,
    request: &'a Arc<RouterRequest>,
    target: Target,
    at: FallbackHop,
    chain: &'a mut FallbackChain,
    failures: LevelFailures,
}

/// The deployments one level's attempts failed on.
#[derive(Debug, Default)]
struct LevelFailures {
    /// The one its first attempt failed on, or the one whose stream failed.
    first: Option<String>,
    ids: Vec<String>,
    /// The level's stream failed after sending part of its answer, which only a deployment
    /// can finish.
    resumes_output: bool,
}

impl LevelFailures {
    fn record(&mut self, failed: &Failed) {
        if let Some(id) = &failed.deployment_id
            && !self.ids.contains(id)
        {
            self.ids.push(id.clone());
        }
    }
}

/// The order tiers a level already served when its first pick landed past the lowest one, as it
/// does while that one is cooling down.
struct PassedTiers {
    started: i64,
    /// The tiers with a deployment that is not cooling down and that the level did not fail on.
    untried: Vec<i64>,
    /// What a hop back to one of `untried` never picks.
    excluded: Arc<[String]>,
}

/// A step of a level's fallback chain: a configured target, or an order level of the group.
#[derive(Clone, Debug)]
enum Next {
    /// A configured target, with the order level a dict target of the router's own lists pins
    /// through `_target_order`. A list the request passed never pins one.
    Fallback(FallbackTarget, Option<i64>),
    Order(String, i64),
    /// An order level the level's first pick already passed, without the deployments that failed.
    OrderPeers(String, i64, Arc<[String]>),
    /// A weighted failover hop: the same group without the deployments already excluded, kept
    /// to the order tier of the deployment a request over its itpm failed on.
    Failover(String, Arc<[String]>, Option<i64>),
}

/// An attempt the chain already made (`fallback_attempt_key`).
#[derive(Clone, Debug, PartialEq)]
enum Tried {
    Target(FallbackTarget),
    Order(String, i64),
    Failover(String, Vec<String>),
}

/// The fallback lists a call reads: the request's own where it passed them, else the router's.
struct Lists<'a> {
    fallbacks: Option<&'a Fallbacks>,
    context_window: Option<&'a Fallbacks>,
    content_policy: Option<&'a Fallbacks>,
    keys: Cow<'a, FallbackKeys>,
}

impl<'a> Lists<'a> {
    fn of(snapshot: &'a RouterStateSnapshot, request: &'a RouterRequest) -> Self {
        let dynamic = &snapshot.settings.dynamic;
        let pick = |own: &'a Option<Option<Fallbacks>>, router: Option<&'a Fallbacks>| match own {
            Some(own) => own.as_ref(),
            None => router,
        };
        let mut keys = Cow::Borrowed(&dynamic.fallback_keys);
        if !request.provider_prefixed.is_empty() {
            keys.to_mut()
                .provider_prefixed
                .extend(request.provider_prefixed.clone());
        }
        Self {
            fallbacks: pick(&request.fallbacks, Some(&dynamic.fallbacks)),
            context_window: pick(
                &request.context_window_fallbacks,
                dynamic.context_window_fallbacks.as_ref(),
            ),
            content_policy: pick(
                &request.content_policy_fallbacks,
                dynamic.content_policy_fallbacks.as_ref(),
            ),
            keys,
        }
    }

    fn has_regular(&self) -> bool {
        self.fallbacks.is_some_and(|list| !list.is_empty())
    }
}

/// `has_unattempted_fallback_target` over the chain `list` resolves for the level's lookup
/// groups: before the first hop nothing counts as tried, and a dict target with its own params
/// is never skipped.
fn unattempted_chain(
    list: &Fallbacks,
    lists: &Lists<'_>,
    level: &Level<'_>,
    served: (Option<&str>, Option<&str>),
) -> bool {
    let Level {
        snapshot,
        request,
        target,
        at,
        chain,
        ..
    } = level;
    let attempted = &chain.attempted;
    let (routed, served_as) = served;
    let lookup = fallback_lookup(snapshot, routed, served_as, target, request);
    list.lookup_groups(&lookup, &lists.keys)
        .is_some_and(|targets| {
            at.level == 0
                || targets.iter().any(|next| match next.identity() {
                    FallbackTarget::Params(_) => true,
                    identity => !attempted.contains(&Tried::Target(identity)),
                })
        })
}

fn refused_by_provider(error: &Error) -> bool {
    error
        .attempt()
        .is_some_and(|failure| failure.is_a("ContextWindowExceededError"))
}

fn context_window_fallback_resolves(level: &Level<'_>) -> bool {
    let Level {
        snapshot,
        request,
        target,
        at,
        chain,
        ..
    } = level;
    let max_fallbacks = request
        .max_fallbacks
        .unwrap_or(snapshot.settings.max_fallbacks);
    if request.disable_fallbacks || at.depth >= max_fallbacks {
        return false;
    }
    let lists = Lists::of(snapshot, request);
    let failed = target.routed.as_deref().unwrap_or(&target.group);
    let lookup = fallback_lookup(snapshot, target.routed.as_deref(), None, target, request);
    lists
        .context_window
        .and_then(|list| list.lookup_groups(&lookup, &lists.keys))
        .is_some_and(|targets| {
            targets
                .iter()
                .map(FallbackTarget::identity)
                .any(|identity| match identity {
                    FallbackTarget::Name(ref name) if name == failed => false,
                    FallbackTarget::Params(_) => true,
                    identity => !chain.attempted.contains(&Tried::Target(identity)),
                })
        })
}

/// The deployments `_core_get_model_list(model_name=group, team_id=team_id)` lists: the name's own
/// (a team's public name among them), an alias's target's, a routing group's members, and only
/// when none of those serve it, the wildcard routes (`_get_wildcard_deployments`), the proxy-wide
/// pattern's and then the team's.
fn group_members(
    snapshot: &RouterStateSnapshot,
    group: &str,
    team_id: Option<&str>,
) -> Vec<Arc<crate::registry::Deployment>> {
    let registry = &snapshot.registry;
    let all = |name: &str, team_id: Option<&str>| {
        crate::resolve::all_deployments(registry, name, team_id).unwrap_or_default()
    };
    let members = |routing_group: &litellm_router_types::RoutingGroupSpec| {
        crate::routing_groups::members(routing_group, |member| all(member, None))
    };
    let mut rows = all(group, team_id);
    if let Some(alias_target) = registry.alias_of(group) {
        rows.extend(match registry.routing_group_named(alias_target) {
            Some(routing_group) => members(routing_group),
            None => all(alias_target, None),
        });
    }
    if let Some(routing_group) = registry.routing_group_named(group) {
        rows.extend(members(routing_group));
    }
    if rows.is_empty() {
        if let Some((_, routed)) = registry.wildcard_for(group) {
            rows.extend(routed);
        }
        if let Some(team) = team_id {
            rows.extend(Lookup::new(registry).team_wildcard(group, team));
        }
    }
    rows
}

fn listed_members(
    snapshot: &RouterStateSnapshot,
    request: &RouterRequest,
    group: &str,
) -> Vec<Arc<crate::registry::Deployment>> {
    let team = request.listing_team_id.as_deref();
    let mut members = group_members(snapshot, group, team);
    members.retain(|d| d.listed_for_team(team));
    members
}

/// The deployments weighted failover leaves out. In a group with several order levels that takes
/// in every deployment the level failed on. A group without them only leaves out the last one.
fn failed_in_order_levels(level: &Level<'_>, routed: Option<&str>) -> Arc<[String]> {
    let target = &level.target;
    let known = &target.failover_excluded;
    if level.failures.ids.is_empty() {
        return known.clone();
    }
    let group = routed.unwrap_or(target.group.as_str());
    let orders: BTreeSet<i64> = listed_members(level.snapshot, level.request, group)
        .iter()
        .filter_map(|d| d.order())
        .collect();
    if orders.len() < 2 {
        return known.clone();
    }
    let new = level.failures.ids.iter().filter(|id| !known.contains(id));
    known.iter().chain(new).cloned().collect()
}

/// What `_maybe_run_weighted_failover` catches and defers to the regular fallbacks:
/// `openai.APIError` (every litellm provider error, a failure the host reported no classes for
/// among them), `RouterRateLimitError` and `RouterRateLimitErrorBasic`. Anything else propagates.
fn defers_to_regular_fallbacks(error: &Error) -> bool {
    retried_failure(error).is_some_and(|failure| {
        failure.classes.is_empty()
            || [
                "APIError",
                "BadRequestError",
                "ServiceUnavailableError",
                "RouterRateLimitError",
                "RouterRateLimitErrorBasic",
            ]
            .iter()
            .any(|class| failure.is_a(class))
    })
}

/// `is_bad_request_without_fallback` with `fallback_on_unsupported_params` off: an unsupported
/// params error, or a provider's plain 400, 413 or 422 bad request.
fn is_bad_request_without_fallback(failure: &AttemptError) -> bool {
    if !failure.is_a("BadRequestError") {
        return false;
    }
    if failure.is_a("UnsupportedParamsError") {
        return true;
    }
    if failure.is_retried_refusal()
        || [
            "ContextWindowExceededError",
            "ContentPolicyViolationError",
            "UnresolvablePreviousResponseError",
        ]
        .iter()
        .any(|class| failure.is_a(class))
    {
        return false;
    }
    matches!(failure.status, Some(400 | 413 | 422)) && failure.names_provider
}

type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// `KeyError`'s classes, most specific first.
/// The failure a retry loop decides by: an attempt's, or the exception a failed pick raised
/// (Python's loop retries a pick's error like any other: no deployment available, a stale
/// routing group's `KeyError`, ...).
fn retry_skips(
    declined: &[String],
    benched: &[String],
    healthy: &[Arc<Deployment>],
    failed: &[String],
) -> Vec<String> {
    let untried = healthy.iter().any(|d| !failed.contains(&d.id));
    declined
        .iter()
        .chain(
            benched
                .iter()
                .filter(|id| untried && !declined.contains(id)),
        )
        .cloned()
        .collect()
}

fn retried_failure(error: &Error) -> Option<Cow<'_, AttemptError>> {
    match error {
        Error::Attempt { failure, .. } => Some(Cow::Borrowed(failure)),
        _ => error.pick_failure().map(Cow::Owned),
    }
}

fn served_model(deployment: &Deployment) -> String {
    provider_model_id(&named_model(deployment), deployment.provider()).to_owned()
}

fn serving_the_refused_model<'a>(
    snapshot: &RouterStateSnapshot,
    refused: &'a str,
    candidates: &'a Candidates,
) -> impl Iterator<Item = String> + 'a {
    let model = candidates
        .healthy
        .iter()
        .find(|d| d.id == refused)
        .map(|d| served_model(d))
        .or_else(|| {
            snapshot
                .registry
                .deployment(refused)
                .map(|deployment| served_model(&deployment))
        });
    let refused_window = candidates.pre_call.max_input_tokens(refused);
    let has_a_larger_window = move |d: &Deployment| {
        matches!(
            (candidates.pre_call.max_input_tokens(&d.id), refused_window),
            (Some(window), Some(limit)) if window > limit
        )
    };
    candidates
        .healthy
        .iter()
        .filter(move |d| {
            d.id == refused || (model.as_ref() == Some(&served_model(d)) && !has_a_larger_window(d))
        })
        .map(|d| d.id.clone())
}

fn context_window_refusal(failed: &Failed) -> Option<Failed> {
    match &*failed.error {
        Error::Attempt { failure, raised_by } if failure.is_a("ContextWindowExceededError") => {
            Some(Failed {
                error: Box::new(Error::Attempt {
                    failure: failure.clone(),
                    raised_by: raised_by.clone(),
                }),
                deployment_id: failed.deployment_id.clone(),
                routed: failed.routed.clone(),
                served_as: failed.served_as.clone(),
                raised_while_picking: failed.raised_while_picking,
            })
        }
        _ => None,
    }
}

fn raised_by_the_same_attempt(refusal: &Failed, failed: &Failed) -> bool {
    let slot = |error: &Error| match error {
        Error::Attempt {
            raised_by: RaisedBy::Host(raised_at),
            ..
        } => Some(*raised_at),
        _ => None,
    };
    slot(&refusal.error) == slot(&failed.error) && refusal.deployment_id == failed.deployment_id
}

fn blocked_by_guardrail(error: &Error) -> bool {
    retried_failure(error).is_some_and(|failure| failure.kind == FailureKind::GuardrailIntervention)
}

/// `fallback_lookup_groups`: the group a pre-routing hook selected, the group being served, then
/// the group the request was for.
fn fallback_lookup<'a>(
    snapshot: &'a RouterStateSnapshot,
    routed: Option<&'a str>,
    served_as: Option<&'a str>,
    target: &'a Target,
    request: &'a RouterRequest,
) -> Vec<&'a str> {
    fallback_lookup_groups(
        routed
            .into_iter()
            .chain(served_as)
            .chain([target.group.as_str(), request.model.as_str()]),
        (!request.specific_deployment).then_some(&snapshot.registry),
    )
}

/// The host refused an attempt, the dynamic queue did, or no deployment can answer the request,
/// somewhere in the walk: the request ends with that error, whichever level or fallback hop raised
/// it.
fn ends_call(error: &Error) -> bool {
    matches!(error, Error::Refused(_))
        || retried_failure(error).is_some_and(|failure| {
            failure.queue_rejected() || failure.invalid_on_every_deployment()
        })
}

fn may_have_created(error: &Error) -> bool {
    retried_failure(error).is_some_and(|failure| failure.create_may_exist)
}

impl<H: RouterHost> Call<'_, H> {
    pub(crate) async fn call(
        &self,
        op: Op,
        request: Arc<RouterRequest>,
    ) -> Result<RouterResponse<H::Response>, Error> {
        let snapshot = self.snapshot.load_full();
        let mut chain = FallbackChain::default();
        let target = Target {
            group: request.model.clone(),
            order: None,
            params: None,
            excluded: Arc::from([]),
            failover_excluded: Arc::from([]),
            routed: None,
            served_as: None,
            hook_pick: None,
            re_pick_tier: None,
            logged_as: None,
            last_resort: false,
        };
        let level = Level {
            snapshot: &snapshot,
            op: &op,
            request: &request,
            target,
            at: FallbackHop::default(),
            chain: &mut chain,
            failures: LevelFailures::default(),
        };
        // A fallbacks mock stands in for the requested group's retry loop: no pick, no attempt.
        let Some(mock) = request.mock_failure.filter(|mock| mock.before_retries()) else {
            return self.with_fallbacks(level).await;
        };
        let failed = Failed::from(self.mock_failed(mock, &level, None));
        self.fall_back(level, failed).await
    }

    /// One level of `async_function_with_fallbacks`: the target's retry loop, then its
    /// fallbacks if every attempt failed.
    fn with_fallbacks<'a>(
        &'a self,
        mut level: Level<'a>,
    ) -> BoxFuture<'a, Result<RouterResponse<H::Response>, Error>> {
        Box::pin(async move {
            let failed = match self.with_retries(&mut level).await {
                Ok(response) => return Ok(response),
                Err(failed) => failed,
            };
            self.fall_back(level, failed).await
        })
    }

    /// The level after its own failure: the no-fallback checks, weighted failover, then the
    /// fallback targets. A level that fails raises its own error, whatever its fallbacks raised,
    /// except an order chain's failure, which raises what the chain's last hop raised
    /// ([`RouterEvent::OrderChainFailed`]) unless the level's error is a context window or content
    /// policy one, or the last tier had none to try and the error is a deployment's own answer
    /// while no deployment of that tier is cooling down, or a refusal with its own status that the
    /// host raised while picking when no tier reached a deployment.
    /// A stream that fails before content re-enters here (`fallback_stream`), so the group's
    /// retry loop does not run again.
    async fn fall_back(
        &self,
        mut level: Level<'_>,
        failed: Failed,
    ) -> Result<RouterResponse<H::Response>, Error> {
        let failed_on_a_deployment = failed.reached_a_deployment();
        level.chain.record(&failed);
        level.failures.record(&failed);
        let Failed {
            error,
            deployment_id: failed_id,
            routed,
            served_as,
            raised_while_picking,
        } = failed;
        let error = *error;
        let last_resort = matches!(
            error,
            Error::ContextWindowExceeded {
                held_for_fallback: true,
                ..
            }
        )
        .then(|| Target {
            last_resort: true,
            ..level.target.clone()
        });
        let (snapshot, request, at) = (level.snapshot, level.request, level.at);
        self.level_failed(&level, &error, false);
        let over_this_deployment = error
            .attempt()
            .is_some_and(|failure| failure.is_a("RequestOverDeploymentItpmError"));
        let fallbacks_off = self.raises_without_fallback(snapshot, request, &error);
        if fallbacks_off && !over_this_deployment {
            return Err(error);
        }
        // `async_function_with_fallbacks_common_utils` lists the group's deployments
        // (`_core_get_model_list`) for its order fallbacks: a written index position past the
        // model list raises there, before any fallback.
        if let Err(raised) = crate::resolve::all_deployments(
            &snapshot.registry,
            &level.target.group,
            request.listing_team_id.as_deref(),
        ) {
            self.level_failed(&level, &raised, true);
            return Err(raised);
        }
        let passed = self.passed_tiers(&level, routed.as_deref()).await;
        let (targets, order_path) = self.fallback_targets(
            &level,
            routed.as_deref(),
            served_as.as_deref(),
            &error,
            passed.as_ref(),
        );
        if !order_path && !fallbacks_off {
            self.host.observe(&RouterEvent::FallingBack {
                level: at.level,
                model: level.target.group.clone(),
            });
        }
        level.target.routed = routed;
        level.target.served_as = served_as.clone();
        // `_maybe_run_weighted_failover`: its own `run_async_fallback`, before the regular one.
        level.target.failover_excluded =
            failed_in_order_levels(&level, level.target.routed.as_deref());
        let stays_in_its_order_tier = order_path
            && over_this_deployment
            && self
                .another_in_its_order_tier(&level, failed_id.as_deref())
                .await;
        let failover = if order_path && !stays_in_its_order_tier {
            None
        } else {
            match self
                .weighted_failover(&level, &error, failed_id.as_deref())
                .await
            {
                Ok(failover) => failover,
                Err(raised) => {
                    // `_get_routing_context` raised inside the level's fallback handling: the
                    // level raises that error, before any regular fallback.
                    self.level_failed(&level, &raised, true);
                    return Err(raised);
                }
            }
        };
        let mut re_picked_group = None;
        if let Some(failover) = failover {
            let excluded = match &failover {
                Next::Failover(_, excluded, _) => excluded.clone(),
                _ => Arc::from([]),
            };
            level.target.failover_excluded = excluded;
            match self
                .run_fallbacks(
                    &mut level,
                    vec![failover],
                    over_this_deployment,
                    over_this_deployment,
                )
                .await
            {
                Ok(response) => return Ok(response),
                Err(Some(raised))
                    if ends_call(&raised) || level.chain.guardrail_blocked_a_retry =>
                {
                    return Err(raised);
                }
                // A request over one deployment's itpm re-picked what was left of its group.
                Err(raised)
                    if over_this_deployment
                        && (fallbacks_off || order_path)
                        && !raised.as_ref().is_some_and(may_have_created) =>
                {
                    re_picked_group = Some(raised);
                }
                Err(raised)
                    if !raised.as_ref().is_some_and(may_have_created)
                        && defers_to_regular_fallbacks(raised.as_ref().unwrap_or(&error)) => {}
                // Outside the `try` around the regular fallbacks: the level raises it as it is.
                Err(raised) => {
                    self.host.observe(&RouterEvent::OrderChainFailed {
                        level: at.level,
                        last_hop: raised.is_some(),
                    });
                    return Err(raised.unwrap_or(error));
                }
            }
        }
        let max_fallbacks = request
            .max_fallbacks
            .unwrap_or(snapshot.settings.max_fallbacks);
        let counted_fallbacks_off = fallbacks_off || at.depth >= max_fallbacks;
        if order_path && over_this_deployment && counted_fallbacks_off {
            let tiers: Vec<Next> = targets
                .iter()
                .flatten()
                .filter(|next| matches!(next, Next::Order(..) | Next::OrderPeers(..)))
                .cloned()
                .collect();
            if !tiers.is_empty() {
                match self.run_fallbacks(&mut level, tiers, true, true).await {
                    Ok(response) => return Ok(response),
                    Err(Some(raised)) => re_picked_group = Some(Some(raised)),
                    // The re-pick already tried every tier left.
                    Err(None) => {}
                }
            }
        }
        if counted_fallbacks_off && let Some(raised) = re_picked_group {
            self.host.observe(&RouterEvent::OrderChainFailed {
                level: at.level,
                last_hop: raised.is_some(),
            });
            return Err(raised.unwrap_or(error));
        }
        if fallbacks_off {
            return Err(error);
        }
        let Some(targets) = targets else {
            self.host.observe(&RouterEvent::FallbacksFailed {
                level: at.level,
                chain: false,
                last_hop: false,
            });
            return Err(error);
        };
        let last_hop_error = match self
            .run_fallbacks(&mut level, targets, false, over_this_deployment)
            .await
        {
            Ok(response) => return Ok(response),
            Err(Some(raised)) if ends_call(&raised) || level.chain.guardrail_blocked_a_retry => {
                return Err(raised);
            }
            // The re-pick walked every tier left, so the level raises what it raised.
            Err(None) if re_picked_group.as_ref().is_some_and(Option::is_some) => {
                self.host.observe(&RouterEvent::OrderChainFailed {
                    level: at.level,
                    last_hop: true,
                });
                return Err(re_picked_group.flatten().unwrap_or(error));
            }
            Err(raised) => raised,
        };
        if !order_path {
            let error = match last_resort.filter(|_| !level.chain.provider_refused_window) {
                Some(last_resort) => {
                    level.target = last_resort;
                    match self.with_retries(&mut level).await {
                        Ok(response) => return Ok(response),
                        Err(failed) => *failed.error,
                    }
                }
                None => error,
            };
            self.host.observe(&RouterEvent::FallbacksFailed {
                level: at.level,
                chain: true,
                last_hop: last_hop_error.is_some(),
            });
            return Err(last_hop_error.filter(may_have_created).unwrap_or(error));
        }
        // The order path's `raise`, outside the `try` that re-raises the original error: a context
        // window or content policy error stays the one the caller sees, and so does a refusal with
        // its own status that the host raised while picking (a routing filter's, with its headers)
        // when no tier of the chain reached a deployment and the last one had none to try. A
        // deployment's own answer stays too when no deployment of the chain failed with a status a
        // retry is due for and the chain ends
        // on a tier of this order walk that had none to try and none of its deployments is out
        // only for now, since no wait makes that tier serve the request. A tier of the chain whose
        // candidates the routing strategy all refused (each at its rpm or tpm limit) is out only
        // for now, so the chain's last error stays.
        let refused_before_any_attempt = raised_while_picking
            && !level.chain.reached_a_deployment
            && matches!(&error, Error::Attempt { failure, .. } if failure.status.is_some());
        let last_tier_was_empty =
            matches!(last_hop_error, Some(Error::NoHealthyDeployments { .. }));
        let order_group = level
            .target
            .routed
            .as_deref()
            .unwrap_or(&level.target.group);
        let keeps_original = (last_tier_was_empty
            && (refused_before_any_attempt
                || (failed_on_a_deployment
                    && !level.chain.a_retry_is_due
                    && !level.chain.strategy_refused_a_tier
                    && match &level.chain.last_hop_tier {
                        Some(tier) if tier.0 == order_group => {
                            !self.is_out_for_now(&level, tier).await
                        }
                        _ => false,
                    })))
            || retried_failure(&error).is_some_and(|failure| {
                failure.is_a("ContextWindowExceededError")
                    || failure.is_a("ContentPolicyViolationError")
            });
        let raised = last_hop_error.filter(|_| !keeps_original);
        self.host.observe(&RouterEvent::OrderChainFailed {
            level: at.level,
            last_hop: raised.is_some(),
        });
        Err(raised.unwrap_or(error))
    }

    /// Whether a deployment of the order tier is only out for now, cooling down or marked
    /// unhealthy by the background health checks, so a later try of the same request can find
    /// it. It reads the pool a pick's cooldown and health-check filters read.
    async fn is_out_for_now(&self, level: &Level<'_>, (group, order): &(String, i64)) -> bool {
        let Ok(candidates) = self
            .select_candidates(level.snapshot, level.op, level.request, group, &counting())
            .await
        else {
            return false;
        };
        let unpaused: Vec<_> = candidates
            .all
            .iter()
            .filter(|d| !d.model_info.blocked)
            .cloned()
            .collect();
        let ids: Vec<String> = unpaused
            .iter()
            .filter(|d| d.order() == Some(*order))
            .map(|d| d.id.clone())
            .collect();
        if self
            .health()
            .cooling(&ids, !candidates.skips_batch_only)
            .await
            .is_ok_and(|cooling| !cooling.is_empty())
        {
            return true;
        }
        let when_all_unhealthy = if level.request.health_check_probe {
            WhenAllUnhealthy::Nothing
        } else {
            WhenAllUnhealthy::KeepAll
        };
        let checked = self
            .health()
            .health_check_filter(&level.snapshot.settings, unpaused, when_all_unhealthy)
            .await;
        checked.iter().filter(|d| ids.contains(&d.id)).count() < ids.len()
    }

    /// `run_async_fallback` over one chain: the depth is checked once on entry, then every
    /// target tried counts one more, except in a chain that re-picks the group of a request over
    /// one deployment's itpm (`uncounted`), which neither checks nor adds to the depth. A walk of
    /// such a request's order tiers (`keeps_hook_pick`) resolves the group its pre-routing hook
    /// picked without asking the hook again. When the chain served nothing, the error its last hop
    /// raised (`error_from_fallbacks`), or `None` when no hop ran.
    fn run_fallbacks<'a>(
        &'a self,
        level: &'a mut Level<'_>,
        targets: Vec<Next>,
        uncounted: bool,
        keeps_hook_pick: bool,
    ) -> BoxFuture<'a, Result<RouterResponse<H::Response>, Option<Error>>> {
        Box::pin(async move {
            let (snapshot, op, request, at) = (level.snapshot, level.op, level.request, level.at);
            let (target, chain) = (&level.target, &mut *level.chain);
            let max_fallbacks = request
                .max_fallbacks
                .unwrap_or(snapshot.settings.max_fallbacks);
            if at.depth >= max_fallbacks && !uncounted {
                return Err(None);
            }
            let failed = Tried::Target(FallbackTarget::Name(
                target
                    .routed
                    .clone()
                    .unwrap_or_else(|| target.group.clone()),
            ));
            if !chain.attempted.contains(&failed) {
                chain.attempted.push(failed);
            }
            // Before the loop, or the refusal would be one target's failure: no target of the
            // chain is tried, and the walk raises a `ValueError` the host holds.
            let dicts: Vec<Map<String, Value>> = targets
                .iter()
                .filter_map(|next| match next {
                    Next::Fallback(FallbackTarget::Params(dict), _) => Some(dict.clone()),
                    _ => None,
                })
                .collect();
            if !dicts.is_empty() && self.host.refuses_fallbacks(at.level, &dicts).await {
                let refused = AttemptError::host_raised(&["ValueError"]);
                return Err(Some(refused.into()));
            }
            let mut params = target.params.clone();
            let mut hop = at.depth;
            let mut last_hop_error = None;
            // `kwargs["model"]` as a dict target's non-string `model` left it: later targets
            // without a `model` keep it.
            let mut unroutable: Option<Value> = None;
            for next in targets {
                let (tried, group, order) = match &next {
                    Next::Order(group, order) | Next::OrderPeers(group, order, _) => {
                        // An order level of the group a pre-routing hook selected passes the
                        // fallback gates as any group the level did not serve does.
                        if *group != target.group {
                            match self.host.allow_fallback(group).await {
                                Ok(true) => {}
                                Ok(false) => continue,
                                Err(raised) => return Err(Some(raised.into())),
                            }
                        }
                        (
                            Tried::Order(group.clone(), *order),
                            group.clone(),
                            Some(*order),
                        )
                    }
                    Next::Failover(group, excluded, _) => {
                        let mut key = excluded.to_vec();
                        key.sort();
                        (Tried::Failover(group.clone(), key), group.clone(), None)
                    }
                    // The group that just failed: the pre-routing selection when there was one, so
                    // a subagent bound to another tier can fall back to the model it asked for.
                    Next::Fallback(FallbackTarget::Name(name), _)
                        if *name == target.routed.as_deref().unwrap_or(&target.group) =>
                    {
                        continue;
                    }
                    // A provider-scoped request never leaves its group; a dict target with no
                    // `model` names no group, so it is skipped too.
                    Next::Fallback(fallback, _)
                        if request.same_group_fallbacks_only
                            && fallback.model() != Some(target.group.as_str()) =>
                    {
                        continue;
                    }
                    Next::Fallback(fallback, order) => {
                        if let Some(model) = fallback.model()
                            && model != target.group
                        {
                            // A check that raises ends the loop outside its `try`, as the
                            // chain's own failure.
                            match self.host.allow_fallback(model).await {
                                Ok(true) => {}
                                Ok(false) => continue,
                                Err(raised) => return Err(Some(raised.into())),
                            }
                        }
                        let group = fallback.model().unwrap_or(&target.group).to_owned();
                        (Tried::Target(fallback.identity()), group, *order)
                    }
                };
                if chain.attempted.contains(&tried) {
                    continue;
                }
                chain.attempted.push(tried);
                if let Next::Fallback(fallback, _) = &next
                    && let Some(merged) = fallback.params()
                {
                    let mut combined = params.as_deref().cloned().unwrap_or_default();
                    combined.extend(merged.iter().map(|(k, v)| (k.clone(), v.clone())));
                    params = Some(Arc::new(combined));
                }
                match &next {
                    Next::Fallback(fallback, _) if fallback.model().is_none() => {
                        if let Some(model) = fallback.unroutable_model() {
                            unroutable = Some(model.clone());
                        }
                    }
                    _ => unroutable = None,
                }
                let group = unroutable.as_ref().map_or(group, id_text);
                if !uncounted {
                    hop += 1;
                }
                self.host.observe(&RouterEvent::RetryLogged {
                    scope: at.scope,
                    level: at.level,
                    model: target.group.clone(),
                    attempted_retries: None,
                    cause: RetryCause::Level,
                });
                chain.scopes += 1;
                let first_pick_name = target
                    .logged_as
                    .clone()
                    .or_else(|| target.served_as.clone())
                    .unwrap_or_else(|| target.group.clone());
                let served_as = match &next {
                    Next::Failover(..) if uncounted => first_pick_name.clone(),
                    _ => group.clone(),
                };
                self.host.observe(&RouterEvent::Fallback {
                    from: target.group.clone(),
                    to: served_as.clone(),
                    order,
                    depth: hop,
                    level: at.level + 1,
                    scope: chain.scopes,
                    parent: at.scope,
                    max_fallbacks,
                    unroutable: unroutable.clone(),
                });
                chain.last_hop_tier = match &next {
                    Next::Order(group, order) | Next::OrderPeers(group, order, _) => {
                        Some((group.clone(), *order))
                    }
                    _ => None,
                };
                let excluded = match &next {
                    Next::Failover(_, excluded, _) | Next::OrderPeers(_, _, excluded) => {
                        excluded.clone()
                    }
                    Next::Fallback(..) | Next::Order(..) => target.excluded.clone(),
                };
                let optional = matches!(next, Next::OrderPeers(..));
                let re_pick_tier = match &next {
                    Next::Failover(_, _, tier) => *tier,
                    _ => None,
                };
                let walks_a_tier = matches!(next, Next::Order(..) | Next::OrderPeers(..));
                let hook_pick = (target.routed.is_some() || target.served_as.is_some())
                    .then(|| HookPick {
                        group: target
                            .routed
                            .clone()
                            .unwrap_or_else(|| target.group.clone()),
                        served_as: target.served_as.clone(),
                    })
                    .filter(|_| uncounted || (keeps_hook_pick && walks_a_tier));
                let next = Target {
                    group: group.clone(),
                    order,
                    params: params.clone(),
                    excluded,
                    failover_excluded: target.failover_excluded.clone(),
                    routed: None,
                    served_as: None,
                    logged_as: hook_pick
                        .as_ref()
                        .map(|_| first_pick_name)
                        .filter(|name| *name != group),
                    hook_pick,
                    re_pick_tier,
                    last_resort: false,
                };
                let parent = at;
                let at = FallbackHop {
                    depth: hop,
                    level: at.level + 1,
                    scope: chain.scopes,
                };
                // A non-string `model` is a hop that fails before any attempt, on an error its
                // own level's fallback lookup raises too, so it walks no chain of its own.
                let result = match &unroutable {
                    Some(_) => Err(Error::UnknownModel {
                        model: group.clone(),
                    }),
                    None => {
                        self.with_fallbacks(Level {
                            snapshot,
                            op,
                            request,
                            target: next,
                            at,
                            chain,
                            failures: LevelFailures::default(),
                        })
                        .await
                    }
                };
                self.host.observe(&RouterEvent::FallbackDone {
                    from: target.group.clone(),
                    to: served_as,
                    level: parent.level,
                    scope: at.scope,
                    parent: parent.scope,
                    succeeded: result.is_ok(),
                });
                match result {
                    Ok(mut response) => {
                        if !uncounted {
                            response.attempted_fallbacks = hop;
                        }
                        return Ok(response);
                    }
                    Err(raised)
                        if ends_call(&raised)
                            || may_have_created(&raised)
                            || chain.guardrail_blocked_a_retry =>
                    {
                        return Err(Some(raised));
                    }
                    Err(Error::NoHealthyDeployments { .. }) if optional => {}
                    Err(raised) => last_hop_error = Some(raised),
                }
            }
            Err(last_hop_error)
        })
    }

    /// Another deployment of the failed one's order tier that is not cooling down and the level
    /// has not failed on yet, which a request over the failed deployment's itpm may still fit.
    async fn another_in_its_order_tier(&self, level: &Level<'_>, failed_id: Option<&str>) -> bool {
        let group = level
            .target
            .routed
            .as_deref()
            .unwrap_or(&level.target.group);
        let members = listed_members(level.snapshot, level.request, group);
        let Some(failed) = failed_id.and_then(|id| members.iter().find(|d| d.id == id)) else {
            return false;
        };
        let excluded = &level.target.failover_excluded;
        let skip_batch_only = skips_batch_only(level.request, &members);
        let peers: Vec<String> = members
            .iter()
            .filter(|d| d.order() == failed.order() && d.id != failed.id)
            .filter(|d| !excluded.contains(&d.id))
            .filter(|d| !skip_batch_only || !d.serves_only_batches())
            .map(|d| d.id.clone())
            .collect();
        if peers.is_empty() {
            return false;
        }
        let cooling = self
            .health()
            .cooling(&peers, !skip_batch_only)
            .await
            .unwrap_or_default();
        peers
            .iter()
            .any(|id| !cooling.iter().any(|(cooled, _)| cooled == id))
    }

    /// `_maybe_run_weighted_failover`'s hop for a failed deployment, when it applies: the
    /// simple-shuffle group re-picked without every deployment already excluded, while one
    /// that is not cooling down remains. A request alone over the picked deployment's itpm limit
    /// (`RequestOverDeploymentItpmError`) takes that hop in any group, whatever its strategy and
    /// `enable_weighted_failover`, since another deployment of the group may fit it.
    async fn weighted_failover(
        &self,
        level: &Level<'_>,
        error: &Error,
        failed_id: Option<&str>,
    ) -> Result<Option<Next>, Error> {
        let Level {
            snapshot,
            request,
            target,
            ..
        } = level;
        let over_this_deployment = retried_failure(error)
            .is_some_and(|failure| failure.is_a("RequestOverDeploymentItpmError"));
        if !snapshot.settings.enable_weighted_failover && !over_this_deployment {
            return Ok(None);
        }
        if retried_failure(error).is_some_and(|failure| {
            failure.is_a("ContextWindowExceededError")
                || failure.is_a("ContentPolicyViolationError")
        }) {
            return Ok(None);
        }
        // `_get_routing_context` runs first, whatever failed: a stale routing-group member map
        // raises its `KeyError` here.
        if snapshot.settings.enable_weighted_failover {
            snapshot.missing_routing_group(request, &target.group)?;
        }
        if request.skip_weighted_failover || error.attempt().is_none() {
            return Ok(None);
        }
        let kind = snapshot
            .registry
            .resolve(&target.group, ResolveScope::default())
            .map_or(ResolveKind::Group, |resolution| resolution.kind);
        let (strategy, _) = crate::strategy::routing_context(
            &snapshot.registry,
            &snapshot.settings.routing_strategy,
            request.routing_strategy.as_ref(),
            &kind,
            &target.group,
        );
        if strategy != litellm_router_types::RoutingStrategy::SimpleShuffle && !over_this_deployment
        {
            return Ok(None);
        }
        let Some(failed_id) = failed_id else {
            return Ok(None);
        };
        let mut excluded: Vec<String> = target.failover_excluded.to_vec();
        if !excluded.iter().any(|id| id == failed_id) {
            excluded.push(failed_id.to_owned());
        }
        let group = if over_this_deployment {
            target.routed.as_deref().unwrap_or(&target.group)
        } else {
            &target.group
        };
        let members = listed_members(snapshot, request, group);
        let skip_batch_only = skips_batch_only(request, &members);
        let ids: Vec<String> = members
            .iter()
            .filter(|d| !skip_batch_only || !d.serves_only_batches())
            .map(|d| d.id.clone())
            .collect();
        let cooling = self
            .health()
            .cooling(&ids, !skip_batch_only)
            .await
            .unwrap_or_default();
        let remaining = ids
            .iter()
            .any(|id| !excluded.contains(id) && !cooling.iter().any(|(cooled, _)| cooled == id));
        let tier = members
            .iter()
            .find(|d| d.id == failed_id)
            .and_then(|d| d.order())
            .filter(|_| over_this_deployment);
        Ok(remaining.then(|| Next::Failover(target.group.clone(), excluded.into(), tier)))
    }

    /// The order tiers the level's first pick passed on its way to the one it served, that one
    /// included, or `None` when it served the tier the order walk starts after.
    async fn passed_tiers(&self, level: &Level<'_>, routed: Option<&str>) -> Option<PassedTiers> {
        let Level {
            snapshot,
            op,
            request,
            target,
            ..
        } = level;
        let started_on = level.failures.first.as_deref()?;
        if target.order.is_some() && routed.is_none() {
            return None;
        }
        let group = routed.unwrap_or(target.group.as_str());
        let members = listed_members(snapshot, request, group);
        let started = members.iter().find(|d| d.id == started_on)?.order()?;
        if members
            .iter()
            .filter_map(|d| d.order())
            .all(|order| order >= started)
        {
            return None;
        }
        let excluded: Arc<[String]> = target
            .excluded
            .iter()
            .chain(target.failover_excluded.iter())
            .chain(&level.failures.ids)
            .cloned()
            .collect();
        let untried = self
            .select_candidates(snapshot, op, request, group, &counting())
            .await
            .map(|candidates| candidates.healthy)
            .unwrap_or_default()
            .iter()
            .filter(|d| !excluded.contains(&d.id))
            .filter_map(|d| d.order())
            .collect::<Vec<_>>();
        // A stream cut after part of its answer has nothing else to finish it, so the walk
        // takes every tier again, the stream's own deployment included.
        if level.failures.resumes_output && untried.is_empty() {
            return None;
        }
        Some(PassedTiers {
            started,
            untried,
            excluded,
        })
    }

    /// `async_function_with_fallbacks_common_utils` raises before looking for any fallback:
    /// fallbacks are off, the error is a guardrail's or the request is invalid as sent (an unknown
    /// follow-up, a Responses message without a role), a bad request without
    /// `fallback_on_unsupported_params`, or no fallback serves the error at all.
    fn raises_without_fallback(
        &self,
        snapshot: &RouterStateSnapshot,
        request: &RouterRequest,
        error: &Error,
    ) -> bool {
        if request.disable_fallbacks {
            return true;
        }
        // Python decides by the exception alone, so a pick's error falls back like an attempt's:
        // an `UnsupportedParamsError` raises, and the refusals name no provider. Only an error no
        // pick raises (no Python exception stands behind it) has no fallback.
        retried_failure(error).is_none_or(|failure| {
            failure.kind == FailureKind::GuardrailIntervention
                || failure.create_may_exist
                || failure.queue_rejected()
                || failure.invalid_as_sent()
                || (!snapshot.settings.fallback_on_unsupported_params
                    && is_bad_request_without_fallback(&failure))
        })
    }

    /// The fallback targets for a failure, or `None` when it must be raised as is
    /// (`async_function_with_fallbacks_common_utils`).
    fn fallback_targets(
        &self,
        level: &Level<'_>,
        routed: Option<&str>,
        served_as: Option<&str>,
        error: &Error,
        passed: Option<&PassedTiers>,
    ) -> (Option<Vec<Next>>, bool) {
        let Level {
            snapshot,
            request,
            target,
            ..
        } = level;
        // A pick's error decides by its exception's classes as an attempt's does: a pre-call
        // context window refusal takes the context window fallbacks, any other the generic ones.
        let failure = retried_failure(error);
        let is_a = |name: &str| failure.as_ref().is_some_and(|f| f.is_a(name));
        let lists = Lists::of(snapshot, request);
        let lookup = fallback_lookup(snapshot, routed, served_as, target, request);
        // `order_model_group`: the pre-routing selection's order levels, else the level's own.
        let order_group = routed.unwrap_or(target.group.as_str());
        let chain = |list: &Fallbacks| {
            if list.is_client_side(&lists.keys) {
                Some(list.as_chain())
            } else {
                list.lookup_groups(&lookup, &lists.keys)
            }
        };
        let fallbacks_of = |targets: Vec<FallbackTarget>, router_owned: bool| {
            targets
                .into_iter()
                .map(|target| {
                    let order = target.target_order().filter(|_| router_owned);
                    Next::Fallback(target, order)
                })
                .collect::<Vec<_>>()
        };
        let regular_router_owned = request.fallbacks.is_none();
        // Only an error-specific chain the group matched takes precedence; an unmatched one falls
        // through to the order tiers and the regular fallbacks.
        let (error_specific_list, error_specific_router_owned) =
            if is_a("ContextWindowExceededError") {
                (
                    lists.context_window,
                    request.context_window_fallbacks.is_none(),
                )
            } else if is_a("ContentPolicyViolationError") {
                (
                    lists.content_policy,
                    request.content_policy_fallbacks.is_none(),
                )
            } else {
                (None, false)
            };
        let error_specific_targets =
            error_specific_list.and_then(|list| list.lookup_groups(&lookup, &lists.keys));
        if error_specific_targets.is_none() {
            // A routing group's members, with a priority group's priorities as their order.
            let members = listed_members(snapshot, request, order_group);
            let batch_levels_only =
                request.batch_create && members.iter().any(|d| d.is_batch_capable());
            let skips_batch_only = skips_batch_only(request, &members);
            let mut orders: Vec<i64> = members
                .iter()
                .filter(|d| !batch_levels_only || !d.cannot_run_batches())
                .filter(|d| !skips_batch_only || !d.serves_only_batches())
                .filter_map(|d| d.order())
                .collect();
            orders.sort_unstable();
            orders.dedup();
            if orders.len() > 1 {
                let current = target
                    .order
                    .filter(|_| routed.is_none())
                    .unwrap_or(orders[0]);
                let mut targets: Vec<Next> = orders
                    .into_iter()
                    .filter(|order| *order > current)
                    .filter_map(|order| {
                        let group = order_group.to_owned();
                        match passed.filter(|passed| order <= passed.started) {
                            None => Some(Next::Order(group, order)),
                            Some(passed) => passed
                                .untried
                                .contains(&order)
                                .then(|| Next::OrderPeers(group, order, passed.excluded.clone())),
                        }
                    })
                    .collect();
                if let Some(list) = lists.fallbacks {
                    targets.extend(fallbacks_of(
                        chain(list).unwrap_or_default(),
                        regular_router_owned,
                    ));
                }
                if !targets.is_empty() {
                    return (Some(targets), true);
                }
            }
        }
        if let Some(targets) = error_specific_targets {
            return (
                Some(fallbacks_of(targets, error_specific_router_owned)),
                false,
            );
        }
        if let Some(list) = lists.fallbacks
            && list.is_client_side(&lists.keys)
        {
            return (
                Some(fallbacks_of(list.as_chain(), regular_router_owned)),
                false,
            );
        }
        (
            lists
                .fallbacks
                .and_then(|list| list.lookup_groups(&lookup, &lists.keys))
                .map(|targets| fallbacks_of(targets, regular_router_owned)),
            false,
        )
    }

    /// A level's first attempt, or the rate-limit mock in its place
    /// (`_handle_mock_testing_rate_limit_error`), which the retry loop handles like a failed
    /// attempt.
    async fn first_attempt(
        &self,
        level: &Level<'_>,
        inputs: &SelectInputs,
        max_retries: u32,
    ) -> Result<RouterResponse<H::Response>, Failed> {
        if level.request.mock_failure != Some(MockFailure::RateLimit) {
            return self.attempt(level, inputs, (0, max_retries)).await;
        }
        // A lone deployment's `num_retries` rides on the mock error, as on a real one.
        let lone = level
            .snapshot
            .registry
            .group(&level.target.group)
            .and_then(|group| {
                let skips_batch_only = skips_batch_only(level.request, &group);
                let mut usable = group
                    .into_iter()
                    .filter(|d| !skips_batch_only || !d.serves_only_batches());
                usable.next().filter(|_| usable.next().is_none())
            })
            .and_then(|deployment| deployment.raw_params.get("num_retries")?.as_u64())
            .and_then(|retries| u32::try_from(retries).ok());
        Err(self.mock_failed(MockFailure::RateLimit, level, lone).into())
    }

    /// `async_function_with_retries` for one level: the first attempt, then a retry while
    /// [`retry_step`] grants one. The loop sleeps, attempts and reports. The step decides.
    async fn with_retries(
        &self,
        level: &mut Level<'_>,
    ) -> Result<RouterResponse<H::Response>, Failed> {
        let (snapshot, op, request, at) = (level.snapshot, level.op, level.request, level.at);
        let target = &level.target;
        let mut inputs = SelectInputs {
            target_order: target.order.or(target.re_pick_tier),
            excluded_ids: target.excluded.clone(),
            requested: Some(target.group.clone()),
            fallback_hop: at.level > 0,
            refuse_uncertain: level.refuses_uncertain(),
            ..SelectInputs::default()
        };
        let counting = counting();
        let first_budget = request.num_retries.unwrap_or(snapshot.settings.num_retries);
        self.host.observe(&RouterEvent::RetriesOpened {
            scope: at.scope,
            max_retries: first_budget,
            model_group_size: snapshot.registry.model_list_len(&target.group),
        });
        let first = self.first_attempt(level, &inputs, first_budget).await;
        let mut failed = match first {
            Ok(response) => return Ok(response),
            Err(failed) => failed,
        };
        level.chain.record(&failed);
        level.failures.record(&failed);
        level.failures.first = failed.deployment_id.clone();
        level.chain.provider_refused_window |= refused_by_provider(&failed.error);
        self.pick_failed(level, &failed.error);
        // A guardrail's block, a failure no retry can clear and a create the provider may already
        // hold are re-raised as they are, before anything else looks at them
        // (`async_function_with_retries`).
        if matches!(
            &*failed.error,
            Error::Attempt { failure, .. }
                if failure.kind == FailureKind::GuardrailIntervention
                    || failure.ends_retries()
                    || failure.create_may_exist
        ) {
            return Err(failed);
        }
        // The first failure looks the group's retry policy up; a lookup that raises replaces the
        // failure with its own error, before any retry (`async_function_with_retries`).
        if request.retry_policy_raises.contains(&target.group) {
            self.host.observe(&RouterEvent::RetryPolicyRaised {
                level: at.level,
                model: target.group.clone(),
                cause: RetryCause::of(&failed.error),
            });
            return Err(Failed::from(Error::from(AttemptError::host_raised(&[
                "Exception",
            ]))));
        }
        let Some(first_failure) = retried_failure(&failed.error) else {
            return Err(failed);
        };
        let (num_retries, policy_applies) = unary_retry_budget(level, &first_failure);
        let mut refusal = if policy_applies {
            None
        } else {
            context_window_refusal(&failed)
        };
        let refused_or =
            |refusal: Option<Failed>, failed: Failed| self.refused_or(at.level, refusal, failed);
        drop(first_failure);
        let all = self
            .select_candidates(snapshot, op, request, &target.group, &counting)
            .await
            .map(|c| retry_deployment_count(&c, c.routable()))
            .unwrap_or(0);

        let mut declined_ids: Vec<String> = Vec::new();
        let mut benched_ids: Vec<String> = Vec::new();
        for retry in 0..=num_retries {
            if retry > 0 {
                self.log_retry(level, retry, &failed.error);
            }
            let healthy_deployments = self.healthy_deployments(level, &counting).await;
            let healthy = healthy_deployments.len();
            // A pick's error is retried as Python's loop retries any exception: a retry policy
            // keeps going, else `should_retry_this_error` decides (it raises when nothing is
            // healthy).
            let Some(failure) = retried_failure(&failed.error) else {
                return Err(refused_or(refusal, failed));
            };
            let refused_by = failure
                .failed_deployment_id
                .as_ref()
                .or(failed.deployment_id.as_ref());
            if let Some(id) = refused_by
                && !inputs.failed_ids.contains(id)
            {
                inputs.failed_ids.push(id.clone());
            }
            let provider_refused_window =
                failure.is_a("ContextWindowExceededError") && failed.error.attempt().is_some();
            inputs.refuse_uncertain |= provider_refused_window;
            let untried = match refused_by {
                Some(refused) if !policy_applies && failure.is_a("ContextWindowExceededError") => {
                    let group = failed.routed.as_deref().unwrap_or(target.group.as_str());
                    self.refuse(level, group, refused, &mut inputs).await
                }
                _ => 0,
            };
            let lookup = fallback_lookup(
                snapshot,
                failed.routed.as_deref(),
                failed.served_as.as_deref(),
                target,
                request,
            );
            let budget = (num_retries, policy_applies);
            let step = level.retry_step(&failure, budget, retry, (healthy, untried), all, &lookup);
            let backoff = match step {
                RetryStep::Raise => return Err(refused_or(refusal, failed)),
                RetryStep::Retry { backoff } | RetryStep::Exhausted { backoff } => backoff,
            };
            let uncounted = request.uncounted_retries.filter(|_| !policy_applies);
            if retry == 0 && uncounted.is_none() {
                self.host.observe(&RouterEvent::RetryBudget {
                    scope: at.scope,
                    max_retries: num_retries,
                });
            }
            if uncounted == Some(UncountedRetries::Raises) {
                if let Some(refusal) = refusal {
                    return Err(refusal);
                }
                self.host.observe(&RouterEvent::RetryCountRaised {
                    level: at.level,
                    model: target.group.clone(),
                    cause: RetryCause::of(&failed.error),
                });
                return Err(Failed::from(Error::from(AttemptError::host_raised(&[
                    "Exception",
                ]))));
            }
            if num_retries == 0 {
                return Err(refused_or(refusal, failed));
            }
            if retry == 0 {
                self.log_retry(level, 0, &failed.error);
            }
            let declined = failure
                .status
                .is_some_and(|status| !should_retry_status(status));
            if let Some(id) = refused_by {
                if declined && !declined_ids.contains(id) {
                    declined_ids.push(id.clone());
                }
                if !benched_ids.contains(id) && self.pod_cooling(&failure).await {
                    benched_ids.push(id.clone());
                }
            }
            inputs.skipped_ids = retry_skips(
                &declined_ids,
                &benched_ids,
                &healthy_deployments,
                &inputs.failed_ids,
            );
            // An endpoint a deployment does not serve is retried on the others, until every
            // one refused (`_every_deployment_refused`).
            if failure.is_a("UnsupportedEndpointError")
                && healthy_deployments
                    .iter()
                    .all(|d| declined_ids.contains(&d.id))
            {
                return Err(refused_or(refusal, failed));
            }
            let delay = backoff.delay(|| self.rng.next_f64());
            self.host.sleep(delay).await;
            if matches!(step, RetryStep::Exhausted { .. }) {
                let raised = refused_or(refusal, failed);
                self.host.observe(&RouterEvent::RetriesExhausted {
                    model_group: target.group.clone(),
                    attempted: num_retries,
                    max: num_retries,
                    level: at.level,
                    picked: raised.error.attempt().is_none(),
                });
                return Err(raised);
            }
            self.host.observe(&RouterEvent::Retry {
                model_group: target.group.clone(),
                retry: retry + 1,
                delay,
            });
            let attempted = self.attempt(level, &inputs, (retry + 1, num_retries)).await;
            if let Err(next) = &attempted {
                level.chain.record(next);
                level.failures.record(next);
            }
            match attempted {
                Ok(mut response) => {
                    response.max_retries = Some(num_retries);
                    return Ok(response);
                }
                Err(next) if next.error.attempt().is_some_and(|f| f.create_may_exist) => {
                    return Err(next);
                }
                Err(next) if next.error.attempt().is_some_and(AttemptError::ends_retries) => {
                    level.chain.guardrail_blocked_a_retry |= blocked_by_guardrail(&next.error);
                    return Err(refused_or(refusal, next));
                }
                Err(next)
                    if provider_refused_window
                        && matches!(*next.error, Error::ContextWindowExceeded { .. }) =>
                {
                    return Err(refused_or(refusal, failed));
                }
                Err(next) => {
                    level.chain.provider_refused_window |= refused_by_provider(&next.error);
                    self.pick_failed(level, &next.error);
                    refusal = refusal
                        .or_else(|| context_window_refusal(&next).filter(|_| !policy_applies));
                    failed = next;
                }
            }
        }
        Err(refused_or(refusal, failed))
    }

    fn refused_or(&self, level: u32, refusal: Option<Failed>, failed: Failed) -> Failed {
        match refusal {
            Some(refusal)
                if !ends_call(&failed.error)
                    && !retried_failure(&failed.error)
                        .is_some_and(|failure| failure.invalid_as_sent())
                    && !blocked_by_guardrail(&failed.error) =>
            {
                if !raised_by_the_same_attempt(&refusal, &failed) {
                    self.host.observe(&RouterEvent::ContextWindowRaised {
                        level,
                        deployment_id: refusal.deployment_id.clone(),
                        stream_origin: matches!(
                            &*refusal.error,
                            Error::Attempt {
                                raised_by: RaisedBy::Core,
                                ..
                            }
                        ),
                    });
                }
                refusal
            }
            _ => failed,
        }
    }

    async fn refuse(
        &self,
        level: &Level<'_>,
        group: &str,
        refused: &str,
        inputs: &mut SelectInputs,
    ) -> usize {
        let Level {
            snapshot,
            op,
            request,
            ..
        } = level;
        if !snapshot.settings.enable_pre_call_checks {
            return 0;
        }
        let candidates = match self
            .select_candidates(snapshot, op, request, group, inputs)
            .await
        {
            Ok(c) if !c.kind.is_single() => c,
            _ => return 0,
        };
        let serving: Vec<String> =
            serving_the_refused_model(snapshot, refused, &candidates).collect();
        let untried = candidates
            .healthy
            .iter()
            .filter(|d| !serving.contains(&d.id))
            .count();
        inputs.refused_ids.extend(serving);
        untried
    }

    /// The deployments `_async_get_healthy_deployments` counts as healthy for the level's group.
    async fn healthy_deployments(
        &self,
        level: &Level<'_>,
        counting: &SelectInputs,
    ) -> Vec<Arc<Deployment>> {
        let Level {
            snapshot,
            op,
            request,
            target,
            ..
        } = level;
        match self
            .select_candidates(snapshot, op, request, &target.group, counting)
            .await
        {
            Ok(c) => {
                let healthy = retry_deployment_count(&c, c.healthy.len());
                c.healthy.into_iter().take(healthy).collect()
            }
            // `_async_get_healthy_deployments` swallows the lookup's error and still reads the
            // cooldowns: a Redis round trip the refused pick's failure log runs across.
            Err(_) => {
                let _ = self
                    .health()
                    .active_cooldowns(&snapshot.registry.ids())
                    .await;
                Vec::new()
            }
        }
    }

    async fn pod_cooling(&self, failure: &AttemptError) -> bool {
        let Some(pod) = &failure.pod else {
            return false;
        };
        self.health()
            .active_cooldowns(&[pod.id.to_string()])
            .await
            .is_ok_and(|cooling| !cooling.is_empty())
    }

    /// `error` is a pick's: reported as it happens, whatever the level then does with it.
    fn pick_failed(&self, level: &Level<'_>, error: &Error) {
        if let Some(picked) = PickError::of(error) {
            self.host.observe(&RouterEvent::PickFailed {
                level: level.at.level,
                model: level.target.group.clone(),
                error: picked,
            });
        }
    }

    /// The level serving `target` raises a pick's `error` ([`RouterEvent::LevelFailed`]);
    /// `handling` when its fallback handling raised it.
    fn level_failed(&self, level: &Level<'_>, error: &Error, handling: bool) {
        if let Some(picked) = PickError::of(error) {
            self.host.observe(&RouterEvent::LevelFailed {
                level: level.at.level,
                model: level.target.group.clone(),
                error: picked,
                handling,
            });
        }
    }

    /// `_core_log_retry` for a failure in the level's retry loop.
    fn log_retry(&self, level: &Level<'_>, retry: u32, error: &Error) {
        let cause = match RetryCause::of(error) {
            RetryCause::Other => RetryCause::Attempt,
            cause => cause,
        };
        self.host.observe(&RouterEvent::RetryLogged {
            scope: level.at.scope,
            level: level.at.level,
            model: level.target.group.clone(),
            attempted_retries: Some(retry),
            cause,
        });
    }

    /// A `mock_testing_*` failure for the level's group, reported to the host, which raises
    /// the matching exception.
    fn mock_failed(&self, mock: MockFailure, level: &Level<'_>, num_retries: Option<u32>) -> Error {
        self.host.observe(&RouterEvent::MockFailed {
            mock,
            level: level.at.level,
            model: level.target.group.clone(),
            num_retries,
        });
        mock.failure(num_retries).into()
    }

    /// One attempt: select a deployment, run it through the host, record the outcome.
    async fn attempt(
        &self,
        level: &Level<'_>,
        inputs: &SelectInputs,
        (retry, max_retries): (u32, u32),
    ) -> Result<RouterResponse<H::Response>, Failed> {
        let (snapshot, op, request, at) = (level.snapshot, level.op, level.request, level.at);
        let target = &level.target;
        if request.unrouted {
            return self.unrouted_attempt(level, (retry, max_retries)).await;
        }
        let pick_started = self.health().now_time();
        let (deployment, candidates) = match self.pick_for_attempt(level, inputs, retry).await {
            Ok(picked) => picked,
            Err(failed)
                if request.passthrough_on_no_deployment
                    && !(request.keep_callback_filter_refusal
                        && failed.error.is_callback_filter_refusal()) =>
            {
                self.pick_failed(level, &failed.error);
                return self.unrouted_attempt(level, (retry, max_retries)).await;
            }
            Err(failed) => {
                return Err(Failed {
                    raised_while_picking: true,
                    ..failed
                });
            }
        };
        self.host.observe(&RouterEvent::Selected {
            model_group: candidates.model_group.clone(),
            deployment_id: deployment.id.clone(),
            pick: self
                .health()
                .now_time()
                .duration_since(pick_started)
                .unwrap_or_default(),
        });
        // A name no deployment serves is routed to the first default fallback
        // (`_common_checks_available_deployment`), still stamped as the name.
        let defaulted = candidates.model_group != target.group
            && matches!(
                crate::resolve::resolve_request(
                    &snapshot.registry,
                    &target.group,
                    request.specific_deployment,
                    crate::resolve::Caller {
                        team_id: request.team_id.as_deref(),
                        proxy_admin: request.proxy_admin,
                        key_models: &request.key_models,
                        allowed_models: &request.allowed_models,
                        wildcard_request: candidates.wildcard_request.as_deref(),
                        refuse_cross_group_litellm_model: snapshot
                            .settings
                            .enable_cross_model_group_collision_check,
                        ..crate::resolve::Caller::default()
                    },
                    None,
                    snapshot.settings.dynamic.default_ref(),
                    self.health().timestamp(),
                ),
                Ok(None)
            );
        let attempt = Attempt {
            op: op.clone(),
            request: request.clone(),
            deployment: deployment.clone(),
            name: target.group.clone(),
            logged_as: target.logged_as.clone(),
            model_group: if defaulted {
                target.group.clone()
            } else {
                candidates.model_group.clone()
            },
            routed: routed_name(target, &candidates),
            target_order: target.order,
            candidate_ids: candidates.all.iter().map(|d| d.id.clone()).collect(),
            retry,
            fallback_depth: at.depth,
            fallback_level: at.level,
            timeout: snapshot.settings.timeout,
            params: target.params.clone(),
            scope: at.scope,
            max_retries,
            model_group_size: snapshot.registry.model_list_len(&target.group),
            refused_ids: inputs.refused_ids.clone(),
            provider_refused_window: level.chain.provider_refused_window,
            failover_excluded: failed_in_order_levels(
                level,
                routed_name(target, &candidates).as_deref(),
            ),
            attempted_targets: level.chain.attempted_targets(),
        };
        // Every attempt runs through the host; the core records its outcome itself, as far as the
        // request's `OutcomeCallbacks` reach, except a deferred stream's: its request counts now
        // (`increment_deployment_usage_for_response`), its success or failure when the host reports
        // the stream's end.
        let checks = &self.core.config.pre_call_checks;
        let admitted = checks
            .admit(self.host.cache(), &deployment, self.core.clock.now())
            .await;
        let ran = match admitted {
            Err(refusal) => Err(refusal),
            Ok(()) => self
                .host
                .attempt(&attempt)
                .await
                .map_err(|failure| self.record_attempt_failure(failure, Some(&deployment.id))),
        };
        match ran {
            Ok(output) => {
                let tpm_tokens = deployment.tpm_tokens(output.total_tokens, output.cached_tokens);
                if !output.deferred {
                    checks
                        .settle(
                            self.host.cache(),
                            Settled::LoggedUsage {
                                deployment: &deployment,
                                total_tokens: output.total_tokens,
                                tpm_tokens,
                            },
                            self.core.clock.now(),
                        )
                        .await;
                }
                // `_should_raise_content_policy_error`: a blocked response is raised only when
                // a content-policy fallback would serve it, and counts as no failure.
                let routed = routed_name(target, &candidates);
                let served = (routed.as_deref(), candidates.served_as.as_deref());
                let raised = match output.blocked {
                    Some(Blocked::ContentFilter) => has_content_policy_fallback(level, served),
                    Some(Blocked::Refusal) => refusal_fallback_available(level, served),
                    None => false,
                };
                let tracks = output
                    .tracks_usage
                    .unwrap_or_else(|| deployment.tracks_usage());
                // A shared logging object logs the success of the response that serves the
                // request alone, so a raised blocked response counts its request and no success.
                let callbacks = match raised && request.outcome_callbacks.shared_logging {
                    true => OutcomeCallbacks {
                        success: false,
                        ..request.outcome_callbacks
                    },
                    false => request.outcome_callbacks,
                };
                let recorded = match (output.deferred, tracks) {
                    (true, true) => {
                        let tokens = tpm_tokens as f64;
                        self.health()
                            .add_usage(&deployment, None, tokens, 1.0)
                            .await
                            .map(|_| ())
                    }
                    (true, false) => Ok(()),
                    (false, _) => {
                        self.health()
                            .record_success(callbacks, &deployment, tpm_tokens, tracks)
                            .await
                    }
                };
                if let Err(error) = recorded {
                    warn!(deployment_id = %deployment.id, error = %error, "usage was not recorded");
                }
                self.host.observe(&RouterEvent::Succeeded {
                    deployment_id: deployment.id.clone(),
                });
                if let Some(blocked) = output.blocked.filter(|_| raised) {
                    self.host.observe(&RouterEvent::Blocked {
                        level: at.level,
                        model: target.group.clone(),
                        blocked,
                    });
                    let mut failure =
                        AttemptError::new(FailureKind::ContentPolicyViolation, Some(400));
                    failure.classes = crate::retry::content_policy_classes();
                    return Err(Failed {
                        error: Box::new(failure.into()),
                        deployment_id: Some(deployment.id.clone()),
                        routed: routed_name(target, &candidates),
                        served_as: candidates.served_as.clone(),
                        raised_while_picking: false,
                    });
                }
                Ok(RouterResponse {
                    output,
                    deployment_id: deployment.id.clone(),
                    name: target.group.clone(),
                    model_group: candidates.model_group,
                    attempted_retries: retry,
                    max_retries: None,
                    attempted_fallbacks: at.depth,
                    origin: StreamOrigin::of(
                        Target {
                            routed,
                            ..target.clone()
                        },
                        Some(deployment.id.clone()),
                        &attempt,
                    ),
                })
            }
            Err(mut error) => {
                let failed_deployment = match &mut error {
                    Error::Attempt { failure, raised_by } => {
                        match raised_by {
                            // A refused deployment that cooled down is retried as Python's loop
                            // retries it, on a healthy sibling at once. One that stayed healthy (a
                            // lone deployment) would be retried after its `retry-after`, a minute,
                            // so its refusal is answered now.
                            RaisedBy::PreCallCheck(_) => {
                                let cooled = self
                                    .cool_down_refused(snapshot, request, &deployment, failure)
                                    .await;
                                if !cooled {
                                    failure.num_retries = Some(0);
                                }
                            }
                            RaisedBy::Host(_) | RaisedBy::Core | RaisedBy::CallbackFilter
                                if !failure.recorded && !failure.queue_rejected() =>
                            {
                                self.record_failure(
                                    snapshot,
                                    request,
                                    &candidates,
                                    &deployment,
                                    failure,
                                )
                                .await;
                            }
                            RaisedBy::Host(_) | RaisedBy::Core | RaisedBy::CallbackFilter => {}
                        }
                        Some(deployment.id.clone())
                    }
                    _ => None,
                };
                Err(Failed {
                    error: Box::new(error),
                    deployment_id: failed_deployment,
                    routed: routed_name(target, &candidates),
                    served_as: candidates.served_as.clone(),
                    raised_while_picking: false,
                })
            }
        }
    }

    /// The attempt's pick: the deployment and the candidates it was picked from.
    async fn pick_for_attempt(
        &self,
        level: &Level<'_>,
        inputs: &SelectInputs,
        retry: u32,
    ) -> Result<(Arc<crate::registry::Deployment>, Candidates), Failed> {
        let (snapshot, op, request, at) = (level.snapshot, level.op, level.request, level.at);
        let target = &level.target;
        crate::routing_plugins::refuse_sync_pick(
            snapshot.settings.routing_plugins,
            &snapshot.settings.routing_strategy,
            request,
        )?;
        self.host.observe(&RouterEvent::PickStarted {
            model: target.group.clone(),
        });
        let excluded_ids = union_of(&request.excluded_ids, &inputs.excluded_ids);
        let skipped_ids = union_of(&request.retry_skipped_ids, &inputs.skipped_ids);
        let routed = match &target.hook_pick {
            Some(pick) => PreRouted::Model(pick.group.clone()),
            None => {
                self.pre_routed(PreRoute {
                    op,
                    request,
                    name: &target.group,
                    fallback_depth: at.depth,
                    retry,
                    excluded_ids: &excluded_ids,
                    skipped_ids: &skipped_ids,
                    target_order: inputs
                        .target_order
                        .or(request.target_order.filter(|_| !inputs.fallback_hop)),
                })
                .await?
            }
        };
        let (routed, served_as) = match routed {
            PreRouted::Bound { model, group } => (PreRouted::Model(model), Some(group)),
            other => (
                other,
                target
                    .hook_pick
                    .as_ref()
                    .and_then(|pick| pick.served_as.clone()),
            ),
        };
        match routed {
            PreRouted::Model(name) => {
                match self
                    .pick_in_group(snapshot, op, request, &name, inputs)
                    .await
                {
                    Ok((deployment, candidates)) => Ok((
                        deployment,
                        Candidates {
                            served_as,
                            ..candidates
                        },
                    )),
                    // Whatever fails once the hook rerouted the pick, the failure names the
                    // group it was routed to and the group it is served for
                    // (`record_pre_routing_selection` runs before the group is resolved).
                    Err(error) => Err(Failed {
                        routed: (name != target.group).then_some(name),
                        served_as,
                        ..error.into()
                    }),
                }
            }
            // A custom strategy's pick is served as is, for the requested name.
            PreRouted::Bound { .. } => unreachable!("mapped to a model above"),
            PreRouted::Deployment(deployment) => {
                let candidates = Candidates {
                    name: target.group.clone(),
                    model_group: target.group.clone(),
                    kind: ResolveKind::Group,
                    all: vec![deployment.clone()],
                    healthy: vec![deployment.clone()],
                    skips_batch_only: skips_batch_only(request, std::slice::from_ref(&deployment)),
                    wildcard_request: None,
                    served_as: None,
                    pre_call: PreCallFacts::default(),
                };
                Ok((deployment, candidates))
            }
        }
    }

    /// The pick among the deployments of `name`.
    async fn pick_in_group(
        &self,
        snapshot: &RouterStateSnapshot,
        op: &Op,
        request: &Arc<RouterRequest>,
        name: &str,
        inputs: &SelectInputs,
    ) -> Result<(Arc<crate::registry::Deployment>, Candidates), Error> {
        snapshot.missing_routing_group(request, name)?;
        let candidates = self
            .select_candidates(snapshot, op, request, name, inputs)
            .await?;
        if candidates.healthy.is_empty() {
            return Err(candidates.none_healthy(&snapshot.registry));
        }
        let deployment = self.pick(snapshot, op, request, &candidates).await?;
        Ok((deployment, candidates))
    }

    /// An attempt on a name that is no model group: the host serves it under that name, with no
    /// deployment picked and no outcome recorded.
    async fn unrouted_attempt(
        &self,
        level: &Level<'_>,
        (retry, max_retries): (u32, u32),
    ) -> Result<RouterResponse<H::Response>, Failed> {
        let (snapshot, op, request, at) = (level.snapshot, level.op, level.request, level.at);
        let target = &level.target;
        let deployment = Arc::new(
            crate::registry::Deployment::unrouted_stand_in(&target.group).map_err(Error::from)?,
        );
        let attempt = Attempt {
            op: op.clone(),
            request: request.clone(),
            deployment,
            name: target.group.clone(),
            logged_as: target.logged_as.clone(),
            model_group: target.group.clone(),
            routed: None,
            target_order: target.order,
            candidate_ids: Vec::new(),
            retry,
            fallback_depth: at.depth,
            fallback_level: at.level,
            timeout: snapshot.settings.timeout,
            params: target.params.clone(),
            scope: at.scope,
            max_retries,
            model_group_size: snapshot.registry.model_list_len(&target.group),
            refused_ids: Vec::new(),
            provider_refused_window: level.chain.provider_refused_window,
            failover_excluded: target.failover_excluded.clone(),
            attempted_targets: level.chain.attempted_targets(),
        };
        match self.host.attempt(&attempt).await {
            Ok(output) => Ok(RouterResponse {
                output,
                deployment_id: String::new(),
                name: target.group.clone(),
                model_group: target.group.clone(),
                attempted_retries: retry,
                max_retries: None,
                attempted_fallbacks: at.depth,
                origin: StreamOrigin::of(
                    Target {
                        routed: None,
                        ..target.clone()
                    },
                    None,
                    &attempt,
                ),
            }),
            Err(failure) => Err(self.record_attempt_failure(failure, None).into()),
        }
    }

    /// `async_deployment_callback_on_failure`, when it runs for this failure.
    async fn count_failed_request(
        &self,
        deployment: &crate::registry::Deployment,
        failure: &AttemptError,
    ) {
        let counted = if failure.billed_response_tokens > 0 {
            self.health()
                .add_usage(
                    deployment,
                    None,
                    f64::from(failure.billed_response_tokens),
                    1.0,
                )
                .await
                .map(|_| ())
        } else if failure.uncounted_request {
            return;
        } else {
            self.health().count_failed_request(deployment, None).await
        };
        if let Err(error) = counted {
            warn!(deployment_id = %deployment.id, error = %error, "usage was not recorded");
        }
    }

    /// `async_routing_strategy_pre_call_checks`' cooldown for a deployment a pre-call check
    /// refused: `set_cooldown_deployments` alone, as the Python host reports its own refusal.
    /// Returns whether the deployment was cooled down.
    async fn cool_down_refused(
        &self,
        snapshot: &RouterStateSnapshot,
        request: &RouterRequest,
        deployment: &crate::registry::Deployment,
        failure: &AttemptError,
    ) -> bool {
        let report = FailureReport {
            uncounted: true,
            batch_api: request.batch_api,
            ..FailureReport::default()
        };
        let cooled = self
            .core
            .reported_failure(
                snapshot,
                self.host.cache(),
                &deployment.id,
                failure,
                &report,
            )
            .await;
        match cooled {
            Ok(Some(Cooled::Deployment(cooldown))) => {
                self.host.observe(&RouterEvent::CooldownSet {
                    deployment_id: deployment.id.clone(),
                    cooldown,
                });
                true
            }
            Ok(Some(Cooled::Pod(..)) | None) => false,
            Err(error) => {
                warn!(deployment_id = %deployment.id, error = %error, "cooldown was not recorded");
                false
            }
        }
    }

    async fn record_failure(
        &self,
        snapshot: &RouterStateSnapshot,
        request: &RouterRequest,
        candidates: &Candidates,
        deployment: &crate::registry::Deployment,
        failure: &AttemptError,
    ) {
        self.host.observe(&RouterEvent::AttemptFailed {
            deployment_id: deployment.id.clone(),
            kind: failure.kind,
            status: failure.status,
        });
        if failure.billed_response_tokens > 0 {
            self.core
                .config
                .pre_call_checks
                .settle(
                    self.host.cache(),
                    Settled::LoggedUsage {
                        deployment,
                        total_tokens: u64::from(failure.billed_response_tokens),
                        tpm_tokens: u64::from(failure.billed_response_tokens),
                    },
                    self.core.clock.now(),
                )
                .await;
        }
        let recorded = request.outcome_callbacks.record(
            OutcomeWrite::Failure,
            self.attempt_failure(snapshot, request, candidates, deployment, failure),
        );
        if let Err(error) = recorded.await {
            warn!(deployment_id = %deployment.id, error = %error, "cooldown was not recorded");
        }
    }

    /// What the failure callbacks record for a failed attempt.
    async fn attempt_failure(
        &self,
        snapshot: &RouterStateSnapshot,
        request: &RouterRequest,
        candidates: &Candidates,
        deployment: &crate::registry::Deployment,
        failure: &AttemptError,
    ) -> Result<(), Error> {
        // The default deployment's copy is no configured deployment: Python's cooldown check finds
        // no group for its id and records nothing, unless the id names a configured deployment,
        // which then takes the failure.
        let configured;
        let deployment = if candidates.kind == ResolveKind::Default {
            match snapshot.registry.deployment(&deployment.id) {
                Some(found) => {
                    configured = found;
                    &*configured
                }
                None => {
                    self.count_failed_request(deployment, failure).await;
                    return Ok(());
                }
            }
        } else {
            deployment
        };
        let has_fallback_group = snapshot
            .settings
            .dynamic
            .fallback_targets(&[candidates.model_group.as_str()])
            .is_some();
        let batch_call = !candidates.skips_batch_only;
        let shape = GroupShape::of_failure(batch_call, has_fallback_group, |batch_call| {
            // The deployment's own group decides, also when the call named the deployment by id.
            snapshot
                .registry
                .group(&deployment.model_name)
                .map_or(deployment.peers_in(&candidates.all, batch_call) == 1, |group| {
                    deployment.peers_in(&group, batch_call) == 1
                })
                // A routing group call with alternatives cools its member down so selection
                // moves on (`routing_group_alternatives`).
                && !(candidates.kind == ResolveKind::RoutingGroup
                    && deployment.peers_in(&candidates.all, batch_call) > 1)
                // As does a team deployment with a sibling under its public name
                // (`team_model_alternatives`).
                && !team_model_has_alternatives(&snapshot.registry, deployment, batch_call)
        });
        self.count_failed_request(deployment, failure).await;
        match self
            .health()
            .record_failure(
                &snapshot.settings,
                deployment,
                shape,
                request.cooldown_time,
                failure,
            )
            .await
        {
            Ok(Some(Cooled::Pod(pod, cooldown))) => {
                self.host.observe(&RouterEvent::PodCooldownSet {
                    deployment_id: deployment.id.clone(),
                    pod: pod.to_string(),
                    cooldown,
                })
            }
            Ok(Some(Cooled::Deployment(cooldown))) => {
                self.host.observe(&RouterEvent::CooldownSet {
                    deployment_id: deployment.id.clone(),
                    cooldown,
                });
            }
            Ok(None) => {}
            Err(error) => return Err(error),
        }
        Ok(())
    }
}

/// `_has_content_policy_fallback`: the content-policy chain resolves for the level's
/// lookup groups and holds a target the chain has not tried; with no content-policy list,
/// any router `"*"` entry.
fn has_content_policy_fallback(level: &Level<'_>, served: (Option<&str>, Option<&str>)) -> bool {
    let lists = Lists::of(level.snapshot, level.request);
    match lists.content_policy {
        Some(list) => unattempted_chain(list, &lists, level, served),
        None => level.snapshot.settings.dynamic.fallbacks.has_star(),
    }
}

/// `_refusal_fallback_available`: the content-policy list decides when there is one;
/// else a router `"*"` entry, else a generic chain with a target the chain has not tried.
fn refusal_fallback_available(level: &Level<'_>, served: (Option<&str>, Option<&str>)) -> bool {
    if level.request.disable_fallbacks {
        return false;
    }
    let lists = Lists::of(level.snapshot, level.request);
    if lists.content_policy.is_some() {
        return has_content_policy_fallback(level, served);
    }
    if level.snapshot.settings.dynamic.fallbacks.has_star() {
        return true;
    }
    lists
        .fallbacks
        .is_some_and(|list| unattempted_chain(list, &lists, level, served))
}

/// A pick that only counts the group's deployments (`_async_get_healthy_deployments`).
fn counting() -> SelectInputs {
    SelectInputs {
        count_only: true,
        ..SelectInputs::default()
    }
}

/// `_async_get_healthy_deployments` finds no group for a deployment id, so a call by id counts no
/// deployments when deciding whether to retry.
fn retry_deployment_count(candidates: &Candidates, n: usize) -> usize {
    if candidates.kind.is_single() { 0 } else { n }
}

/// The unary loop's retry budget for the level's first failure, and whether a retry policy
/// granted it. A request's `num_retries`, a count or not, wins over the deployment's and the
/// router's, and a retry policy that names the failure wins over all three. The stream loop
/// resolves its own budget (`stream_retry_budget`).
fn unary_retry_budget(level: &Level<'_>, failure: &AttemptError) -> (u32, bool) {
    let (settings, request) = (&level.snapshot.settings, level.request);
    let plain = if request.uncounted_retries.is_some() {
        0
    } else {
        request
            .num_retries
            .or(failure.num_retries)
            .unwrap_or(settings.num_retries)
    };
    let group_policies = request
        .model_group_retry_policy
        .as_ref()
        .unwrap_or(&settings.model_group_retry_policy);
    let policy_retries = (request.num_retries != Some(0))
        .then(|| {
            resolve_retry_policy(
                settings.retry_policy.as_ref(),
                &level.target.group,
                Some(group_policies),
            )?
            .retries_for(failure)
        })
        .flatten();
    (policy_retries.unwrap_or(plain), policy_retries.is_some())
}

impl Level<'_> {
    fn refuses_uncertain(&self) -> bool {
        self.chain.provider_refused_window
            || (!self.target.last_resort && context_window_fallback_resolves(self))
    }

    /// [`retry_step`] for a failure in this level's group, with the fallback lists the request
    /// reads and the router's `retry_after`.
    fn retry_step(
        &self,
        failure: &AttemptError,
        (budget, policy_applies): (u32, bool),
        attempted: u32,
        (healthy, untried): (usize, usize),
        all: usize,
        lookup: &[&str],
    ) -> RetryStep {
        let lists = Lists::of(self.snapshot, self.request);
        retry_step(RetryState {
            failure,
            budget,
            attempted,
            policy_applies,
            context: RetryContext {
                healthy,
                untried,
                all,
                has_context_window_fallbacks: lists
                    .context_window
                    .is_some_and(|list| list.lookup_groups(lookup, &lists.keys).is_some()),
                has_content_policy_fallbacks: lists.content_policy.is_some(),
                has_regular_fallbacks: lists.has_regular(),
            },
            floor: self.snapshot.settings.retry_after,
        })
    }
}

/// The name a pre-routing hook rewrote the level's group to for this pick, if it did.
fn union_of(first: &[String], second: &[String]) -> Vec<String> {
    let added = second.iter().filter(|id| !first.contains(id));
    first.iter().chain(added).cloned().collect()
}

fn routed_name(target: &Target, candidates: &Candidates) -> Option<String> {
    (candidates.name != target.group).then(|| candidates.name.clone())
}
