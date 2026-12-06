//! The attempts of a call (design §4.2 steps 4–7, §8.3): route, admit, dispatch and call one
//! deployment, then retry within the group or fall back to another one. Every attempt is its
//! own operation, admitted and settled on its own (§8.3 "每个目标新 attempt").

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::billing::{CallEnd, ChargePolicy, Slot};
use litellm_domain::cache::{BreakpointDialect, openai_takes_breakpoint};
use litellm_domain::continuity::Provenance;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::money::Money;
use litellm_domain::router::affinity::{AffinityKey, affinity_key};
use litellm_domain::router::lar1::Lar1Meta;
use litellm_domain::router::retry::next_delay;
use litellm_domain::router::timeouts::{RequestBudget, budget_allows};
use litellm_domain::router::{ContinuityDomain, UpstreamErrorClass};
use litellm_domain::usage::Usage;
use litellm_domain::usage::event::{ErrorClass, EventControls, RequestEnd, Timeline};
use litellm_ports::billing::{OperationKey, SettleOutcome};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, DeploymentView, Outcome, Protocol, ProviderId, signature_family, upstream_model_of,
    within_request,
};
use litellm_ports::telemetry::{
    DeploymentLabel, MEDIA_IMAGES_GENERATED, MEDIA_VIDEO_SECONDS, RoutingEvent, StatusClass,
    Surface,
};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use super::bridged::{BridgedRequest, TargetBridge};
use super::continuation::Resume;
use super::continuity::{carries_opaque, strip_opaque, wrap_response};
use super::controls::{byok, injected_fault, unsupported_policy};
use super::fanout::Routed;
use super::hedge::Launch;
use super::pipeline::{
    CallPipeline, Frozen, Observed, charge_of, context_capacity, covers_requested_output,
    deployment_url, plugin_error,
};
use super::settle::{
    Admitted, OwnedPricing, attach_content, completed, extra_tokens, failed_item, llm_detail,
    media_generated, settle_with_retries, tokens_of,
};
use super::stream::{LiveAttempt, StreamSuccess, UpstreamStream};
use super::{CallEndpoint, CallResponse, ResponseBody, Terminal};
use crate::admission::Ticket;
use crate::billing::free_quota::claim_for;
use crate::billing::settle_item_for_end;
use crate::cache::{CacheProvenance, CachedResponse};
use crate::catalog::lookup;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::router::{
    AttemptFailure, AttemptOutcome, InFlight, RouteDecision, RouteRequest, RouterError, group_row,
};
use crate::router::{group_cache_policy, group_deployments};
use litellm_ports::billing::EventMeta;

/// The span of one attempt (design §8.9: `request` -> `router.attempt[n]` -> `provider.call`).
pub(super) fn attempt_span(attempt: u16) -> tracing::Span {
    tracing::info_span!("router.attempt", attempt_index = attempt)
}

/// The `gen_ai.operation.name` of a call on `protocol`.
fn gen_ai_operation(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::Chat
        | Protocol::Messages
        | Protocol::Responses
        | Protocol::Interactions
        | Protocol::AssistantsRuns => "chat",
        Protocol::TextCompletion => "text_completion",
        Protocol::GenerateContent => "generate_content",
        Protocol::A2a => "invoke_agent",
        Protocol::Embeddings => "embeddings",
        Protocol::ImageGeneration => "image_generation",
        Protocol::ImageEdit => "image_edit",
        Protocol::ImageVariation => "image_variation",
        Protocol::Transcription => "transcription",
        Protocol::Translation => "translation",
        Protocol::Speech => "speech",
        Protocol::Moderations => "moderations",
        Protocol::Rerank => "rerank",
        Protocol::Ocr => "ocr",
        Protocol::Decisions => "decisions",
        Protocol::Extraction => "extraction",
    }
}

/// A completed upstream call, not yet settled.
pub(super) struct Success<E: CallEndpoint> {
    pub(super) resp: E::Resp,
    pub(super) usage: Usage,
    pub(super) ticket: Ticket,
    pub(super) admitted: Admitted,
    pub(super) served: ModelGroupId,
    pub(super) deployment: DeploymentRow,
    pub(super) family: String,
    pub(super) path: Vec<ModelGroupId>,
    pub(super) fallback: bool,
    /// How long the upstream call took, for the request metrics.
    pub(super) upstream: Duration,
    /// The items of every operation of a call that ran as parts; a plain call settles its one.
    pub(super) items: Option<Vec<litellm_ports::billing::SettleItem>>,
}

impl<E: CallEndpoint> Success<E> {
    /// The ticket of a call that is not carried on.
    pub(super) fn into_ticket(self) -> Ticket {
        self.ticket
    }
}

/// A call served by an attempt: its complete response, or a stream past its commit point.
pub(super) enum Served<E: CallEndpoint> {
    Complete(Box<Success<E>>),
    Stream(Box<StreamSuccess<E>>),
}

/// How one attempt ended.
pub(super) enum AttemptEnd<E: CallEndpoint> {
    Served(Served<E>),
    Failed {
        error: litellm_ports::provider::UpstreamError,
        deployment: DeploymentId,
    },
}

/// What stops an attempt: the token that ends it before its stream commits (the client leaving, or
/// a hedged call choosing another attempt), and whether that also abandons an upstream call still
/// being opened (a dispatched plain call otherwise runs to its settlement, §8.4).
#[derive(Clone, Copy)]
pub(super) struct Stop<'a> {
    pub(super) token: &'a CancellationToken,
    pub(super) abort_open: bool,
    /// The token a blocking `during_call` plugin cancels, shared by the attempts of a hedged round
    /// (the plugin chain follows only the latest attempt); each attempt's upstream token is its
    /// child. `None`: the attempt's own.
    pub(super) upstream: Option<&'a CancellationToken>,
}

/// How one group (the requested one or a fallback) ended.
enum TargetEnd<E: CallEndpoint> {
    Served(Served<E>),
    /// The group has nothing more to try; the class selects the fallback chain, `None` when no
    /// fallback may help (the caller is not authorized, a continuity target is gone).
    Exhausted(Option<UpstreamErrorClass>),
}

/// What changes while the attempts of a call go on.
pub(super) struct DriveState {
    /// The ticket admitted before routing: attempt 0 of the requested group.
    pre: Option<Ticket>,
    next_attempt: u16,
    affinity: Option<DeploymentId>,
    pub(super) path: Vec<ModelGroupId>,
    last: Option<litellm_ports::provider::UpstreamError>,
    last_route: Option<RouterError>,
    /// The protocol of the last deployment left out because it needs a bridge response direction.
    bridged: Option<litellm_ports::provider::Protocol>,
}

impl DriveState {
    /// The state of a call that only routes: no ticket was admitted before it.
    pub(super) fn routing_only(group: ModelGroupId) -> DriveState {
        DriveState {
            pre: None,
            next_attempt: 0,
            affinity: None,
            path: vec![group],
            last: None,
            last_route: None,
            bridged: None,
        }
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Steps 4–10 for a call whose cache lookup missed.
    pub(super) async fn serve_upstream(
        &self,
        f: Frozen<E>,
        row: &litellm_ports::config::ModelGroupRow,
        ticket: Ticket,
        affinity: Option<DeploymentId>,
        seen: &mut Observed,
    ) -> Result<CallResponse<E>, AppError> {
        let mut state = DriveState {
            pre: Some(ticket),
            next_attempt: 0,
            affinity,
            // A budget fallback's call starts on the fallback, the refused group already behind it.
            path: f
                .budget_from
                .into_iter()
                .chain([f.requested.group])
                .collect(),
            last: None,
            last_route: None,
            bridged: None,
        };
        match self.drive(&f, &mut state).await {
            Ok(Served::Complete(success)) => self.finish(f, row, *success, seen).await,
            Ok(Served::Stream(success)) => self.begin_stream(f, row, *success, seen).await,
            Err(error) => {
                if let Some(ticket) = state.pre.take() {
                    self.svc.admission.abandon(ticket).await;
                }
                Err(error)
            }
        }
    }

    async fn drive(&self, f: &Frozen<E>, st: &mut DriveState) -> Result<Served<E>, AppError> {
        let mut target = f.requested.clone();
        loop {
            let class = match self.drive_target(f, &target, st).await? {
                TargetEnd::Served(served) => {
                    if st.path.len() > 1 {
                        self.svc.service_metrics.fallback_outcome(true);
                    }
                    return Ok(served);
                }
                TargetEnd::Exhausted(class) => class,
            };
            let next = class.and_then(|class| self.next_target(f, &st.path, class));
            let Some(next) = next else {
                if st.path.len() > 1 {
                    self.svc.service_metrics.fallback_outcome(false);
                }
                let skipped =
                    class.map_or(0, |class| self.skipped_for_capacity(f, &st.path, class));
                return Err(match (st.last.take(), st.last_route.take()) {
                    (Some(upstream), ..) => {
                        self.record_request_end(f, &upstream).await;
                        if skipped > 0 {
                            tracing::info!(
                                event = "fallbacks_skipped_for_capacity",
                                skipped,
                                requested_output = ?f.requested_output,
                            );
                            AppError::UpstreamFallbacksSkipped {
                                error: upstream,
                                skipped,
                            }
                        } else {
                            AppError::Upstream(upstream)
                        }
                    }
                    (None, ..) if st.bridged.is_some() => AppError::BridgeUnavailable {
                        from: E::PROTOCOL,
                        to: st.bridged.unwrap_or(E::PROTOCOL),
                    },
                    (None, Some(routing)) => AppError::Routing(routing),
                    (None, None) => AppError::Internal("no attempt was made"),
                });
            };
            self.svc
                .metrics
                .routing(&self.labels_for(f, "none"), RoutingEvent::Fallback);
            st.path.push(next.group);
            target = next;
        }
    }

    /// Records that every attempt of the request failed upstream, from the one place that knows
    /// the retries and fallbacks are over: no attempt's own event can say it is the last, so a
    /// trace closes the request's root span from this event (design §8.19.4). A request that asked
    /// to be left out of logging (`no_log`) leaves no such event; one that disabled some
    /// destinations carries those controls, and delivery filters it like its usage events. A failed write is logged and the request
    /// goes on with its error.
    async fn record_request_end(
        &self,
        f: &Frozen<E>,
        error: &litellm_ports::provider::UpstreamError,
    ) {
        if f.event_controls.no_log {
            return;
        }
        let end = RequestEnd {
            request_id: f.request_id,
            parent_request_id: f
                .internal
                .and_then(|call| call.parent)
                .map(|parent| parent.request_id),
            org: f.principal.org,
            team: f.principal.team,
            key: f.principal.key,
            controls: (f.event_controls != EventControls::default())
                .then(|| f.event_controls.clone()),
            trace: f.trace,
            received: f.received,
            completed: self.svc.clock.now(),
            error: ErrorClass::Upstream(error.class),
        };
        if let Err(error) = self.svc.request_end.write(&end).await {
            tracing::warn!(event = "request_end_unrecorded", request = %f.request_id, %error);
        }
    }

    pub(super) fn labels_for(
        &self,
        f: &Frozen<E>,
        provider: &str,
    ) -> litellm_ports::telemetry::RequestLabels {
        let snapshot = self.svc.snapshot.load();
        let owner =
            group_row(&snapshot, &f.principal, f.requested.group).and_then(|row| row.owner_org);
        litellm_ports::telemetry::RequestLabels {
            org: owner,
            model_group: f.requested_name.clone(),
            provider: provider.to_owned(),
            surface: Surface::Call(E::PROTOCOL),
            tenant: litellm_ports::telemetry::TenantDims::default(),
        }
    }

    /// The first group of the fallback chain for `class` that was not tried yet (§6.3) and whose
    /// models can produce the client's output cap: a group below it is skipped, never served at a
    /// lower cap (user ruling 2026-12-06, ruling 97).
    pub(super) fn next_target(
        &self,
        f: &Frozen<E>,
        path: &[ModelGroupId],
        class: UpstreamErrorClass,
    ) -> Option<ResolvedModel> {
        self.untried_fallbacks(f, path, class)
            .into_iter()
            .find(|target| covers_requested_output(f, target))
    }

    /// How many untried fallback groups for `class` were skipped because their models cannot
    /// produce the client's output cap (ruling 97).
    fn skipped_for_capacity(
        &self,
        f: &Frozen<E>,
        path: &[ModelGroupId],
        class: UpstreamErrorClass,
    ) -> u32 {
        let skipped = self
            .untried_fallbacks(f, path, class)
            .iter()
            .filter(|target| !covers_requested_output(f, target))
            .count();
        u32::try_from(skipped).unwrap_or(u32::MAX)
    }

    /// The groups of the fallback chain for `class` not tried yet, in chain order.
    fn untried_fallbacks(
        &self,
        f: &Frozen<E>,
        path: &[ModelGroupId],
        class: UpstreamErrorClass,
    ) -> Vec<ResolvedModel> {
        if f.controls.disable_fallbacks == Some(true) || f.single_attempt() {
            return Vec::new();
        }
        let request_list = match class {
            UpstreamErrorClass::ContextWindow if !f.fallbacks.context_window.is_empty() => {
                &f.fallbacks.context_window
            }
            UpstreamErrorClass::ContentPolicy if !f.fallbacks.content_policy.is_empty() => {
                &f.fallbacks.content_policy
            }
            _ => &f.fallbacks.generic,
        };
        self.svc
            .router
            .fallback_targets(
                &f.principal,
                f.requested.group,
                class,
                f.requested.captured.as_deref(),
                request_list,
            )
            .into_iter()
            .filter(|target| !path.contains(&target.group))
            .collect()
    }

    async fn drive_target(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        st: &mut DriveState,
    ) -> Result<TargetEnd<E>, AppError> {
        let mut excluded = BTreeSet::new();
        let mut retries: BTreeMap<UpstreamErrorClass, u32> = BTreeMap::new();
        loop {
            if f.cancel.is_cancelled() {
                return Err(AppError::Cancelled);
            }
            let affinity = st.affinity.take();
            let decision = match self
                .route_open(f, target, st, &mut excluded, affinity)
                .await
            {
                Ok(decision) => decision,
                Err(error) => return Ok(TargetEnd::Exhausted(self.unroutable(st, error))),
            };
            self.affinity_metric(f, &decision);
            let (ticket, attempt) = self.ticket_for(f, target, &decision, st).await?;
            let hedge = f
                .policy
                .hedge
                .filter(|_| !f.single_attempt() && self.parts_for(f, target).is_empty());
            let ended = match hedge {
                Some(hedge) => {
                    let first = Launch {
                        decision,
                        ticket,
                        attempt,
                    };
                    self.run_hedged(f, target, st, &mut excluded, hedge, first)
                        .await?
                }
                None => {
                    self.run_attempt(
                        f,
                        target,
                        decision,
                        ticket,
                        attempt,
                        &st.path,
                        st.path.len() > 1,
                        None,
                        Stop {
                            token: &f.cancel,
                            // A background run is stopped by its execution token (shutdown, cancel) with
                            // no client whose departure would drop the call, so the wait for the
                            // upstream's answer ends with it (design §8.18.4.1).
                            abort_open: f
                                .meta
                                .as_ref()
                                .is_some_and(|meta| meta.background.is_some()),
                            upstream: None,
                        },
                    )
                    .instrument(attempt_span(attempt))
                    .await?
                }
            };
            match ended {
                AttemptEnd::Served(served) => return Ok(TargetEnd::Served(served)),
                AttemptEnd::Failed { error, deployment } => {
                    excluded.insert(deployment);
                    let class = error.class;
                    let delay = self.retry_delay(f, &error, &mut retries);
                    st.last = Some(error);
                    match delay {
                        Some(delay) => self.pause(f, delay).await?,
                        None => return Ok(TargetEnd::Exhausted(Some(class))),
                    }
                }
            }
        }
    }

    /// The next deployment of `target` that can serve the call as it is; one that needs a bridge
    /// is left out and remembered.
    pub(super) async fn route_open(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        st: &mut DriveState,
        excluded: &mut BTreeSet<DeploymentId>,
        affinity: Option<DeploymentId>,
    ) -> Result<RouteDecision, RouterError> {
        let mut affinity = affinity;
        loop {
            let decision = {
                let request = self.route_request(f, target, excluded);
                self.svc
                    .router
                    .route_queued(
                        &request,
                        affinity.take(),
                        f.controls.priority.as_deref(),
                        f.controls.drop_params == Some(true),
                    )
                    .await?
            };
            if decision.prioritized {
                f.prioritized
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
            if decision.bridge.is_none_or(E::serves_bridge) {
                return Ok(decision);
            }
            st.bridged = Some(decision.target_protocol);
            excluded.insert(decision.deployment.id);
        }
    }

    /// A group the router cannot route: only a group whose deployments are all out can be
    /// replaced by a fallback.
    fn unroutable(&self, st: &mut DriveState, error: RouterError) -> Option<UpstreamErrorClass> {
        let class = match error {
            RouterError::Unavailable(unavailable) if unavailable.status == 429 => {
                Some(UpstreamErrorClass::RateLimited)
            }
            RouterError::Unavailable(_) => Some(UpstreamErrorClass::Server),
            RouterError::NoDeploymentsWithProviderBudgetRouting => {
                Some(UpstreamErrorClass::RateLimited)
            }
            RouterError::PinnedTargetUnavailable
            | RouterError::NoAuthorizedCandidate
            | RouterError::NoDeploymentsWithTagRouting
            | RouterError::QueueFull { .. }
            | RouterError::InvalidPriority => None,
        };
        st.last_route = Some(error);
        class
    }

    fn affinity_metric(&self, f: &Frozen<E>, decision: &RouteDecision) {
        let snapshot = self.svc.snapshot.load();
        let has_policy = group_row(&snapshot, &f.principal, f.requested.group)
            .and_then(|row| row.settings.as_ref())
            .is_some_and(|settings| settings.routing.affinity.is_some());
        if has_policy {
            let event = if decision.affinity_hit {
                RoutingEvent::AffinityHit
            } else {
                RoutingEvent::AffinityMiss
            };
            self.svc
                .metrics
                .routing(&self.labels_for(f, &decision.deployment.provider), event);
        }
    }

    fn budget(&self, f: &Frozen<E>) -> RequestBudget {
        let now_ms = u64::try_from(self.svc.clock.now().as_millisecond()).unwrap_or(0);
        let left = f.deadline.saturating_duration_since(Instant::now());
        RequestBudget {
            deadline_ms: now_ms.saturating_add(u64::try_from(left.as_millis()).unwrap_or(u64::MAX)),
        }
    }

    pub(super) fn route_request<'a>(
        &self,
        f: &'a Frozen<E>,
        target: &ResolvedModel,
        excluded: &'a BTreeSet<DeploymentId>,
    ) -> RouteRequest<'a> {
        RouteRequest {
            principal: &f.principal,
            group: target.clone(),
            protocol: E::PROTOCOL,
            controls: &f.routing,
            continuity: f.continuity.clone(),
            origin: f
                .meta
                .as_ref()
                .and_then(|meta| meta.parent.as_ref())
                .and_then(|parent| parent.origin),
            affinity: self.affinity_for(f, target.group),
            estimated_tokens: f.input.uncached.saturating_add(
                self.output_cap_for(f, target)
                    .unwrap_or(f.max_output)
                    .saturating_mul(u64::from(E::n(&f.req))),
            ),
            budget: self.budget(f),
            tags: f.controls.tags.clone(),
            user_agent: f.user_agent.clone(),
            region: f.controls.region.clone(),
            excluded,
            resources: &f.resources,
            lar1: f
                .controls
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get("lar1"))
                .map(|raw| Lar1Meta::parse(Some(raw))),
        }
    }

    /// The affinity key the group's policy derives from the request (E-T20-1: the caller's
    /// session id enters here).
    fn affinity_for(&self, f: &Frozen<E>, group: ModelGroupId) -> Option<AffinityKey> {
        let snapshot = self.svc.snapshot.load();
        let policy = group_row(&snapshot, &f.principal, group)?
            .settings
            .as_ref()?
            .routing
            .affinity?;
        let messages = E::prefix_messages(&f.req);
        let slices: Vec<&[u8]> = messages.iter().map(Vec::as_slice).collect();
        affinity_key(
            policy.mode,
            f.principal.key,
            f.controls.session_id.as_deref(),
            &slices,
            policy.prefix_messages.get(),
        )
    }

    /// The retry delay after a failure of `error.class`, or `None` when the class has no retry
    /// left or the delay does not fit the request budget (§8.3). The random draw maps to a
    /// jitter factor `permille / 1000` with `permille = draw mod 2001 ∈ [0, 2000]`, the full
    /// range `next_delay` accepts.
    fn retry_delay(
        &self,
        f: &Frozen<E>,
        error: &litellm_ports::provider::UpstreamError,
        retries: &mut BTreeMap<UpstreamErrorClass, u32>,
    ) -> Option<Duration> {
        if f.single_attempt() {
            return None;
        }
        let used = retries.entry(error.class).or_default();
        let jitter = u16::try_from(self.svc.rng.draw() % 2001).unwrap_or(1000);
        let delay = next_delay(
            &f.policy.retry,
            error.class,
            *used,
            error.retry_after,
            jitter,
        )?;
        let now_ms = u64::try_from(self.svc.clock.now().as_millisecond()).unwrap_or(0);
        if !budget_allows(now_ms, self.budget(f), delay) {
            return None;
        }
        *used += 1;
        Some(delay)
    }

    async fn pause(&self, f: &Frozen<E>, delay: Duration) -> Result<(), AppError> {
        tokio::select! {
            () = tokio::time::sleep(delay) => Ok(()),
            () = f.cancel.cancelled() => Err(AppError::Cancelled),
        }
    }

    /// The ticket and attempt index of the next attempt: the ticket admitted before routing for
    /// attempt 0 of the requested group, a fresh admission (new operation, new reservation,
    /// §8.3) for every other attempt.
    pub(super) async fn ticket_for(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        decision: &RouteDecision,
        st: &mut DriveState,
    ) -> Result<(Ticket, u16), AppError> {
        let svc = &*self.svc;
        match st.pre.take() {
            // A call served by a covered deployment is admitted again under its own charge: the
            // ticket taken before routing is billable.
            Some(ticket)
                if target.group == f.requested.group
                    && charge_of(Some(&decision.deployment)) == ChargePolicy::Billable =>
            {
                st.next_attempt = 1;
                Ok((ticket, 0))
            }
            other => {
                if let Some(unused) = other {
                    svc.admission.abandon(unused).await;
                    st.next_attempt = st.next_attempt.max(1);
                }
                let attempt = st.next_attempt;
                st.next_attempt = attempt.saturating_add(1);
                let ticket = self
                    .admit_attempt(f, target, &decision.deployment, attempt, None)
                    .await?;
                Ok((ticket, attempt))
            }
        }
    }

    pub(super) async fn admit_attempt(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        deployment: &DeploymentRow,
        attempt: u16,
        resume: Option<&Resume<E>>,
    ) -> Result<Ticket, AppError> {
        let snapshot = &f.snapshot;
        let bound = self.bound_over(
            snapshot,
            resume.map_or(&f.frozen, |resume| &resume.frozen),
            f.price,
            std::slice::from_ref(deployment),
            target.captured.as_deref(),
        );
        let key = OperationKey {
            request_id: f.request_id,
            attempt_index: attempt,
            part_index: f.part(),
            slot: Slot::PRIMARY,
        };
        let mut plan = self.plan(
            f,
            target.group,
            Some(deployment),
            target.captured.as_deref(),
            key,
            (bound.bound, bound.unboundable),
        );
        plan.max_output = match resume {
            Some(resume) => {
                plan.input.uncached = resume.input;
                resume.cap
            }
            None => self.output_cap_for(f, target)?,
        };
        let plan = self.with_parts(f, target, Some(deployment), plan).await?;
        let plan = self.with_attached(f, plan, attempt);
        self.admit_plan(f, plan).await.map_err(AppError::from)
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Dispatches and runs one attempt on the routed deployment. A failed upstream attempt is
    /// settled here (§8.7.1) and reported as [`AttemptEnd::Failed`] for the retry rules; a
    /// success is returned open so that the post-call plugins and the cache write come before
    /// its settlement.
    #[allow(clippy::too_many_arguments)] // one attempt's routed facts, kept apart rather than boxed
    pub(super) async fn run_attempt(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        decision: RouteDecision,
        mut ticket: Ticket,
        attempt: u16,
        path: &[ModelGroupId],
        fallback: bool,
        resume: Option<&Resume<E>>,
        stop: Stop<'_>,
    ) -> Result<AttemptEnd<E>, AppError> {
        let svc = &*self.svc;
        let key = OperationKey {
            request_id: f.request_id,
            attempt_index: attempt,
            part_index: f.part(),
            slot: Slot::PRIMARY,
        };
        let RouteDecision {
            deployment,
            probe,
            continuity_stripped,
            in_flight,
            ..
        } = decision;
        if let Some(error) = injected_fault(&f.controls, attempt) {
            svc.admission.abandon(ticket).await;
            return Ok(AttemptEnd::Failed {
                error,
                deployment: deployment.id,
            });
        }
        let prepared = match self
            .prepare(f, target, &deployment, continuity_stripped, resume)
            .await
        {
            Ok(prepared) => prepared,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        if stop.token.is_cancelled() {
            svc.admission.abandon(ticket).await;
            return Err(AppError::Cancelled);
        }
        if resume.is_none() {
            let parts = self.parts_for(f, target);
            if !parts.is_empty() {
                let routed = Routed {
                    target,
                    deployment,
                    probe,
                    prepared,
                    ticket,
                    attempt,
                    path,
                    fallback,
                    stop,
                };
                return self.run_parts(f, parts, routed, in_flight).await;
            }
        }
        let admitted = match Admitted::of(&ticket, &key) {
            Ok(admitted) => admitted,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        if let Err(error) = self.dispatch_attempt(f, &mut ticket, &[key], attempt).await {
            svc.admission.abandon(ticket).await;
            return Err(error.into());
        }
        let admitted = Admitted {
            dispatched: Some(svc.clock.now()),
            ..admitted
        };
        let started = Instant::now();
        let upstream_cancel = self.start_upstream(f, stop);
        let Some(result) = self
            .open_upstream(f, target, &prepared, attempt, &upstream_cancel, stop)
            .await
        else {
            upstream_cancel.cancel();
            drop(in_flight);
            self.settle_cancelled(f, target, ticket, admitted, &deployment, fallback)
                .await;
            return Err(AppError::Cancelled);
        };
        let result = match result {
            Ok(Opened::Stream(upstream)) => {
                let live = LiveAttempt {
                    ticket,
                    admitted,
                    in_flight: Some(in_flight),
                    mock: false,
                    probe,
                    deployment,
                    family: prepared.family,
                    path: path.to_vec(),
                    fallback,
                    started,
                    upstream_cancel,
                    parts: None,
                };
                return self
                    .stream_attempt(f, target, upstream, live, stop.token)
                    .await;
            }
            Ok(Opened::Complete(resp, usage)) => Ok((resp, usage)),
            Err(error) => Err(error),
        };
        let latency = started.elapsed();
        let failure = result.as_ref().err().map(|error| AttemptFailure {
            status: error.status,
            class: error.class,
        });
        let tokens = result.as_ref().map_or(0, |(_, usage)| tokens_of(usage));
        self.report_attempt(f, target, Some(in_flight), probe, latency, tokens, failure);
        match result {
            Ok((resp, usage)) => {
                let family = prepared.family;
                Ok(AttemptEnd::Served(Served::Complete(Box::new(Success {
                    resp,
                    usage,
                    upstream: latency,
                    ticket,
                    admitted,
                    served: target.group,
                    deployment,
                    family,
                    path: path.to_vec(),
                    fallback,
                    items: None,
                }))))
            }
            Err(error) => {
                if upstream_cancel.is_cancelled() {
                    let during = f.chain.await_during().await;
                    self.record_plugin_settlements(f, &mut ticket, attempt);
                    self.settle_cancelled(f, target, ticket, admitted, &deployment, fallback)
                        .await;
                    return during.map_or_else(
                        |rejection| Err(plugin_error(rejection)),
                        |()| Err(AppError::PluginAborted),
                    );
                }
                self.settle_failed(f, target, ticket, admitted, &deployment, &error, fallback)
                    .await;
                Ok(AttemptEnd::Failed {
                    error,
                    deployment: deployment.id,
                })
            }
        }
    }

    /// The request of an attempt whose adapter does not serve the endpoint's protocol but another
    /// of chat, messages and responses (§7.5): the endpoint's request converted for the
    /// deployment's model under the attempt's unsupported-parameter policy, by the bridge the router
    /// chooses for the adapter's protocols. `None` when the adapter serves the protocol itself or
    /// the endpoint does not serve that bridge. A request the bridge refuses is the client's error.
    fn target_bridge(
        &self,
        f: &Frozen<E>,
        row: &DeploymentRow,
        base: &url::Url,
        target: &ResolvedModel,
        request: &E::Req,
    ) -> Result<Option<TargetBridge>, AppError> {
        let svc = &*self.svc;
        let Some(ports) = svc.providers.get(&ProviderId(row.provider.clone())) else {
            return Ok(None);
        };
        let view = DeploymentView {
            row,
            captured_model: target.captured.as_deref(),
            base_url: base,
            provider_params: &row.params.provider,
            flags: None,
        };
        let native = ports.provider().capabilities(&view).native;
        let Some((protocol, Some(bridge))) = crate::bridge::select_target(E::PROTOCOL, native)
        else {
            return Ok(None);
        };
        if !E::serves_bridge(bridge) {
            return Ok(None);
        }
        let model = upstream_model_of(row, target.captured.as_deref()).into_owned();
        let entry = f
            .snapshot
            .catalog_for(row.owner_org)
            .and_then(|catalog| lookup(catalog, &row.provider, &model));
        let mut caps = entry.map_or_else(Default::default, |entry| {
            crate::bridge::ModelCaps::of_catalog(&entry.capabilities)
        });
        // The Messages protocol itself takes `top_k` (design B8: `generationConfig.topK` is Mapped
        // when the target is messages); the catalog lists no flag for it.
        caps.top_k |= protocol == Protocol::Messages;
        let catalog_max_output = entry.and_then(|entry| entry.capabilities.max_output_tokens);
        let cx = crate::bridge::BridgeCx {
            target_model: &model,
            target_model_caps: caps,
            same_provider_family: false,
            unsupported: row.params.unsupported_params,
            catalog_max_output,
            effort_table: &svc.effort,
        };
        let converted = match protocol {
            Protocol::Chat => E::to_chat(request, &cx)
                .map(|made| made.map(|(made, report)| (BridgedRequest::Chat(made), report))),
            Protocol::Messages => E::to_messages(request, &cx)
                .map(|made| made.map(|(made, report)| (BridgedRequest::Messages(made), report))),
            Protocol::Responses => E::to_responses(request, &cx)
                .map(|made| made.map(|(made, report)| (BridgedRequest::Responses(made), report))),
            _ => None,
        }
        .ok_or(AppError::Internal(
            "the endpoint has no bridge to the protocol of the deployment",
        ))?;
        let (mut converted, report) = converted?;
        // The bridge asks for usage in a stream as the gateway always needs it (§6.4); a deployment
        // that does not take `stream_options` takes the call as it is and settles on the estimate (§8.4).
        // A Responses client always has its usage reported, so `client_usage` is no sign that it
        // asked for `stream_options`: the option on its bridged request is the bridge's own.
        if let BridgedRequest::Chat(chat) = &mut converted
            && (!f.client_usage || E::PROTOCOL == Protocol::Responses)
            && !self.takes_stream_options(row, base, target)
        {
            chat.stream_options = None;
        }
        report.record(bridge, &*svc.metrics);
        let json_answer = match &converted {
            BridgedRequest::Messages(sent) => E::json_answer(request, sent),
            BridgedRequest::Chat(_) | BridgedRequest::Responses(_) => {
                crate::bridge::b1::JsonAnswer::default()
            }
        };
        Ok(Some(TargetBridge {
            bridge,
            request: converted,
            ids: crate::bridge::b7::IdRestore::default(),
            target_model: model,
            caps,
            unsupported: row.params.unsupported_params,
            catalog_max_output,
            created: u64::try_from(svc.clock.now().as_second()).unwrap_or(0),
            reasoning_requested: E::asks_for_thoughts(request),
            json_answer,
        }))
    }

    /// The deployment row the adapter sees (the client's `drop_params` applied), its URL and
    /// credentials, and the request of this attempt (the opaque state a stripped continuity
    /// constraint left behind removed, §8.3).
    pub(super) async fn prepare(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        deployment: &DeploymentRow,
        stripped: bool,
        resume: Option<&Resume<E>>,
    ) -> Result<Prepared<E>, AppError> {
        let svc = &*self.svc;
        let byok = byok(&f.controls, deployment)?;
        let mut row = deployment.clone();
        row.params.unsupported_params = unsupported_policy(&f.controls, deployment);
        let base = byok
            .as_ref()
            .and_then(|b| b.base.clone())
            .or_else(|| deployment_url(deployment))
            .ok_or(AppError::Internal("the deployment has no usable url"))?;
        let credentials = svc
            .credentials
            .resolve_for(deployment, byok.as_ref().map(|b| b.key), f.principal.user)
            .await?;
        let request = if stripped {
            svc.metrics.bridge_lossy("continuity_strip", "opaque_state");
            let mut body = match resume {
                Some(resume) => serde_json::to_value(&resume.req)
                    .map_err(|_| AppError::Internal("request encoding"))?,
                None => f.body.clone(),
            };
            strip_opaque(&mut body);
            serde_json::from_value(body).map_err(|_| AppError::Internal("request encoding"))?
        } else {
            resume.map_or_else(|| f.req.clone(), |resume| resume.req.clone())
        };
        // The client's own unknown keys, read from the frozen request: not from a continuation's
        // request, whose prefill marker is the gateway's, nor after the gateway places cache
        // markers of its own.
        let unknown = E::unknown_keys(&f.req);
        let mut request = E::bind_resources(&request, &f.resources, deployment.id)?;
        self.screen_unknown(&row, &base, target, &unknown, &mut request)?;
        let model = upstream_model_of(&row, target.captured.as_deref());
        if let Some(dialect) = breakpoint_dialect(&row, &base, &model)
            && let Some(policy) = group_cache_policy(&f.snapshot, &f.principal, target.group)
        {
            let added = E::inject_cache_control(&mut request, policy, dialect)?;
            if added > 0 {
                tracing::debug!(group = ?target.group, added, "cache control breakpoints injected");
            }
        }
        if f.streaming && !f.client_usage && self.takes_stream_options(&row, &base, target) {
            E::inject_usage(&mut request);
        }
        if E::GENERATES && resume.is_none() && target.group != f.requested.group {
            let param = E::output_cap_param(&request);
            E::set_output_cap(&mut request, self.output_cap_for(f, target)?, param);
        }
        let family = family_of(&row, &base, f.requested.captured.as_deref());
        let divided = resume.is_none() && !self.parts_for(f, target).is_empty();
        let bridge = if divided {
            None
        } else {
            self.target_bridge(f, &row, &base, target, &request)?
        };
        Ok(Prepared {
            row,
            base,
            credentials,
            request,
            family,
            bridge,
        })
    }

    /// The gate of user ruling 122 for an attempt on `row`: when its adapter serves the endpoint's
    /// protocol natively, every client key in `unknown` the adapter does not take for it is
    /// refused, or under the `drop` policy left out of `request` when it is a top-level one. A
    /// bridged attempt is screened by its bridge, which refuses every key it does not name.
    fn screen_unknown(
        &self,
        row: &DeploymentRow,
        base: &url::Url,
        target: &ResolvedModel,
        unknown: &[String],
        request: &mut E::Req,
    ) -> Result<(), AppError> {
        if unknown.is_empty() {
            return Ok(());
        }
        let Some(ports) = self.svc.providers.get(&ProviderId(row.provider.clone())) else {
            return Ok(());
        };
        let view = DeploymentView {
            row,
            captured_model: target.captured.as_deref(),
            base_url: base,
            provider_params: &row.params.provider,
            flags: None,
        };
        let provider = ports.provider();
        if !provider.capabilities(&view).native.contains(E::PROTOCOL) {
            return Ok(());
        }
        let accepted = provider.accepted_extra(E::PROTOCOL, &view);
        let dropped = super::extra_gate::screen(unknown, &accepted, row.params.unsupported_params)?;
        let Some(first) = dropped.first() else {
            return Ok(());
        };
        let Some(extra) = E::top_extra(request) else {
            return Err(super::extra_gate::refusal(first));
        };
        for key in &dropped {
            extra.remove(key);
        }
        tracing::debug!(?dropped, "unknown_request_fields_dropped");
        Ok(())
    }

    /// The chat request of one part of a divided call (§7.5, §8.7): the part's own request
    /// converted for the deployment of `prepared`, `None` when that adapter serves the endpoint
    /// itself.
    pub(super) fn bridge_for(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        prepared: &Prepared<E>,
        request: &E::Req,
    ) -> Result<Option<TargetBridge>, AppError> {
        self.target_bridge(f, &prepared.row, &prepared.base, target, request)
    }

    /// Starts what runs beside an upstream call: the `during_call` plugins, which stop it through
    /// the returned token (the child of the hedged round's, when there is one).
    pub(super) fn start_upstream(&self, f: &Frozen<E>, stop: Stop<'_>) -> CancellationToken {
        let upstream_cancel = stop
            .upstream
            .map_or_else(CancellationToken::new, CancellationToken::child_token);
        if !f.chain.is_empty() {
            let plugin_stop = stop
                .upstream
                .map_or_else(|| upstream_cancel.clone(), Clone::clone);
            f.chain
                .during_call(std::sync::Arc::clone(&f.view), plugin_stop);
        }
        upstream_cancel
    }

    /// Opens the upstream call; `None` when `stop` abandoned it first.
    async fn open_upstream(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        prepared: &Prepared<E>,
        attempt: u16,
        cancel: &CancellationToken,
        stop: Stop<'_>,
    ) -> Option<Result<Opened<E>, litellm_ports::provider::UpstreamError>> {
        let call = self.call_upstream(
            f,
            target,
            (prepared, prepared.bridge.as_ref()),
            prepared.request.clone(),
            attempt,
            cancel,
        );
        if !stop.abort_open {
            return Some(call.await);
        }
        tokio::select! {
            biased;
            () = stop.token.cancelled() => None,
            result = call => Some(result),
        }
    }

    pub(super) async fn call_upstream(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        (prepared, bridge): (&Prepared<E>, Option<&TargetBridge>),
        request: E::Req,
        attempt: u16,
        cancel: &CancellationToken,
    ) -> Result<Opened<E>, litellm_ports::provider::UpstreamError> {
        let svc = &*self.svc;
        let view = DeploymentView {
            row: &prepared.row,
            captured_model: target.captured.as_deref(),
            base_url: &prepared.base,
            provider_params: &prepared.row.params.provider,
            flags: f
                .snapshot
                .catalog_for(prepared.row.owner_org)
                .and_then(|catalog| {
                    lookup(
                        catalog,
                        &prepared.row.provider,
                        &upstream_model_of(&prepared.row, target.captured.as_deref()),
                    )
                })
                .map(|entry| litellm_ports::provider::ModelFlags::of_catalog(&entry.capabilities)),
        };
        let span = tracing::info_span!(
            "provider.call",
            attempt,
            "gen_ai.operation.name" = gen_ai_operation(E::PROTOCOL),
            "gen_ai.provider.name" = %prepared.row.provider,
            "gen_ai.request.model" = %f.requested_name,
            "gen_ai.usage.input_tokens" = tracing::field::Empty,
            "gen_ai.usage.output_tokens" = tracing::field::Empty,
        );
        if let Some(bridge) = bridge {
            let ports = svc
                .providers
                .get(&ProviderId(prepared.row.provider.clone()))
                .ok_or_else(internal_failure)?;
            let shell = Call {
                request: (),
                deployment: &view,
                credentials: &prepared.credentials,
                timeouts: f.policy.timeouts,
                request_budget: f.deadline,
                cancel: cancel.clone(),
                span: &span,
                attempt_index: attempt,
                session_id: f.controls.session_id.as_deref(),
                client_headers: f.client_headers.clone(),
            };
            let call = bridge.call(ports, shell).ok_or_else(internal_failure)?;
            let outcome = within_request(f.request_id, call).await?;
            return bridge.open::<E>(outcome, f.streaming, &svc.effort, &svc.metrics);
        }
        let call = Call {
            request,
            deployment: &view,
            credentials: &prepared.credentials,
            timeouts: f.policy.timeouts,
            request_budget: f.deadline,
            cancel: cancel.clone(),
            span: &span,
            attempt_index: attempt,
            session_id: f.controls.session_id.as_deref(),
            client_headers: f.client_headers.clone(),
        };
        let invoked = svc
            .providers
            .get(&ProviderId(prepared.row.provider.clone()))
            .and_then(|ports| E::invoke(ports, call));
        match invoked {
            Some(future) => match within_request(f.request_id, future).await? {
                Outcome::Complete(resp, usage) if !f.streaming => {
                    span.record(
                        "gen_ai.usage.input_tokens",
                        usage.input_uncached.saturating_add(usage.cache_read),
                    );
                    span.record(
                        "gen_ai.usage.output_tokens",
                        usage.output_text.saturating_add(usage.output_reasoning),
                    );
                    Ok(Opened::Complete(resp, usage))
                }
                Outcome::Stream(stream) if f.streaming => Ok(Opened::Stream(stream)),
                Outcome::Complete(..) | Outcome::Stream(_) => Err(internal_failure()),
            },
            None => Err(internal_failure()),
        }
    }

    /// Settles an attempt that ended in an upstream failure on the ledger. The ticket is
    /// finished either way: a settlement that cannot be confirmed is logged and left to lease
    /// recovery, since the caller's failure handling must go on.
    #[allow(clippy::too_many_arguments)] // one failed attempt's facts, kept apart rather than boxed
    async fn settle_failed(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        ticket: Ticket,
        admitted: Admitted,
        deployment: &DeploymentRow,
        error: &litellm_ports::provider::UpstreamError,
        fallback: bool,
    ) {
        let detail = llm_detail(
            f.requested_group_id(),
            target.group,
            deployment.id,
            &deployment.provider,
            target.captured.as_deref(),
            Usage::default(),
        );
        let settled = async {
            let pricing =
                self.pricing(f, admitted.event_at, deployment, target.captured.as_deref());
            let proven_zero = self.proven_zero(deployment, target.captured.as_deref());
            let mut item = failed_item(admitted.op, error, &proven_zero, detail, &pricing.view())?;
            item.meta = self.event_meta(f, deployment, target.group, admitted, fallback);
            item.meta.error = Some(ErrorClass::Upstream(error.class));
            settle_with_retries(
                &*self.svc.admission,
                self.svc.cfg.settle_retries,
                ticket,
                vec![item],
                0,
            )
            .await
        }
        .await;
        if let Err(error) = settled {
            tracing::error!(event = "attempt_settlement_failed", %error);
        }
    }

    /// Settles an attempt whose upstream call a blocking plugin stopped: nothing proves that no
    /// generation happened, so the operation stays for the evidence rules (§8.7.1).
    pub(super) async fn settle_cancelled(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        ticket: Ticket,
        admitted: Admitted,
        deployment: &DeploymentRow,
        fallback: bool,
    ) {
        let detail = llm_detail(
            f.requested_group_id(),
            target.group,
            deployment.id,
            &deployment.provider,
            target.captured.as_deref(),
            Usage::default(),
        );
        let settled = async {
            let pricing =
                self.pricing(f, admitted.event_at, deployment, target.captured.as_deref());
            let mut item =
                settle_item_for_end(admitted.op, CallEnd::NoEvidence, detail, &pricing.view())
                    .map_err(|_| AppError::Internal("the cancelled attempt cannot be settled"))?;
            item.meta = self.event_meta(f, deployment, target.group, admitted, fallback);
            item.meta.error = Some(ErrorClass::Cancelled);
            settle_with_retries(
                &*self.svc.admission,
                self.svc.cfg.settle_retries,
                ticket,
                vec![item],
                0,
            )
            .await
        }
        .await;
        if let Err(error) = settled {
            tracing::error!(event = "attempt_settlement_failed", %error);
        }
    }

    pub(super) fn pricing(
        &self,
        f: &Frozen<E>,
        event_at: jiff::Timestamp,
        deployment: &DeploymentRow,
        captured: Option<&str>,
    ) -> OwnedPricing {
        // The adjustment is the one the call was bounded under: the instant its operation persists.
        let entry = f.snapshot.priced_entry(
            deployment,
            &upstream_model_of(deployment, captured),
            f.frozen.priced_at,
        );
        OwnedPricing::new(entry.as_ref(), event_at, f.price)
    }

    /// Steps 7–10 of a completed call: the plugin checks, the settlement (whose commit is what
    /// lets the response go out, step 9), the cache write after the commit, and the response.
    async fn finish(
        &self,
        f: Frozen<E>,
        row: &litellm_ports::config::ModelGroupRow,
        success: Success<E>,
        seen: &mut Observed,
    ) -> Result<CallResponse<E>, AppError> {
        let svc = &*self.svc;
        let Success {
            resp,
            usage,
            upstream,
            mut ticket,
            admitted,
            served,
            deployment,
            family,
            path,
            fallback,
            items,
        } = success;
        let items = match items {
            Some(items) => Ok(items),
            None => self
                .completion_item(&f, admitted, &deployment, served, &usage, fallback)
                .map(|item| vec![item]),
        };
        let items = match items {
            Ok(items) => items,
            Err(error) => {
                let target = ResolvedModel {
                    group: served,
                    captured: f.requested.captured.clone(),
                };
                self.settle_cancelled(&f, &target, ticket, admitted, &deployment, fallback)
                    .await;
                return Err(error);
            }
        };
        let mut items = items;
        attach_content(
            &*svc.content,
            &f.principal,
            f.controls.logging.redact,
            &f.body,
            &resp,
            admitted.op,
            &mut items,
        )
        .await;
        let cost = items
            .iter()
            .try_fold(Money::ZERO, |sum, item| sum.checked_add(item.cost.total))
            .ok();
        let mut headers = self.headers(&f, served, Some(deployment.id), fallback, &ticket, row);
        let tokens = tokens_of(&usage);
        let reusable = serde_json::to_value(&resp).ok();
        let checked = self
            .after_upstream(&f, resp, &mut ticket, admitted.key.attempt_index)
            .await;
        let cost = self.total_cost(&f, &ticket, (cost, admitted.key.attempt_index));
        headers.response_cost = cost;
        let final_resp = match checked {
            Ok(response) => response,
            Err(rejection) => {
                if let Err(error) = settle_with_retries(
                    &*svc.admission,
                    svc.cfg.settle_retries,
                    ticket,
                    items,
                    tokens,
                )
                .await
                {
                    tracing::error!(event = "rejected_call_settlement_failed", %error);
                }
                return Err(rejection);
            }
        };
        let produced = Produced {
            op: admitted.op,
            deployment: Some(deployment.id),
            usage: &usage,
        };
        let body = match self
            .seal(&f, final_resp, Some(family.as_str()), &mut ticket, produced)
            .await
        {
            Ok(body) => body,
            Err(error) => {
                if let Err(settle) = settle_with_retries(
                    &*svc.admission,
                    svc.cfg.settle_retries,
                    ticket,
                    items,
                    tokens,
                )
                .await
                {
                    tracing::error!(event = "unsaved_call_settlement_failed", error = %settle);
                }
                return Err(error);
            }
        };
        let keyed = self.keyed(&f);
        let influence = self.plugin_influence(&f);
        let request = self.cache_request(&f, &keyed, &influence, row);
        let controls = super::controls::cache_controls(&f.controls);
        let commit = Box::pin(async {
            let settled = settle_with_retries(
                &*svc.admission,
                svc.cfg.settle_retries,
                ticket,
                items,
                tokens,
            )
            .await?;
            settled
                .items
                .iter()
                .find(|settled| settled.op == admitted.op)
                .map(|settled| settled.outcome)
                .ok_or(AppError::Internal(
                    "the settlement does not name the operation",
                ))
        });
        self.store(
            &f,
            &request,
            &controls,
            reusable.as_ref(),
            &usage,
            &deployment,
            &path,
            served,
            commit,
        )
        .await?;
        self.observe_prompt_cache(&f, served, &deployment, &usage);
        self.note_session(
            &f,
            served,
            &row.name,
            cost.map(|cost| cost.amount()).unwrap_or_default(),
        );
        self.served_metrics(
            &f,
            &deployment,
            &usage,
            upstream,
            cost.map(|cost| cost.amount()),
        );
        seen.extra_tokens = extra_tokens(&usage);
        seen.labels = Some(self.labels(row, &deployment.provider));
        seen.tokens_in = usage.input_uncached.saturating_add(usage.cache_read);
        seen.tokens_out = usage.output_text.saturating_add(usage.output_reasoning);
        seen.cost = cost.map(|cost| cost.amount()).unwrap_or_default();
        seen.upstream = Some(upstream);
        Ok(CallResponse {
            status: 200,
            headers,
            body: ResponseBody::Complete(body),
        })
    }

    /// Commits the settlement and, when the result is reusable, writes it to the cache after
    /// the commit (§8.5): complete, no replayable provider state, not a bypassed request.
    #[allow(clippy::too_many_arguments)] // the cache entry's inputs, kept apart rather than boxed
    async fn store(
        &self,
        f: &Frozen<E>,
        request: &crate::cache::CacheRequest<'_>,
        controls: &crate::cache::CacheControls,
        reusable: Option<&serde_json::Value>,
        usage: &Usage,
        deployment: &DeploymentRow,
        path: &[ModelGroupId],
        served: ModelGroupId,
        commit: futures_util::future::BoxFuture<'_, Result<SettleOutcome, AppError>>,
    ) -> Result<SettleOutcome, AppError> {
        let Some(reusable) = reusable.filter(|value| !carries_opaque(value) && E::cacheable(value))
        else {
            return commit.await;
        };
        let entry = CachedResponse {
            provenance: CacheProvenance {
                requested_group: f.requested.group,
                served_group: served,
                deployment: deployment.id,
                authorized_groups: path.to_vec(),
                router_group: f.smart.as_ref().map(|state| state.router.id),
            },
            usage: usage.clone(),
            body: reusable.clone(),
            complete: true,
        };
        let outcome = self
            .svc
            .cache
            .store_after_commit(&f.principal, *request, controls, &entry, commit)
            .await?;
        if matches!(outcome, SettleOutcome::Applied { .. }) {
            self.store_semantic(f, request, controls, &entry).await;
        }
        Ok(outcome)
    }

    /// Writes the result to the semantic layer, under the embedding the lookup made. A request
    /// that was not embedded (no semantic policy, a subcall, a failed embedding) writes nothing.
    async fn store_semantic(
        &self,
        f: &Frozen<E>,
        request: &crate::cache::CacheRequest<'_>,
        controls: &crate::cache::CacheControls,
        entry: &CachedResponse,
    ) {
        let query = f
            .semantic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(query) = query {
            self.svc
                .semantic
                .store(&f.principal, *request, controls, &query, entry)
                .await;
        }
    }

    /// The response of a call as it goes to the client and into the store: this call's own
    /// identity, the opaque values wrapped with the family that issued them (a cache hit has none),
    /// and the save of the stored resource attached to the ticket, so that it commits with the
    /// settlement or not at all.
    pub(super) async fn seal(
        &self,
        f: &Frozen<E>,
        resp: E::Resp,
        family: Option<&str>,
        ticket: &mut Ticket,
        produced: Produced<'_>,
    ) -> Result<E::Resp, AppError> {
        let resp = self.identified(f, resp, family)?;
        self.attach_effects(f, &resp, ticket, produced).await?;
        Ok(resp)
    }

    /// `resp` restamped with this call's identity and wrapped with `family`'s provenance.
    pub(super) fn identified(
        &self,
        f: &Frozen<E>,
        mut resp: E::Resp,
        family: Option<&str>,
    ) -> Result<E::Resp, AppError> {
        if let Some(meta) = &f.meta {
            E::restamp(&mut resp, meta);
        }
        match family {
            Some(family) => self.wrap(f, resp, family),
            None => Ok(resp),
        }
    }

    /// Attaches the writes the settlement transaction makes for `resp` to `ticket`.
    pub(super) async fn attach_effects(
        &self,
        f: &Frozen<E>,
        resp: &E::Resp,
        ticket: &mut Ticket,
        produced: Produced<'_>,
    ) -> Result<(), AppError> {
        let Some(meta) = &f.meta else {
            return Ok(());
        };
        let effects = E::settle_effects(
            &self.svc,
            meta,
            Terminal {
                resp,
                op: produced.op,
                deployment: produced.deployment,
                group: f.requested.group,
                usage: produced.usage,
            },
        )
        .await?;
        effects.into_iter().for_each(|effect| ticket.attach(effect));
        Ok(())
    }

    /// The response for the client: the opaque values it carries are wrapped with the sealed
    /// provenance of the deployment family that issued them (§8.15).
    fn wrap(&self, f: &Frozen<E>, resp: E::Resp, family: &str) -> Result<E::Resp, AppError> {
        let mut value =
            serde_json::to_value(&resp).map_err(|_| AppError::Internal("response encoding"))?;
        let provenance = Provenance {
            domain: ContinuityDomain::ProviderFamily(family.to_owned()),
            team: f.principal.team,
            issued_at_ms: u64::try_from(self.svc.clock.now().as_millisecond()).unwrap_or(0),
        };
        if !wrap_response(&*self.svc.sealer, &provenance, &mut value) {
            return Ok(resp);
        }
        serde_json::from_value(value).map_err(|_| AppError::Internal("response encoding"))
    }
}

/// What a call produced, as the stored resource of its response records it.
pub(super) struct Produced<'a> {
    pub(super) op: litellm_domain::ids::OperationId,
    pub(super) deployment: Option<DeploymentId>,
    pub(super) usage: &'a Usage,
}

/// What an upstream call opened: the complete response, or the stream of one.
pub(super) enum Opened<E: CallEndpoint> {
    Complete(E::Resp, Usage),
    Stream(UpstreamStream<E::Chunk>),
}

/// What one attempt sends: the adapter's view of the deployment, its URL and credentials, and the
/// request.
pub(super) struct Prepared<E: CallEndpoint> {
    row: DeploymentRow,
    base: url::Url,
    credentials: litellm_ports::provider::ResolvedCredentials,
    pub(super) request: E::Req,
    pub(super) family: String,
    /// The chat request this attempt sends, when the adapter serves chat only (§7.5).
    pub(super) bridge: Option<TargetBridge>,
}

/// The provider that serves the Anthropic wire dialect of `cache_control` breakpoints.
const ANTHROPIC_PROVIDER: &str = "anthropic";
const OPENAI_PROVIDER: &str = "openai";
const OPENAI_API_HOST: &str = "api.openai.com";

/// How the deployment takes prompt-cache breakpoints, `None` when the gateway places none on its
/// requests: Anthropic's own API; OpenAI's own API for a model that takes the breakpoint (an
/// OpenAI-compatible third-party host is not assumed to speak the dialect).
fn breakpoint_dialect(
    row: &DeploymentRow,
    base: &url::Url,
    model: &str,
) -> Option<BreakpointDialect> {
    match row.provider.as_str() {
        ANTHROPIC_PROVIDER => Some(BreakpointDialect::Anthropic),
        OPENAI_PROVIDER
            if openai_takes_breakpoint(model)
                && base.host_str().is_some_and(|host| {
                    host == OPENAI_API_HOST || host.ends_with(&format!(".{OPENAI_API_HOST}"))
                }) =>
        {
            Some(BreakpointDialect::OpenAi)
        }
        _ => None,
    }
}

fn family_of(row: &DeploymentRow, base: &url::Url, captured: Option<&str>) -> String {
    signature_family(&DeploymentView {
        row,
        captured_model: captured,
        base_url: base,
        provider_params: &row.params.provider,
        flags: None,
    })
}

/// An adapter that has no port for the endpoint, or returned a stream for a non-streaming call.
pub(super) fn internal_failure() -> litellm_ports::provider::UpstreamError {
    litellm_ports::provider::UpstreamError {
        class: UpstreamErrorClass::Server,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Reports how an attempt ended to the router, which releases its in-flight count; a call
    /// on request credentials is not the shared deployment's health (E-T21-2).
    #[allow(clippy::too_many_arguments)] // one attempt's outcome, kept apart rather than boxed
    pub(super) fn report_attempt(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        in_flight: Option<InFlight>,
        probe: bool,
        latency: Duration,
        tokens: u64,
        failure: Option<AttemptFailure>,
    ) {
        let Some(in_flight) = in_flight else {
            return;
        };
        if f.controls.credentials.is_some() {
            drop(in_flight);
            return;
        }
        self.attempt_metrics(f, in_flight.deployment(), failure.as_ref());
        self.svc.router.observe(
            in_flight,
            AttemptOutcome {
                group: target.group,
                captured: target.captured.clone(),
                org: f.principal.org,
                probe,
                latency,
                tokens,
                failure,
            },
        );
    }

    /// The attempt counters of the deployment that answered and, for a failure, the upstream
    /// failure of the group that was asked.
    fn attempt_metrics(
        &self,
        f: &Frozen<E>,
        deployment: DeploymentId,
        failure: Option<&AttemptFailure>,
    ) {
        let Some(label) = self.deployment_label(f, deployment) else {
            return;
        };
        let metrics = &self.svc.service_metrics;
        let Some(failure) = failure else {
            metrics.deployment_attempt(&label, litellm_ports::telemetry::AttemptOutcome::Success);
            return;
        };
        metrics.deployment_attempt(&label, litellm_ports::telemetry::AttemptOutcome::Failure);
        let status_class = failure
            .status
            .map_or(StatusClass::ServerError, StatusClass::of);
        let labels = litellm_ports::telemetry::RequestLabels {
            org: label.org,
            model_group: label.model_group.clone(),
            provider: label.provider.clone(),
            surface: Surface::Call(E::PROTOCOL),
            tenant: litellm_ports::telemetry::TenantDims::default(),
        };
        metrics.upstream_failure(&labels, status_class);
    }

    fn deployment_label(&self, f: &Frozen<E>, deployment: DeploymentId) -> Option<DeploymentLabel> {
        let (row, group) = f.snapshot.deployment(f.principal.org, deployment)?;
        Some(DeploymentLabel {
            org: row.owner_org,
            model_group: group.to_owned(),
            provider: row.provider.clone(),
            deployment: row.id.to_string(),
        })
    }

    /// What a served call adds to the per-deployment latency and the cost and media counters.
    pub(super) fn served_metrics(
        &self,
        f: &Frozen<E>,
        deployment: &DeploymentRow,
        usage: &Usage,
        upstream: Duration,
        cost: Option<Decimal>,
    ) {
        let metrics = &self.svc.service_metrics;
        let Some(label) = self.deployment_label(f, deployment.id) else {
            return;
        };
        let output = usage.output_text.saturating_add(usage.output_reasoning);
        let per_token = output
            .to_f64()
            .filter(|tokens| *tokens > 0.0)
            .and_then(|tokens| Duration::try_from_secs_f64(upstream.as_secs_f64() / tokens).ok());
        if let Some(per_token) = per_token {
            metrics.latency_per_output_token(&label, per_token);
        }
        if cost.is_some_and(|cost| cost.is_zero()) {
            metrics.zero_cost_request(&label);
        }
        let (images, video_seconds) = media_generated(usage);
        if images > 0 {
            metrics.media_units(MEDIA_IMAGES_GENERATED, &label, images);
        }
        if video_seconds > 0 {
            metrics.media_units(MEDIA_VIDEO_SECONDS, &label, video_seconds);
        }
    }

    /// Whether the deployment accepts `stream_options`, which is how the gateway asks an
    /// OpenAI-shaped upstream for usage in the stream (§8.4); an upstream that does not takes the
    /// call as it is and settles on the adapter's estimate.
    fn takes_stream_options(
        &self,
        row: &DeploymentRow,
        base: &url::Url,
        target: &ResolvedModel,
    ) -> bool {
        self.svc
            .providers
            .get(&ProviderId(row.provider.clone()))
            .is_some_and(|ports| {
                ports
                    .provider()
                    .capabilities(&DeploymentView {
                        row,
                        captured_model: target.captured.as_deref(),
                        base_url: base,
                        provider_params: &row.params.provider,
                        flags: None,
                    })
                    .params
                    .supported
                    .contains("stream_options")
            })
    }

    /// The statuses the deployment's adapter declares as not billed (empty without an adapter).
    pub(super) fn proven_zero(
        &self,
        deployment: &DeploymentRow,
        captured: Option<&str>,
    ) -> std::collections::BTreeSet<u16> {
        let (Some(ports), Some(base)) = (
            self.svc
                .providers
                .get(&ProviderId(deployment.provider.clone())),
            deployment_url(deployment),
        ) else {
            return std::collections::BTreeSet::new();
        };
        ports.provider().proven_zero_statuses(&DeploymentView {
            row: deployment,
            captured_model: captured,
            base_url: &base,
            provider_params: &deployment.params.provider,
            flags: None,
        })
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// The output cap of a call to `target`: the frozen cap for the requested group, and for a
    /// fallback group that cap tightened again by the group's own capacity and default (§8.2).
    pub(super) fn output_cap_for(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
    ) -> Result<u64, AppError> {
        if !E::GENERATES {
            return Ok(0);
        }
        if target.group == f.requested.group {
            return Ok(f.max_output);
        }
        let rows = group_deployments(&f.snapshot, &f.principal, target.group);
        let capacity = context_capacity(&f.snapshot, &rows, target.captured.as_deref());
        let own = self.svc.admission.max_output(
            &f.principal,
            target.group,
            Some(f.max_output),
            capacity,
        )?;
        // Only what the gateway chose itself above the client's cap (a group default, a tier's
        // raise) is fitted to the fallback group; the client's cap is never lowered, since a group
        // that cannot produce it was skipped (`next_target`, user ruling 2026-12-06, ruling 97).
        Ok(own.min(f.max_output).max(f.requested_output.unwrap_or(0)))
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// The usage-event columns of an attempt on `deployment` (§8.4.1.4 row 8).
    pub(super) fn event_meta(
        &self,
        f: &Frozen<E>,
        deployment: &DeploymentRow,
        served: ModelGroupId,
        admitted: Admitted,
        fallback: bool,
    ) -> EventMeta {
        let attempt = admitted.key.attempt_index;
        EventMeta {
            mock: false,
            controls_used: f.controls_used.clone(),
            credential_source: Some(
                if f.controls.credentials.is_some() {
                    "request"
                } else {
                    "deployment"
                }
                .to_owned(),
            ),
            routing_decision: Some(routing_decision_json(
                f,
                served,
                deployment.id,
                (attempt, fallback),
            )),
            trace: f.trace,
            timeline: admitted.dispatched.map(|dispatched| Timeline {
                received: f.received,
                admitted: admitted.event_at,
                dispatched,
                first_token: admitted.first_token,
                completed: self.svc.clock.now(),
            }),
            error: None,
            payload: None,
            agent: f.principal.agent_attribution(),
        }
    }

    /// The settlement item of a completed call, priced under the call's frozen snapshot.
    #[allow(clippy::too_many_arguments)] // one completed attempt's facts, kept apart rather than boxed
    pub(super) fn completion_item(
        &self,
        f: &Frozen<E>,
        admitted: Admitted,
        deployment: &DeploymentRow,
        served: ModelGroupId,
        usage: &Usage,
        fallback: bool,
    ) -> Result<litellm_ports::billing::SettleItem, AppError> {
        let bounded;
        let usage = if E::settles_at_bound(usage) {
            let bound = self.bound_over(
                &f.snapshot,
                &f.frozen,
                f.price,
                std::slice::from_ref(deployment),
                f.requested.captured.as_deref(),
            );
            bounded = match bound.unboundable {
                None => E::at_bound(usage.clone(), &bound.bound),
                Some(_) => usage.clone(),
            };
            &bounded
        } else {
            usage
        };
        let pricing = self.pricing(
            f,
            admitted.event_at,
            deployment,
            f.requested.captured.as_deref(),
        );
        let detail = llm_detail(
            f.requested_group_id(),
            served,
            deployment.id,
            &deployment.provider,
            f.requested.captured.as_deref(),
            usage.clone(),
        );
        let mut item = settle_item_for_end(admitted.op, completed(usage), detail, &pricing.view())
            .map_err(|_| AppError::Internal("the completed call cannot be settled"))?;
        item.meta = self.event_meta(f, deployment, served, admitted, fallback);
        let own_credential = matches!(byok(&f.controls, deployment), Ok(None));
        item.free_quota = own_credential
            .then(|| {
                claim_for(
                    pricing.view().prices,
                    usage,
                    deployment.credential_id,
                    &upstream_model_of(deployment, f.requested.captured.as_deref()),
                    admitted.event_at,
                )
            })
            .flatten();
        Ok(item)
    }
}

/// The `routing_decision` column of an attempt's usage event: where the attempt went and, for a
/// call a smart router routed, the router's own decision (§8.24.1).
pub(super) fn routing_decision_json<E: CallEndpoint>(
    f: &Frozen<E>,
    served: ModelGroupId,
    deployment: DeploymentId,
    (attempt, fallback): (u16, bool),
) -> serde_json::Value {
    let mut value = serde_json::json!({
        "served_group": served.to_string(),
        "deployment": deployment.to_string(),
        "attempt": attempt,
        "fallback": fallback,
    });
    let decision = f.smart.as_ref().and_then(|state| state.decision.as_ref());
    if let (Some(decision), Some(object)) = (decision, value.as_object_mut())
        && let Ok(serde_json::Value::Object(routed)) = serde_json::to_value(decision)
    {
        object.extend(routed);
    }
    value
}
