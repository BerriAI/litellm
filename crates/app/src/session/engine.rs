//! The session engine (design §4.2 Session shape, §8.18.5): it authenticates and routes the
//! session like a call, holds the session's rpm and concurrency permit, arms a billable window
//! for turn 0 before it connects the upstream, and from then on settles each window in the
//! transaction that arms the next one. Every way a session can end converges on [`Driver::finish`]
//! or [`Driver::refused`], the two places that close the upstream and settle the open window.

use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::{Resolution, ResolvedModel};
use litellm_domain::billing::{
    CallEnd, OperationRole, PartialEvidence, PartialReason, SafetyFactor, SettlementBasis,
    SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::bound::{PRICE_REQUIRED, Unboundable, UpperBound};
use litellm_domain::cost::meter::{InputUnit, Meter};
use litellm_domain::cost::price::{Adjustments, Price, Prices, When};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::RequestId;
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::timeouts::RequestBudget;
use litellm_domain::session::limits::{
    LimitHit, SessionLimits, SessionProgress, check, window_expired,
};
use litellm_domain::session::settle::{Finding, Situation, WindowFacts, disposition};
use litellm_domain::session::turn_bound::{
    TurnCtx, gateway_metered, transcription_bound, window_seconds,
};
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::billing::{AdmittedOp, OperationKey, SettleItem};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{DeploymentView, ProviderId, upstream_model_of};
use litellm_ports::session::{ClientFrameBytes, SessionOpen, UpstreamEvents, UpstreamSession};
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use super::{
    ClientFrameKind, ClientSocket, SessionEnd, SessionEndpoint, SessionInbound, SessionOverrides,
    SessionSummary, TranscriptionCheck, TranscriptionCx, TurnObservation, UpstreamEventKind,
};
use crate::admission::{AdmissionFailure, AdmissionShape, CallPlan, NotArmed, PlannedOp, Ticket};
use crate::auth::{Principal, resolve_requested_model};
use crate::billing::{
    Pricing, settle_item_at_reservation, settle_item_for_end, settle_item_partial,
};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::{
    PipelineServices, charge_of, deployment_url, price_version, settle_with_retries, zero_bound,
};
use crate::router::{
    AttemptFailure, AttemptOutcome, DeploymentNeeds, InFlight, RouteDecision, RouteRequest,
    RoutingControls, group_row,
};
use litellm_domain::usage::detail::EndpointFamily;
use litellm_ports::provider::Protocol;

/// A declared transcription model the catalog has no entry for (ruling 132, ruling 71).
const TRANSCRIPTION_UNPRICED: Unboundable = Unboundable {
    unit: "transcription",
    reason: PRICE_REQUIRED,
};

/// The dearest transcription bound of one window over the declared transcription models, each
/// under its own catalog entry (ruling 132); `None` when none is declared. A model whose
/// transcription is unpriced refuses the window (`PRICE_REQUIRED`).
fn dearest_transcription(
    ctx: &TurnCtx<'_>,
    tables: &BTreeMap<String, (Prices, Adjustments)>,
    price: &PriceVersion,
) -> Result<Option<UpperBound>, Unboundable> {
    tables
        .values()
        .try_fold(None, |dearest: Option<UpperBound>, (prices, adjustments)| {
            let bound = transcription_bound(ctx, prices, adjustments, price)?;
            Ok(Some(match dearest {
                Some(held) if held.amount >= bound.amount => held,
                _ => bound,
            }))
        })
}

/// The `code` of the error event a session that reached a limit ends with (§6.5); the limit is
/// in the summary and the message.
pub const SESSION_LIMIT_CODE: &str = "session_limit_reached";

/// Settings of the session engine (`[realtime]`, plan Task 27 wires them).
#[derive(Debug, Clone, Copy)]
pub struct SessionConfig {
    pub limits: SessionLimits,
    /// The most audio tokens one second of input amounts to (§8.18.5.3).
    pub audio_tokens_per_second: u64,
    /// Bytes of input audio per second, to turn forwarded bytes into seconds.
    pub audio_bytes_per_second: u64,
    /// Bytes of output audio per token, to turn forwarded output into tokens (§8.18.5.4).
    pub output_audio_bytes_per_token: u64,
    pub safety_factor: SafetyFactor,
    /// How long routing and the upstream connect may take.
    pub connect_budget: Duration,
}

impl Default for SessionConfig {
    fn default() -> SessionConfig {
        SessionConfig {
            limits: SessionLimits::default(),
            audio_tokens_per_second: 20,
            audio_bytes_per_second: 48_000,
            output_audio_bytes_per_token: 2_400,
            safety_factor: SafetyFactor::DEFAULT,
            connect_budget: Duration::from_secs(30),
        }
    }
}

pub struct SessionPipeline<S: SessionEndpoint, A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
    cfg: SessionConfig,
    check: Arc<dyn TranscriptionCheck>,
    marker: PhantomData<fn() -> S>,
}

/// The facts of the window being billed.
#[derive(Default)]
struct Window {
    opened: Option<Instant>,
    facts: WindowFacts,
    /// Usage a turn reported apart from its end (Gemini `usageMetadata`).
    observed: Option<Usage>,
    /// The usage that ended the turn.
    usage: Option<Usage>,
    transcription: Option<Usage>,
    audio_in_bytes: u64,
    /// The seconds of audio the provider sent itself for a response the client started in this
    /// window (`Live::injected_audio_seconds`, or zero).
    injected_audio_seconds: u64,
    audio_out_bytes: u64,
    text_messages: u64,
}

impl Window {
    fn opened_now() -> Window {
        Window {
            opened: Some(Instant::now()),
            ..Window::default()
        }
    }
}

/// An open session: everything `open` resolved and acquired.
struct Live {
    principal: Arc<Principal>,
    request_id: RequestId,
    requested: ResolvedModel,
    deployment: DeploymentRow,
    overrides: SessionOverrides,
    price: PriceVersion,
    prices: Prices,
    adjustments: Adjustments,
    /// The instant the session's prices were resolved at (its open): every window is bounded and
    /// settled under them, and records it.
    priced_at: jiff::Timestamp,
    context_tokens: Option<u64>,
    /// The catalog entry of each declared transcription model (ruling 132), which prices the
    /// transcription a conversation window reports.
    transcription_tables: BTreeMap<String, (Prices, Adjustments)>,
    /// The transcription model the last forwarded `session.update` named.
    transcription_model: Option<String>,
    bound: UpperBound,
    unboundable: Option<Unboundable>,
    upstream: Option<UpstreamSession>,
    in_flight: Option<InFlight>,
    probe: bool,
    session: Option<Ticket>,
    turn: Option<Ticket>,
    part: u32,
    window: Window,
    started: Instant,
    last_activity: Instant,
    settled_turns: u32,
    /// Committed inputs whose transcription has not been reported yet, for a check that inspects.
    held_responses: u32,
    /// The audio the provider declares it sends itself for a `response.create` that comes before
    /// any client audio (`RealtimeProvider::injected_response_audio_seconds`).
    injected_audio_seconds: u64,
    /// The client sent audio in this session: the provider sends no more audio of its own.
    client_audio_seen: bool,
}

/// How a session is closed out.
#[derive(Debug, Clone, Copy)]
enum Close {
    ClientGone,
    UpstreamEnded,
    Limit(LimitHit),
    Shutdown,
}

impl<S: SessionEndpoint, A: ApiAuthentication + 'static> SessionPipeline<S, A> {
    pub fn new(
        svc: Arc<PipelineServices<A>>,
        cfg: SessionConfig,
        check: Arc<dyn TranscriptionCheck>,
    ) -> SessionPipeline<S, A> {
        SessionPipeline {
            svc,
            cfg,
            check,
            marker: PhantomData,
        }
    }

    /// Runs one session to its end. A session that cannot be opened (authentication, routing,
    /// admission of its first window, the upstream connect) tells the client in an error event,
    /// leaves nothing reserved and returns the error.
    pub async fn run(
        &self,
        inbound: SessionInbound,
        mut client: ClientSocket,
    ) -> Result<SessionSummary, AppError> {
        let span = tracing::info_span!("session", request_id = %inbound.request_id);
        async {
            match self.open(&inbound).await {
                Ok(live) => {
                    let cancel = inbound.cancel.clone();
                    Ok(self.drive(live, &mut client, cancel).await)
                }
                Err(error) => {
                    tracing::warn!(event = "session_refused", %error);
                    let frame = S::error_frame(error_code(&error), &error.client_message());
                    if client.outgoing.send(frame).await.is_err() {
                        tracing::debug!(event = "session_client_gone_before_open");
                    }
                    Err(error)
                }
            }
        }
        .instrument(span)
        .await
    }

    async fn open(&self, inbound: &SessionInbound) -> Result<Live, AppError> {
        let svc = &*self.svc;
        let principal = svc
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
        svc.admission
            .gate(&principal, AdmissionShape::SESSION)
            .await?;
        let name = S::model(&inbound.query).ok_or_else(|| AppError::InvalidRequest {
            reason: "the session needs a model".to_owned(),
        })?;
        let snapshot = svc.snapshot.load();
        let requested = match resolve_requested_model(&snapshot, &principal, name) {
            Resolution::Resolved(resolved) => resolved,
            Resolution::Unavailable(group) => return Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => return Err(AppError::ModelNotFound),
        };
        group_row(&snapshot, &principal, requested.group)
            .and_then(|row| row.settings.as_ref())
            .ok_or(AppError::ModelNotFound)?;
        let price = price_version(&snapshot)?;
        let decision = self.route(&principal, &requested).await?;
        let (deployment, in_flight, probe) =
            (decision.deployment, decision.in_flight, decision.probe);
        let overrides = S::session_overrides(&deployment, &inbound.query);
        if overrides.transcription_only && !S::SERVES_TRANSCRIPTION {
            return Err(AppError::InvalidRequest {
                reason: "the model serves transcription sessions only, on the realtime wire"
                    .to_owned(),
            });
        }
        // A missing realtime port fails the connect; the bound is never used then.
        let injected_audio_seconds = svc
            .providers
            .get(&ProviderId(deployment.provider.clone()))
            .and_then(|ports| ports.families.realtime.as_ref())
            .map_or(0, |provider| provider.injected_response_audio_seconds());
        let priced_at = self.svc.clock.now();
        let entry = snapshot.priced_entry(
            &deployment,
            &upstream_model_of(&deployment, requested.captured.as_deref()),
            priced_at,
        );
        let prices = entry
            .as_ref()
            .map(|e| e.lowered.prices.clone())
            .unwrap_or_default();
        let adjustments = entry
            .as_ref()
            .map(|e| e.lowered.adjustments.clone())
            .unwrap_or_default();
        let context_tokens = entry.as_ref().and_then(|e| e.capabilities.max_input_tokens);
        let transcription_tables = deployment
            .params
            .realtime_transcription_models
            .iter()
            .map(|model| {
                snapshot
                    .priced_entry(&deployment, model, priced_at)
                    .map(|e| (model.clone(), (e.lowered.prices, e.lowered.adjustments)))
                    .ok_or(AdmissionFailure::Unboundable(TRANSCRIPTION_UNPRICED))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let mut live = Live {
            request_id: inbound.request_id,
            principal,
            requested,
            deployment,
            overrides,
            price,
            prices,
            adjustments,
            priced_at,
            context_tokens,
            transcription_tables,
            transcription_model: None,
            bound: zero_bound(price),
            unboundable: None,
            upstream: None,
            in_flight: Some(in_flight),
            probe,
            session: None,
            turn: None,
            part: 0,
            window: Window::opened_now(),
            started: Instant::now(),
            last_activity: Instant::now(),
            settled_turns: 0,
            held_responses: 0,
            injected_audio_seconds,
            client_audio_seen: false,
        };
        self.start(&mut live, inbound).await?;
        Ok(live)
    }

    async fn route(
        &self,
        principal: &Principal,
        requested: &ResolvedModel,
    ) -> Result<RouteDecision, AppError> {
        let svc = &*self.svc;
        let now_ms = u64::try_from(svc.clock.now().as_millisecond()).unwrap_or(0);
        let budget_ms = u64::try_from(self.cfg.connect_budget.as_millis()).unwrap_or(u64::MAX);
        let controls = RoutingControls {
            deployment_id: None,
            needs: DeploymentNeeds {
                family: Some(EndpointFamily::Realtime),
                ..DeploymentNeeds::default()
            },
        };
        let excluded = BTreeSet::new();
        let resources = crate::resources::ResourceRefSet::default();
        let request = RouteRequest {
            principal,
            group: requested.clone(),
            protocol: Protocol::Chat,
            controls: &controls,
            continuity: None,
            origin: None,
            affinity: None,
            estimated_tokens: 0,
            budget: RequestBudget {
                deadline_ms: now_ms.saturating_add(budget_ms),
            },
            tags: Vec::new(),
            user_agent: None,
            region: None,
            excluded: &excluded,
            resources: &resources,
            lar1: None,
        };
        Ok(svc.router.route(&request).await?)
    }

    /// Acquires the session's permit, arms window 0 and connects the upstream, in that order:
    /// the upstream is never connected without a committed intent to bill (§8.18.5.2).
    async fn start(&self, live: &mut Live, inbound: &SessionInbound) -> Result<(), AppError> {
        let svc = &*self.svc;
        let session_plan = self.plan(live, Vec::new(), 0);
        let session = svc
            .admission
            .admit(&live.principal, AdmissionShape::SESSION, session_plan)
            .await?;
        live.session = Some(session);
        self.bound_turn(live);
        let plan = self.turn_plan(live, 0);
        match svc
            .admission
            .arm(&live.principal, AdmissionShape::TURN, plan)
            .await
        {
            Ok(turn) => live.turn = Some(turn),
            Err(failure) => {
                self.release_session(live).await;
                return Err(failure.into());
            }
        }
        if let Err(error) = self.connect(live, inbound).await {
            self.abort_start(live).await;
            return Err(error);
        }
        Ok(())
    }

    async fn connect(&self, live: &mut Live, inbound: &SessionInbound) -> Result<(), AppError> {
        let svc = &*self.svc;
        let ports = svc
            .providers
            .get(&ProviderId(live.deployment.provider.clone()))
            .ok_or(AppError::Internal(
                "the realtime provider is not registered",
            ))?;
        let provider = ports
            .families
            .realtime
            .clone()
            .ok_or(AppError::Internal("the deployment has no realtime port"))?;
        let base = deployment_url(&live.deployment)
            .ok_or(AppError::Internal("the deployment has no base url"))?;
        let credentials = svc.credentials.resolve(&live.deployment, None).await?;
        let view = DeploymentView {
            row: &live.deployment,
            captured_model: live.requested.captured.as_deref(),
            base_url: &base,
            provider_params: &live.deployment.params.provider,
            flags: None,
        };
        let open = SessionOpen {
            query: inbound.query.clone(),
            max_response_output_tokens: live.deployment.params.max_response_output_tokens,
            cancel: inbound.cancel.clone(),
        };
        let mut upstream = provider
            .connect(&view, &credentials, open)
            .await
            .map_err(AppError::Upstream)?;
        if let Some(frame) = S::session_setup(&live.overrides)
            && let Err(error) = upstream.sink.send(ClientFrameBytes(frame)).await
        {
            upstream.close().await;
            return Err(AppError::Upstream(error));
        }
        live.upstream = Some(upstream);
        Ok(())
    }

    /// A start that failed after window 0 was armed: the window was never used, so it settles as
    /// not invoked, and the permit is released.
    async fn abort_start(&self, live: &mut Live) {
        let Some(item) = self.item(
            live,
            SettlementBasis::ProvenZero,
            serde_json::json!({
                "ending": "connect_failed",
            }),
        ) else {
            return;
        };
        self.settle_turn(live, vec![item], 0).await;
        self.release_session(live).await;
        self.observe(live, Some(UpstreamErrorClass::Connection));
    }

    async fn release_session(&self, live: &mut Live) {
        if let Some(ticket) = live.session.take() {
            self.settle_ticket(ticket, Vec::new(), 0).await;
        }
    }

    fn observe(&self, live: &mut Live, failure: Option<UpstreamErrorClass>) {
        let Some(in_flight) = live.in_flight.take() else {
            return;
        };
        self.svc.router.observe(
            in_flight,
            AttemptOutcome {
                group: live.requested.group,
                captured: live.requested.captured.clone(),
                org: live.principal.org,
                probe: live.probe,
                latency: live.started.elapsed(),
                tokens: 0,
                failure: failure.map(|class| AttemptFailure {
                    status: None,
                    class,
                }),
            },
        );
    }

    /// The bound of a window: the endpoint's rule over the deployment's catalog entry. A window
    /// with a meter the entry does not price (`price_required`) or that cannot be bounded
    /// (`bound_required`) is refused under every scope; a gateway-metered window that cannot be
    /// bounded only by a hard-budget scope.
    fn bound_turn(&self, live: &mut Live) {
        let ctx = TurnCtx {
            prices: &live.prices,
            adjustments: &live.adjustments,
            at: self.svc.clock.now(),
            context_tokens: live.context_tokens,
            max_turn_window: self.cfg.limits.max_turn_window,
            audio_tokens_per_second: self.cfg.audio_tokens_per_second,
            max_output_tokens: live.overrides.max_response_output_tokens,
            transcription: live.overrides.transcription_only,
            injected_audio_seconds: live.injected_audio_seconds,
        };
        let bounded = S::turn_bound(&ctx, &live.price).and_then(|bound| {
            let transcription = dearest_transcription(&ctx, &live.transcription_tables, &live.price)?;
            match transcription {
                Some(extra) if !live.overrides.transcription_only => bound.checked_plus(&extra),
                _ => Ok(bound),
            }
        });
        match bounded {
            Ok(bound) => {
                live.bound = bound;
                live.unboundable = None;
            }
            Err(reason) => {
                live.bound = zero_bound(live.price);
                live.unboundable = Some(reason);
            }
        }
    }

    fn plan(&self, live: &Live, ops: Vec<PlannedOp>, max_output: u64) -> CallPlan {
        CallPlan {
            captured_model: None,
            served_group: live.requested.group,
            deployment: Some(live.deployment.id),
            provider: Some(live.deployment.provider.clone()),
            tags: Vec::new(),
            requested_class: None,
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            input: InputTokens {
                uncached: live.context_tokens.unwrap_or(0),
                cache_read: 0,
            },
            max_output,
            unboundable: live.unboundable,
            n: 1,
            ops,
            admit_effects: Vec::new(),
        }
    }

    /// The plan of window `part` (`part_index` is the window's number in the session, §8.18.5.2).
    fn turn_plan(&self, live: &Live, part: u32) -> CallPlan {
        let key = OperationKey {
            request_id: live.request_id,
            attempt_index: 0,
            part_index: part,
            slot: Slot::PRIMARY,
        };
        let op = PlannedOp {
            key,
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(live.requested.group),
            contract: SettlementContract::Metered,
            charge: charge_of(Some(&live.deployment)),
            bound: live.bound.clone(),
            priced_at: live.priced_at,
        };
        self.plan(
            live,
            vec![op],
            live.overrides.max_response_output_tokens.unwrap_or(0),
        )
    }

    async fn drive(
        &self,
        live: Live,
        client: &mut ClientSocket,
        cancel: CancellationToken,
    ) -> SessionSummary {
        let mut driver = Driver {
            pipe: self,
            live,
            out: client.outgoing.clone(),
        };
        let mut events = driver.take_events();
        let end = loop {
            let wake = driver.next_wake();
            let ended = tokio::select! {
                biased;
                () = cancel.cancelled() => Some(driver.finish(Close::Shutdown).await),
                frame = client.incoming.recv() => match frame {
                    None => Some(driver.finish(Close::ClientGone).await),
                    Some(frame) => driver.on_client(frame).await,
                },
                event = events.next() => match event {
                    None | Some(Err(_)) => Some(driver.finish(Close::UpstreamEnded).await),
                    Some(Ok(event)) => driver.on_upstream(event).await,
                },
                () = tokio::time::sleep_until(wake) => driver.on_timer().await,
            };
            if let Some(end) = ended {
                break end;
            }
        };
        SessionSummary {
            turns: driver.live.settled_turns,
            end,
        }
    }

    /// The settlement item of the open window of `live` on `basis`; `None` when the window has no
    /// operation or cannot be priced (logged).
    fn item(
        &self,
        live: &Live,
        basis: SettlementBasis,
        evidence: serde_json::Value,
    ) -> Option<SettleItem> {
        self.item_on(live, self.observation(live), basis, evidence)
    }

    /// The item of a transcription-only window that ended from the gateway side without usage:
    /// estimated on the seconds the window was open, measured by the gateway and capped at the
    /// seconds its bound reserved (user ruling 2026-12-04).
    fn wall_clock_item(&self, live: &Live, evidence: serde_json::Value) -> Option<SettleItem> {
        let open = live
            .window
            .opened
            .map_or(Duration::ZERO, |opened| opened.elapsed());
        let observation = TurnObservation {
            usage: None,
            transcription: None,
            audio_in_seconds: window_seconds(open)
                .min(window_seconds(self.cfg.limits.max_turn_window)),
            ..self.observation(live)
        };
        self.item_on(
            live,
            observation,
            SettlementBasis::ContractEstimated,
            evidence,
        )
    }

    fn item_on(
        &self,
        live: &Live,
        mut observation: TurnObservation,
        basis: SettlementBasis,
        evidence: serde_json::Value,
    ) -> Option<SettleItem> {
        let ticket = live.turn.as_ref()?;
        let admitted = ticket.operations().first()?;
        // A conversation window's input transcription bills under the transcription model's own
        // catalog entry, not the session model's (ruling 132).
        let transcription = if live.overrides.transcription_only {
            None
        } else {
            observation.transcription.take()
        };
        let item = self.window_item(live, observation, basis, evidence, admitted)?;
        let Some(usage) = transcription.filter(|_| {
            matches!(
                basis,
                SettlementBasis::Authoritative | SettlementBasis::ContractEstimated
            )
        }) else {
            return Some(item);
        };
        Some(self.with_transcription(live, item, &usage, admitted))
    }

    /// `item` with the cost of `usage` under the transcription model the session named. A
    /// transcription the gateway cannot price that way (no model named, or a meter the model's
    /// entry does not price) settles the window at its reservation, which bounded the dearest
    /// declared model (ruling 132, user ruling 2026-12-05).
    fn with_transcription(
        &self,
        live: &Live,
        mut item: SettleItem,
        usage: &Usage,
        admitted: &AdmittedOp,
    ) -> SettleItem {
        let model = live.transcription_model.as_deref();
        let table = model.and_then(|model| live.transcription_tables.get(model));
        let cost = table.and_then(|(prices, adjustments)| {
            let ctx = PricingContext {
                at: admitted.event_at,
                explicit_cache: false,
                price_version: live.price,
            };
            apply(prices, adjustments, usage, &ctx).ok()
        });
        let merged = cost.filter(|cost| cost.is_complete()).and_then(|cost| {
            let total = item.cost.total.checked_add(cost.total).ok()?;
            item.cost.total = total;
            item.cost.lines.extend(cost.lines);
            Some(())
        });
        if merged.is_some() {
            let evidence = item.evidence.take().unwrap_or(serde_json::Value::Null);
            item.evidence = Some(serde_json::json!({
                "window": evidence,
                "transcription": {"model": model, "usage": usage},
            }));
            return item;
        }
        tracing::warn!(event = "session_transcription_unpriced", model = ?model);
        let pricing = Pricing {
            prices: &live.prices,
            adjustments: &live.adjustments,
            ctx: PricingContext {
                at: admitted.event_at,
                explicit_cache: false,
                price_version: live.price,
            },
        };
        settle_item_at_reservation(
            admitted.id,
            item.usage_detail,
            &pricing,
            Some(serde_json::json!({"transcription_unpriced": {"model": model}})),
        )
    }

    fn window_item(
        &self,
        live: &Live,
        observation: TurnObservation,
        basis: SettlementBasis,
        evidence: serde_json::Value,
        admitted: &AdmittedOp,
    ) -> Option<SettleItem> {
        let pricing = Pricing {
            prices: &live.prices,
            adjustments: &live.adjustments,
            ctx: PricingContext {
                at: admitted.event_at,
                explicit_cache: false,
                price_version: live.price,
            },
        };
        let metered = S::turn_meter(&observation);
        let detail = |usage: Usage| UsageDetail::Llm {
            requested_group: live.requested.group,
            served_group: live.requested.group,
            deployment: live.deployment.id,
            provider: live.deployment.provider.clone(),
            captured_model: live.requested.captured.clone(),
            usage,
            cache_hit: false,
        };
        let built = match basis {
            SettlementBasis::Authoritative => settle_item_for_end(
                admitted.id,
                CallEnd::CompletedWithUsage,
                detail(metered.usage),
                &pricing,
            ),
            SettlementBasis::ContractEstimated => settle_item_for_end(
                admitted.id,
                CallEnd::CompletedEstimated,
                detail(metered.usage),
                &pricing,
            ),
            SettlementBasis::ProvenZero => settle_item_for_end(
                admitted.id,
                CallEnd::NotInvoked,
                detail(Usage::estimated()),
                &pricing,
            ),
            SettlementBasis::Unknown => settle_item_for_end(
                admitted.id,
                CallEnd::NoEvidence,
                detail(Usage::estimated()),
                &pricing,
            ),
            SettlementBasis::PartialEvidence => {
                let forwarded =
                    live.window.audio_out_bytes / self.cfg.output_audio_bytes_per_token.max(1);
                settle_item_partial(
                    admitted.id,
                    PartialEvidence {
                        observed_input: live.window.observed.as_ref().map(input_tokens),
                        forwarded_output: forwarded,
                        safety_factor: self.cfg.safety_factor,
                        reason: PartialReason::ClientCancelled,
                    },
                    self.estimated_input(live),
                    detail(Usage::estimated()),
                    &pricing,
                )
            }
        };
        match built {
            Ok(mut item) => {
                item.evidence = Some(match item.evidence.take() {
                    Some(partial) => serde_json::json!({"partial": partial, "session": evidence}),
                    None => evidence,
                });
                Some(item)
            }
            Err(error) => {
                tracing::warn!(event = "session_window_settled_at_reservation", %error);
                Some(settle_item_at_reservation(
                    admitted.id,
                    detail(Usage::estimated()),
                    &pricing,
                    Some(evidence),
                ))
            }
        }
    }

    /// The input tokens of a window that was cut: the forwarded input audio and the audio the
    /// provider sent itself, at the audio rate.
    fn estimated_input(&self, live: &Live) -> u64 {
        (live.window.audio_in_bytes / self.cfg.audio_bytes_per_second.max(1))
            .saturating_add(live.window.injected_audio_seconds)
            .saturating_mul(self.cfg.audio_tokens_per_second)
    }

    fn observation(&self, live: &Live) -> TurnObservation {
        let w = &live.window;
        let priced = |meter: Meter| {
            live.prices
                .get(&Price::online(meter, When::default()))
                .is_some()
        };
        let audio_in_seconds = w
            .audio_in_bytes
            .div_ceil(self.cfg.audio_bytes_per_second.max(1))
            .saturating_add(w.injected_audio_seconds);
        let metered = gateway_metered(&live.prices);
        TurnObservation {
            usage: w.usage.clone().or_else(|| w.observed.clone()),
            transcription: w.transcription.clone(),
            audio_in_seconds,
            audio_in_tokens: audio_in_seconds.saturating_mul(self.cfg.audio_tokens_per_second),
            bills_audio_seconds: live.overrides.transcription_only || metered,
            text_messages: w.text_messages,
            bills_text_messages: priced(Meter::Input(InputUnit::TextMessage)),
            gateway_metered: metered,
        }
    }

    /// Settles the open window with `items`; a failure is logged, the session is over anyway.
    async fn settle_turn(&self, live: &mut Live, items: Vec<SettleItem>, tokens: u64) {
        if let Some(ticket) = live.turn.take() {
            self.settle_ticket(ticket, items, tokens).await;
        }
    }

    async fn settle_ticket(&self, ticket: Ticket, items: Vec<SettleItem>, tokens: u64) {
        if let Err(error) = settle_with_retries(
            &*self.svc.admission,
            self.svc.cfg.settle_retries,
            ticket,
            items,
            tokens,
        )
        .await
        {
            tracing::error!(event = "session_settlement_failed", %error);
        }
    }
}

/// The tokens a usage reports on the input side.
fn input_tokens(usage: &Usage) -> u64 {
    usage.prompt_total().unwrap_or(u64::MAX)
}

/// The tokens a usage amounts to, as the rate limiter counts them.
fn tokens_of(usage: &Usage) -> u64 {
    [
        usage.input_uncached,
        usage.cache_read,
        usage.cache_write_5m,
        usage.cache_write_1h,
        usage.cache_write_12h,
        usage.output_text,
        usage.output_reasoning,
        usage.audio_in,
        usage.audio_out,
    ]
    .into_iter()
    .fold(0, u64::saturating_add)
}

pub(super) fn error_code(error: &AppError) -> &'static str {
    match error {
        AppError::Admission(AdmissionFailure::BudgetExceeded { .. }) => "insufficient_quota",
        AppError::Admission(AdmissionFailure::RateLimited(_)) => "rate_limit_exceeded",
        AppError::Admission(AdmissionFailure::Unboundable(_)) => "cost_unbounded",
        AppError::Auth(_) => "invalid_api_key",
        AppError::ModelNotFound | AppError::ModelUnavailable { .. } => "model_not_found",
        AppError::InvalidRequest { .. } => "invalid_request_error",
        _ => "server_error",
    }
}

fn failure_code(failure: &AdmissionFailure) -> &'static str {
    match failure {
        AdmissionFailure::BudgetExceeded { .. } => "insufficient_quota",
        AdmissionFailure::RateLimited(_) => "rate_limit_exceeded",
        _ => "server_error",
    }
}

/// The running half of a session: the open session, and where the client's frames go.
struct Driver<'a, S: SessionEndpoint, A: ApiAuthentication> {
    pipe: &'a SessionPipeline<S, A>,
    live: Live,
    out: mpsc::Sender<Bytes>,
}

impl<S: SessionEndpoint, A: ApiAuthentication + 'static> Driver<'_, S, A> {
    fn take_events(&mut self) -> UpstreamEvents {
        match self.live.upstream.as_mut() {
            Some(upstream) => std::mem::replace(
                &mut upstream.events,
                futures_util::stream::pending().boxed(),
            ),
            None => futures_util::stream::empty().boxed(),
        }
    }

    fn progress(&self) -> SessionProgress {
        SessionProgress {
            elapsed: self.live.started.elapsed(),
            idle: self.live.last_activity.elapsed(),
            turns: self.live.settled_turns,
        }
    }

    /// The next moment something may be due: the total duration, the idle time or the end of
    /// the window.
    fn next_wake(&self) -> Instant {
        let limits = &self.pipe.cfg.limits;
        let total = self.live.started + limits.max_total;
        let idle = self.live.last_activity + limits.idle;
        let window = match self.live.window.opened {
            Some(opened) if !self.live.window.facts.turn_in_flight => {
                opened + limits.max_turn_window
            }
            _ => total,
        };
        total.min(idle).min(window)
    }

    async fn on_timer(&mut self) -> Option<SessionEnd> {
        if let Some(hit) = check(&self.pipe.cfg.limits, &self.progress()) {
            return Some(self.finish(Close::Limit(hit)).await);
        }
        let age = self.live.window.opened.map(|opened| opened.elapsed())?;
        if self.live.window.facts.turn_in_flight || !window_expired(&self.pipe.cfg.limits, age) {
            return None;
        }
        self.window_expired().await
    }

    async fn send_client(&mut self, frame: Bytes) -> bool {
        self.out.send(frame).await.is_ok()
    }

    async fn on_client(&mut self, frame: Bytes) -> Option<SessionEnd> {
        self.live.last_activity = Instant::now();
        let kind = S::classify_client(&frame);
        if kind == ClientFrameKind::Invalid {
            let error = S::error_frame("invalid_event", "the event is not valid");
            if !self.send_client(error).await {
                return Some(self.finish(Close::ClientGone).await);
            }
            return None;
        }
        // A refused frame never reaches the upstream and counts toward nothing the window bills
        // (user rulings 2026-12-06, ruling 100 and ruling 123).
        if let Some(error) = S::refuse_client(&frame, kind, &self.live.overrides) {
            tracing::warn!(event = "session_client_frame_refused");
            if !self.send_client(error).await {
                return Some(self.finish(Close::ClientGone).await);
            }
            return None;
        }
        match kind {
            ClientFrameKind::AudioAppend { bytes } => {
                self.live.window.audio_in_bytes =
                    self.live.window.audio_in_bytes.saturating_add(bytes);
                self.live.client_audio_seen = true;
            }
            ClientFrameKind::UserTextMessage => {
                self.live.window.text_messages = self.live.window.text_messages.saturating_add(1);
            }
            // The provider's own audio goes upstream once per response; the bound reserves one.
            ClientFrameKind::ResponseCreate if !self.live.client_audio_seen => {
                self.live.window.injected_audio_seconds = self.live.injected_audio_seconds;
            }
            ClientFrameKind::SessionUpdate
            | ClientFrameKind::AudioCommit
            | ClientFrameKind::ResponseCreate
            | ClientFrameKind::Other
            | ClientFrameKind::Invalid => {}
        }
        let named = if kind == ClientFrameKind::SessionUpdate {
            S::transcription_model(&frame)
        } else {
            None
        };
        let forwarded = S::rewrite_client(frame, kind, &self.live.overrides);
        if self.send_upstream(forwarded).await {
            if named.is_some() {
                self.live.transcription_model = named;
            }
            None
        } else {
            Some(self.finish(Close::UpstreamEnded).await)
        }
    }

    async fn send_upstream(&mut self, frame: Bytes) -> bool {
        match self.live.upstream.as_mut() {
            Some(upstream) => upstream.sink.send(ClientFrameBytes(frame)).await.is_ok(),
            None => false,
        }
    }

    async fn on_upstream(
        &mut self,
        event: litellm_ports::session::UpstreamEvent,
    ) -> Option<SessionEnd> {
        self.live.last_activity = Instant::now();
        let raw = event_frame(&event);
        let mut ended = None;
        let mut forward = raw.is_some();
        for kind in S::classify_upstream(&event) {
            match kind {
                UpstreamEventKind::TurnDone(end) => {
                    forward = false;
                    ended = self.turn_done(end, raw.clone()).await;
                }
                UpstreamEventKind::TranscriptionDone { usage, transcript } => {
                    if self.live.overrides.transcription_only {
                        forward = false;
                        ended = self.transcription_done(usage, raw.clone()).await;
                    } else {
                        self.note_transcription(usage);
                        if let Some(end) = self.release_held_response(transcript).await {
                            ended = Some(end);
                        }
                    }
                }
                other => {
                    if let Some(end) = self.note(other).await {
                        ended = Some(end);
                    }
                }
            }
            if ended.is_some() {
                return ended;
            }
        }
        if forward
            && let Some(frame) = raw
            && !self.send_client(frame).await
        {
            return Some(self.finish(Close::ClientGone).await);
        }
        None
    }

    fn note_transcription(&mut self, usage: Option<Usage>) {
        let facts = &mut self.live.window.facts;
        facts.billing_event_seen = true;
        if let Some(usage) = usage {
            facts.transcription_usage = true;
            self.live.window.transcription = Some(match self.live.window.transcription.take() {
                Some(held) => super::add(held, &usage),
                None => usage,
            });
        }
    }

    /// Events that only change what the window knows.
    async fn note(&mut self, kind: UpstreamEventKind) -> Option<SessionEnd> {
        match kind {
            UpstreamEventKind::TurnStarted => {
                let facts = &mut self.live.window.facts;
                facts.turn_in_flight = true;
                facts.billing_event_seen = true;
            }
            UpstreamEventKind::TranscriptionActivity => {
                self.live.window.facts.billing_event_seen = true;
            }
            UpstreamEventKind::UsageObserved(usage) => self.live.window.observed = Some(usage),
            UpstreamEventKind::OutputAudio { bytes } => {
                self.live.window.audio_out_bytes =
                    self.live.window.audio_out_bytes.saturating_add(bytes);
            }
            UpstreamEventKind::AudioCommitted => return self.start_response().await,
            UpstreamEventKind::Error(message) => {
                tracing::warn!(event = "session_upstream_error_event", %message);
            }
            UpstreamEventKind::Other
            | UpstreamEventKind::TurnDone(_)
            | UpstreamEventKind::TranscriptionDone { .. } => {}
        }
        None
    }

    fn transcription_cx(&self) -> TranscriptionCx<'_> {
        TranscriptionCx {
            principal: &self.live.principal,
            model: self.live.requested.group,
            request: self.live.request_id,
        }
    }

    /// The gateway starts the response itself for an upstream told not to (§8.18.5.2). When a
    /// transcription check inspects the session the response waits for the transcription.
    async fn start_response(&mut self) -> Option<SessionEnd> {
        if !self.live.overrides.can_disable_auto_reply {
            return None;
        }
        let pipe = self.pipe;
        if pipe.check.inspects(&self.transcription_cx()).await {
            self.live.held_responses = self.live.held_responses.saturating_add(1);
            return None;
        }
        self.create_response().await
    }

    async fn create_response(&mut self) -> Option<SessionEnd> {
        if self.send_upstream(S::create_response()).await {
            None
        } else {
            Some(self.finish(Close::UpstreamEnded).await)
        }
    }

    /// The transcription of a held input arrived: the response starts when the check allows it.
    /// A transcription the upstream did not carry cannot be checked, so it is refused.
    async fn release_held_response(&mut self, transcript: Option<String>) -> Option<SessionEnd> {
        if self.live.held_responses == 0 {
            return None;
        }
        self.live.held_responses -= 1;
        let pipe = self.pipe;
        let allowed = match &transcript {
            Some(text) => pipe.check.allow(&self.transcription_cx(), text).await,
            None => false,
        };
        if allowed {
            return self.create_response().await;
        }
        let error = S::error_frame("content_policy_violation", "the input was refused");
        if self.send_client(error).await {
            None
        } else {
            Some(self.finish(Close::ClientGone).await)
        }
    }

    async fn turn_done(&mut self, end: super::TurnEnd, raw: Option<Bytes>) -> Option<SessionEnd> {
        self.live.window.facts.turn_in_flight = false;
        self.live.window.facts.billing_event_seen = true;
        let reported = end.usage.or_else(|| self.live.window.observed.clone());
        let counted = self.pipe.observation(&self.live).gateway_metered;
        let situation = Situation::ResponseDone {
            usage: reported.is_some() || counted,
            cancelled: end.cancelled,
        };
        self.live.window.usage = reported;
        self.boundary(situation, raw).await
    }

    async fn transcription_done(
        &mut self,
        usage: Option<Usage>,
        raw: Option<Bytes>,
    ) -> Option<SessionEnd> {
        self.note_transcription(usage.clone());
        let situation = Situation::ResponseDone {
            usage: usage.is_some(),
            cancelled: false,
        };
        self.boundary(situation, raw).await
    }

    /// A window with no usage that reached its longest length: settled on the figures observed,
    /// or on the audio forwarded, and the next window armed (§8.18.5.2).
    async fn window_expired(&mut self) -> Option<SessionEnd> {
        let observed = self.live.window.transcription.is_some()
            || self.live.window.observed.is_some()
            || self.live.window.usage.is_some();
        let basis = if observed {
            SettlementBasis::Authoritative
        } else {
            SettlementBasis::ContractEstimated
        };
        let evidence = serde_json::json!({"ending": "window_expired"});
        let item = self.pipe.item(&self.live, basis, evidence);
        self.boundary_with(item, None).await
    }

    async fn boundary(&mut self, situation: Situation, raw: Option<Bytes>) -> Option<SessionEnd> {
        let (basis, evidence) = disposition(&situation);
        let evidence = serde_json::to_value(evidence).unwrap_or_default();
        let item = self.pipe.item(&self.live, basis, evidence);
        self.boundary_with(item, raw).await
    }

    /// Settles the open window and arms the next in one transaction, then lets the client read
    /// the event that ended the window. When the next window cannot be admitted, the upstream is
    /// closed before the client is told (§8.18.5.2).
    async fn boundary_with(
        &mut self,
        item: Option<SettleItem>,
        raw: Option<Bytes>,
    ) -> Option<SessionEnd> {
        let Some(item) = item else {
            return Some(self.finish(Close::UpstreamEnded).await);
        };
        let tokens = self
            .pipe
            .observation(&self.live)
            .usage
            .as_ref()
            .map_or(0, tokens_of);
        let Some(prev) = self.live.turn.take() else {
            return Some(self.finish(Close::UpstreamEnded).await);
        };
        let part = self.live.part.saturating_add(1);
        let next = self.pipe.turn_plan(&self.live, part);
        let armed = self
            .pipe
            .svc
            .admission
            .settle_and_arm(
                &self.live.principal,
                prev,
                vec![item.clone()],
                AdmissionShape::TURN,
                next,
                tokens,
            )
            .await;
        match armed {
            Ok(ticket) => {
                self.live.turn = Some(ticket);
                self.live.part = part;
                self.live.settled_turns = self.live.settled_turns.saturating_add(1);
                self.live.window = Window::opened_now();
                if let Some(frame) = raw
                    && !self.send_client(frame).await
                {
                    return Some(self.finish(Close::ClientGone).await);
                }
                match check(&self.pipe.cfg.limits, &self.progress()) {
                    Some(hit) => Some(self.finish(Close::Limit(hit)).await),
                    None => None,
                }
            }
            Err(not_armed) => Some(self.refused(*not_armed, item, tokens, raw).await),
        }
    }

    /// The boundary that did not commit: the upstream is closed first, so it cannot start a
    /// window nobody holds an intent for, then the ended window settles on its own, the client
    /// reads its last event and the error, and the session ends.
    async fn refused(
        &mut self,
        not_armed: NotArmed,
        item: SettleItem,
        tokens: u64,
        raw: Option<Bytes>,
    ) -> SessionEnd {
        let NotArmed { prev, failure } = not_armed;
        tracing::warn!(event = "session_next_turn_refused", code = failure.code());
        self.close_upstream().await;
        self.pipe.settle_ticket(prev, vec![item], tokens).await;
        if let Some(frame) = raw
            && !self.send_client(frame).await
        {
            tracing::debug!(event = "session_client_gone_at_refusal");
        }
        let message = AppError::Admission(failure.clone()).client_message();
        let error = S::error_frame(failure_code(&failure), &message);
        if !self.send_client(error).await {
            tracing::debug!(event = "session_client_gone_at_refusal");
        }
        self.pipe.release_session(&mut self.live).await;
        self.pipe.observe(&mut self.live, None);
        SessionEnd::NextTurnRefused
    }

    async fn close_upstream(&mut self) -> bool {
        match self.live.upstream.take() {
            Some(upstream) => {
                upstream.close().await;
                true
            }
            None => false,
        }
    }

    /// The one exit of a session that is not refused at a boundary: the client hears why,
    /// the upstream is closed, the open window settles by the table of §8.18.5.4 and the permit
    /// is released.
    async fn finish(&mut self, close: Close) -> SessionEnd {
        match close {
            Close::Limit(hit) => {
                let frame = S::error_frame(SESSION_LIMIT_CODE, hit.message());
                self.send_client(frame).await;
            }
            Close::Shutdown => {
                let frame = S::error_frame("gateway_shutdown", "the gateway is shutting down");
                self.send_client(frame).await;
            }
            Close::ClientGone | Close::UpstreamEnded => {}
        }
        let closed_here = self.close_upstream().await && !matches!(close, Close::UpstreamEnded);
        let facts = WindowFacts {
            upstream_closed_by_gateway: closed_here,
            transcription_only: self.live.overrides.transcription_only,
            audio_forwarded: self.live.window.audio_in_bytes > 0,
            ..self.live.window.facts
        };
        let situation = match close {
            Close::ClientGone | Close::Shutdown => Situation::ClientDisconnected(facts),
            Close::UpstreamEnded => Situation::UpstreamEnded(facts),
            Close::Limit(hit) => Situation::LimitReached { hit, facts },
        };
        let (basis, evidence) = disposition(&situation);
        let wall_clock = evidence.finding == Finding::WallClockSeconds;
        let evidence = serde_json::to_value(evidence).unwrap_or_default();
        let item = if wall_clock {
            self.pipe.wall_clock_item(&self.live, evidence)
        } else {
            self.pipe.item(&self.live, basis, evidence)
        };
        let tokens = self
            .pipe
            .observation(&self.live)
            .usage
            .as_ref()
            .map_or(0, tokens_of);
        self.pipe
            .settle_turn(&mut self.live, item.into_iter().collect(), tokens)
            .await;
        self.pipe.release_session(&mut self.live).await;
        let failure =
            matches!(close, Close::UpstreamEnded).then_some(UpstreamErrorClass::Connection);
        self.pipe.observe(&mut self.live, failure);
        match close {
            Close::ClientGone => SessionEnd::ClientClosed,
            Close::UpstreamEnded => SessionEnd::UpstreamEnded,
            Close::Limit(hit) => SessionEnd::Limit(hit),
            Close::Shutdown => SessionEnd::Shutdown,
        }
    }
}

/// The frame an upstream event is relayed to the client as.
fn event_frame(event: &litellm_ports::session::UpstreamEvent) -> Option<Bytes> {
    match event {
        litellm_ports::session::UpstreamEvent::Event(event) => {
            serde_json::to_vec(event.as_ref()).ok().map(Bytes::from)
        }
        litellm_ports::session::UpstreamEvent::Binary(bytes) => Some(bytes.clone()),
    }
}
