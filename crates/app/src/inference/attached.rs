//! Attached operations (design §8.18.8): the paid sub-calls a request triggers besides its main
//! call (guardrails, the smart router's classifier and embedding, the semantic cache's embedding,
//! RAG sub-calls). Step 2 freezes them as an [`AttachedPlan`]; they are admitted with the main
//! call as extra [`PlannedOp`]s of one transaction, the pre-call ones are dispatched and run
//! before the upstream call, the others are dispatched with it, and every one of them settles in
//! the transaction that settles the call.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::billing::{
    AttachedRole, CallEnd, ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::controls::RequestControls;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::price::{Adjustments, Prices};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::guardrails::block::GuardrailBlocked;
use litellm_domain::guardrails::failure::GuardrailUnavailable;
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::billing::{OperationKey, SettleItem};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::CallEndpoint;
use super::pipeline::{CallPipeline, Frozen};
use super::settle::{Admitted, OwnedPricing};
use crate::admission::{CallPlan, PlannedOp, Ticket};
use crate::auth::{Principal, RequestContext};
use crate::billing::settle_item_for_end;
use crate::config::Snapshot;
use crate::error::AppError;
use crate::guardrails::binder::BoundGuardrails;
use crate::identity::api_auth::ApiAuthentication;
use crate::plugins::SettlementLog;

/// When an attached operation runs relative to the main call: `Pre` before the upstream call is
/// made (and before the cache is read), `During` beside it, `Post` after its response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Pre,
    During,
    Post,
}

/// An attached operation as the planner mounts it, before its slot is known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachedDraft {
    pub role: AttachedRole,
    /// What it is billed against: the guardrail, or the embedding model group of a router or a
    /// semantic cache (never the main call's group).
    pub resource: ResourceRef,
    pub bound: UpperBound,
    pub charge: ChargePolicy,
    pub phase: Phase,
}

/// An attached operation of a frozen plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachedItem {
    pub role: AttachedRole,
    pub slot: Slot,
    pub resource: ResourceRef,
    pub bound: UpperBound,
    pub charge: ChargePolicy,
    pub phase: Phase,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AttachedError {
    #[error("a request carries at most {} attached operations", u16::MAX)]
    TooMany,
    #[error("the {0:?} operation cannot run in the {1:?} phase")]
    PhaseMismatch(AttachedRole, Phase),
}

/// The attached operations step 2 froze for one request. A replay of the request freezes the same
/// plan, so every operation keeps its slot.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AttachedPlan {
    items: Vec<AttachedItem>,
}

/// The fixed order of the roles: the slots run through the roles in this order, and through the
/// mounts of one role in the order they were mounted. The RAG roles come first so that the
/// retrieved context exists before a pre-call guardrail inspects the request.
fn rank(role: AttachedRole) -> u8 {
    match role {
        AttachedRole::RagEmbedding => 0,
        AttachedRole::RagVectorSearch => 1,
        AttachedRole::RagRerank => 2,
        AttachedRole::GuardrailPre => 3,
        AttachedRole::GuardrailDuring => 4,
        AttachedRole::GuardrailPost => 5,
        AttachedRole::GuardrailLogging => 6,
        AttachedRole::RouterClassifier => 7,
        AttachedRole::RouterEmbedding => 8,
        AttachedRole::CacheEmbedding => 9,
        AttachedRole::ToolFilterEmbedding => 10,
        AttachedRole::Compaction => 11,
    }
}

/// The only phase a role can run in.
fn phase_of(role: AttachedRole) -> Phase {
    match role {
        AttachedRole::GuardrailDuring => Phase::During,
        AttachedRole::GuardrailPost | AttachedRole::GuardrailLogging => Phase::Post,
        AttachedRole::GuardrailPre
        | AttachedRole::RouterClassifier
        | AttachedRole::RouterEmbedding
        | AttachedRole::CacheEmbedding
        | AttachedRole::ToolFilterEmbedding
        | AttachedRole::Compaction
        | AttachedRole::RagEmbedding
        | AttachedRole::RagRerank
        | AttachedRole::RagVectorSearch => Phase::Pre,
    }
}

/// The usage origin of an attached role. An attached call is never a `user` origin, which is the
/// only one the `requests` metric counts (§6.4); the roles without an origin of their own are
/// system calls.
fn origin_of(role: AttachedRole) -> UsageOrigin {
    match role {
        AttachedRole::RouterClassifier => UsageOrigin::RouterClassifier,
        AttachedRole::RouterEmbedding => UsageOrigin::RouterEmbedding,
        AttachedRole::Compaction => UsageOrigin::Compaction,
        AttachedRole::RagEmbedding | AttachedRole::RagRerank | AttachedRole::RagVectorSearch => {
            UsageOrigin::RagSubcall
        }
        AttachedRole::GuardrailPre
        | AttachedRole::GuardrailDuring
        | AttachedRole::GuardrailPost
        | AttachedRole::GuardrailLogging
        | AttachedRole::CacheEmbedding
        | AttachedRole::ToolFilterEmbedding => UsageOrigin::System,
    }
}

impl AttachedPlan {
    /// Numbers the drafts, given in mount order, from slot 1 (slot 0 is the main call): by the
    /// fixed role order, then by mount order.
    pub fn freeze(drafts: Vec<AttachedDraft>) -> Result<AttachedPlan, AttachedError> {
        if let Some(draft) = drafts
            .iter()
            .find(|draft| draft.phase != phase_of(draft.role))
        {
            return Err(AttachedError::PhaseMismatch(draft.role, draft.phase));
        }
        let mut mounted: Vec<(usize, AttachedDraft)> = drafts.into_iter().enumerate().collect();
        mounted.sort_by_key(|(mount, draft)| (rank(draft.role), *mount));
        let items = mounted
            .into_iter()
            .enumerate()
            .map(|(index, (_, draft))| {
                let slot = u16::try_from(index + 1).map_err(|_| AttachedError::TooMany)?;
                Ok(AttachedItem {
                    role: draft.role,
                    slot: Slot(slot),
                    resource: draft.resource,
                    bound: draft.bound,
                    charge: draft.charge,
                    phase: draft.phase,
                })
            })
            .collect::<Result<Vec<_>, AttachedError>>()?;
        Ok(AttachedPlan { items })
    }

    /// The plan with `extra` operations mounted after the ones it holds, numbered again in the
    /// fixed role order.
    pub fn with(self, extra: Vec<AttachedDraft>) -> Result<AttachedPlan, AttachedError> {
        let mut drafts: Vec<AttachedDraft> = self
            .items
            .into_iter()
            .map(|item| AttachedDraft {
                role: item.role,
                resource: item.resource,
                bound: item.bound,
                charge: item.charge,
                phase: item.phase,
            })
            .collect();
        drafts.extend(extra);
        AttachedPlan::freeze(drafts)
    }

    pub fn items(&self) -> &[AttachedItem] {
        &self.items
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn in_phase(&self, phase: Phase) -> impl Iterator<Item = &AttachedItem> {
        self.items.iter().filter(move |item| item.phase == phase)
    }

    /// The plan of a later attempt of the same request: what ran before the first upstream call
    /// does not run again.
    fn after_pre(&self) -> AttachedPlan {
        AttachedPlan {
            items: self
                .items
                .iter()
                .filter(|item| item.phase != Phase::Pre)
                .cloned()
                .collect(),
        }
    }
}

/// The key of the attached operation in `slot` of an attempt.
fn key_of(request_id: RequestId, attempt: u16, part: u32, slot: Slot) -> OperationKey {
    OperationKey {
        request_id,
        attempt_index: attempt,
        part_index: part,
        slot,
    }
}

/// The plan operations of the attached items, children of the main operation `main`.
pub fn expand(plan: &AttachedPlan, main: &PlannedOp) -> Vec<PlannedOp> {
    plan.items
        .iter()
        .map(|item| PlannedOp {
            key: key_of(
                main.key.request_id,
                main.key.attempt_index,
                main.key.part_index,
                item.slot,
            ),
            role: OperationRole::Attached(item.role),
            parent: Some(main.key),
            origin: origin_of(item.role),
            resource: item.resource,
            contract: SettlementContract::Metered,
            charge: item.charge,
            bound: item.bound.clone(),
            priced_at: main.priced_at,
        })
        .collect()
}

/// The edge facts of a client request: its context and headers, what the MCP side reads the
/// caller's access from.
#[derive(Debug, Clone)]
pub struct RequestEdge {
    pub ctx: RequestContext,
    pub headers: Vec<(String, String)>,
}

/// What the runtime sees of the call an attached operation belongs to.
pub struct AttachedCall<'a> {
    pub principal: &'a Principal,
    pub group: ModelGroupId,
    /// The request as it stands: the original, or what the earlier pre-call operations made of it.
    pub request: &'a Value,
    /// The guardrails bound to the request.
    pub guardrails: &'a BoundGuardrails,
    /// The controls the request carried, judged against its principal at step 1.
    pub controls: &'a RequestControls,
    /// Where the request came from; `None` for a call the gateway makes with no client behind it.
    pub edge: Option<&'a RequestEdge>,
    /// Cancellation and end of the request, for an operation that calls out.
    pub cancel: &'a CancellationToken,
    pub deadline: Instant,
    /// The catalog and price version the call is priced by.
    pub snapshot: &'a Snapshot,
    pub price: PriceVersion,
    /// The instant the call is priced at, the one its main operation records.
    pub priced_at: jiff::Timestamp,
    /// The output token cap the call is admitted with.
    pub max_output: u64,
    /// What the earlier operations of this request carried for the later ones, oldest first.
    pub carried: &'a [AttachedCarry],
}

/// A value one attached operation hands to a later one of the same request (see
/// [`AttachedRun::carry`]). Read back by type.
#[derive(Clone)]
pub struct AttachedCarry(Arc<dyn std::any::Any + Send + Sync>);

impl AttachedCarry {
    pub fn new<T: std::any::Any + Send + Sync>(value: T) -> AttachedCarry {
        AttachedCarry(Arc::new(value))
    }

    pub fn get<T: std::any::Any>(&self) -> Option<&T> {
        self.0.downcast_ref::<T>()
    }
}

impl std::fmt::Debug for AttachedCarry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttachedCarry").finish_non_exhaustive()
    }
}

impl PartialEq for AttachedCarry {
    fn eq(&self, other: &AttachedCarry) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The catalog entry an attached call is priced by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PricedAs {
    pub provider: String,
    pub model: String,
    /// Unit prices that replace the entry's own for those units (a guardrail instance's
    /// `price_override`, design §8.20.5).
    pub unit_prices: std::collections::BTreeMap<
        litellm_domain::usage::GuardrailUnitName,
        litellm_domain::money::UnitPrice,
    >,
}

impl PricedAs {
    /// The rates and adjustments that price this call as of `at`: the catalog entry with the
    /// cost adjustment, the unit prices laid over it. The one function the admission bound, the
    /// settlement and the direct apply route price a guardrail check from. An override prices a
    /// unit the catalog does not know too.
    pub fn rates(&self, snapshot: &Snapshot, at: jiff::Timestamp) -> Option<(Prices, Adjustments)> {
        let markup = snapshot.adjustment_for(&self.provider, None, at);
        let entry = snapshot.entry_for(None, &self.provider, &self.model, markup.clone());
        if self.unit_prices.is_empty() {
            return entry.map(|e| (e.lowered.prices, e.lowered.adjustments));
        }
        let (prices, adjustments) = entry.map_or_else(
            || {
                let adjustments = match markup {
                    Some(markup) => Adjustments::default().with_markup(markup),
                    None => Adjustments::default(),
                };
                (Prices::default(), adjustments)
            },
            |e| (e.lowered.prices, e.lowered.adjustments),
        );
        let prices = self
            .unit_prices
            .iter()
            .fold(prices, |prices, (unit, rate)| {
                prices.with_rate(Meter::Guardrail(unit.clone()), *rate)
            });
        Some((prices, adjustments))
    }
}

/// How an attached operation that ran ended.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachedRun {
    pub end: CallEnd,
    pub detail: UsageDetail,
    /// The catalog entry that prices `detail`; `None` for a call the catalog does not price.
    pub priced_as: Option<PricedAs>,
    /// The request the operation changed, when it did (a `pre_call` rewrite).
    pub rewrite: Option<Value>,
    /// A refusal the operation ended the request with (a blocking guardrail): the operation is
    /// settled as it ran, and the main call is cancelled before it is dispatched.
    pub reject: Option<AttachedReject>,
    /// Gateway headers the operation adds to the response of the request.
    pub response_headers: Vec<(String, String)>,
    /// State this operation hands to the later operations of the same request. It lives in the
    /// pre-call phase of this request only: never in the body, so a client cannot set it and it
    /// is never sent upstream or stored.
    pub carry: Option<AttachedCarry>,
}

/// Why an attached operation stops the request.
#[derive(Debug, Clone, PartialEq)]
pub enum AttachedReject {
    Blocked(Box<GuardrailBlocked>),
    Unavailable {
        cause: GuardrailUnavailable,
        retry_after: Option<Duration>,
    },
    /// The operation failed in a way that ends the request (a retrieval that could not be
    /// served): the error is the one the request answers.
    Failed(AttachedFailure),
}

/// The failures an attached operation can end its request with.
#[derive(Debug, Clone, PartialEq)]
pub enum AttachedFailure {
    NotFound,
    Upstream(litellm_ports::provider::UpstreamError),
    InvalidRequest(String),
    Internal(&'static str),
}

impl From<AppError> for AttachedFailure {
    fn from(error: AppError) -> AttachedFailure {
        match error {
            AppError::NotFound => AttachedFailure::NotFound,
            AppError::Upstream(failure) => AttachedFailure::Upstream(failure),
            AppError::InvalidRequest { reason } => AttachedFailure::InvalidRequest(reason),
            _ => AttachedFailure::Internal("an attached operation failed"),
        }
    }
}

impl From<AttachedReject> for AppError {
    fn from(reject: AttachedReject) -> AppError {
        match reject {
            AttachedReject::Blocked(blocked) => AppError::GuardrailBlocked(blocked),
            AttachedReject::Unavailable { cause, retry_after } => {
                AppError::GuardrailUnavailable { cause, retry_after }
            }
            AttachedReject::Failed(failure) => match failure {
                AttachedFailure::NotFound => AppError::NotFound,
                AttachedFailure::Upstream(failure) => AppError::Upstream(failure),
                AttachedFailure::InvalidRequest(reason) => AppError::InvalidRequest { reason },
                AttachedFailure::Internal(what) => AppError::Internal(what),
            },
        }
    }
}

impl AttachedRun {
    /// The outcome of an operation that was dispatched and never called, proven in this process.
    pub fn not_invoked(resource: ResourceRef) -> AttachedRun {
        AttachedRun {
            end: CallEnd::NotInvoked,
            detail: UsageDetail::Operation {
                resource,
                deployment: None,
                provider: None,
            },
            priced_as: None,
            rewrite: None,
            reject: None,
            response_headers: Vec::new(),
            carry: None,
        }
    }
}

/// What mounts and runs the attached operations of a call. The paid guardrails (P8) and the
/// smart router and semantic cache (P9) implement it.
pub trait AttachedRuntime: Send + Sync {
    /// Step 2: the operations this request triggers. A request that triggers none returns the
    /// empty plan, which leaves the call's transactions exactly as they are without attachments.
    fn plan<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
    ) -> BoxFuture<'a, Result<AttachedPlan, AppError>>;

    /// Runs one pre-call operation.
    fn run<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        item: &'a AttachedItem,
    ) -> BoxFuture<'a, AttachedRun>;

    /// How a `During` or `Post` operation ended, from what the plugins of the call stated about
    /// their hooks. An operation no plugin stated anything for was never invoked.
    fn settle(
        &self,
        _call: &AttachedCall<'_>,
        item: &AttachedItem,
        _log: &SettlementLog,
    ) -> AttachedRun {
        AttachedRun::not_invoked(item.resource)
    }
}

/// The runtime of a gateway with no attached operations.
pub struct NoAttached;

impl AttachedRuntime for NoAttached {
    fn plan<'a>(
        &'a self,
        _call: &'a AttachedCall<'a>,
    ) -> BoxFuture<'a, Result<AttachedPlan, AppError>> {
        Box::pin(std::future::ready(Ok(AttachedPlan::default())))
    }

    fn run<'a>(
        &'a self,
        _call: &'a AttachedCall<'a>,
        item: &'a AttachedItem,
    ) -> BoxFuture<'a, AttachedRun> {
        Box::pin(std::future::ready(AttachedRun::not_invoked(item.resource)))
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Step 2: the attached plan of the request being frozen.
    pub(super) async fn freeze_attached(
        &self,
        principal: &Principal,
        group: ModelGroupId,
        request: &Value,
        guardrails: &BoundGuardrails,
        controls: &RequestControls,
        (cancel, deadline, edge): (&CancellationToken, Instant, Option<&RequestEdge>),
        (snapshot, price, max_output, priced_at): (&Snapshot, PriceVersion, u64, jiff::Timestamp),
    ) -> Result<AttachedPlan, AppError> {
        let call = AttachedCall {
            principal,
            group,
            request,
            guardrails,
            controls,
            edge,
            cancel,
            deadline,
            snapshot,
            price,
            priced_at,
            max_output,
            carried: &[],
        };
        self.svc.attached.plan(&call).await
    }

    /// `plan` with the attached operations of `attempt` added to its operations: all of them in
    /// the first attempt, the ones that run beside or after the upstream call in a later one.
    pub(super) fn with_attached(&self, f: &Frozen<E>, plan: CallPlan, attempt: u16) -> CallPlan {
        let Some(main) = plan.ops.first().cloned() else {
            return plan;
        };
        let attached = if attempt == 0 {
            f.attached.clone()
        } else {
            f.attached.after_pre()
        };
        let mut ops = plan.ops;
        ops.extend(expand(&attached, &main));
        CallPlan { ops, ..plan }
    }

    /// Dispatches `keys` and the attached operations of the attempt that run with the upstream
    /// call, in one transaction. Until one of them runs it ends as not invoked.
    pub(super) async fn dispatch_attempt(
        &self,
        f: &Frozen<E>,
        ticket: &mut Ticket,
        keys: &[OperationKey],
        attempt: u16,
    ) -> Result<(), crate::admission::AdmissionFailure> {
        let attached: Vec<(OperationKey, &AttachedItem)> = f
            .attached
            .items()
            .iter()
            .filter(|item| item.phase != Phase::Pre)
            .map(|item| (key_of(f.request_id, attempt, f.part(), item.slot), item))
            .filter(|(key, _)| ticket.operation(key).is_some())
            .collect();
        let all: Vec<OperationKey> = keys
            .iter()
            .copied()
            .chain(attached.iter().map(|(key, _)| *key))
            .collect();
        self.svc.admission.dispatch(ticket, &all).await?;
        for (key, item) in attached {
            match self.attached_item(
                f,
                ticket,
                key,
                item,
                AttachedRun::not_invoked(item.resource),
            ) {
                Ok(settle) => ticket.record(settle),
                Err(error) => {
                    tracing::error!(event = "attached_default_unbuilt", slot = key.slot.0, %error);
                }
            }
        }
        Ok(())
    }

    /// What the call costs the caller: the main call's `main` plus every billable attached
    /// operation whose settlement is recorded (`x-litellm-response-cost`, §8.20.5).
    pub(super) fn total_cost(
        &self,
        f: &Frozen<E>,
        ticket: &Ticket,
        (main, attempt): (Option<Money>, u16),
    ) -> Option<Money> {
        f.attached
            .items()
            .iter()
            .filter(|item| item.charge == ChargePolicy::Billable)
            .try_fold(main?, |sum, item| {
                let at = if item.phase == Phase::Pre { 0 } else { attempt };
                let key = key_of(f.request_id, at, f.part(), item.slot);
                ticket
                    .recorded_cost(&key)
                    .map_or(Some(sum), |cost| sum.checked_add(cost).ok())
            })
    }

    /// Records how the `During` and `Post` operations of `attempt` ended, from what the plugins of
    /// the call stated about their hooks. It replaces the not invoked record
    /// [`CallPipeline::dispatch_attempt`] made, so the operations settle with what the checks cost.
    pub(super) fn record_plugin_settlements(
        &self,
        f: &Frozen<E>,
        ticket: &mut Ticket,
        attempt: u16,
    ) {
        let call = AttachedCall {
            principal: &f.principal,
            group: f.requested.group,
            request: &f.body,
            guardrails: &f.guardrails,
            controls: &f.controls,
            edge: f.edge.as_deref(),
            cancel: &f.cancel,
            deadline: f.deadline,
            snapshot: &f.snapshot,
            price: f.price,
            priced_at: f.frozen.priced_at,
            max_output: f.max_output,
            carried: &[],
        };
        for item in f
            .attached
            .items()
            .iter()
            .filter(|item| item.phase != Phase::Pre)
        {
            let key = key_of(f.request_id, attempt, f.part(), item.slot);
            if !ticket.is_dispatched(&key) {
                continue;
            }
            let run = self.svc.attached.settle(&call, item, f.chain.settlements());
            match self.attached_item(f, ticket, key, item, run) {
                Ok(settle) => ticket.record(settle),
                Err(error) => {
                    tracing::error!(event = "attached_settlement_unbuilt", slot = key.slot.0, %error);
                }
            }
        }
    }

    /// The settlement of the attached operation in `key` by how it `run`.
    fn attached_item(
        &self,
        f: &Frozen<E>,
        ticket: &Ticket,
        key: OperationKey,
        item: &AttachedItem,
        run: AttachedRun,
    ) -> Result<SettleItem, AppError> {
        let admitted = Admitted::of(ticket, &key)?;
        let rates = run
            .priced_as
            .as_ref()
            .and_then(|priced| priced.rates(&f.snapshot, f.frozen.priced_at));
        let pricing = OwnedPricing::from_rates(rates, admitted.event_at, f.price);
        let mut settle =
            settle_item_for_end(admitted.op, run.end, run.detail.clone(), &pricing.view())
                .or_else(|_| {
                    settle_item_for_end(
                        admitted.op,
                        CallEnd::NoEvidence,
                        run.detail,
                        &pricing.view(),
                    )
                })
                .map_err(|_| AppError::Internal("the attached operation cannot be settled"))?;
        if run.end == CallEnd::NotInvoked {
            settle.evidence = Some(serde_json::json!({
                "source": "in_process_confirmation",
                "reason": "not_invoked",
                "role": item.role,
            }));
        }
        Ok(settle)
    }

    /// Dispatches and runs the pre-call operations of the first attempt, in slot order, each
    /// seeing the request the ones before it left. A request they changed is frozen again and
    /// the main call's bound raised if it grew (§8.18.8). On every error the operations that ran
    /// stay recorded on the ticket and settle when it is abandoned.
    pub(super) async fn run_pre_phase(
        &self,
        mut f: Frozen<E>,
        ticket: Ticket,
    ) -> Result<(Frozen<E>, Ticket), AppError> {
        let pre: Vec<AttachedItem> = f.attached.in_phase(Phase::Pre).cloned().collect();
        if pre.is_empty() {
            return Ok((f, ticket));
        }
        let svc = &*self.svc;
        let mut ticket = ticket;
        if f.cancel.is_cancelled() {
            svc.admission.abandon(ticket).await;
            return Err(AppError::Cancelled);
        }
        let keys: Vec<OperationKey> = pre
            .iter()
            .map(|item| key_of(f.request_id, 0, f.part(), item.slot))
            .collect();
        if let Err(error) = svc.admission.dispatch(&mut ticket, &keys).await {
            svc.admission.abandon(ticket).await;
            return Err(error.into());
        }
        let mut body = f.body.clone();
        let mut carried: Vec<AttachedCarry> = Vec::new();
        for item in &pre {
            let call = AttachedCall {
                principal: &f.principal,
                group: f.requested.group,
                request: &body,
                guardrails: &f.guardrails,
                controls: &f.controls,
                edge: f.edge.as_deref(),
                cancel: &f.cancel,
                deadline: f.deadline,
                snapshot: &f.snapshot,
                price: f.price,
                priced_at: f.frozen.priced_at,
                max_output: f.max_output,
                carried: &carried,
            };
            let mut run = svc.attached.run(&call, item).await;
            let rewrite = run.rewrite.take();
            let reject = run.reject.take();
            carried.extend(run.carry.take());
            f.response_headers
                .extend(std::mem::take(&mut run.response_headers));
            let key = key_of(f.request_id, 0, f.part(), item.slot);
            match self.attached_item(&f, &ticket, key, item, run) {
                Ok(settle) => ticket.record(settle),
                Err(error) => {
                    svc.admission.abandon(ticket).await;
                    return Err(error);
                }
            }
            if let Some(reject) = reject {
                svc.admission.abandon(ticket).await;
                return Err(reject.into());
            }
            if let Some(changed) = rewrite {
                body = changed;
            }
        }
        if body == f.body {
            return Ok((f, ticket));
        }
        self.reframe(f, ticket, body).await
    }

    /// The call's own operations as admitted: its root and its parts.
    async fn main_ops(&self, f: &Frozen<E>) -> Result<Vec<PlannedOp>, AppError> {
        let first = super::pipeline::first_key(f);
        let plan = self.plan(
            f,
            f.requested.group,
            None,
            f.requested.captured.as_deref(),
            first,
            (f.bound.clone(), f.unboundable),
        );
        Ok(self.with_parts(f, &f.requested, None, plan).await?.ops)
    }

    /// Freezes the request again as `body`, which a pre-call operation produced, and raises the
    /// bound of each of the call's operations that grew. A budget that cannot hold the increase
    /// refuses the call.
    async fn reframe(
        &self,
        f: Frozen<E>,
        ticket: Ticket,
        body: Value,
    ) -> Result<(Frozen<E>, Ticket), AppError> {
        let svc = &*self.svc;
        let before = match self.main_ops(&f).await {
            Ok(ops) => ops,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let f = match self.refreeze(f, body).await {
            Ok(f) => f,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let after = match self.main_ops(&f).await {
            Ok(ops) => ops,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        if before.len() != after.len()
            || before
                .iter()
                .zip(&after)
                .any(|(old, new)| old.key != new.key)
        {
            svc.admission.abandon(ticket).await;
            return Err(AppError::Internal(
                "an attached operation changed how the request divides",
            ));
        }
        for (old, new) in before.iter().zip(&after) {
            if new.bound.amount <= old.bound.amount {
                continue;
            }
            if let Err(failure) = svc
                .admission
                .rebound(&f.principal, &ticket, &new.key, new.bound.clone())
                .await
            {
                svc.admission.abandon(ticket).await;
                return Err(failure.into());
            }
        }
        Ok((f, ticket))
    }

    /// `f` with the request replaced by `body`: its estimate and bound computed again.
    async fn refreeze(&self, f: Frozen<E>, body: Value) -> Result<Frozen<E>, AppError> {
        let svc = &*self.svc;
        let mut req: E::Req = serde_json::from_value(body).map_err(|_| {
            AppError::Internal("an attached operation produced a request the endpoint cannot serve")
        })?;
        if E::model(&req) != E::model(&f.req) {
            return Err(AppError::Internal(
                "an attached operation changed the model of the request",
            ));
        }
        E::check(&req, &svc.cfg).map_err(|reason| AppError::InvalidRequest { reason })?;
        // What the operation put in the request (the retrieved context of a RAG query) is text the
        // pre-call plugins and guardrails have not seen: the chain runs again on the request that
        // will be sent, so it can mask or refuse that text like the user's own, and the view and
        // the request log hold what is actually sent.
        let row = crate::router::group_row(&f.snapshot, &f.principal, f.requested.group)
            .cloned()
            .ok_or(AppError::ModelNotFound)?;
        let (chain, view) = self
            .run_pre_call(
                &f.principal,
                &row,
                &mut req,
                &f.controls,
                (
                    &*f.guardrails,
                    f.internal
                        .as_ref()
                        .is_none_or(|call| call.run_gateway_plugins),
                ),
            )
            .await?;
        let input = self.estimate_input(&req).await;
        let value =
            serde_json::to_value(&req).map_err(|_| AppError::Internal("request encoding"))?;
        let frozen = super::pipeline::frozen_request::<E>(&req, &value, input, f.frozen.priced_at);
        let rows = crate::router::smart::hook::bound_rows(
            &f.snapshot,
            &f.principal,
            f.requested.group,
            f.smart.as_ref(),
        );
        let super::pipeline::Bound { bound, unboundable } = self.bound_over(
            &f.snapshot,
            &frozen,
            f.price,
            &rows,
            f.requested.captured.as_deref(),
        );
        if f.unboundable.is_none()
            && let Some(reason) = unboundable
        {
            return Err(AppError::Admission(
                crate::admission::AdmissionFailure::Unboundable(reason),
            ));
        }
        Ok(Frozen {
            req,
            body: value,
            frozen,
            input: litellm_domain::ratelimit::InputTokens {
                uncached: input,
                cache_read: 0,
            },
            bound,
            unboundable: f.unboundable,
            chain: Arc::new(chain),
            view: Arc::new(view),
            ..f
        })
    }
}
