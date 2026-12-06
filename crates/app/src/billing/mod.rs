//! Billing of the call pipeline (design §8.7, §8.7.1, §8.18.1; P2 plan D25, D33; P3 plan D4): the
//! settlement items of a call end (the settlement-basis matrix) and of partial evidence (M1),
//! which the pipeline hands to `AdmissionService::settle`, the one entry of call-path ledger
//! orchestration; manual resolution behind `billing:resolve` (R10, [`ManualResolution`]); leases
//! ([`lease`]) and the recovery of expired ones ([`recovery`], D7, D8).

pub mod free_quota;
pub mod lease;
pub mod recovery;
pub mod recovery_background;

pub use lease::{
    ConfigError, LeaseKeeper, LeaseKeeperHandle, LeaseSettings, lease_renewal, validate,
};
pub use recovery::{
    ExpiredOpHook, HeartbeatWorkerCheck, RecoveryConfig, RecoveryHookError, RecoveryLoop,
    WorkerCheck, worker_is_gone,
};

use std::collections::BTreeSet;

use litellm_domain::admission::scopes::EffectiveScope;
use litellm_domain::authz::{Action, Caller, Decision, Subject, Target, authorize};
use litellm_domain::billing::{
    BillingEvent, CallEnd, PartialEvidence, SettlementBasis, classify, partial_usage,
};
use litellm_domain::cost::apply::{CostBreakdown, PricingContext, apply};
use litellm_domain::cost::price::{Adjustments, Prices};
use litellm_domain::ids::{EndUserId, InstanceId, OperationId, TagId, UserId};
use litellm_domain::jobs::JobTerminal;
use litellm_domain::jobs::billing::terminal_to_event;
use litellm_domain::money::Money;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::billing::{
    AdmissionBatch, AdmitEffect, Attribution, BillingError, BillingRepo, BudgetScope, EventMeta,
    Lease, OperationSpec, PeriodAnchor, ReservationReason, SettleItem, SettleOutcome,
};

use crate::auth::Principal;

/// The settlement basis of a call end (§8.7.1 matrix; the domain `classify`).
pub fn settlement_basis_for(end: CallEnd) -> SettlementBasis {
    classify(&end)
}

/// The ports admission batch of one admission (D32: the design's app-level
/// `AdmissionBatch { principal, period, ops }` turned into what the repository needs): the
/// attribution from `p` and the resolved end user and tags, a budget scope for every effective
/// scope with a budget (with its policy version, D5), and `ops`. All operations of a request are
/// admitted together at its first admission (§4.2 step 5), whose transaction time anchors the
/// budget period; a batch of later attempts only (`attempt_index > 0`) takes the root's anchor
/// (D6). `effects` ride in the same transaction (design §8.15). `None` for no operations.
pub fn to_port_batch(
    p: &Principal,
    end_user: Option<EndUserId>,
    tags: Vec<(TagId, String)>,
    scopes: &[EffectiveScope],
    ops: Vec<OperationSpec>,
    effects: Vec<AdmitEffect>,
) -> Option<AdmissionBatch> {
    let request_id = ops.first()?.key.request_id;
    let anchor = if ops.iter().any(|op| op.key.attempt_index == 0) {
        PeriodAnchor::Transaction
    } else {
        PeriodAnchor::Root
    };
    let budgets = scopes
        .iter()
        .filter_map(|s| {
            s.budget.map(|budget| BudgetScope {
                scope: s.scope.clone(),
                budget,
                policy_version: s.policy_version,
            })
        })
        .collect();
    Some(AdmissionBatch {
        request_id,
        anchor,
        attribution: Attribution {
            org: p.org,
            team: p.team,
            project: p.project,
            key: p.key,
            user: p.user,
            membership: p.membership,
            end_user,
            tags,
        },
        budgets,
        ops,
        effects,
    })
}

/// How a settlement is priced: the operation's catalog entry prices and the pricing context of
/// its admission (`ctx.at` = the operation's `event_at`, `ctx.price_version` = the admitted
/// version; the ledger rejects a cost priced under any other version).
#[derive(Debug, Clone, Copy)]
pub struct Pricing<'a> {
    pub prices: &'a Prices,
    pub adjustments: &'a Adjustments,
    pub ctx: PricingContext,
}

/// The settlement item of a dispatched operation by how its call ended (§8.7.1): `ProvenZero` at
/// amount 0 (`NotInvoked` as `SettleNotInvoked`), any other basis at the price of `detail`'s
/// usage. `Unknown` makes a metered operation uncertain (its reservation kept) and settles a price
/// contract at the priced amount. A partial end is refused: it settles through
/// [`settle_item_partial`], which carries its evidence. The pipeline settles the item through
/// `AdmissionService::settle` (D4).
pub fn settle_item_for_end(
    op: OperationId,
    end: CallEnd,
    detail: UsageDetail,
    pricing: &Pricing<'_>,
) -> Result<SettleItem, BillingError> {
    let basis = settlement_basis_for(end);
    let (event, cost) = match basis {
        SettlementBasis::PartialEvidence => {
            return Err(BillingError::InvalidBatch(
                "a partial call end settles with its evidence",
            ));
        }
        SettlementBasis::ProvenZero if end == CallEnd::NotInvoked => {
            (BillingEvent::SettleNotInvoked, zero_cost(pricing))
        }
        SettlementBasis::ProvenZero => (BillingEvent::Settle { basis }, zero_cost(pricing)),
        SettlementBasis::Authoritative
        | SettlementBasis::ContractEstimated
        | SettlementBasis::Unknown => (BillingEvent::Settle { basis }, price(&detail, pricing)?),
    };
    Ok(SettleItem {
        op,
        event,
        usage_detail: detail,
        cost,
        evidence: priced_under_adjustment(None, pricing, basis != SettlementBasis::ProvenZero),
        meta: EventMeta::default(),
        free_quota: None,
        settle_at_reservation: None,
    })
}

/// The settlement item of a dispatched operation whose answered usage cannot be priced (its
/// quantities overflow the price arithmetic, the only error left once admission refuses every
/// unpriced unit, user ruling 2026-12-06): it settles at the admitted reservation through the one
/// reservation path, never at 0 and never left to lease recovery (user rulings 2026-12-05, 39 and
/// 42). The usage it carries is the empty estimate; `evidence` records what was answered.
pub fn settle_item_at_reservation(
    op: OperationId,
    detail: UsageDetail,
    pricing: &Pricing<'_>,
    evidence: Option<serde_json::Value>,
) -> SettleItem {
    SettleItem {
        op,
        event: BillingEvent::Settle {
            basis: SettlementBasis::ContractEstimated,
        },
        usage_detail: detail,
        cost: zero_cost(pricing),
        evidence,
        meta: EventMeta::default(),
        free_quota: None,
        settle_at_reservation: Some(ReservationReason::UnreadableUsage),
    }
}

/// The settlement item of an asynchronous job that reached `terminal` with usage known on `basis`
/// (§8.18.6.2): `AsyncJobFinished` at the price of `detail`'s usage, or at amount 0 when the
/// basis is proven zero. The evidence is saved with the settlement.
pub fn settle_item_for_job(
    op: OperationId,
    terminal: JobTerminal,
    basis: SettlementBasis,
    detail: UsageDetail,
    evidence: Option<serde_json::Value>,
    pricing: &Pricing<'_>,
) -> Result<SettleItem, BillingError> {
    let event = terminal_to_event(terminal, basis).map_err(|_| {
        BillingError::InvalidBatch("the end of the job cannot settle on this basis")
    })?;
    let cost = match basis {
        SettlementBasis::ProvenZero => zero_cost(pricing),
        _ => price(&detail, pricing)?,
    };
    Ok(SettleItem {
        op,
        event,
        usage_detail: detail,
        cost,
        evidence: priced_under_adjustment(evidence, pricing, basis != SettlementBasis::ProvenZero),
        meta: EventMeta::default(),
        free_quota: None,
        settle_at_reservation: None,
    })
}

/// The settlement item of a response-cache hit on a still reserved operation (§8.5): `ProvenZero`
/// at amount 0 whose usage event keeps the groups and deployment the cached result came from.
/// `detail` must be a model-group call marked `cache_hit`.
pub fn settle_item_cache_hit(
    op: OperationId,
    detail: UsageDetail,
    pricing: &Pricing<'_>,
) -> Result<SettleItem, BillingError> {
    if !matches!(
        detail,
        UsageDetail::Llm {
            cache_hit: true,
            ..
        }
    ) {
        return Err(BillingError::InvalidBatch(
            "a cache hit settles as a cache-hit model call",
        ));
    }
    Ok(SettleItem {
        op,
        event: BillingEvent::CacheHitSettle,
        usage_detail: detail,
        cost: zero_cost(pricing),
        evidence: None,
        meta: EventMeta::default(),
        free_quota: None,
        settle_at_reservation: None,
    })
}

/// The settlement item of a mock response (A.3.13.6): no upstream call was made, so the reserved
/// operation settles at amount 0 by the same transition as a cache hit (`CacheHitSettle`), and
/// its usage event is not marked as a cache hit.
pub fn settle_item_mock(
    op: OperationId,
    detail: UsageDetail,
    pricing: &Pricing<'_>,
) -> Result<SettleItem, BillingError> {
    if !matches!(
        detail,
        UsageDetail::Llm {
            cache_hit: false,
            ..
        }
    ) {
        return Err(BillingError::InvalidBatch(
            "a mock settles as a model call that is not a cache hit",
        ));
    }
    Ok(SettleItem {
        op,
        event: BillingEvent::CacheHitSettle,
        usage_detail: detail,
        cost: zero_cost(pricing),
        evidence: None,
        meta: EventMeta::default(),
        free_quota: None,
        settle_at_reservation: None,
    })
}

/// The settlement item of a cut stream on its evidence (M1): the usage of `partial_usage` (input
/// reported by the upstream, else `admitted_prompt`; forwarded output times the safety factor)
/// replaces `detail`'s usage and is priced; the evidence is saved with the settlement.
pub fn settle_item_partial(
    op: OperationId,
    e: PartialEvidence,
    admitted_prompt: u64,
    detail: UsageDetail,
    pricing: &Pricing<'_>,
) -> Result<SettleItem, BillingError> {
    let usage = partial_usage(&e, admitted_prompt)
        .map_err(|_| BillingError::InvalidBatch("the partial evidence overflows"))?;
    settle_item_partial_usage(op, e, usage, detail, pricing)
}

/// [`settle_item_partial`] for an endpoint whose cut call settles on units of its own (delivered
/// images, the characters of a text): `usage` is what the endpoint derived from the evidence.
pub fn settle_item_partial_usage(
    op: OperationId,
    e: PartialEvidence,
    usage: Usage,
    detail: UsageDetail,
    pricing: &Pricing<'_>,
) -> Result<SettleItem, BillingError> {
    let detail = with_usage(detail, usage)?;
    let cost = price(&detail, pricing)?;
    let evidence =
        serde_json::to_value(e).map_err(|err| BillingError::Persistence(err.to_string()))?;
    Ok(SettleItem {
        op,
        event: BillingEvent::Settle {
            basis: SettlementBasis::PartialEvidence,
        },
        usage_detail: detail,
        cost,
        evidence: priced_under_adjustment(Some(evidence), pricing, true),
        meta: EventMeta::default(),
        free_quota: None,
        settle_at_reservation: None,
    })
}

/// Manual resolution of uncertain operations (§8.7.1, R10) over a repository, acting as gateway
/// instance `instance` (the owner of the lease it takes over). Not call orchestration: that is
/// `AdmissionService` alone (D4).
#[derive(Debug, Clone)]
pub struct ManualResolution<R: BillingRepo> {
    repo: R,
    instance: InstanceId,
}

impl<R: BillingRepo> ManualResolution<R> {
    pub fn new(repo: R, instance: InstanceId) -> ManualResolution<R> {
        ManualResolution { repo, instance }
    }

    /// Resolves an uncertain operation at the verified amount, for an actor holding
    /// `billing:resolve` on it: authorization against the operation's stored org/team/project,
    /// then a take-over of its lease by this instance (only an uncertain operation can be taken
    /// over; a dispatched one is refused before any write), then the resolution.
    pub async fn resolve_as(
        &self,
        actor: &Subject,
        op: OperationId,
        verified: Money,
        evidence: serde_json::Value,
    ) -> Result<SettleOutcome, BillingError> {
        let (user, lease) = self.prepare(actor, op).await?;
        self.repo.resolve(op, lease, verified, evidence, user).await
    }

    /// Cancels an uncertain operation verified as never executed, under the same authorization
    /// as [`resolve_as`](Self::resolve_as).
    pub async fn resolve_not_executed_as(
        &self,
        actor: &Subject,
        op: OperationId,
        evidence: serde_json::Value,
    ) -> Result<SettleOutcome, BillingError> {
        let (user, lease) = self.prepare(actor, op).await?;
        self.repo
            .resolve_not_executed(op, lease, evidence, user)
            .await
    }

    /// The ledger this resolution runs on.
    pub fn repo(&self) -> &R {
        &self.repo
    }

    /// Authorizes `actor` for `op` and takes its lease over: the resolver's user and the lease
    /// the resolution must present.
    pub async fn prepare(
        &self,
        actor: &Subject,
        op: OperationId,
    ) -> Result<(UserId, Lease), BillingError> {
        let user = self.authorize_resolution(actor, op).await?;
        let lease = self.repo.take_over(op, self.instance).await?;
        Ok((user, lease))
    }

    /// The user recorded as the resolver, once `actor` may resolve `op`. The target is built
    /// from the operation's row; a missing operation is reported as such only to an actor who
    /// could resolve any operation (a platform-level grant), as `Forbidden` to everyone else. A
    /// resolution names a user: a caller without one (the master key, an ownerless key) is
    /// forbidden.
    async fn authorize_resolution(
        &self,
        actor: &Subject,
        op: OperationId,
    ) -> Result<UserId, BillingError> {
        let target = match self.repo.operation_scope(op).await {
            Ok(scope) => Target {
                org: Some(scope.org),
                team: Some(scope.team),
                project: scope.project,
                ..Target::default()
            },
            Err(BillingError::NotFound(missing)) => {
                return Err(
                    match authorize(actor, &Action::ResolveBilling, &Target::default()) {
                        Decision::Allow => BillingError::NotFound(missing),
                        Decision::Deny(_) => BillingError::Forbidden,
                    },
                );
            }
            Err(e) => return Err(e),
        };
        if let Decision::Deny(_) = authorize(actor, &Action::ResolveBilling, &target) {
            return Err(BillingError::Forbidden);
        }
        match &actor.caller {
            Caller::Session { user }
            | Caller::Key {
                owner_user: Some(user),
                ..
            }
            | Caller::External {
                user: Some(user), ..
            } => Ok(*user),
            Caller::Key {
                owner_user: None, ..
            }
            | Caller::External { user: None, .. }
            | Caller::MasterKey => Err(BillingError::Forbidden),
        }
    }
}

/// `detail` with its metered usage replaced by `usage`; a tool call has no usage to replace.
fn with_usage(detail: UsageDetail, usage: Usage) -> Result<UsageDetail, BillingError> {
    match detail {
        UsageDetail::Llm {
            requested_group,
            served_group,
            deployment,
            provider,
            captured_model,
            cache_hit,
            ..
        } => Ok(UsageDetail::Llm {
            requested_group,
            served_group,
            deployment,
            provider,
            captured_model,
            usage,
            cache_hit,
        }),
        UsageDetail::Service {
            family,
            target,
            deployment,
            provider,
            ..
        } => Ok(UsageDetail::Service {
            family,
            target,
            deployment,
            provider,
            usage,
        }),
        UsageDetail::Storage { resource, day, .. } => Ok(UsageDetail::Storage {
            resource,
            day,
            usage,
        }),
        UsageDetail::Tool { .. } => Err(BillingError::InvalidBatch(
            "a tool call has no metered usage",
        )),
        UsageDetail::Operation { .. } => Err(BillingError::InvalidBatch(
            "an operation-row outcome has no metered usage",
        )),
    }
}

/// The domain `apply` of `detail`'s usage.
fn price(detail: &UsageDetail, pricing: &Pricing<'_>) -> Result<CostBreakdown, BillingError> {
    let usage = match detail {
        UsageDetail::Llm { usage, .. }
        | UsageDetail::Service { usage, .. }
        | UsageDetail::Storage { usage, .. } => usage,
        UsageDetail::Tool { .. } => {
            return Err(BillingError::InvalidBatch(
                "a tool call is priced by its price contract",
            ));
        }
        UsageDetail::Operation { .. } => {
            return Err(BillingError::InvalidBatch(
                "an operation-row outcome carries no usage to price",
            ));
        }
    };
    apply(pricing.prices, pricing.adjustments, usage, &pricing.ctx)
        .map_err(|_| BillingError::InvalidBatch("the usage cannot be priced"))
}

/// `evidence` of a settlement, with the cost adjustment its price carries (§8.8) recorded under
/// `cost_adjustment`: which adjustment row priced it and its margin and discount, so the amount
/// can be explained and recomputed. A settlement at zero (`priced` false) or under no
/// adjustment keeps `evidence` as it is.
fn priced_under_adjustment(
    evidence: Option<serde_json::Value>,
    pricing: &Pricing<'_>,
    priced: bool,
) -> Option<serde_json::Value> {
    let Some(markup) = pricing.adjustments.markup().filter(|_| priced) else {
        return evidence;
    };
    let applied = serde_json::json!({
        "id": markup.id,
        "margin": markup.margin.to_string(),
        "discount": markup.discount.to_string(),
    });
    let mut evidence = match evidence {
        Some(serde_json::Value::Object(fields)) => fields,
        Some(other) => serde_json::Map::from_iter([("evidence".to_owned(), other)]),
        None => serde_json::Map::new(),
    };
    evidence.insert("cost_adjustment".to_owned(), applied);
    Some(serde_json::Value::Object(evidence))
}

/// A zero cost under the pricing's version (a proven-zero settlement).
fn zero_cost(pricing: &Pricing<'_>) -> CostBreakdown {
    CostBreakdown {
        total: Money::ZERO,
        lines: Vec::new(),
        price_missing: BTreeSet::new(),
        price_tier_fallback: BTreeSet::new(),
        price_version: pricing.ctx.price_version,
    }
}
