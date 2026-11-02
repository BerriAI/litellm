//! The billing service of the call pipeline (design §8.7, §8.7.1, §8.18.1; plan D25, D33):
//! admission, dispatch, settlement by call end (the settlement-basis matrix), partial evidence
//! (M1) and manual resolution behind `billing:resolve` (R10) over one [`BillingRepo`]; leases
//! ([`lease`]) and the recovery of expired ones ([`recovery`], D7, D8).

pub mod lease;
pub mod recovery;

pub use lease::{
    ConfigError, LeaseKeeper, LeaseKeeperHandle, LeaseSettings, lease_renewal, validate,
};
pub use recovery::{RecoveryConfig, RecoveryLoop, worker_is_gone};

use std::collections::BTreeSet;

use litellm_domain::admission::scopes::EffectiveScope;
use litellm_domain::authz::{Action, Caller, Decision, Subject, Target, authorize};
use litellm_domain::billing::{
    BillingEvent, CallEnd, PartialEvidence, SettlementBasis, classify, partial_usage,
};
use litellm_domain::cost::apply::{CostBreakdown, PricingContext, apply};
use litellm_domain::cost::price::{Adjustments, Prices};
use litellm_domain::ids::{EndUserId, InstanceId, OperationId, TagId, UserId};
use litellm_domain::money::Money;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, Admitted, Attribution, BillingError, BillingRepo, BudgetScope,
    Dispatched, Lease, OperationSpec, PeriodAnchor, SettleItem, SettleOutcome, SettlementBatch,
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
/// (D6). `None` for no operations.
pub fn to_port_batch(
    p: &Principal,
    end_user: Option<EndUserId>,
    tags: Vec<(TagId, String)>,
    scopes: &[EffectiveScope],
    ops: Vec<OperationSpec>,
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
            key: Some(p.key),
            user: p.user,
            membership: p.membership,
            end_user,
            tags,
        },
        budgets,
        ops,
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

/// Billing use cases over a repository, acting as gateway instance `instance` (the owner of the
/// leases it takes).
#[derive(Debug, Clone)]
pub struct Billing<R: BillingRepo> {
    repo: R,
    instance: InstanceId,
}

impl<R: BillingRepo> Billing<R> {
    pub fn new(repo: R, instance: InstanceId) -> Billing<R> {
        Billing { repo, instance }
    }

    /// Creates the request's operations and reserves their bounds (one transaction).
    pub async fn admit(&self, batch: AdmissionBatch) -> Result<Admitted, AdmitError> {
        self.repo.admit(batch).await
    }

    /// Moves reserved operations to dispatched under a lease of this instance; the upstream call
    /// may start only after this returns `Ok`.
    pub async fn dispatch(&self, ops: &[OperationId]) -> Result<Dispatched, BillingError> {
        self.repo.dispatch(ops, self.instance).await
    }

    /// Settles one operation. A repeated settlement of a final operation is an idempotent
    /// success that returns the existing result (`SettleOutcome::Existing`, M2).
    pub async fn settle_one(
        &self,
        lease: Option<Lease>,
        item: SettleItem,
    ) -> Result<SettleOutcome, BillingError> {
        let op = item.op;
        let settled = self
            .repo
            .settle(SettlementBatch {
                release: Vec::new(),
                lease,
                items: vec![item],
            })
            .await?;
        settled
            .items
            .into_iter()
            .find(|settled| settled.op == op)
            .map(|settled| settled.outcome)
            .ok_or_else(|| BillingError::Persistence(format!("no settlement outcome for {op}")))
    }

    /// Settles a dispatched operation by how its call ended (§8.7.1): `ProvenZero` at amount 0
    /// (`NotInvoked` as `SettleNotInvoked`), any other basis at the price of `detail`'s usage.
    /// `Unknown` makes a metered operation uncertain (its reservation kept) and settles a price
    /// contract at the priced amount. A partial end settles through
    /// [`settle_partial`](Self::settle_partial), which carries its evidence.
    pub async fn settle_end(
        &self,
        lease: Option<Lease>,
        op: OperationId,
        end: CallEnd,
        detail: UsageDetail,
        pricing: &Pricing<'_>,
    ) -> Result<SettleOutcome, BillingError> {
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
            | SettlementBasis::Unknown => {
                (BillingEvent::Settle { basis }, price(&detail, pricing)?)
            }
        };
        self.settle_one(
            lease,
            SettleItem {
                op,
                event,
                usage_detail: detail,
                cost,
                evidence: None,
            },
        )
        .await
    }

    /// Settles a cut stream on its evidence (M1): the usage of `partial_usage` (input reported
    /// by the upstream, else `admitted_prompt`; forwarded output times the safety factor)
    /// replaces `detail`'s usage and is priced; the evidence is saved with the settlement.
    pub async fn settle_partial(
        &self,
        lease: Option<Lease>,
        op: OperationId,
        e: PartialEvidence,
        admitted_prompt: u64,
        detail: UsageDetail,
        pricing: &Pricing<'_>,
    ) -> Result<SettleOutcome, BillingError> {
        let usage = partial_usage(&e, admitted_prompt)
            .map_err(|_| BillingError::InvalidBatch("the partial evidence overflows"))?;
        let detail = with_usage(detail, usage)?;
        let cost = price(&detail, pricing)?;
        let evidence =
            serde_json::to_value(e).map_err(|err| BillingError::Persistence(err.to_string()))?;
        self.settle_one(
            lease,
            SettleItem {
                op,
                event: BillingEvent::Settle {
                    basis: SettlementBasis::PartialEvidence,
                },
                usage_detail: detail,
                cost,
                evidence: Some(evidence),
            },
        )
        .await
    }

    /// Resolves an uncertain operation at the verified amount, for an actor holding
    /// `billing:resolve` on it (§8.7.1, R10): authorization against the operation's stored
    /// org/team/project, then a take-over of its lease by this instance (only an uncertain
    /// operation can be taken over; a dispatched one is refused before any write), then the
    /// resolution.
    pub async fn resolve_as(
        &self,
        actor: &Subject,
        op: OperationId,
        verified: Money,
        evidence: serde_json::Value,
    ) -> Result<SettleOutcome, BillingError> {
        let user = self.authorize_resolution(actor, op).await?;
        let lease = self.repo.take_over(op, self.instance).await?;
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
        let user = self.authorize_resolution(actor, op).await?;
        let lease = self.repo.take_over(op, self.instance).await?;
        self.repo
            .resolve_not_executed(op, lease, evidence, user)
            .await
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
            } => Ok(*user),
            Caller::Key {
                owner_user: None, ..
            }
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
            cache_hit,
            ..
        } => Ok(UsageDetail::Llm {
            requested_group,
            served_group,
            deployment,
            provider,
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
