//! The transition transaction of settlement, late evidence, manual resolution and abort (D3:
//! `BEGIN` + S1 [+ S1b] [+ S2] + S3 [+ S4]), and the accrual transaction. Each operation's
//! transition, fencing and outcome come from the domain state machine; the account deltas,
//! alert thresholds, rollup rows (D22), usage events, uncertain backlog counts (D9) and contract
//! overage (R8) are computed between the account lock and S3, so at most two statements follow
//! the `budget_accounts` lock. S2 runs only when a transition settles or releases a billable
//! reservation, S4 only when there is an outbox row or a contract pause to write.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use litellm_domain::alerting::{AlertFacts, dedup_key, exception_class};
use litellm_domain::billing::{
    BillingEvent, BillingOpState, BillingOutcome, BillingStep, ChargePolicy, Fencing,
    OperationRole, ReservationEffect, SettlementBasis, SettlementContract, Slot, TakeOver,
    UsageOrigin, fenced_generation, fencing, take_over, transition,
};
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::bound::{UpperBound, exceeds};
use litellm_domain::cost::free_quota::{FreeQuotaClaim, discount, freed_units};
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, EndUserId, EventId, InstanceId, ModelGroupId,
    OperationId, OrgId, ProjectId, RequestId, TeamId, UserId,
};
use litellm_domain::limits::{
    AccountBalance, AlertThreshold, BudgetPeriod, crossed_thresholds, period_start,
};
use litellm_domain::money::Money;
use litellm_domain::resource::{ResourceKind, ResourceRef};
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{ErrorClass, EventControls, UsageEvent, UsageEventStatus};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::billing::{
    Accrual, BillingError, EventMeta, ExpireOutcome, Lease, ReservationReason, SettleEffect,
    SettleItem, SettleOutcome, Settled, SettledItem, SettlementBatch,
};
use litellm_ports::billing_ops::{ResolveOutcome, ResolveRecord, resolution_body};
use litellm_ports::clock::IdGen;
use litellm_ports::event_payloads::SealedPayload;
use litellm_ports::idempotency::IdemOutcome;
use rust_decimal::Decimal;
use serde_json::Value;
use sqlx::{PgPool, Postgres, Transaction};
use uuid::Uuid;

use super::admit::{Account, Load, insert_accounts};
use super::{BillingConfig, Statements, bump_lease, effects, parse_state, persistence};
use crate::error::DbError;
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros, ts_to_micros};

/// What a transition carries besides its event.
pub(super) enum Payload {
    Usage(Box<Metered>),
    Resolution(Resolution),
    /// Nothing: an abort before dispatch.
    Bare,
    /// A lease expiry applied by recovery, or a job's timeout or loss: the effect follows from
    /// the operation row alone.
    Expiry,
}

/// A metered outcome: the usage, its cost priced under the admission's price version, and the
/// evidence saved with it.
pub(super) struct Metered {
    pub(super) detail: UsageDetail,
    pub(super) cost: CostBreakdown,
    pub(super) evidence: Option<Value>,
    pub(super) meta: EventMeta,
    /// Settle at the reservation whatever `cost` is (`reserved_cost`).
    pub(super) settle_at_reservation: Option<ReservationReason>,
}

/// A manual resolution (§8.7.1): the verified amount (`None`: not executed), its evidence and
/// who decided.
pub(super) struct Resolution {
    pub(super) verified: Option<Money>,
    pub(super) evidence: Value,
    pub(super) actor: UserId,
}

/// One operation's transition request.
pub(super) struct Item {
    pub(super) op: OperationId,
    pub(super) event: BillingEvent,
    /// The free quota the settlement counts units against.
    pub(super) claim: Option<FreeQuotaClaim>,
    pub(super) payload: Payload,
}

/// An operation row locked by S1.
struct OpRow {
    id: Uuid,
    state: String,
    settlement_contract: String,
    lease_generation: i64,
    settled_amount: Option<Decimal>,
    request_id: Uuid,
    attempt_index: i32,
    part_index: i64,
    slot: i32,
    role: String,
    attached_role: Option<String>,
    origin: String,
    charge_policy: String,
    parent_operation_id: Option<Uuid>,
    parent_request_id: Option<Uuid>,
    org_id: Uuid,
    team_id: Uuid,
    project_id: Option<Uuid>,
    key_id: Option<Uuid>,
    user_id: Option<Uuid>,
    end_user_id: Option<Uuid>,
    membership_id: Option<Uuid>,
    tags: Vec<String>,
    tag_ids: Vec<Uuid>,
    resource_kind: String,
    resource_id: Uuid,
    deployment_id: Option<Uuid>,
    provider: Option<String>,
    catalog_version_id: Uuid,
    overrides_revision: i64,
    upper_bound: Decimal,
    bound_units: Value,
    event_id: Uuid,
    event_at_us: i64,
    session_id: Option<String>,
    captured_model: Option<String>,
    event_controls: Option<Value>,
    /// `lease_until < clock_timestamp()` under the lock (false without a lease).
    lease_expired: bool,
}

/// A held reservation of an applied operation with its account, locked by S2 (an accrual's
/// accounts carry amount 0: nothing was reserved).
struct HeldRow {
    account_id: Uuid,
    scope_kind: String,
    scope_id: String,
    resource_kind: Option<String>,
    resource_id: Option<Uuid>,
    period_type: String,
    period_start: String,
    hard_limit: Option<Decimal>,
    soft_limit: Option<Decimal>,
    settled: Decimal,
    reserved: Decimal,
    adjustments: Decimal,
    operation_id: Uuid,
    amount: Decimal,
}

/// A settled outcome: what the spend event, the usage event and the rollups record.
struct Settlement {
    detail: UsageDetail,
    cost: CostBreakdown,
    evidence: Option<Value>,
    meta: EventMeta,
    status: UsageEventStatus,
    /// Meters beyond the operation's bound (R8).
    overage: Vec<Meter>,
    /// Settled at the operation's reservation (`reserved_cost`).
    at_reservation: bool,
}

/// What an applied transition does.
enum Effect {
    Settle(Box<Settlement>),
    /// Into uncertain: the reservation is kept.
    Uncertain {
        evidence: Option<Value>,
    },
    /// Cancelled: the reservation is released.
    Release,
}

/// An item whose transition applies in this transaction.
struct Applied {
    row: OpRow,
    /// The units of the settlement the free quota paid for.
    free_units: i64,
    /// `None`: the operation is created by this transaction (accrual).
    from: Option<BillingOpState>,
    step: BillingStep,
    amount: Money,
    charge: ChargePolicy,
    origin: UsageOrigin,
    effect: Effect,
    resolution: Option<Resolution>,
}

impl Applied {
    /// Whether the transition settles or releases the operation's reservations.
    fn moves_reservations(&self) -> bool {
        matches!(self.effect, Effect::Settle(_) | Effect::Release)
    }

    fn settlement(&self) -> Option<&Settlement> {
        match &self.effect {
            Effect::Settle(s) => Some(s),
            Effect::Uncertain { .. } | Effect::Release => None,
        }
    }
}

/// `settle`: only settlement events (`CacheHitSettle`, `SettleNotInvoked`, `Settle`), plus an
/// `AbortBeforeDispatch` of every `release` operation in the same transaction (E-FR-1 ④).
pub(super) async fn settle(
    pool: &PgPool,
    idgen: &dyn IdGen,
    b: SettlementBatch,
    n: &mut Statements,
) -> Result<Settled, BillingError> {
    let prepared = prepare(b)?;
    transact(
        pool,
        idgen,
        prepared.lease,
        prepared.items,
        &prepared.effects,
        n,
    )
    .await
}

/// A settlement batch that passed its checks, ready to run inside a transaction.
pub(super) struct Prepared {
    lease: Option<Lease>,
    items: Vec<Item>,
    effects: Vec<SettleEffect>,
}

/// The checks of `settle` before any statement: only settlement events, effects naming
/// operations of the batch, a job's end carrying its finish effect; the `release` operations
/// become `AbortBeforeDispatch` items.
pub(super) fn prepare(b: SettlementBatch) -> Result<Prepared, BillingError> {
    if b.effects.iter().any(|effect| match effect {
        SettleEffect::SaveResponse { op, .. }
        | SettleEffect::ActivateResource { op, .. }
        | SettleEffect::ReleaseEnqueued { op }
        | SettleEffect::FinishAsyncJob { op, .. }
        | SettleEffect::RecordStreamedRun { op, .. } => !b.items.iter().any(|item| item.op == *op),
        SettleEffect::RecordConversation(_) => false,
        SettleEffect::SuspendAsyncJob { .. } => true,
    }) {
        return Err(BillingError::InvalidBatch(
            "an effect names an operation outside the batch",
        ));
    }
    let finished: BTreeSet<OperationId> = b
        .effects
        .iter()
        .filter_map(|effect| match effect {
            SettleEffect::FinishAsyncJob { op, .. } => Some(*op),
            _ => None,
        })
        .collect();
    let mut items = Vec::with_capacity(b.items.len() + b.release.len());
    for item in b.items {
        let settles_job = matches!(item.event, BillingEvent::AsyncJobFinished { .. });
        let is_settlement = settles_job
            || matches!(
                item.event,
                BillingEvent::CacheHitSettle
                    | BillingEvent::SettleNotInvoked
                    | BillingEvent::Settle { .. }
            );
        if !is_settlement {
            return Err(BillingError::InvalidBatch("the event is not a settlement"));
        }
        if settles_job != finished.contains(&item.op) {
            return Err(BillingError::InvalidBatch(
                "a job's end settles with async_job_finished and its finish effect",
            ));
        }
        items.push(metered(item));
    }
    items.extend(b.release.into_iter().map(|op| Item {
        op,
        event: BillingEvent::AbortBeforeDispatch,
        claim: None,
        payload: Payload::Bare,
    }));
    Ok(Prepared {
        lease: b.lease,
        items,
        effects: b.effects,
    })
}

/// The settlement of `prepared` inside the open transaction `tx`, the first half of a
/// settle-and-arm; nothing to settle runs no statement.
pub(super) async fn settle_in(
    tx: &mut Transaction<'static, Postgres>,
    idgen: &dyn IdGen,
    prepared: Prepared,
    n: &mut Statements,
) -> Result<Settled, BillingError> {
    if prepared.items.is_empty() {
        return Ok(Settled { items: Vec::new() });
    }
    let ids = operation_ids(&prepared.items)?;
    let presented = prepared.lease.map_or(0, |lease| lease.generation);
    decide_and_write(
        tx,
        idgen,
        presented,
        prepared.items,
        &ids,
        &prepared.effects,
        n,
    )
    .await
}

/// The operation ids of `items`, which must not repeat.
fn operation_ids(items: &[Item]) -> Result<Vec<Uuid>, BillingError> {
    let ids: Vec<Uuid> = items.iter().map(|item| to_uuid(item.op.ulid())).collect();
    if ids.iter().collect::<BTreeSet<_>>().len() != ids.len() {
        return Err(BillingError::InvalidBatch("operation listed twice"));
    }
    Ok(ids)
}

fn metered(item: SettleItem) -> Item {
    Item {
        op: item.op,
        event: item.event,
        claim: item.free_quota,
        payload: Payload::Usage(Box::new(Metered {
            detail: item.usage_detail,
            cost: item.cost,
            evidence: item.evidence,
            meta: item.meta,
            settle_at_reservation: item.settle_at_reservation,
        })),
    }
}

/// Applies `items` in one transaction; `lease` is the writer's lease (`None` presents
/// generation 0).
pub(super) async fn transact(
    pool: &PgPool,
    idgen: &dyn IdGen,
    lease: Option<Lease>,
    items: Vec<Item>,
    effects: &[SettleEffect],
    n: &mut Statements,
) -> Result<Settled, BillingError> {
    if items.is_empty() {
        return Ok(Settled { items: Vec::new() });
    }
    let ids = operation_ids(&items)?;
    let presented = lease.map_or(0, |lease| lease.generation);
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match decide_and_write(&mut tx, idgen, presented, items, &ids, effects, n).await {
        Ok(settled) => {
            tx.commit().await.map_err(persistence)?;
            Ok(settled)
        }
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            Err(e)
        }
    }
}

/// A manual resolution in one transaction (§8.7.1, §8.11.8): the idempotency slot, the
/// settlement, the audit row `billing.resolve` and the finished idempotency record commit
/// together, so a failed audit or record write leaves the operation uncertain and the ledger
/// untouched. A slot held by an unfinished or different request ends the transaction with
/// nothing written.
pub(super) async fn transact_resolution(
    pool: &PgPool,
    idgen: &dyn IdGen,
    lease: Lease,
    item: Item,
    record: &ResolveRecord<'_>,
    n: &mut Statements,
) -> Result<ResolveOutcome, BillingError> {
    let op = item.op;
    let ids = operation_ids(std::slice::from_ref(&item))?;
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match resolve_in(&mut tx, idgen, lease, item, &ids, record, n).await {
        Ok(ResolveOutcome::Done { outcome, body }) => {
            tx.commit().await.map_err(persistence)?;
            Ok(ResolveOutcome::Done { outcome, body })
        }
        Ok(other) => {
            tx.rollback().await.map_err(persistence)?;
            Ok(other)
        }
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            tracing::debug!(%op, "a resolution transaction rolled back");
            Err(e)
        }
    }
}

async fn resolve_in(
    tx: &mut Transaction<'static, Postgres>,
    idgen: &dyn IdGen,
    lease: Lease,
    item: Item,
    ids: &[Uuid],
    record: &ResolveRecord<'_>,
    n: &mut Statements,
) -> Result<ResolveOutcome, BillingError> {
    let op = item.op;
    match crate::idempotency::claim(&mut *tx, record.idem)
        .await
        .map_err(persistence)?
    {
        IdemOutcome::Fresh => {}
        IdemOutcome::Mismatch => return Ok(ResolveOutcome::Mismatch),
        IdemOutcome::Replay {
            body: Some(body),
            status,
            ..
        } if status != 0 => return Ok(ResolveOutcome::Replay { body }),
        IdemOutcome::Replay { .. } => return Ok(ResolveOutcome::InProgress),
    }
    let settled = decide_and_write(tx, idgen, lease.generation, vec![item], ids, &[], n).await?;
    let outcome = settled
        .items
        .into_iter()
        .find(|settled| settled.op == op)
        .map(|settled| settled.outcome)
        .ok_or_else(|| persistence(format!("no transition outcome for {op}")))?;
    let (state, amount) = match &outcome {
        SettleOutcome::Applied { state, amount } => (*state, Some(*amount)),
        SettleOutcome::Existing { state, amount } => (*state, *amount),
    };
    crate::tenancy::write_audit_details(
        &mut *tx,
        record.audit,
        crate::tenancy::Audited {
            action: "billing.resolve",
            target_kind: "billing_operation",
            target_id: op.to_string(),
            org: Some(record.org),
            team: None,
        },
        record.details,
    )
    .await
    .map_err(persistence)?;
    let body = resolution_body(op, record.decision, state, amount);
    crate::idempotency::finish(
        &mut *tx,
        record.idem,
        Some(&op.to_string()),
        200,
        Some(&body),
    )
    .await
    .map_err(persistence)?;
    Ok(ResolveOutcome::Done { outcome, body })
}

/// Recovery of one expired lease (§8.7, D8): `BEGIN` + S1 (the operation locked, with whether
/// its lease has expired by PostgreSQL's clock) + the take-over (generation + 1 for `owner`) [+
/// S2] + S3 [+ S4] of the `LeaseExpired` transition. The writer must still see
/// `observed_generation` (CAS) and the domain must let recovery take the lease over
/// (`billing::take_over`); otherwise nothing is written. Reserved → cancelled (5/1), dispatched
/// metered → uncertain with the backlog counted by S3 (4/0), dispatched price contract →
/// settled at its price (6/2).
pub(super) async fn expire(
    pool: &PgPool,
    idgen: &dyn IdGen,
    cfg: BillingConfig,
    op: OperationId,
    observed: u64,
    owner: InstanceId,
    n: &mut Statements,
) -> Result<ExpireOutcome, BillingError> {
    let ttl_us = duration_to_micros(cfg.lease_ttl).map_err(persistence)?;
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match expire_in(&mut tx, idgen, ttl_us, op, observed, owner, n).await {
        Ok(outcome) => {
            tx.commit().await.map_err(persistence)?;
            Ok(outcome)
        }
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            Err(e)
        }
    }
}

async fn expire_in(
    tx: &mut Transaction<'static, Postgres>,
    idgen: &dyn IdGen,
    ttl_us: i64,
    op: OperationId,
    observed: u64,
    owner: InstanceId,
    n: &mut Statements,
) -> Result<ExpireOutcome, BillingError> {
    let id = to_uuid(op.ulid());
    n.sent();
    let mut row = lock_operations(tx, &[id])
        .await?
        .pop()
        .ok_or(BillingError::NotFound(op))?;
    let current = u64::try_from(row.lease_generation)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("lease_generation")))?;
    if current != observed {
        return Err(BillingError::StaleGeneration {
            presented: observed,
            current,
        });
    }
    let from = parse_state(&row.state).map_err(persistence)?;
    take_over(
        from,
        TakeOver::Recovery {
            lease_expired: row.lease_expired,
        },
    )
    .map_err(|e| BillingError::InvalidTransition {
        from: e.from,
        event: e.event,
    })?;
    n.sent();
    let generation = bump_lease(tx, ttl_us, id, owner).await?;
    row.lease_generation = i64::try_from(generation)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("lease_generation")))?;
    let item = Item {
        op,
        event: BillingEvent::LeaseExpired,
        claim: None,
        payload: Payload::Expiry,
    };
    let applied = match decide(row, item, generation, false)? {
        Decision::Apply(a) => *a,
        Decision::Existing(_) => {
            return Err(BillingError::InvalidTransition {
                from: from.name(),
                event: BillingEvent::LeaseExpired.name(),
            });
        }
    };
    let outcome = match applied.step.to {
        BillingOpState::Cancelled => ExpireOutcome::Cancelled,
        BillingOpState::Uncertain => ExpireOutcome::Uncertain,
        BillingOpState::Settled => ExpireOutcome::SettledByContract,
        BillingOpState::Reserved | BillingOpState::Dispatched | BillingOpState::AsyncPending => {
            return Err(persistence(format!(
                "a lease expiry moved {op} to {}",
                applied.step.to.name()
            )));
        }
    };
    write(tx, &[applied], idgen, n).await?;
    Ok(outcome)
}

async fn decide_and_write(
    tx: &mut Transaction<'static, Postgres>,
    idgen: &dyn IdGen,
    presented: u64,
    items: Vec<Item>,
    ids: &[Uuid],
    effects: &[SettleEffect],
    n: &mut Statements,
) -> Result<Settled, BillingError> {
    let poll_fenced: BTreeSet<Uuid> = effects
        .iter()
        .filter_map(|effect| match effect {
            SettleEffect::FinishAsyncJob { op, .. } | SettleEffect::SuspendAsyncJob { op, .. } => {
                Some(to_uuid(op.ulid()))
            }
            _ => None,
        })
        .collect();
    n.sent();
    let mut rows: HashMap<Uuid, OpRow> = lock_operations(tx, ids)
        .await?
        .into_iter()
        .map(|row| (row.id, row))
        .collect();
    let missing: Vec<Uuid> = ids
        .iter()
        .filter(|id| !rows.contains_key(id))
        .copied()
        .collect();
    let mut tombstones = HashMap::new();
    if !missing.is_empty() {
        n.sent();
        tombstones = read_tombstones(tx, &missing).await?;
        if let Some(id) = missing.iter().find(|id| !tombstones.contains_key(id)) {
            return Err(BillingError::NotFound(OperationId::new(from_uuid(*id))));
        }
    }
    let mut outcomes = Vec::with_capacity(items.len());
    let mut applied = Vec::new();
    let mut claims = Vec::new();
    let mut slots = Vec::new();
    for item in items {
        let id = to_uuid(item.op.ulid());
        if let Some(outcome) = tombstones.remove(&id) {
            outcomes.push(SettledItem {
                op: item.op,
                outcome,
            });
            continue;
        }
        let row = rows.remove(&id).ok_or(BillingError::NotFound(item.op))?;
        let claim = item.claim.clone();
        // The batch's lease is judged per operation (E-FR-1 ④); a take-over (`expire_in`)
        // presents the generation it just took instead.
        let state = parse_state(&row.state).map_err(persistence)?;
        let fenced = poll_fenced.contains(&id);
        match decide(row, item, fenced_generation(state, presented), fenced)? {
            Decision::Existing(settled) => outcomes.push(settled),
            Decision::Apply(a) => {
                slots.push(outcomes.len());
                claims.push(claim);
                outcomes.push(SettledItem {
                    op: item_op(&a),
                    outcome: SettleOutcome::Applied {
                        state: a.step.to,
                        amount: a.amount,
                    },
                });
                applied.push(*a);
            }
        }
    }
    deduct_free_quota(tx, &mut applied, &claims, n).await?;
    for (slot, a) in slots.iter().zip(&applied) {
        if let Some(outcome) = outcomes.get_mut(*slot) {
            outcome.outcome = SettleOutcome::Applied {
                state: a.step.to,
                amount: a.amount,
            };
        }
    }
    effects::settle_effects(tx, effects, n).await?;
    write(tx, &applied, idgen, n).await?;
    Ok(Settled { items: outcomes })
}

fn item_op(a: &Applied) -> OperationId {
    OperationId::new(from_uuid(a.row.id))
}

/// The free quota of the settlements that claim one (§8.23.9, OD-14 option A): counts their units
/// in the counter rows and discounts each cost by the units the quota paid for. The rows are
/// locked in key order after the operations and before every budget account, so no transaction
/// holds an account while it waits for a counter. Only an operation that settles in this
/// transaction gets here (a final one keeps its result), so a repeated settlement counts nothing.
/// An operation settled at its reservation (`reserved_cost`) neither counts nor discounts: the
/// reservation is what it settles at.
async fn deduct_free_quota(
    tx: &mut Transaction<'static, Postgres>,
    applied: &mut [Applied],
    claims: &[Option<FreeQuotaClaim>],
    n: &mut Statements,
) -> Result<(), BillingError> {
    let mut work: Vec<(usize, &FreeQuotaClaim)> = claims
        .iter()
        .enumerate()
        .filter_map(|(index, claim)| claim.as_ref().map(|claim| (index, claim)))
        .filter(|(index, _)| {
            applied
                .get(*index)
                .is_some_and(|a| matches!(&a.effect, Effect::Settle(s) if !s.at_reservation))
        })
        .collect();
    work.sort_by_key(|(_, claim)| {
        (
            to_uuid(claim.credential.ulid()),
            claim.group.clone(),
            ts_to_micros(claim.period_start),
        )
    });
    for (index, claim) in work {
        let credential = to_uuid(claim.credential.ulid());
        let period = ts_to_micros(claim.period_start);
        let units = i64::try_from(claim.units)
            .map_err(|_| persistence(DbError::IntegerOutOfRange("free quota units")))?;
        n.sent();
        sqlx::query!(
            "INSERT INTO free_quota_counters (credential_id, shared_group, period_start, used)
             VALUES ($1, $2, timestamptz 'epoch' + $3::bigint * interval '1 microsecond', 0)
             ON CONFLICT DO NOTHING",
            credential,
            claim.group,
            period
        )
        .execute(&mut **tx)
        .await
        .map_err(persistence)?;
        n.sent();
        let total_after = sqlx::query_scalar!(
            r#"UPDATE free_quota_counters SET used = used + $4
                WHERE credential_id = $1 AND shared_group = $2
                  AND period_start = timestamptz 'epoch' + $3::bigint * interval '1 microsecond'
            RETURNING used AS "used!""#,
            credential,
            claim.group,
            period,
            units
        )
        .fetch_one(&mut **tx)
        .await
        .map_err(persistence)?;
        let total_after = u64::try_from(total_after)
            .map_err(|_| persistence(DbError::IntegerOutOfRange("free quota used")))?;
        let freed = freed_units(claim.allowance, claim.units, total_after);
        let Some(a) = applied.get_mut(index) else {
            continue;
        };
        let Effect::Settle(settlement) = &mut a.effect else {
            continue;
        };
        let discounted = discount(settlement.cost.clone(), freed, &claim.meter)
            .map_err(|_| BillingError::InvalidBatch("the free quota discount overflows"))?;
        a.amount = discounted.total;
        settlement.cost = discounted;
        a.free_units = i64::try_from(freed)
            .map_err(|_| persistence(DbError::IntegerOutOfRange("free units")))?;
    }
    Ok(())
}

/// S2 (when a billable reservation moves), S3 and S4 (when there is something to emit) of the applied
/// transitions.
async fn write(
    tx: &mut Transaction<'static, Postgres>,
    applied: &[Applied],
    idgen: &dyn IdGen,
    n: &mut Statements,
) -> Result<(), BillingError> {
    if applied.is_empty() {
        return Ok(());
    }
    write_payloads(tx, applied, n).await?;
    let billable: Vec<Uuid> = applied
        .iter()
        .filter(|a| a.moves_reservations() && a.charge.counts_toward_budget())
        .map(|a| a.row.id)
        .collect();
    let mut held = Vec::new();
    if !billable.is_empty() {
        n.sent_lock();
        held = lock_accounts(tx, &billable).await?;
        n.lock_acquired();
    }
    finish(tx, applied, &held, idgen, n).await
}

/// S3 and S4 over the locked accounts.
async fn finish(
    tx: &mut Transaction<'static, Postgres>,
    applied: &[Applied],
    held: &[HeldRow],
    idgen: &dyn IdGen,
    n: &mut Statements,
) -> Result<(), BillingError> {
    let plan = Plan::of(applied, held, idgen)?;
    n.sent();
    write_transitions(tx, applied, &plan, idgen).await?;
    if !plan.outbox.is_empty() || !plan.pauses.is_empty() {
        n.sent();
        write_outbox(tx, applied, &plan).await?;
    }
    Ok(())
}

enum Decision {
    Existing(SettledItem),
    Apply(Box<Applied>),
}

/// The domain transition of one item: a final operation keeps its result (M2); an applied
/// transition must present the current lease generation (late evidence is fenced by the
/// evidence instead). The effect must match what the item carries: usage for a settlement or an
/// uncertain outcome, a resolution for a manual decision, nothing for an abort.
fn decide(
    row: OpRow,
    item: Item,
    presented: u64,
    poll_fenced: bool,
) -> Result<Decision, BillingError> {
    let from = parse_state(&row.state).map_err(persistence)?;
    let contract: SettlementContract = parse(
        &row.settlement_contract,
        "billing_operations.settlement_contract",
    )?;
    let invalid = || BillingError::InvalidTransition {
        from: from.name(),
        event: item.event.name(),
    };
    let step = match transition(Some(from), &item.event, contract) {
        Ok(BillingOutcome::AlreadyFinal(state)) => {
            return Ok(Decision::Existing(SettledItem {
                op: item.op,
                outcome: SettleOutcome::Existing {
                    state,
                    amount: row.settled_amount.map(Money::new),
                },
            }));
        }
        Ok(BillingOutcome::Applied(step)) => Ok(step),
        Err(e) => Err(BillingError::InvalidTransition {
            from: e.from,
            event: e.event,
        }),
    };
    // A writer whose lease was taken over is fenced whatever it attempts (§8.7.1): a worker
    // settling an operation recovery made uncertain learns that its generation is stale. Any
    // other mismatch (no lease presented, or a lease newer than the operation's, such as a
    // batch lease over an attached operation still reserved) gets the transition's verdict first.
    let current = u64::try_from(row.lease_generation)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("lease_generation")))?;
    match fencing(Some(from), &item.event) {
        Fencing::LeaseGeneration
            if presented != current
                && (step.is_ok() || (presented != 0 && presented < current)) =>
        {
            return Err(BillingError::StaleGeneration { presented, current });
        }
        Fencing::LeaseGeneration | Fencing::None | Fencing::EvidenceOnly => {}
        Fencing::PollGeneration if poll_fenced => {}
        Fencing::PollGeneration => return Err(invalid()),
    }
    let step = step?;
    let (effect, resolution) = match (step.to, step.effect, item.payload) {
        (BillingOpState::Settled, ReservationEffect::ConvertToSettled, Payload::Usage(m)) => (
            Effect::Settle(Box::new(settlement(&row, step.basis, contract, *m)?)),
            None,
        ),
        (BillingOpState::Settled, ReservationEffect::ConvertToSettled, Payload::Resolution(r)) => {
            let verified = r.verified.ok_or_else(invalid)?;
            if verified.is_negative() {
                return Err(BillingError::InvalidBatch(
                    "a verified amount is never negative",
                ));
            }
            (Effect::Settle(Box::new(resolved(&row, verified)?)), Some(r))
        }
        (BillingOpState::Uncertain, ReservationEffect::Keep, Payload::Usage(m)) => (
            Effect::Uncertain {
                evidence: m.evidence,
            },
            None,
        ),
        (
            BillingOpState::Cancelled,
            ReservationEffect::Release,
            Payload::Bare | Payload::Expiry,
        ) => (Effect::Release, None),
        (BillingOpState::Uncertain, ReservationEffect::Keep, Payload::Expiry) => {
            (Effect::Uncertain { evidence: None }, None)
        }
        (BillingOpState::Settled, ReservationEffect::ConvertToSettled, Payload::Expiry) => (
            Effect::Settle(Box::new(contract_settlement(&row, step.basis, contract)?)),
            None,
        ),
        (BillingOpState::Cancelled, ReservationEffect::Release, Payload::Resolution(r))
            if r.verified.is_none() =>
        {
            (Effect::Release, Some(r))
        }
        _ => return Err(invalid()),
    };
    make_applied(row, Some(from), step, effect, resolution).map(|a| Decision::Apply(Box::new(a)))
}

fn make_applied(
    row: OpRow,
    from: Option<BillingOpState>,
    step: BillingStep,
    effect: Effect,
    resolution: Option<Resolution>,
) -> Result<Applied, BillingError> {
    let charge = parse(&row.charge_policy, "billing_operations.charge_policy")?;
    let origin = parse(&row.origin, "billing_operations.origin")?;
    let amount = match &effect {
        Effect::Settle(s) => s.cost.total,
        Effect::Uncertain { .. } | Effect::Release => Money::ZERO,
    };
    Ok(Applied {
        row,
        free_units: 0,
        from,
        step,
        amount,
        charge,
        origin,
        effect,
        resolution,
    })
}

/// The price version the operation was admitted under (its rows' columns).
fn admitted_version(row: &OpRow) -> Result<PriceVersion, BillingError> {
    Ok(PriceVersion {
        catalog: CatalogVersionId::new(from_uuid(row.catalog_version_id)),
        overrides: OverridesRevision(
            u64::try_from(row.overrides_revision)
                .map_err(|_| persistence(DbError::IntegerOutOfRange("overrides_revision")))?,
        ),
    })
}

/// The `settled_by` evidence of an operation settled at its reservation because the reported usage
/// carried a meter the admission bound did not price.
const PRICE_MISSING_RESERVED: &str = "price_missing_reserved";

/// The `settled_by` evidence of an operation settled at its reservation because the usage the
/// upstream answered could not all be read ([`ReservationReason::UnreadableUsage`]).
const UNREADABLE_USAGE_RESERVED: &str = "unreadable_usage_reserved";

/// The `settled_by` evidence of a settlement at the reservation, `None` when it settles at its
/// cost: the item's [`ReservationReason`], else a cost with an unpriced meter (user rulings
/// 2026-12-05).
fn reservation_reason(m: &Metered) -> Option<&'static str> {
    match m.settle_at_reservation {
        Some(ReservationReason::UnreadableUsage) => Some(UNREADABLE_USAGE_RESERVED),
        None if !m.cost.is_complete() => Some(PRICE_MISSING_RESERVED),
        None => None,
    }
}

/// A metered settlement: a proven-zero basis carries amount 0, the cost is priced under the
/// admission's price version, a contract estimate carries estimated usage (M7). Upstream-reported
/// usage (`Authoritative` on a metered contract) beyond the operation's bound is a contract
/// overage of its deployment (R8); estimates and price-contract amounts are not compared. A cost
/// with any unpriced meter, or an item that asks for it, settles at the reservation
/// (`reserved_cost`).
fn settlement(
    row: &OpRow,
    basis: Option<SettlementBasis>,
    contract: SettlementContract,
    m: Metered,
) -> Result<Settlement, BillingError> {
    let reason = reservation_reason(&m);
    if basis == Some(SettlementBasis::ProvenZero)
        && (m.cost.total != Money::ZERO || reason.is_some())
    {
        return Err(BillingError::InvalidBatch(
            "a proven-zero settlement carries a non-zero amount",
        ));
    }
    if m.cost.price_version != admitted_version(row)? {
        return Err(BillingError::InvalidBatch(
            "the cost is priced under another price version than the admission",
        ));
    }
    let usage = m.detail.usage();
    if basis == Some(SettlementBasis::ContractEstimated)
        && usage.is_some_and(|u| u.usage_source != UsageSource::Estimated)
    {
        return Err(BillingError::InvalidBatch(
            "a contract estimate must carry estimated usage",
        ));
    }
    let mut overage = Vec::new();
    if let (Some(SettlementBasis::Authoritative), SettlementContract::Metered, Some(_), Some(u)) =
        (basis, contract, row.deployment_id, usage)
    {
        let bound: UpperBound =
            serde_json::from_value(row.bound_units.clone()).map_err(persistence)?;
        overage = exceeds(&bound, u);
    }
    let (cost, evidence) = match reason {
        None => (m.cost, m.evidence),
        Some(settled_by) => reserved_cost(row, settled_by, m.cost, m.evidence)?,
    };
    Ok(Settlement {
        detail: m.detail,
        cost,
        evidence,
        meta: m.meta,
        status: UsageEventStatus::Settled,
        overage,
        at_reservation: reason.is_some(),
    })
}

/// The one settlement at the operation's reservation (`upper_bound`): a reported cost with a meter
/// the admission bound did not price (ruling 39) or usage that could not all be read (ruling 25)
/// settles there, never at the partial sum of the priced lines, never at zero and never above the
/// reservation (user rulings 2026-12-05). The breakdown keeps the unpriced meters and has no lines,
/// so its total is the reservation; the evidence records why (`settled_by`) and what was reported.
/// Such an event is not backfilled: the reservation already charged what was not priced.
fn reserved_cost(
    row: &OpRow,
    settled_by: &'static str,
    reported: CostBreakdown,
    evidence: Option<Value>,
) -> Result<(CostBreakdown, Option<Value>), BillingError> {
    let reserved = Money::new(row.upper_bound);
    let missing = serde_json::to_value(&reported.price_missing).map_err(persistence)?;
    tracing::warn!(
        event = "settlement_at_reservation",
        settled_by,
        operation = %row.id,
        reserved = %reserved.amount(),
        reported = %reported.total.amount(),
        price_missing = %missing,
    );
    let evidence = serde_json::json!({
        "settled_by": settled_by,
        "price_missing": missing,
        "reported_amount": reported.total.amount().to_string(),
        "reported": evidence,
    });
    let cost = CostBreakdown {
        total: reserved,
        lines: Vec::new(),
        ..reported
    };
    Ok((cost, Some(evidence)))
}

/// A manual resolution at `verified`: no basis, a `resolved` event described by the operation row
/// with no metered usage (`row_detail`).
fn resolved(row: &OpRow, verified: Money) -> Result<Settlement, BillingError> {
    Ok(Settlement {
        detail: row_detail(row)?,
        cost: row_cost(row, verified)?,
        evidence: None,
        meta: EventMeta::default(),
        status: UsageEventStatus::Resolved,
        overage: Vec::new(),
        at_reservation: false,
    })
}

/// A price contract whose lease expired after dispatch (§8.7.1 write-back): settled by recovery
/// at the price-table amount the operation was admitted with (its `upper_bound`), on the basis
/// the domain transition records (`Authoritative`), never re-derived. The spend event is
/// described by the operation row with no metered usage (`row_detail`).
fn contract_settlement(
    row: &OpRow,
    basis: Option<SettlementBasis>,
    contract: SettlementContract,
) -> Result<Settlement, BillingError> {
    if contract != SettlementContract::PriceContract {
        return Err(BillingError::InvalidTransition {
            from: BillingOpState::Dispatched.name(),
            event: BillingEvent::LeaseExpired.name(),
        });
    }
    let detail = row_detail(row)?;
    let evidence = serde_json::json!({ "settled_by": "lease_expired" });
    settlement(
        row,
        basis,
        contract,
        Metered {
            detail,
            cost: row_cost(row, Money::new(row.upper_bound))?,
            evidence: Some(evidence),
            meta: EventMeta::default(),
            settle_at_reservation: None,
        },
    )
}

/// The usage detail of an outcome recorded from the operation row alone, with no metered usage
/// (recovery of a price contract, manual resolution): a model-group operation with a deployment
/// is a call of that group; every other operation (attached guardrail, tool, service, or no
/// deployment) is described by its resource, deployment and provider (E-FR-1 ⑥).
fn row_detail(row: &OpRow) -> Result<UsageDetail, BillingError> {
    let kind: ResourceKind = parse(&row.resource_kind, "billing_operations.resource_kind")?;
    let deployment = row.deployment_id.map(|d| DeploymentId::new(from_uuid(d)));
    Ok(match (kind, deployment) {
        (ResourceKind::ModelGroup, Some(deployment)) => {
            let group = ModelGroupId::new(from_uuid(row.resource_id));
            UsageDetail::Llm {
                requested_group: group,
                served_group: group,
                deployment,
                provider: row.provider.clone().unwrap_or_default(),
                captured_model: row.captured_model.clone(),
                usage: Usage::default(),
                cache_hit: false,
            }
        }
        _ => UsageDetail::Operation {
            resource: ResourceRef::from_parts(kind, from_uuid(row.resource_id)),
            deployment,
            provider: row.provider.clone(),
        },
    })
}

/// A cost of `total` without price lines under the operation's admission price version.
fn row_cost(row: &OpRow, total: Money) -> Result<CostBreakdown, BillingError> {
    Ok(CostBreakdown {
        total,
        lines: Vec::new(),
        price_missing: BTreeSet::new(),
        price_tier_fallback: BTreeSet::new(),
        price_version: admitted_version(row)?,
    })
}

/// S1: the batch's operations in id order, locked.
async fn lock_operations(
    tx: &mut Transaction<'static, Postgres>,
    ids: &[Uuid],
) -> Result<Vec<OpRow>, BillingError> {
    sqlx::query_as!(
        OpRow,
        r#"SELECT o.id, o.state, o.settlement_contract, o.lease_generation, o.settled_amount,
                  o.request_id, o.attempt_index, o.part_index, o.slot, o.role, o.attached_role,
                  o.origin, o.charge_policy, o.parent_operation_id,
                  p.request_id AS "parent_request_id?", o.org_id, o.team_id, o.project_id,
                  o.key_id, o.user_id, o.end_user_id, o.membership_id, o.tags, o.tag_ids,
                  o.resource_kind, o.resource_id, o.deployment_id, o.provider,
                  o.catalog_version_id, o.overrides_revision, o.upper_bound, o.bound_units,
                  o.event_id, (extract(epoch FROM o.event_at) * 1000000)::bigint AS "event_at_us!",
                  o.session_id,
                  o.captured_model,
                  o.event_controls,
                  COALESCE(o.lease_until < clock_timestamp(), false) AS "lease_expired!"
             FROM billing_operations o
             LEFT JOIN billing_operations p ON p.id = o.parent_operation_id
            WHERE o.id = ANY($1)
            ORDER BY o.id
              FOR UPDATE OF o"#,
        ids
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(persistence)
}

/// S1b: the tombstones of archived operations (read-only, no account lock; R9).
async fn read_tombstones(
    tx: &mut Transaction<'static, Postgres>,
    missing: &[Uuid],
) -> Result<HashMap<Uuid, SettleOutcome>, BillingError> {
    let rows = sqlx::query!(
        "SELECT operation_id, final_state, settled_amount
           FROM billing_operation_tombstones WHERE operation_id = ANY($1)",
        missing
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(persistence)?;
    rows.into_iter()
        .map(|row| {
            let state = parse_state(&row.final_state).map_err(persistence)?;
            Ok((
                row.operation_id,
                SettleOutcome::Existing {
                    state,
                    amount: row.settled_amount.map(Money::new),
                },
            ))
        })
        .collect()
}

/// S2: the accounts holding reservations of the given operations, locked in id order (the
/// admission order, §8.2).
async fn lock_accounts(
    tx: &mut Transaction<'static, Postgres>,
    ops: &[Uuid],
) -> Result<Vec<HeldRow>, BillingError> {
    sqlx::query_as!(
        HeldRow,
        r#"SELECT a.id AS account_id, a.scope_kind, a.scope_id, a.resource_kind, a.resource_id,
                  a.period_type, a.period_start::text AS "period_start!", a.hard_limit,
                  a.soft_limit, a.settled, a.reserved, a.adjustments, r.operation_id, r.amount
             FROM budget_reservations r
             JOIN budget_accounts a ON a.id = r.account_id
            WHERE r.operation_id = ANY($1) AND r.state = 'held'
            ORDER BY a.id, r.operation_id
              FOR UPDATE OF a"#,
        ops
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(persistence)
}

/// Movement of one locked account.
struct AccountDelta {
    held: Decimal,
    actual: Decimal,
}

/// One `spend_rollups` row key (D22).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct RollupKey {
    pub(crate) scope_type: &'static str,
    pub(crate) scope_id: String,
    pub(crate) period_type: &'static str,
    pub(crate) period_start: String,
    pub(crate) resource_kind: String,
    pub(crate) resource_id: Uuid,
    pub(crate) provider: String,
}

#[derive(Debug, Default)]
struct RollupDelta {
    cost: Decimal,
    metered_only_cost: Decimal,
    input_tokens: i64,
    output_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
    requests: i64,
}

/// One `event_outbox` row.
struct OutboxRow {
    event_id: Uuid,
    kind: &'static str,
    org_id: Uuid,
    team_id: Uuid,
    metadata: Value,
    payload_ref: Option<Uuid>,
    dedup_key: Option<String>,
}

/// One `deployment_contract_pauses` row (R8).
struct PauseRow {
    deployment_id: Uuid,
    operation_id: Uuid,
    meters: Value,
}

/// Everything the writes need, computed under the account locks.
struct Plan {
    accounts: BTreeMap<Uuid, AccountDelta>,
    rollups: BTreeMap<RollupKey, RollupDelta>,
    outbox: Vec<OutboxRow>,
    pauses: Vec<PauseRow>,
    /// Net change of `billing_backlog.uncertain_count` per `(org, deployment)` (D9; no deployment:
    /// the organization-level row).
    backlog: BTreeMap<(Uuid, Option<Uuid>), i64>,
}

impl Plan {
    fn of(applied: &[Applied], held: &[HeldRow], idgen: &dyn IdGen) -> Result<Plan, BillingError> {
        let by_id: HashMap<Uuid, &Applied> = applied.iter().map(|a| (a.row.id, a)).collect();
        let mut accounts: BTreeMap<Uuid, AccountDelta> = BTreeMap::new();
        for row in held {
            let a = by_id
                .get(&row.operation_id)
                .ok_or_else(|| persistence("a reservation of an unknown operation was locked"))?;
            let delta = accounts.entry(row.account_id).or_insert(AccountDelta {
                held: Decimal::ZERO,
                actual: Decimal::ZERO,
            });
            delta.held = add(delta.held, row.amount)?;
            delta.actual = add(delta.actual, a.amount.amount())?;
        }
        let mut outbox = Vec::new();
        let mut pauses = Vec::new();
        let mut paused = BTreeSet::new();
        let mut rollups = BTreeMap::new();
        let mut backlog: BTreeMap<(Uuid, Option<Uuid>), i64> = BTreeMap::new();
        for a in applied {
            if let Some(s) = a.settlement() {
                outbox.push(OutboxRow {
                    event_id: a.row.event_id,
                    kind: if s.meta.error.is_some() {
                        "usage_failed"
                    } else {
                        "usage"
                    },
                    org_id: a.row.org_id,
                    team_id: a.row.team_id,
                    metadata: serde_json::to_value(usage_event(a, s).map_err(persistence)?)
                        .map_err(persistence)?,
                    payload_ref: s
                        .meta
                        .payload
                        .as_ref()
                        .map(|p| to_uuid(p.payload_ref.ulid())),
                    dedup_key: None,
                });
                add_rollups(&mut rollups, a, s)?;
                if let Some(row) = llm_exception(a, s, idgen)? {
                    outbox.push(row);
                }
                if let (Some(deployment), false) = (a.row.deployment_id, s.overage.is_empty()) {
                    let (row, pause) = overage(a, deployment, &s.overage, idgen)?;
                    outbox.push(row);
                    if paused.insert(deployment) {
                        pauses.push(pause);
                    }
                }
            }
            // An operation without a deployment counts in its organization-level backlog
            // (`deployment_id` NULL, E-FR-1 ⑥).
            let into = i64::from(a.step.to == BillingOpState::Uncertain);
            let out = i64::from(a.from == Some(BillingOpState::Uncertain));
            if into != out {
                *backlog
                    .entry((a.row.org_id, a.row.deployment_id))
                    .or_default() += into - out;
            }
        }
        outbox.extend(alerts(&by_id, held, &accounts, idgen)?);
        Ok(Plan {
            accounts,
            rollups,
            outbox,
            pauses,
            backlog,
        })
    }
}

/// The `llm_exceptions` alert of an attempt that ended in an upstream failure worth paging on
/// (design §8.22.2): never a client error, an authentication failure or a cancellation. The
/// outbox key is the dedup key, so a burst inside one window writes one row.
fn llm_exception(
    a: &Applied,
    s: &Settlement,
    idgen: &dyn IdGen,
) -> Result<Option<OutboxRow>, BillingError> {
    let Some(ErrorClass::Upstream(class)) = s.meta.error else {
        return Ok(None);
    };
    let Some(class_name) = exception_class(class) else {
        return Ok(None);
    };
    let r = &a.row;
    let deployment = r.deployment_id.map_or_else(
        || "none".to_owned(),
        |d| DeploymentId::new(from_uuid(d)).to_string(),
    );
    let key = dedup_key(&AlertFacts::LlmException {
        org: OrgId::new(from_uuid(r.org_id)),
        team: TeamId::new(from_uuid(r.team_id)),
        deployment: deployment.clone(),
        error_class: class_name.to_owned(),
        at: ts_from_micros(r.event_at_us).map_err(persistence)?,
    });
    Ok(Some(OutboxRow {
        event_id: to_uuid(idgen.ulid()),
        kind: "alert",
        org_id: r.org_id,
        team_id: r.team_id,
        metadata: serde_json::json!({
            "alert_type": "llm_exceptions",
            "dedup_key": key,
            "deployment_id": deployment,
            "provider": r.provider,
            "error_class": class_name,
            "request_id": RequestId::from_ulid(from_uuid(r.request_id)).to_string(),
            "key_id": r.key_id.map(|id| ApiKeyId::new(from_uuid(id)).to_string()),
        }),
        payload_ref: None,
        dedup_key: Some(key),
    }))
}

/// The `contract_overage` event of an operation (one per operation and deployment) and the pause
/// of its deployment (R8).
fn overage(
    a: &Applied,
    deployment: Uuid,
    meters: &[Meter],
    idgen: &dyn IdGen,
) -> Result<(OutboxRow, PauseRow), BillingError> {
    let meters = serde_json::to_value(meters).map_err(persistence)?;
    let deployment_id = DeploymentId::new(from_uuid(deployment));
    let op = OperationId::new(from_uuid(a.row.id));
    Ok((
        OutboxRow {
            event_id: to_uuid(idgen.ulid()),
            kind: "contract_overage",
            org_id: a.row.org_id,
            team_id: a.row.team_id,
            metadata: serde_json::json!({
                "deployment_id": deployment_id.to_string(),
                "operation_id": op.to_string(),
                "meters": meters,
                "bound": a.row.upper_bound,
                "cost": a.amount,
            }),
            payload_ref: None,
            dedup_key: Some(format!("contract_overage:{deployment_id}:{op}")),
        },
        PauseRow {
            deployment_id: deployment,
            operation_id: a.row.id,
            meters,
        },
    ))
}

/// `budget_alert` rows for every threshold an account's settled amount crosses (D21); the
/// dedup key names the account's scope, period and threshold.
fn alerts(
    applied: &HashMap<Uuid, &Applied>,
    held: &[HeldRow],
    accounts: &BTreeMap<Uuid, AccountDelta>,
    idgen: &dyn IdGen,
) -> Result<Vec<OutboxRow>, BillingError> {
    let mut rows = Vec::new();
    let mut seen = BTreeSet::new();
    for row in held {
        if !seen.insert(row.account_id) {
            continue;
        }
        let (Some(delta), Some(a)) = (
            accounts.get(&row.account_id),
            applied.get(&row.operation_id),
        ) else {
            return Err(persistence("an account delta is missing"));
        };
        let before = Money::new(row.settled);
        let after = Money::new(add(row.settled, delta.actual)?);
        let balance = AccountBalance {
            hard_limit: row.hard_limit.map(Money::new),
            soft_limit: row.soft_limit.map(Money::new),
            settled: before,
            reserved: Money::new(row.reserved),
            adjustments: Money::new(row.adjustments),
        };
        let resource = match (&row.resource_kind, row.resource_id) {
            (Some(kind), Some(id)) => format!(":{kind}:{}", from_uuid(id)),
            _ => String::new(),
        };
        for threshold in crossed_thresholds(&balance, before, after) {
            let name = threshold_name(threshold);
            rows.push(OutboxRow {
                event_id: to_uuid(idgen.ulid()),
                kind: "budget_alert",
                org_id: a.row.org_id,
                team_id: a.row.team_id,
                metadata: serde_json::json!({
                    "scope_kind": row.scope_kind,
                    "scope_id": row.scope_id,
                    "resource_kind": row.resource_kind,
                    "resource_id": row.resource_id.map(|id| from_uuid(id).to_string()),
                    "period_type": row.period_type,
                    "period_start": row.period_start,
                    "threshold": name,
                    "settled_before": before,
                    "settled_after": after,
                    "hard_limit": row.hard_limit,
                    "soft_limit": row.soft_limit,
                    "adjustments": row.adjustments,
                }),
                payload_ref: None,
                dedup_key: Some(dedup_key(&AlertFacts::Budget {
                    scope: format!("{}:{}{resource}", row.scope_kind, row.scope_id),
                    period: format!("{}:{}", row.period_type, row.period_start),
                    threshold: name.to_owned(),
                    limit_fingerprint: limit_fingerprint(
                        row.hard_limit,
                        row.soft_limit,
                        row.adjustments,
                    ),
                })),
            });
        }
    }
    Ok(rows)
}

/// The limits an alert was raised under: a moved limit makes the same threshold alert again.
fn limit_fingerprint(hard: Option<Decimal>, soft: Option<Decimal>, adjustments: Decimal) -> String {
    let show = |limit: Option<Decimal>| {
        limit.map_or_else(|| "none".to_owned(), |d| d.normalize().to_string())
    };
    format!(
        "hard={};soft={};adj={}",
        show(hard),
        show(soft),
        adjustments.normalize()
    )
}

fn threshold_name(t: AlertThreshold) -> &'static str {
    match t {
        AlertThreshold::SoftLimit => "soft_limit",
        AlertThreshold::Pct85 => "pct85",
        AlertThreshold::Pct95 => "pct95",
        AlertThreshold::Pct100 => "pct100",
    }
}

fn status_name(s: UsageEventStatus) -> &'static str {
    match s {
        UsageEventStatus::Settled => "settled",
        UsageEventStatus::Resolved => "resolved",
    }
}

/// The facts of an operation that select its rollup rows (D22).
pub(crate) struct RollupSource<'a> {
    pub(crate) team: Uuid,
    pub(crate) org: Uuid,
    pub(crate) key: Option<Uuid>,
    pub(crate) project: Option<Uuid>,
    pub(crate) membership: Option<Uuid>,
    pub(crate) end_user: Option<Uuid>,
    pub(crate) tags: &'a [Uuid],
    pub(crate) resource_kind: &'a str,
    pub(crate) resource_id: Uuid,
    pub(crate) provider: Option<&'a str>,
    pub(crate) event_at: jiff::Timestamp,
}

/// The rollup rows of one operation (D22): its key, team, org, project, membership, end user and
/// every tag, each by UTC day and month of the operation's `event_at`, and its `org_team` row, the
/// one row of the operation that carries both its organization and its team: its scope id is
/// `<org_id>:<team_id>`, so the org_team rows of an organization add up to its org row.
pub(crate) fn rollup_keys(source: &RollupSource<'_>) -> Vec<RollupKey> {
    let mut scopes: Vec<(&'static str, String)> = vec![
        ("team", from_uuid(source.team).to_string()),
        ("org", from_uuid(source.org).to_string()),
        (
            "org_team",
            format!("{}:{}", from_uuid(source.org), from_uuid(source.team)),
        ),
    ];
    for (kind, id) in [
        ("key", source.key),
        ("project", source.project),
        ("membership", source.membership),
        ("end_user", source.end_user),
    ] {
        if let Some(id) = id {
            scopes.push((kind, from_uuid(id).to_string()));
        }
    }
    scopes.extend(
        source
            .tags
            .iter()
            .map(|id| ("tag", from_uuid(*id).to_string())),
    );
    scopes
        .into_iter()
        .flat_map(|(scope_type, scope_id)| {
            [("day", BudgetPeriod::Day), ("month", BudgetPeriod::Month)].map(
                |(period_type, period)| RollupKey {
                    scope_type,
                    scope_id: scope_id.clone(),
                    period_type,
                    period_start: period_start(period, source.event_at).to_string(),
                    resource_kind: source.resource_kind.to_owned(),
                    resource_id: source.resource_id,
                    provider: source.provider.unwrap_or_default().to_owned(),
                },
            )
        })
        .collect()
}

/// The rollup rows of one operation (D22). `MeteredOnly` adds to `metered_only_cost` instead of
/// `cost`; `requests` counts only user-originated operations.
fn add_rollups(
    rollups: &mut BTreeMap<RollupKey, RollupDelta>,
    a: &Applied,
    s: &Settlement,
) -> Result<(), BillingError> {
    let r = &a.row;
    let tokens = s
        .detail
        .usage()
        .map(token_columns)
        .transpose()?
        .unwrap_or_default();
    let (cost, metered_only_cost) = match a.charge {
        ChargePolicy::Billable => (a.amount.amount(), Decimal::ZERO),
        ChargePolicy::MeteredOnly => (Decimal::ZERO, a.amount.amount()),
    };
    let requests = i64::from(a.origin.counts_as_request());
    let source = RollupSource {
        team: r.team_id,
        org: r.org_id,
        key: r.key_id,
        project: r.project_id,
        membership: r.membership_id,
        end_user: r.end_user_id,
        tags: &r.tag_ids,
        resource_kind: &r.resource_kind,
        resource_id: r.resource_id,
        provider: r.provider.as_deref(),
        event_at: ts_from_micros(r.event_at_us).map_err(persistence)?,
    };
    for key in rollup_keys(&source) {
        let d = rollups.entry(key).or_default();
        d.cost = add(d.cost, cost)?;
        d.metered_only_cost = add(d.metered_only_cost, metered_only_cost)?;
        d.input_tokens = add_count(d.input_tokens, tokens.input)?;
        d.output_tokens = add_count(d.output_tokens, tokens.output)?;
        d.cache_read_tokens = add_count(d.cache_read_tokens, tokens.cache_read)?;
        d.cache_write_tokens = add_count(d.cache_write_tokens, tokens.cache_write)?;
        d.requests = add_count(d.requests, requests)?;
    }
    Ok(())
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct TokenColumns {
    pub(super) input: i64,
    pub(super) output: i64,
    pub(super) cache_read: i64,
    pub(super) cache_write: i64,
}

/// The rollup token columns: input = uncached text, audio, image and video input; output = text,
/// reasoning, audio and image output; cache read = text, audio and image reads; cache write =
/// every write TTL.
pub(super) fn token_columns(u: &Usage) -> Result<TokenColumns, BillingError> {
    let sum = |parts: &[u64]| -> Result<i64, BillingError> {
        parts
            .iter()
            .try_fold(0u64, |acc, n| acc.checked_add(*n))
            .and_then(|total| i64::try_from(total).ok())
            .ok_or_else(|| persistence(DbError::IntegerOutOfRange("usage token count")))
    };
    Ok(TokenColumns {
        input: sum(&[u.input_uncached, u.audio_in, u.image_in, u.video_in])?,
        output: sum(&[u.output_text, u.output_reasoning, u.audio_out, u.image_out])?,
        cache_read: sum(&[u.cache_read, u.cache_read_audio, u.cache_read_image])?,
        cache_write: sum(&[u.cache_write_5m, u.cache_write_1h, u.cache_write_12h])?,
    })
}

/// The usage event of a settled operation (§6.4): the `event_outbox(kind = usage)` metadata;
/// the `spend_events` row is written from the same operation row.
fn usage_event(a: &Applied, s: &Settlement) -> Result<UsageEvent, DbError> {
    let r = &a.row;
    let role = OperationRole::from_parts(&r.role, r.attached_role.as_deref()).map_err(|_| {
        DbError::Unreadable {
            column: "billing_operations.role",
            value: r.role.clone(),
        }
    })?;
    let kind: ResourceKind = parse_db(&r.resource_kind, "billing_operations.resource_kind")?;
    Ok(UsageEvent {
        event_id: EventId::new(from_uuid(r.event_id)),
        operation_id: OperationId::new(from_uuid(r.id)),
        request_id: RequestId::from_ulid(from_uuid(r.request_id)),
        attempt_index: u16::try_from(r.attempt_index)
            .map_err(|_| DbError::IntegerOutOfRange("attempt_index"))?,
        part_index: u32::try_from(r.part_index)
            .map_err(|_| DbError::IntegerOutOfRange("part_index"))?,
        slot: Slot(u16::try_from(r.slot).map_err(|_| DbError::IntegerOutOfRange("slot"))?),
        role,
        origin: a.origin,
        parent_operation_id: r
            .parent_operation_id
            .map(|id| OperationId::new(from_uuid(id))),
        parent_request_id: r
            .parent_request_id
            .map(|id| RequestId::from_ulid(from_uuid(id))),
        org: OrgId::new(from_uuid(r.org_id)),
        team: TeamId::new(from_uuid(r.team_id)),
        project: r.project_id.map(|id| ProjectId::new(from_uuid(id))),
        key: r.key_id.map(|id| ApiKeyId::new(from_uuid(id))),
        user: r.user_id.map(|id| UserId::new(from_uuid(id))),
        end_user: r.end_user_id.map(|id| EndUserId::new(from_uuid(id))),
        tags: r.tags.clone(),
        resource: ResourceRef::from_parts(kind, from_uuid(r.resource_id)),
        charge: a.charge,
        settlement_basis: a.step.basis,
        price_version: s.cost.price_version,
        cost: a.amount,
        price_missing: !s.cost.is_complete(),
        status: s.status,
        detail: s.detail.clone(),
        session_id: r.session_id.clone(),
        credential_source: None,
        event_at: ts_from_micros(r.event_at_us)?,
        trace: s.meta.trace,
        timeline: s.meta.timeline,
        error: s.meta.error,
        adjusts_event_id: None,
        controls: EventControls::from_stored(r.event_controls.clone()),
        imported: false,
        agent_actor_id: s.meta.agent.and_then(|agent| agent.actor),
        agent_target_id: s.meta.agent.and_then(|agent| agent.target),
        agent_billing_id: s.meta.agent.and_then(|agent| agent.billing()),
    })
}

/// The `requested_group_id`, `served_group_id` and `cache_hit` columns of a spend event: set by
/// a model-group call, empty and false for every other kind of detail.
pub(super) fn group_columns(detail: &UsageDetail) -> (Option<Uuid>, Option<Uuid>, bool) {
    match detail {
        UsageDetail::Llm {
            requested_group,
            served_group,
            cache_hit,
            ..
        } => (
            Some(to_uuid(requested_group.ulid())),
            Some(to_uuid(served_group.ulid())),
            *cache_hit,
        ),
        UsageDetail::Service { .. }
        | UsageDetail::Tool { .. }
        | UsageDetail::Storage { .. }
        | UsageDetail::Operation { .. } => (None, None, false),
    }
}

/// Column arrays of the operation updates, spend events and resolutions of S3.
#[derive(Default)]
struct TransitionColumns {
    res_ops: Vec<Uuid>,
    res_states: Vec<String>,
    res_amounts: Vec<Option<Decimal>>,
    op_ids: Vec<Uuid>,
    states: Vec<String>,
    bases: Vec<Option<String>>,
    amounts: Vec<Option<Decimal>>,
    evidence: Vec<Option<Value>>,
    resolved: Vec<bool>,
    terminal: Vec<bool>,
    ev_ids: Vec<Uuid>,
    parent_requests: Vec<Option<Uuid>>,
    price_missing: Vec<bool>,
    details: Vec<Value>,
    breakdowns: Vec<Value>,
    statuses: Vec<String>,
    requested_groups: Vec<Option<Uuid>>,
    served_groups: Vec<Option<Uuid>>,
    cache_hits: Vec<bool>,
    mocks: Vec<bool>,
    controls_used: Vec<Value>,
    credential_sources: Vec<Option<String>>,
    routing_decisions: Vec<Option<Value>>,
    free_units: Vec<i64>,
    agent_actors: Vec<Option<Uuid>>,
    agent_targets: Vec<Option<Uuid>>,
    agent_billings: Vec<Option<Uuid>>,
    rz_ids: Vec<Uuid>,
    rz_ops: Vec<Uuid>,
    rz_decisions: Vec<String>,
    rz_verified: Vec<Option<Decimal>>,
    rz_evidence: Vec<Value>,
    rz_actors: Vec<Uuid>,
    rz_before: Vec<Decimal>,
    rz_after: Vec<Decimal>,
}

impl TransitionColumns {
    fn of(applied: &[Applied], idgen: &dyn IdGen) -> Result<TransitionColumns, BillingError> {
        let mut c = TransitionColumns::default();
        for a in applied {
            let settlement = a.settlement();
            if a.moves_reservations() && a.charge.counts_toward_budget() {
                c.res_ops.push(a.row.id);
                c.res_states.push(
                    if settlement.is_some() {
                        "settled"
                    } else {
                        "released"
                    }
                    .to_owned(),
                );
                c.res_amounts.push(settlement.map(|_| a.amount.amount()));
            }
            c.op_ids.push(a.row.id);
            c.states.push(a.step.to.name().to_owned());
            c.bases
                .push(a.step.basis.map(|basis| basis.name().to_owned()));
            c.amounts.push(settlement.map(|_| a.amount.amount()));
            c.evidence.push(match &a.effect {
                Effect::Settle(s) => s.evidence.clone(),
                Effect::Uncertain { evidence } => evidence.clone(),
                Effect::Release => None,
            });
            c.resolved
                .push(settlement.is_some() && a.resolution.is_some());
            c.terminal.push(matches!(
                a.step.to,
                BillingOpState::Settled | BillingOpState::Cancelled
            ));
            if let Some(s) = settlement {
                c.ev_ids.push(a.row.id);
                c.parent_requests.push(a.row.parent_request_id);
                c.price_missing.push(!s.cost.is_complete());
                c.details
                    .push(serde_json::to_value(&s.detail).map_err(persistence)?);
                c.breakdowns
                    .push(serde_json::to_value(&s.cost).map_err(persistence)?);
                c.statuses.push(status_name(s.status).to_owned());
                let (requested, served, cache_hit) = group_columns(&s.detail);
                c.requested_groups.push(requested);
                c.served_groups.push(served);
                c.cache_hits.push(cache_hit);
                c.mocks.push(s.meta.mock);
                c.controls_used
                    .push(serde_json::to_value(&s.meta.controls_used).map_err(persistence)?);
                c.credential_sources.push(s.meta.credential_source.clone());
                c.routing_decisions.push(s.meta.routing_decision.clone());
                c.free_units.push(a.free_units);
                let agent = s.meta.agent.unwrap_or_default();
                c.agent_actors
                    .push(agent.actor.map(|id| to_uuid(id.ulid())));
                c.agent_targets
                    .push(agent.target.map(|id| to_uuid(id.ulid())));
                c.agent_billings
                    .push(agent.billing().map(|id| to_uuid(id.ulid())));
            }
            if let Some(r) = &a.resolution {
                c.rz_ids.push(to_uuid(idgen.ulid()));
                c.rz_ops.push(a.row.id);
                c.rz_decisions.push(
                    if r.verified.is_some() {
                        "settled"
                    } else {
                        "not_executed"
                    }
                    .to_owned(),
                );
                c.rz_verified.push(r.verified.map(|m| m.amount()));
                c.rz_evidence.push(r.evidence.clone());
                c.rz_actors.push(to_uuid(r.actor.ulid()));
                c.rz_before.push(a.row.upper_bound);
                c.rz_after.push(a.amount.amount());
            }
        }
        Ok(c)
    }
}

/// S3: accounts, reservations, operation states, spend events, rollups, the uncertain backlog
/// and manual resolutions in one statement. Rollups are inserted in primary-key order (D22);
/// backlog increments are upserted, decrements update the rows their increments created.
async fn write_transitions(
    tx: &mut Transaction<'static, Postgres>,
    applied: &[Applied],
    plan: &Plan,
    idgen: &dyn IdGen,
) -> Result<(), BillingError> {
    let acc_ids: Vec<Uuid> = plan.accounts.keys().copied().collect();
    let acc_held: Vec<Decimal> = plan.accounts.values().map(|d| d.held).collect();
    let acc_actual: Vec<Decimal> = plan.accounts.values().map(|d| d.actual).collect();
    let c = TransitionColumns::of(applied, idgen)?;
    let r = RollupColumns::of(&plan.rollups);
    let (mut inc_orgs, mut inc_deps, mut inc_n) = (Vec::new(), Vec::new(), Vec::new());
    let (mut dec_orgs, mut dec_deps, mut dec_n) = (Vec::new(), Vec::new(), Vec::new());
    for ((org, deployment), delta) in &plan.backlog {
        if *delta > 0 {
            inc_orgs.push(*org);
            inc_deps.push(*deployment);
            inc_n.push(*delta);
        } else {
            dec_orgs.push(*org);
            dec_deps.push(*deployment);
            dec_n.push(-*delta);
        }
    }
    let written = sqlx::query!(
        r#"WITH acc AS (
             UPDATE budget_accounts a
                SET reserved = a.reserved - d.held, settled = a.settled + d.actual,
                    updated_at = clock_timestamp()
               FROM unnest($1::uuid[], $2::numeric[], $3::numeric[]) AS d(id, held, actual)
              WHERE a.id = d.id
             RETURNING a.id),
           res AS (
             UPDATE budget_reservations r
                SET state = d.state, settled_amount = d.amount
               FROM unnest($4::uuid[], $5::text[], $6::numeric[]) AS d(operation_id, state, amount)
              WHERE r.operation_id = d.operation_id AND r.state = 'held'
             RETURNING r.operation_id),
           upd AS (
             UPDATE billing_operations o
                SET state = d.state, settlement_basis = d.basis, settled_amount = d.amount,
                    evidence = COALESCE(d.evidence, o.evidence),
                    resolved_by_resolution = d.resolved,
                    terminal_at = CASE WHEN d.terminal THEN clock_timestamp() END
               FROM unnest($7::uuid[], $8::text[], $9::text[], $10::numeric[], $11::jsonb[],
                           $12::bool[], $13::bool[])
                    AS d(id, state, basis, amount, evidence, resolved, terminal)
              WHERE o.id = d.id
             RETURNING o.id, o.event_at, o.event_id, o.request_id, o.attempt_index, o.part_index,
                       o.slot, o.role, o.attached_role, o.origin, o.parent_operation_id,
                       o.org_id, o.team_id, o.project_id, o.key_id, o.user_id, o.end_user_id,
                       o.tags, o.resource_kind, o.resource_id, o.deployment_id, o.provider,
                       o.charge_policy, o.settlement_basis, o.catalog_version_id,
                       o.overrides_revision, o.settled_amount, o.evidence, o.event_controls),
           ev AS (
             INSERT INTO spend_events
               (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot,
                role, attached_role, origin, parent_operation_id, parent_request_id, org_id,
                team_id, project_id, key_id, user_id, end_user_id, tags, resource_kind,
                resource_id, deployment_id, provider, charge_policy, settlement_basis, status,
                catalog_version_id, overrides_revision, cost, price_missing, detail,
                cost_breakdown, evidence, requested_group_id, served_group_id, cache_hit,
                mock, controls_used, credential_source, routing_decision, free_units,
                event_controls, agent_actor_id, agent_target_id, agent_billing_id)
             SELECT u.event_at, u.event_id, u.id, u.request_id, u.attempt_index, u.part_index,
                    u.slot, u.role, u.attached_role, u.origin, u.parent_operation_id,
                    e.parent_request_id, u.org_id, u.team_id, u.project_id, u.key_id, u.user_id,
                    u.end_user_id, u.tags, u.resource_kind, u.resource_id, u.deployment_id,
                    u.provider, u.charge_policy, u.settlement_basis, e.status,
                    u.catalog_version_id, u.overrides_revision, u.settled_amount,
                    e.price_missing, e.detail, e.cost_breakdown, u.evidence, e.requested_group,
                    e.served_group, e.cache_hit, e.mock, e.controls_used,
                    e.credential_source, e.routing_decision, e.free_units, u.event_controls,
                    e.agent_actor_id, e.agent_target_id, e.agent_billing_id
               FROM upd u
               JOIN unnest($14::uuid[], $15::uuid[], $16::bool[], $17::jsonb[], $18::jsonb[],
                           $19::text[], $48::uuid[], $49::uuid[], $50::bool[], $51::bool[], $52::jsonb[],
                           $53::text[], $54::jsonb[], $55::int8[], $56::uuid[], $57::uuid[], $58::uuid[])
                    AS e(id, parent_request_id, price_missing, detail, cost_breakdown, status,
                         requested_group, served_group, cache_hit, mock, controls_used,
                         credential_source, routing_decision, free_units, agent_actor_id,
                         agent_target_id, agent_billing_id)
                 ON e.id = u.id
             RETURNING event_id),
           ru AS (
             INSERT INTO spend_rollups
               (scope_type, scope_id, period_type, period_start, resource_kind, resource_id,
                provider, cost, metered_only_cost, input_tokens, output_tokens,
                cache_read_tokens, cache_write_tokens, requests)
             SELECT k.scope_type, k.scope_id, k.period_type, k.period_start::date, k.resource_kind,
                    k.resource_id, k.provider, k.cost, k.metered_only_cost, k.input_tokens,
                    k.output_tokens, k.cache_read_tokens, k.cache_write_tokens, k.requests
               FROM unnest($20::text[], $21::text[], $22::text[], $23::text[], $24::text[],
                           $25::uuid[], $26::text[], $27::numeric[], $28::numeric[], $29::int8[],
                           $30::int8[], $31::int8[], $32::int8[], $33::int8[])
                    AS k(scope_type, scope_id, period_type, period_start, resource_kind,
                         resource_id, provider, cost, metered_only_cost, input_tokens,
                         output_tokens, cache_read_tokens, cache_write_tokens, requests)
              ORDER BY k.scope_type, k.scope_id, k.period_type, k.period_start::date,
                       k.resource_kind, k.resource_id, k.provider
             ON CONFLICT (scope_type, scope_id, period_type, period_start, resource_kind,
                          resource_id, provider)
             DO UPDATE SET cost = spend_rollups.cost + EXCLUDED.cost,
                           metered_only_cost = spend_rollups.metered_only_cost
                                               + EXCLUDED.metered_only_cost,
                           input_tokens = spend_rollups.input_tokens + EXCLUDED.input_tokens,
                           output_tokens = spend_rollups.output_tokens + EXCLUDED.output_tokens,
                           cache_read_tokens = spend_rollups.cache_read_tokens
                                               + EXCLUDED.cache_read_tokens,
                           cache_write_tokens = spend_rollups.cache_write_tokens
                                                + EXCLUDED.cache_write_tokens,
                           requests = spend_rollups.requests + EXCLUDED.requests
             RETURNING 1 AS one),
           bl_inc AS (
             INSERT INTO billing_backlog (org_id, deployment_id, uncertain_count)
             SELECT b.org_id, b.deployment_id, b.n
               FROM unnest($34::uuid[], $35::uuid[], $36::int8[]) AS b(org_id, deployment_id, n)
              ORDER BY b.org_id, b.deployment_id
             ON CONFLICT (org_id, deployment_id)
             DO UPDATE SET uncertain_count = billing_backlog.uncertain_count
                                             + EXCLUDED.uncertain_count
             RETURNING 1 AS one),
           bl_dec AS (
             UPDATE billing_backlog g
                SET uncertain_count = g.uncertain_count - b.n
               FROM unnest($37::uuid[], $38::uuid[], $39::int8[]) AS b(org_id, deployment_id, n)
              WHERE g.org_id = b.org_id AND g.deployment_id IS NOT DISTINCT FROM b.deployment_id
             RETURNING 1 AS one),
           rz AS (
             INSERT INTO billing_resolutions
               (id, operation_id, decision, verified_amount, evidence, actor_user_id,
                amount_before, amount_after)
             SELECT z.id, z.operation_id, z.decision, z.verified_amount, z.evidence,
                    z.actor_user_id, z.amount_before, z.amount_after
               FROM unnest($40::uuid[], $41::uuid[], $42::text[], $43::numeric[], $44::jsonb[],
                           $45::uuid[], $46::numeric[], $47::numeric[])
                    AS z(id, operation_id, decision, verified_amount, evidence, actor_user_id,
                         amount_before, amount_after)
             RETURNING 1 AS one)
           SELECT (SELECT count(*) FROM acc) AS "accounts!",
                  (SELECT count(*) FROM upd) AS "operations!",
                  (SELECT count(*) FROM ev) AS "events!",
                  (SELECT count(*) FROM ru) AS "rollups!",
                  (SELECT count(*) FROM bl_inc) + (SELECT count(*) FROM bl_dec) AS "backlog!",
                  (SELECT count(*) FROM rz) AS "resolutions!""#,
        &acc_ids,
        &acc_held,
        &acc_actual,
        &c.res_ops,
        &c.res_states,
        &c.res_amounts as &[Option<Decimal>],
        &c.op_ids,
        &c.states,
        &c.bases as &[Option<String>],
        &c.amounts as &[Option<Decimal>],
        &c.evidence as &[Option<Value>],
        &c.resolved,
        &c.terminal,
        &c.ev_ids,
        &c.parent_requests as &[Option<Uuid>],
        &c.price_missing,
        &c.details,
        &c.breakdowns,
        &c.statuses,
        &r.scope_type,
        &r.scope_id,
        &r.period_type,
        &r.period_start,
        &r.resource_kind,
        &r.resource_id,
        &r.provider,
        &r.cost,
        &r.metered_only_cost,
        &r.input_tokens,
        &r.output_tokens,
        &r.cache_read_tokens,
        &r.cache_write_tokens,
        &r.requests,
        &inc_orgs,
        &inc_deps as &[Option<Uuid>],
        &inc_n,
        &dec_orgs,
        &dec_deps as &[Option<Uuid>],
        &dec_n,
        &c.rz_ids,
        &c.rz_ops,
        &c.rz_decisions,
        &c.rz_verified as &[Option<Decimal>],
        &c.rz_evidence,
        &c.rz_actors,
        &c.rz_before,
        &c.rz_after,
        &c.requested_groups as &[Option<Uuid>],
        &c.served_groups as &[Option<Uuid>],
        &c.cache_hits,
        &c.mocks,
        &c.controls_used,
        &c.credential_sources as &[Option<String>],
        &c.routing_decisions as &[Option<Value>],
        &c.free_units,
        &c.agent_actors as &[Option<Uuid>],
        &c.agent_targets as &[Option<Uuid>],
        &c.agent_billings as &[Option<Uuid>]
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)?;
    let expected = [
        acc_ids.len(),
        c.op_ids.len(),
        c.ev_ids.len(),
        r.scope_type.len(),
        plan.backlog.len(),
        c.rz_ids.len(),
    ];
    let wrote = [
        written.accounts,
        written.operations,
        written.events,
        written.rollups,
        written.backlog,
        written.resolutions,
    ]
    .map(|count| usize::try_from(count).unwrap_or(usize::MAX));
    if wrote == expected {
        Ok(())
    } else {
        Err(persistence(format!(
            "transition wrote {wrote:?} account, operation, event, rollup, backlog and \
             resolution rows, expected {expected:?}"
        )))
    }
}

/// Column arrays of the rollup rows.
#[derive(Default)]
struct RollupColumns {
    scope_type: Vec<String>,
    scope_id: Vec<String>,
    period_type: Vec<String>,
    period_start: Vec<String>,
    resource_kind: Vec<String>,
    resource_id: Vec<Uuid>,
    provider: Vec<String>,
    cost: Vec<Decimal>,
    metered_only_cost: Vec<Decimal>,
    input_tokens: Vec<i64>,
    output_tokens: Vec<i64>,
    cache_read_tokens: Vec<i64>,
    cache_write_tokens: Vec<i64>,
    requests: Vec<i64>,
}

impl RollupColumns {
    fn of(rollups: &BTreeMap<RollupKey, RollupDelta>) -> RollupColumns {
        let mut c = RollupColumns::default();
        for (k, d) in rollups {
            c.scope_type.push(k.scope_type.to_owned());
            c.scope_id.push(k.scope_id.clone());
            c.period_type.push(k.period_type.to_owned());
            c.period_start.push(k.period_start.clone());
            c.resource_kind.push(k.resource_kind.clone());
            c.resource_id.push(k.resource_id);
            c.provider.push(k.provider.clone());
            c.cost.push(d.cost);
            c.metered_only_cost.push(d.metered_only_cost);
            c.input_tokens.push(d.input_tokens);
            c.output_tokens.push(d.output_tokens);
            c.cache_read_tokens.push(d.cache_read_tokens);
            c.cache_write_tokens.push(d.cache_write_tokens);
            c.requests.push(d.requests);
        }
        c
    }
}

/// The sealed bodies of the settled events (§8.19.8, D28), in one statement ahead of the account
/// lock so that the statements after the lock stay at two. Nothing is sent when no event carries
/// a body.
async fn write_payloads(
    tx: &mut Transaction<'static, Postgres>,
    applied: &[Applied],
    n: &mut Statements,
) -> Result<(), BillingError> {
    let payloads: Vec<&SealedPayload> = applied
        .iter()
        .filter_map(Applied::settlement)
        .filter_map(|s| s.meta.payload.as_ref())
        .collect();
    if payloads.is_empty() {
        return Ok(());
    }
    let refs: Vec<Uuid> = payloads
        .iter()
        .map(|p| to_uuid(p.payload_ref.ulid()))
        .collect();
    let teams: Vec<Uuid> = payloads.iter().map(|p| to_uuid(p.team.ulid())).collect();
    let sealed: Vec<Vec<u8>> = payloads.iter().map(|p| p.sealed.clone()).collect();
    let versions: Vec<i32> = payloads
        .iter()
        .map(|p| i32::try_from(p.redaction_version))
        .collect::<Result<_, _>>()
        .map_err(persistence)?;
    let expiries: Vec<i64> = payloads
        .iter()
        .map(|p| ts_to_micros(p.expires_at))
        .collect();
    n.sent();
    sqlx::query!(
        "INSERT INTO event_payloads (payload_ref, event_day, team_id, sealed, redaction_version,
                                     expires_at)
         SELECT p.payload_ref, (clock_timestamp() AT TIME ZONE 'UTC')::date, p.team_id, p.sealed,
                p.redaction_version, timestamptz 'epoch' + p.expires_us * interval '1 microsecond'
           FROM unnest($1::uuid[], $2::uuid[], $3::bytea[], $4::int4[], $5::int8[])
                AS p(payload_ref, team_id, sealed, redaction_version, expires_us)",
        &refs,
        &teams,
        &sealed,
        &versions,
        &expiries
    )
    .execute(&mut **tx)
    .await
    .map_err(persistence)?;
    Ok(())
}

/// S4: the usage events, budget alerts and contract-overage events (a row already pending under
/// its dedup key is skipped), and the contract pauses of the overrunning deployments (an existing
/// pause stays; R8), in one statement.
async fn write_outbox(
    tx: &mut Transaction<'static, Postgres>,
    applied: &[Applied],
    plan: &Plan,
) -> Result<(), BillingError> {
    let event_ids: Vec<Uuid> = plan.outbox.iter().map(|row| row.event_id).collect();
    let kinds: Vec<String> = plan.outbox.iter().map(|row| row.kind.to_owned()).collect();
    let orgs: Vec<Uuid> = plan.outbox.iter().map(|row| row.org_id).collect();
    let teams: Vec<Uuid> = plan.outbox.iter().map(|row| row.team_id).collect();
    let metadata: Vec<Value> = plan.outbox.iter().map(|row| row.metadata.clone()).collect();
    let dedup: Vec<Option<String>> = plan
        .outbox
        .iter()
        .map(|row| row.dedup_key.clone())
        .collect();
    let payload_refs: Vec<Option<Uuid>> = plan.outbox.iter().map(|row| row.payload_ref).collect();
    let pause_deployments: Vec<Uuid> = plan.pauses.iter().map(|p| p.deployment_id).collect();
    let pause_ops: Vec<Uuid> = plan.pauses.iter().map(|p| p.operation_id).collect();
    let pause_meters: Vec<Value> = plan.pauses.iter().map(|p| p.meters.clone()).collect();
    let usage_rows = sqlx::query_scalar!(
        r#"WITH ob AS (
             INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata, dedup_key, payload_ref)
             SELECT e.event_id, e.kind, e.org_id, e.team_id, e.metadata, e.dedup_key, e.payload_ref
               FROM unnest($1::uuid[], $2::text[], $3::uuid[], $4::uuid[], $5::jsonb[], $6::text[], $10::uuid[])
                    WITH ORDINALITY AS e(event_id, kind, org_id, team_id, metadata, dedup_key, payload_ref, ord)
              ORDER BY e.ord
             ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING
             RETURNING kind),
           pz AS (
             INSERT INTO deployment_contract_pauses (deployment_id, operation_id, meters)
             SELECT p.deployment_id, p.operation_id, p.meters
               FROM unnest($7::uuid[], $8::uuid[], $9::jsonb[])
                    AS p(deployment_id, operation_id, meters)
              ORDER BY p.deployment_id
             ON CONFLICT (deployment_id) DO NOTHING
             RETURNING 1 AS one)
           SELECT count(*) FILTER (WHERE kind IN ('usage', 'usage_failed')) AS "usage!" FROM ob"#,
        &event_ids,
        &kinds,
        &orgs,
        &teams,
        &metadata,
        &dedup as &[Option<String>],
        &pause_deployments,
        &pause_ops,
        &pause_meters,
        &payload_refs as &[Option<Uuid>]
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)?;
    let settled = applied.iter().filter(|a| a.settlement().is_some()).count();
    if usize::try_from(usage_rows).unwrap_or(usize::MAX) == settled {
        Ok(())
    } else {
        Err(persistence(format!(
            "the transition wrote {usage_rows} usage events, expected {settled}"
        )))
    }
}

/// `accrue` (§8.7.1 `Accrue`): `BEGIN` + S1 (create the operation, or read it back, with the
/// archive fence) [+ S2 new period accounts + S3 lock] + S4 transition writes + S5 outbox. The
/// accounts take the amount without a hard-budget check.
pub(super) async fn accrue(
    pool: &PgPool,
    idgen: &dyn IdGen,
    a: Accrual,
    lookback_days: u32,
    n: &mut Statements,
) -> Result<Settled, BillingError> {
    let step = match transition(
        None,
        &BillingEvent::Accrue {
            basis: SettlementBasis::ContractEstimated,
        },
        a.spec.contract,
    ) {
        Ok(BillingOutcome::Applied(step)) => step,
        Ok(BillingOutcome::AlreadyFinal(_)) | Err(_) => {
            return Err(BillingError::InvalidTransition {
                from: "none",
                event: "accrue",
            });
        }
    };
    if a.spec.parent.is_some() {
        return Err(BillingError::InvalidBatch(
            "an accrual has no parent operation",
        ));
    }
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match accrue_in(&mut tx, idgen, a, step, lookback_days, n).await {
        Ok(settled) => {
            tx.commit().await.map_err(persistence)?;
            Ok(settled)
        }
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            Err(e)
        }
    }
}

async fn accrue_in(
    tx: &mut Transaction<'static, Postgres>,
    idgen: &dyn IdGen,
    a: Accrual,
    step: BillingStep,
    lookback_days: u32,
    n: &mut Statements,
) -> Result<Settled, BillingError> {
    let id = to_uuid(idgen.ulid());
    let event_id = to_uuid(idgen.ulid());
    n.sent();
    let row = match create_accrual(tx, &a, id, event_id, lookback_days).await? {
        Created::Existing(item) => return Ok(Settled { items: vec![item] }),
        Created::Inserted(row) => *row,
    };
    let settlement = settlement(
        &row,
        step.basis,
        a.spec.contract,
        Metered {
            detail: a.detail,
            cost: a.cost,
            evidence: None,
            meta: EventMeta::default(),
            settle_at_reservation: None,
        },
    )?;
    let amount = settlement.cost.total;
    let applied = vec![make_applied(
        row,
        None,
        step,
        Effect::Settle(Box::new(settlement)),
        None,
    )?];
    let loads: Vec<Load<'_>> = a
        .budgets
        .iter()
        .filter(|scope| {
            a.spec.charge.counts_toward_budget()
                && scope.scope.covers(a.spec.resource, a.spec.parent_resource)
        })
        .map(|scope| Load {
            scope,
            ops: vec![(id, amount)],
            total: amount,
        })
        .collect();
    let mut held = Vec::new();
    if !loads.is_empty() {
        let mut accounts = BTreeMap::new();
        for load in &loads {
            let account = Account::of(load, a.period_anchor);
            accounts.entry(account.id()).or_insert(account);
        }
        n.sent();
        insert_accounts(tx, &accounts).await.map_err(persistence)?;
        let ids: Vec<Uuid> = accounts.keys().copied().collect();
        n.sent_lock();
        held = lock_accrual_accounts(tx, &ids, id).await?;
        n.lock_acquired();
    }
    finish(tx, &applied, &held, idgen, n).await?;
    Ok(Settled {
        items: vec![SettledItem {
            op: OperationId::new(from_uuid(id)),
            outcome: SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount,
            },
        }],
    })
}

enum Created {
    Inserted(Box<OpRow>),
    Existing(SettledItem),
}

/// S1 of an accrual: inserts the operation (in `reserved`, settled by S4 of the same
/// transaction) unless its key exists or was archived. An existing settled operation is the
/// accrual's earlier result (M2). An anchor later than the transaction time or before the UTC
/// day `lookback_days` before it writes nothing (`InvalidBatch`, E-T22-1).
async fn create_accrual(
    tx: &mut Transaction<'static, Postgres>,
    a: &Accrual,
    id: Uuid,
    event_id: Uuid,
    lookback_days: u32,
) -> Result<Created, BillingError> {
    let s = &a.spec;
    let at = &a.attribution;
    let request = to_uuid(s.key.request_id.ulid());
    let request_ms = i64::try_from(s.key.request_id.timestamp_ms())
        .map_err(|_| persistence(DbError::IntegerOutOfRange("request_id timestamp")))?;
    let overrides = i64::try_from(s.bound.price_version.overrides.0)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("overrides_revision")))?;
    let tags: Vec<String> = at.tags.iter().map(|(_, name)| name.clone()).collect();
    let tag_ids: Vec<Uuid> = at.tags.iter().map(|(id, _)| to_uuid(id.ulid())).collect();
    let bound_units = serde_json::to_value(&s.bound).map_err(persistence)?;
    let found = sqlx::query!(
        r#"WITH anchor AS (
             SELECT timestamptz 'epoch' + $30::bigint * interval '1 microsecond' AS at),
           window_ok AS (
             SELECT anchor.at <= transaction_timestamp()
                    AND anchor.at >= (date_trunc('day', transaction_timestamp() AT TIME ZONE 'UTC')
                                      - $31::int * interval '1 day') AT TIME ZONE 'UTC' AS ok
               FROM anchor),
           fenced AS (
             SELECT x.operation_id, t.final_state, t.settled_amount
               FROM billing_operations_archive x
               JOIN billing_operation_tombstones t ON t.operation_id = x.operation_id
              WHERE x.request_month = date_trunc('month',
                        (timestamptz 'epoch' + $2::bigint * interval '1 millisecond')
                        AT TIME ZONE 'UTC')::date
                AND x.request_id = $3 AND x.attempt_index = $4 AND x.part_index = $5
                AND x.slot = $6),
           ins AS (
             INSERT INTO billing_operations
               (id, request_id, attempt_index, part_index, slot, role, attached_role,
                charge_policy, origin, settlement_contract, state, org_id, team_id, project_id,
                key_id, user_id, end_user_id, membership_id, tags, tag_ids, resource_kind,
                resource_id, deployment_id, provider, catalog_version_id, overrides_revision,
                upper_bound, bound_units, period_anchor, event_id, event_at)
             SELECT $1, $3, $4, $5, $6, $7, $8, $9, $10, $11, 'reserved', $12, $13, $14, $15,
                    $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27, $28,
                    (SELECT at FROM anchor), $29, transaction_timestamp()
              WHERE NOT EXISTS (SELECT 1 FROM fenced) AND (SELECT ok FROM window_ok)
             ON CONFLICT (request_id, attempt_index, part_index, slot) DO NOTHING
             RETURNING id, (extract(epoch FROM event_at) * 1000000)::bigint AS event_at_us)
           SELECT (SELECT ok FROM window_ok) AS "anchor_ok!",
                  (SELECT event_at_us FROM ins) AS "inserted_at_us?",
                  e.id AS "existing_id?", e.state AS "existing_state?",
                  e.settled_amount AS "existing_amount?",
                  (SELECT operation_id FROM fenced) AS "archived_id?",
                  (SELECT final_state FROM fenced) AS "archived_state?",
                  (SELECT settled_amount FROM fenced) AS "archived_amount?"
             FROM (SELECT 1) AS one
             LEFT JOIN billing_operations e
                    ON e.request_id = $3 AND e.attempt_index = $4 AND e.part_index = $5
                   AND e.slot = $6"#,
        id,
        request_ms,
        request,
        i32::from(s.key.attempt_index),
        i64::from(s.key.part_index),
        i32::from(s.key.slot.0),
        s.role.name(),
        s.role.attached().map(|role| role.name()),
        s.charge.name(),
        s.origin.name(),
        s.contract.name(),
        to_uuid(at.org.ulid()),
        to_uuid(at.team.ulid()),
        at.project.map(|p| to_uuid(p.ulid())),
        at.key.map(|k| to_uuid(k.ulid())),
        at.user.map(|u| to_uuid(u.ulid())),
        at.end_user.map(|e| to_uuid(e.ulid())),
        at.membership.map(|m| to_uuid(m.ulid())),
        &tags,
        &tag_ids,
        s.resource.kind().as_str(),
        to_uuid(s.resource.id()),
        s.deployment.map(|d| to_uuid(d.ulid())),
        s.provider.as_deref(),
        to_uuid(s.bound.price_version.catalog.ulid()),
        overrides,
        s.bound.amount.amount(),
        bound_units,
        event_id,
        ts_to_micros(a.period_anchor),
        i32::try_from(lookback_days)
            .map_err(|_| persistence(DbError::IntegerOutOfRange("accrual_lookback_days")))?
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)?;
    if !found.anchor_ok {
        return Err(BillingError::InvalidBatch(
            "the accrual period anchor is outside the accrual window",
        ));
    }
    if let Some(event_at_us) = found.inserted_at_us {
        return Ok(Created::Inserted(Box::new(OpRow {
            id,
            state: BillingOpState::Reserved.name().to_owned(),
            settlement_contract: s.contract.name().to_owned(),
            lease_generation: 0,
            settled_amount: None,
            request_id: request,
            attempt_index: i32::from(s.key.attempt_index),
            part_index: i64::from(s.key.part_index),
            slot: i32::from(s.key.slot.0),
            role: s.role.name().to_owned(),
            attached_role: s.role.attached().map(|role| role.name().to_owned()),
            origin: s.origin.name().to_owned(),
            charge_policy: s.charge.name().to_owned(),
            parent_operation_id: None,
            parent_request_id: None,
            org_id: to_uuid(at.org.ulid()),
            team_id: to_uuid(at.team.ulid()),
            project_id: at.project.map(|p| to_uuid(p.ulid())),
            key_id: at.key.map(|k| to_uuid(k.ulid())),
            user_id: at.user.map(|u| to_uuid(u.ulid())),
            end_user_id: at.end_user.map(|e| to_uuid(e.ulid())),
            membership_id: at.membership.map(|m| to_uuid(m.ulid())),
            tags,
            tag_ids,
            resource_kind: s.resource.kind().as_str().to_owned(),
            resource_id: to_uuid(s.resource.id()),
            deployment_id: s.deployment.map(|d| to_uuid(d.ulid())),
            provider: s.provider.clone(),
            catalog_version_id: to_uuid(s.bound.price_version.catalog.ulid()),
            overrides_revision: overrides,
            upper_bound: s.bound.amount.amount(),
            bound_units: serde_json::to_value(&s.bound).map_err(persistence)?,
            event_id,
            event_at_us,
            session_id: None,
            captured_model: None,
            event_controls: None,
            lease_expired: false,
        })));
    }
    let (state, amount, op) = match (
        found.existing_id,
        found.existing_state,
        found.archived_id,
        found.archived_state,
    ) {
        (Some(op), Some(state), _, _) => (state, found.existing_amount, op),
        (None, _, Some(op), Some(state)) => (state, found.archived_amount, op),
        _ => {
            return Err(BillingError::Conflict);
        }
    };
    let state = parse_state(&state).map_err(persistence)?;
    match transition(
        Some(state),
        &BillingEvent::Accrue {
            basis: SettlementBasis::ContractEstimated,
        },
        s.contract,
    ) {
        Ok(BillingOutcome::AlreadyFinal(state)) => Ok(Created::Existing(SettledItem {
            op: OperationId::new(from_uuid(op)),
            outcome: SettleOutcome::Existing {
                state,
                amount: amount.map(Money::new),
            },
        })),
        Ok(BillingOutcome::Applied(_)) | Err(_) => Err(BillingError::InvalidTransition {
            from: state.name(),
            event: "accrue",
        }),
    }
}

/// S3 of an accrual: its accounts in id order, locked, shaped as reservations of amount 0.
async fn lock_accrual_accounts(
    tx: &mut Transaction<'static, Postgres>,
    ids: &[Uuid],
    op: Uuid,
) -> Result<Vec<HeldRow>, BillingError> {
    sqlx::query_as!(
        HeldRow,
        r#"SELECT a.id AS account_id, a.scope_kind, a.scope_id, a.resource_kind, a.resource_id,
                  a.period_type, a.period_start::text AS "period_start!", a.hard_limit,
                  a.soft_limit, a.settled, a.reserved, a.adjustments,
                  $2::uuid AS "operation_id!", 0::numeric AS "amount!"
             FROM budget_accounts a
            WHERE a.id = ANY($1)
            ORDER BY a.id
              FOR UPDATE"#,
        ids,
        op
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(persistence)
}

fn add(a: Decimal, b: Decimal) -> Result<Decimal, BillingError> {
    a.checked_add(b)
        .ok_or_else(|| persistence("settlement amount overflow"))
}

fn add_count(a: i64, b: i64) -> Result<i64, BillingError> {
    a.checked_add(b)
        .ok_or_else(|| persistence(DbError::IntegerOutOfRange("rollup count")))
}

fn parse_db<T: std::str::FromStr>(value: &str, column: &'static str) -> Result<T, DbError> {
    value.parse().map_err(|_| DbError::Unreadable {
        column,
        value: value.to_owned(),
    })
}

fn parse<T: std::str::FromStr>(value: &str, column: &'static str) -> Result<T, BillingError> {
    parse_db(value, column).map_err(persistence)
}
