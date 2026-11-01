//! The settlement transaction (D3: `BEGIN` + S1 [+ S1b] + S2 + S3 + S4). Each operation's
//! transition, fencing and outcome come from the domain state machine; the account deltas,
//! alert thresholds, rollup rows (D22) and the usage event are computed between S2 and S3, so
//! two statements follow the `budget_accounts` lock.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use litellm_domain::billing::{
    BillingOpState, BillingOutcome, ChargePolicy, Fencing, OperationRole, ReservationEffect,
    SettlementBasis, SettlementContract, Slot, UsageOrigin, fencing, transition,
};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, EndUserId, EventId, OperationId, OrgId, ProjectId, RequestId,
    TeamId, UserId,
};
use litellm_domain::limits::{
    AccountBalance, AlertThreshold, BudgetPeriod, crossed_thresholds, period_start,
};
use litellm_domain::money::Money;
use litellm_domain::resource::{ResourceKind, ResourceRef};
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{UsageEvent, UsageEventStatus};
use litellm_ports::billing::{
    BillingError, SettleItem, SettleOutcome, Settled, SettledItem, SettlementBatch,
};
use rust_decimal::Decimal;
use sqlx::{PgPool, Postgres, Transaction};
use uuid::Uuid;

use super::{Statements, parse_state, persistence};
use crate::error::DbError;
use crate::ids::{from_uuid, to_uuid, ts_from_micros};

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
    provider: Option<String>,
    catalog_version_id: Uuid,
    overrides_revision: i64,
    event_id: Uuid,
    event_at_us: i64,
    session_id: Option<String>,
}

/// A held reservation of an applied operation with its account, locked by S2.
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

/// An item whose transition applies in this transaction.
struct Applied {
    row: OpRow,
    item: SettleItem,
    basis: Option<SettlementBasis>,
    amount: Money,
    charge: ChargePolicy,
    origin: UsageOrigin,
}

pub(super) async fn settle(
    pool: &PgPool,
    b: SettlementBatch,
    n: &mut Statements,
) -> Result<Settled, BillingError> {
    if b.items.is_empty() {
        return Ok(Settled { items: Vec::new() });
    }
    let ids: Vec<Uuid> = b.items.iter().map(|item| to_uuid(item.op.ulid())).collect();
    if ids.iter().collect::<BTreeSet<_>>().len() != ids.len() {
        return Err(BillingError::InvalidBatch("operation listed twice"));
    }
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match decide_and_write(&mut tx, b, &ids, n).await {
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

async fn decide_and_write(
    tx: &mut Transaction<'static, Postgres>,
    b: SettlementBatch,
    ids: &[Uuid],
    n: &mut Statements,
) -> Result<Settled, BillingError> {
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
    let presented = b.lease.map_or(0, |lease| lease.generation);
    let mut outcomes = Vec::with_capacity(b.items.len());
    let mut applied = Vec::new();
    for item in b.items {
        let id = to_uuid(item.op.ulid());
        if let Some(outcome) = tombstones.remove(&id) {
            outcomes.push(SettledItem {
                op: item.op,
                outcome,
            });
            continue;
        }
        let row = rows.remove(&id).ok_or(BillingError::NotFound(item.op))?;
        match decide(row, item, presented)? {
            Decision::Existing(settled) => outcomes.push(settled),
            Decision::Apply(a) => {
                outcomes.push(SettledItem {
                    op: OperationId::new(from_uuid(a.row.id)),
                    outcome: SettleOutcome::Applied {
                        state: BillingOpState::Settled,
                        amount: a.amount,
                    },
                });
                applied.push(*a);
            }
        }
    }
    if applied.is_empty() {
        return Ok(Settled { items: outcomes });
    }
    let billable: Vec<Uuid> = applied
        .iter()
        .filter(|a| a.charge.counts_toward_budget())
        .map(|a| a.row.id)
        .collect();
    n.sent_lock();
    let held = lock_accounts(tx, &billable).await?;
    n.lock_acquired();
    let plan = Plan::of(&applied, &held)?;
    n.sent();
    write_settlement(tx, &applied, &plan).await?;
    n.sent();
    write_outbox(tx, &applied, &plan).await?;
    Ok(Settled { items: outcomes })
}

enum Decision {
    Existing(SettledItem),
    Apply(Box<Applied>),
}

/// The domain transition of one item: a final operation keeps its result (M2); an applied
/// transition must present the current lease generation. Only settling transitions are written
/// here; the other effects arrive with their bookkeeping (Task 10).
fn decide(row: OpRow, item: SettleItem, presented: u64) -> Result<Decision, BillingError> {
    let from = parse_state(&row.state).map_err(persistence)?;
    let contract: SettlementContract = parse(
        &row.settlement_contract,
        "billing_operations.settlement_contract",
    )?;
    let step = match transition(Some(from), &item.event, contract) {
        Err(e) => {
            return Err(BillingError::InvalidTransition {
                from: e.from,
                event: e.event,
            });
        }
        Ok(BillingOutcome::AlreadyFinal(state)) => {
            return Ok(Decision::Existing(SettledItem {
                op: item.op,
                outcome: SettleOutcome::Existing {
                    state,
                    amount: row.settled_amount.map(Money::new),
                },
            }));
        }
        Ok(BillingOutcome::Applied(step)) => step,
    };
    let current = u64::try_from(row.lease_generation)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("lease_generation")))?;
    match fencing(Some(from), &item.event) {
        Fencing::LeaseGeneration if presented != current => {
            return Err(BillingError::StaleGeneration { presented, current });
        }
        Fencing::LeaseGeneration | Fencing::None | Fencing::EvidenceOnly => {}
        Fencing::PollGeneration => {
            return Err(BillingError::InvalidTransition {
                from: from.name(),
                event: item.event.name(),
            });
        }
    }
    if step.to != BillingOpState::Settled || step.effect != ReservationEffect::ConvertToSettled {
        return Err(BillingError::InvalidTransition {
            from: from.name(),
            event: item.event.name(),
        });
    }
    if step.basis == Some(SettlementBasis::ProvenZero) && item.cost.total != Money::ZERO {
        return Err(BillingError::InvalidBatch(
            "a proven-zero settlement carries a non-zero amount",
        ));
    }
    let admitted_version = PriceVersion {
        catalog: CatalogVersionId::new(from_uuid(row.catalog_version_id)),
        overrides: OverridesRevision(
            u64::try_from(row.overrides_revision)
                .map_err(|_| persistence(DbError::IntegerOutOfRange("overrides_revision")))?,
        ),
    };
    if item.cost.price_version != admitted_version {
        return Err(BillingError::InvalidBatch(
            "the cost is priced under another price version than the admission",
        ));
    }
    let charge = parse(&row.charge_policy, "billing_operations.charge_policy")?;
    let origin = parse(&row.origin, "billing_operations.origin")?;
    Ok(Decision::Apply(Box::new(Applied {
        amount: item.cost.total,
        basis: step.basis,
        row,
        item,
        charge,
        origin,
    })))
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
                  o.resource_kind, o.resource_id, o.provider, o.catalog_version_id,
                  o.overrides_revision, o.event_id,
                  (extract(epoch FROM o.event_at) * 1000000)::bigint AS "event_at_us!",
                  o.session_id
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

/// S2: the accounts holding reservations of the billable applied operations, locked in id order
/// (the admission order, §8.2).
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
struct RollupKey {
    scope_type: &'static str,
    scope_id: String,
    period_type: &'static str,
    period_start: String,
    resource_kind: String,
    resource_id: Uuid,
    provider: String,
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
    metadata: serde_json::Value,
    dedup_key: Option<String>,
}

/// Everything the writes need, computed under the account locks.
struct Plan {
    accounts: BTreeMap<Uuid, AccountDelta>,
    rollups: BTreeMap<RollupKey, RollupDelta>,
    outbox: Vec<OutboxRow>,
}

impl Plan {
    fn of(applied: &[Applied], held: &[HeldRow]) -> Result<Plan, BillingError> {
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
        for a in applied {
            outbox.push(OutboxRow {
                event_id: a.row.event_id,
                kind: "usage",
                org_id: a.row.org_id,
                team_id: a.row.team_id,
                metadata: serde_json::to_value(usage_event(a).map_err(persistence)?)
                    .map_err(persistence)?,
                dedup_key: None,
            });
        }
        outbox.extend(alerts(&by_id, held, &accounts)?);
        let mut rollups = BTreeMap::new();
        for a in applied {
            add_rollups(&mut rollups, a)?;
        }
        Ok(Plan {
            accounts,
            rollups,
            outbox,
        })
    }
}

/// `budget_alert` rows for every threshold an account's settled amount crosses (D21); the
/// dedup key names the account's scope, period and threshold.
fn alerts(
    applied: &HashMap<Uuid, &Applied>,
    held: &[HeldRow],
    accounts: &BTreeMap<Uuid, AccountDelta>,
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
                event_id: to_uuid(ulid::Ulid::new()),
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
                dedup_key: Some(format!(
                    "budget_alert:{}:{}{resource}:{}:{}:{name}",
                    row.scope_kind, row.scope_id, row.period_type, row.period_start
                )),
            });
        }
    }
    Ok(rows)
}

fn threshold_name(t: AlertThreshold) -> &'static str {
    match t {
        AlertThreshold::SoftLimit => "soft_limit",
        AlertThreshold::Pct85 => "pct85",
        AlertThreshold::Pct95 => "pct95",
        AlertThreshold::Pct100 => "pct100",
    }
}

/// The rollup rows of one operation (D22): its key, team, org, project, membership, end user and
/// every tag, each by UTC day and month of the operation's `event_at`. `MeteredOnly` adds to
/// `metered_only_cost` instead of `cost`; `requests` counts only user-originated operations.
fn add_rollups(
    rollups: &mut BTreeMap<RollupKey, RollupDelta>,
    a: &Applied,
) -> Result<(), BillingError> {
    let r = &a.row;
    let event_at = ts_from_micros(r.event_at_us).map_err(persistence)?;
    let usage = usage_of(&a.item.usage_detail);
    let tokens = usage.map(token_columns).transpose()?.unwrap_or_default();
    let mut scopes: Vec<(&'static str, Uuid)> = vec![("team", r.team_id), ("org", r.org_id)];
    for (kind, id) in [
        ("key", r.key_id),
        ("project", r.project_id),
        ("membership", r.membership_id),
        ("end_user", r.end_user_id),
    ] {
        if let Some(id) = id {
            scopes.push((kind, id));
        }
    }
    scopes.extend(r.tag_ids.iter().map(|id| ("tag", *id)));
    let (cost, metered_only_cost) = match a.charge {
        ChargePolicy::Billable => (a.amount.amount(), Decimal::ZERO),
        ChargePolicy::MeteredOnly => (Decimal::ZERO, a.amount.amount()),
    };
    let requests = i64::from(a.origin.counts_as_request());
    for (scope_type, scope_id) in scopes {
        for (period_type, period) in [("day", BudgetPeriod::Day), ("month", BudgetPeriod::Month)] {
            let key = RollupKey {
                scope_type,
                scope_id: from_uuid(scope_id).to_string(),
                period_type,
                period_start: period_start(period, event_at).to_string(),
                resource_kind: r.resource_kind.clone(),
                resource_id: r.resource_id,
                provider: r.provider.clone().unwrap_or_default(),
            };
            let d = rollups.entry(key).or_default();
            d.cost = add(d.cost, cost)?;
            d.metered_only_cost = add(d.metered_only_cost, metered_only_cost)?;
            d.input_tokens = add_count(d.input_tokens, tokens.input)?;
            d.output_tokens = add_count(d.output_tokens, tokens.output)?;
            d.cache_read_tokens = add_count(d.cache_read_tokens, tokens.cache_read)?;
            d.cache_write_tokens = add_count(d.cache_write_tokens, tokens.cache_write)?;
            d.requests = add_count(d.requests, requests)?;
        }
    }
    Ok(())
}

#[derive(Debug, Default, Clone, Copy)]
struct TokenColumns {
    input: i64,
    output: i64,
    cache_read: i64,
    cache_write: i64,
}

fn usage_of(detail: &UsageDetail) -> Option<&Usage> {
    match detail {
        UsageDetail::Llm { usage, .. }
        | UsageDetail::Service { usage, .. }
        | UsageDetail::Storage { usage, .. } => Some(usage),
        UsageDetail::Tool { .. } => None,
    }
}

/// The rollup token columns: input = uncached text, audio, image and video input; output = text,
/// reasoning, audio and image output; cache read = text, audio and image reads; cache write =
/// every write TTL.
fn token_columns(u: &Usage) -> Result<TokenColumns, BillingError> {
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

/// The usage event of an applied operation (§6.4): the `event_outbox(kind = usage)` metadata;
/// the `spend_events` row is written from the same operation row.
fn usage_event(a: &Applied) -> Result<UsageEvent, DbError> {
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
        settlement_basis: a.basis,
        price_version: a.item.cost.price_version,
        cost: a.amount,
        price_missing: !a.item.cost.is_complete(),
        status: UsageEventStatus::Settled,
        detail: a.item.usage_detail.clone(),
        session_id: r.session_id.clone(),
        credential_source: None,
        event_at: ts_from_micros(r.event_at_us)?,
    })
}

/// S3: accounts, reservations, operation final state, spend events and rollups in one
/// statement. Rollups are inserted in primary-key order (D22).
async fn write_settlement(
    tx: &mut Transaction<'static, Postgres>,
    applied: &[Applied],
    plan: &Plan,
) -> Result<(), BillingError> {
    let acc_ids: Vec<Uuid> = plan.accounts.keys().copied().collect();
    let acc_held: Vec<Decimal> = plan.accounts.values().map(|d| d.held).collect();
    let acc_actual: Vec<Decimal> = plan.accounts.values().map(|d| d.actual).collect();
    let mut res_ops = Vec::new();
    let mut res_amounts = Vec::new();
    let mut op_ids = Vec::with_capacity(applied.len());
    let mut bases = Vec::with_capacity(applied.len());
    let mut amounts = Vec::with_capacity(applied.len());
    let mut evidence = Vec::with_capacity(applied.len());
    let mut parent_requests = Vec::with_capacity(applied.len());
    let mut price_missing = Vec::with_capacity(applied.len());
    let mut details = Vec::with_capacity(applied.len());
    let mut breakdowns = Vec::with_capacity(applied.len());
    for a in applied {
        if a.charge.counts_toward_budget() {
            res_ops.push(a.row.id);
            res_amounts.push(a.amount.amount());
        }
        op_ids.push(a.row.id);
        bases.push(a.basis.map(|basis| basis.name().to_owned()));
        amounts.push(a.amount.amount());
        evidence.push(a.item.evidence.clone());
        parent_requests.push(a.row.parent_request_id);
        price_missing.push(!a.item.cost.is_complete());
        details.push(serde_json::to_value(&a.item.usage_detail).map_err(persistence)?);
        breakdowns.push(serde_json::to_value(&a.item.cost).map_err(persistence)?);
    }
    let r = RollupColumns::of(&plan.rollups);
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
                SET state = 'settled', settled_amount = d.amount
               FROM unnest($4::uuid[], $5::numeric[]) AS d(operation_id, amount)
              WHERE r.operation_id = d.operation_id AND r.state = 'held'
             RETURNING r.operation_id),
           upd AS (
             UPDATE billing_operations o
                SET state = 'settled', settlement_basis = d.basis, settled_amount = d.amount,
                    evidence = d.evidence, terminal_at = clock_timestamp()
               FROM unnest($6::uuid[], $7::text[], $8::numeric[], $9::jsonb[])
                    AS d(id, basis, amount, evidence)
              WHERE o.id = d.id
             RETURNING o.id, o.event_at, o.event_id, o.request_id, o.attempt_index, o.part_index,
                       o.slot, o.role, o.attached_role, o.origin, o.parent_operation_id,
                       o.org_id, o.team_id, o.project_id, o.key_id, o.user_id, o.end_user_id,
                       o.tags, o.resource_kind, o.resource_id, o.deployment_id, o.provider,
                       o.charge_policy, o.settlement_basis, o.catalog_version_id,
                       o.overrides_revision, o.settled_amount, o.evidence),
           ev AS (
             INSERT INTO spend_events
               (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot,
                role, attached_role, origin, parent_operation_id, parent_request_id, org_id,
                team_id, project_id, key_id, user_id, end_user_id, tags, resource_kind,
                resource_id, deployment_id, provider, charge_policy, settlement_basis, status,
                catalog_version_id, overrides_revision, cost, price_missing, detail,
                cost_breakdown, evidence)
             SELECT u.event_at, u.event_id, u.id, u.request_id, u.attempt_index, u.part_index,
                    u.slot, u.role, u.attached_role, u.origin, u.parent_operation_id,
                    e.parent_request_id, u.org_id, u.team_id, u.project_id, u.key_id, u.user_id,
                    u.end_user_id, u.tags, u.resource_kind, u.resource_id, u.deployment_id,
                    u.provider, u.charge_policy, u.settlement_basis, 'settled',
                    u.catalog_version_id, u.overrides_revision, u.settled_amount,
                    e.price_missing, e.detail, e.cost_breakdown, u.evidence
               FROM upd u
               JOIN unnest($10::uuid[], $11::uuid[], $12::bool[], $13::jsonb[], $14::jsonb[])
                    AS e(id, parent_request_id, price_missing, detail, cost_breakdown)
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
               FROM unnest($15::text[], $16::text[], $17::text[], $18::text[], $19::text[],
                           $20::uuid[], $21::text[], $22::numeric[], $23::numeric[], $24::int8[],
                           $25::int8[], $26::int8[], $27::int8[], $28::int8[])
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
             RETURNING 1 AS one)
           SELECT (SELECT count(*) FROM acc) AS "accounts!",
                  (SELECT count(*) FROM upd) AS "operations!",
                  (SELECT count(*) FROM ev) AS "events!",
                  (SELECT count(*) FROM ru) AS "rollups!""#,
        &acc_ids,
        &acc_held,
        &acc_actual,
        &res_ops,
        &res_amounts,
        &op_ids,
        &bases as &[Option<String>],
        &amounts,
        &evidence as &[Option<serde_json::Value>],
        &op_ids,
        &parent_requests as &[Option<Uuid>],
        &price_missing,
        &details,
        &breakdowns,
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
        &r.requests
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)?;
    let expected = [
        acc_ids.len(),
        op_ids.len(),
        op_ids.len(),
        r.scope_type.len(),
    ];
    let wrote = [
        written.accounts,
        written.operations,
        written.events,
        written.rollups,
    ]
    .map(|count| usize::try_from(count).unwrap_or(usize::MAX));
    if wrote == expected {
        Ok(())
    } else {
        Err(persistence(format!(
            "settlement wrote {wrote:?} account, operation, event and rollup rows, expected \
             {expected:?}"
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

/// S4: the usage events and budget alerts (an alert already pending under its dedup key is
/// skipped).
async fn write_outbox(
    tx: &mut Transaction<'static, Postgres>,
    applied: &[Applied],
    plan: &Plan,
) -> Result<(), BillingError> {
    let event_ids: Vec<Uuid> = plan.outbox.iter().map(|row| row.event_id).collect();
    let kinds: Vec<String> = plan.outbox.iter().map(|row| row.kind.to_owned()).collect();
    let orgs: Vec<Uuid> = plan.outbox.iter().map(|row| row.org_id).collect();
    let teams: Vec<Uuid> = plan.outbox.iter().map(|row| row.team_id).collect();
    let metadata: Vec<serde_json::Value> =
        plan.outbox.iter().map(|row| row.metadata.clone()).collect();
    let dedup: Vec<Option<String>> = plan
        .outbox
        .iter()
        .map(|row| row.dedup_key.clone())
        .collect();
    let usage_rows = sqlx::query_scalar!(
        r#"WITH ob AS (
             INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata, dedup_key)
             SELECT e.event_id, e.kind, e.org_id, e.team_id, e.metadata, e.dedup_key
               FROM unnest($1::uuid[], $2::text[], $3::uuid[], $4::uuid[], $5::jsonb[], $6::text[])
                    WITH ORDINALITY AS e(event_id, kind, org_id, team_id, metadata, dedup_key, ord)
              ORDER BY e.ord
             ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING
             RETURNING kind)
           SELECT count(*) FILTER (WHERE kind = 'usage') AS "usage!" FROM ob"#,
        &event_ids,
        &kinds,
        &orgs,
        &teams,
        &metadata,
        &dedup as &[Option<String>]
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)?;
    if usize::try_from(usage_rows).unwrap_or(usize::MAX) == applied.len() {
        Ok(())
    } else {
        Err(persistence(format!(
            "settlement wrote {usage_rows} usage events, expected {}",
            applied.len()
        )))
    }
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
