//! The admission transaction (D3: `BEGIN` + S1 + S2 + S3 + S4), the rebound of an admitted
//! bound, and the limit-copy refresh of configuration writes (D5).

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::billing::{
    BillingEvent, BillingOpState, BillingOutcome, ChargePolicy, Fencing, ReservationEffect,
    SettlementContract, fenced_generation, fencing, transition,
};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, OperationId};
use litellm_domain::limits::account::{AccountKey, account_id};
use litellm_domain::limits::{
    AccountBalance, Budget, BudgetDecision, LimitScope, check_reservation, period_start,
};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::state::async_job::{
    AsyncJobEvent, AsyncJobState, transition as job_transition,
};
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, Admitted, AdmittedOp, BillingError, BudgetScope, Lease,
    OperationKey, OperationSpec, PeriodAnchor,
};
use litellm_ports::clock::IdGen;
use rust_decimal::Decimal;
use sqlx::{PgConnection, PgPool, Postgres, Transaction};
use uuid::Uuid;

use super::{BillingConfig, Statements, effects};
use crate::error::DbError;
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros, ts_to_micros};

/// Column arrays of the batch's operations for S1, in batch order.
#[derive(Default)]
struct OpColumns {
    ids: Vec<Uuid>,
    event_ids: Vec<Uuid>,
    attempt: Vec<i32>,
    part: Vec<i64>,
    slot: Vec<i32>,
    role: Vec<String>,
    attached: Vec<Option<String>>,
    parent_request: Vec<Option<Uuid>>,
    parent_attempt: Vec<Option<i32>>,
    parent_part: Vec<Option<i64>>,
    parent_slot: Vec<Option<i32>>,
    charge: Vec<String>,
    origin: Vec<String>,
    contract: Vec<String>,
    resource_kind: Vec<String>,
    resource_id: Vec<Uuid>,
    parent_resource_kind: Vec<Option<String>>,
    parent_resource_id: Vec<Option<Uuid>>,
    deployment: Vec<Option<Uuid>>,
    provider: Vec<Option<String>>,
    captured: Vec<Option<String>>,
    catalog: Vec<Uuid>,
    overrides: Vec<i64>,
    upper_bound: Vec<Decimal>,
    bound_units: Vec<serde_json::Value>,
    priced_us: Vec<i64>,
}

impl OpColumns {
    fn of(b: &AdmissionBatch, ids: &dyn IdGen) -> Result<OpColumns, AdmitError> {
        let mut c = OpColumns::default();
        for op in &b.ops {
            c.ids.push(to_uuid(ids.ulid()));
            c.event_ids.push(to_uuid(ids.ulid()));
            c.attempt.push(i32::from(op.key.attempt_index));
            c.part.push(i64::from(op.key.part_index));
            c.slot.push(i32::from(op.key.slot.0));
            c.role.push(op.role.name().to_owned());
            c.attached
                .push(op.role.attached().map(|role| role.name().to_owned()));
            c.parent_request
                .push(op.parent.map(|p| to_uuid(p.request_id.ulid())));
            c.parent_attempt
                .push(op.parent.map(|p| i32::from(p.attempt_index)));
            c.parent_part
                .push(op.parent.map(|p| i64::from(p.part_index)));
            c.parent_slot.push(op.parent.map(|p| i32::from(p.slot.0)));
            c.charge.push(op.charge.name().to_owned());
            c.origin.push(op.origin.name().to_owned());
            c.contract.push(op.contract.name().to_owned());
            c.resource_kind.push(op.resource.kind().as_str().to_owned());
            c.resource_id.push(to_uuid(op.resource.id()));
            c.parent_resource_kind.push(
                op.parent_resource
                    .map(|parent| parent.kind().as_str().to_owned()),
            );
            c.parent_resource_id
                .push(op.parent_resource.map(|parent| to_uuid(parent.id())));
            c.deployment.push(op.deployment.map(|d| to_uuid(d.ulid())));
            c.provider.push(op.provider.clone());
            c.captured.push(op.captured_model.clone());
            c.catalog
                .push(to_uuid(op.bound.price_version.catalog.ulid()));
            c.overrides.push(
                i64::try_from(op.bound.price_version.overrides.0)
                    .map_err(|_| persistence(DbError::IntegerOutOfRange("overrides_revision")))?,
            );
            c.upper_bound.push(op.bound.amount.amount());
            c.bound_units
                .push(serde_json::to_value(&op.bound).map_err(persistence)?);
            c.priced_us.push(op.priced_at.as_microsecond());
        }
        Ok(c)
    }
}

/// Whether an account of `scope` counts `op`: an owner budget counts every operation, a
/// resource budget the operations on its own resource and the operations whose parent resource
/// it is, so a budget on an MCP server counts the calls of the server's tools (§8.2 covers rule,
/// §8.10.8, user ruling 35).
pub(super) fn covers(scope: &BudgetScope, op: &OperationSpec) -> bool {
    scope
        .scope
        .resource
        .is_none_or(|resource| resource == op.resource || op.parent_resource == Some(resource))
}

/// A budget scope and the billable operations of the batch it covers: their positions in the
/// batch and the sum of their bounds.
struct Coverage<'a> {
    scope: &'a BudgetScope,
    ops: Vec<usize>,
    total: Money,
}

/// Checks the batch before any statement: operation keys are unique, and for every budget scope
/// the bounds it covers sum without overflow. Scopes covering no billable operation are dropped.
fn validate(b: &AdmissionBatch) -> Result<Vec<Coverage<'_>>, AdmitError> {
    let keys: BTreeSet<OperationKey> = b.ops.iter().map(|op| op.key).collect();
    if keys.len() != b.ops.len() {
        return Err(AdmitError::InvalidBatch("duplicate operation key"));
    }
    if b.ops.iter().any(|op| op.key.request_id != b.request_id) {
        return Err(AdmitError::InvalidBatch("operation of another request"));
    }
    let mut coverage = Vec::with_capacity(b.budgets.len());
    for scope in &b.budgets {
        let ops: Vec<usize> = b
            .ops
            .iter()
            .enumerate()
            .filter(|(_, op)| op.charge.counts_toward_budget() && covers(scope, op))
            .map(|(i, _)| i)
            .collect();
        if ops.is_empty() {
            continue;
        }
        let total = ops
            .iter()
            .filter_map(|i| b.ops.get(*i))
            .try_fold(Money::ZERO, |sum, op| sum.checked_add(op.bound.amount))
            .map_err(|_| AdmitError::InvalidBatch("upper bound sum overflows"))?;
        coverage.push(Coverage { scope, ops, total });
    }
    Ok(coverage)
}

/// A covered scope with the ids S1 gave its operations.
pub(super) struct Load<'a> {
    pub(super) scope: &'a BudgetScope,
    pub(super) ops: Vec<(Uuid, Money)>,
    pub(super) total: Money,
}

/// One `budget_accounts` row the batch reserves on: the first budget scope that maps to it.
pub(super) struct Account<'a, 'b> {
    load: &'b Load<'a>,
    key: AccountKey,
}

impl<'a, 'b> Account<'a, 'b> {
    /// The account of `load`'s scope in the period containing `anchor`.
    pub(super) fn of(load: &'b Load<'a>, anchor: jiff::Timestamp) -> Account<'a, 'b> {
        let period = load.scope.budget.period;
        Account {
            load,
            key: AccountKey {
                scope: load.scope.scope.clone(),
                period,
                period_start: period_start(period, anchor),
            },
        }
    }

    /// Its deterministic `budget_accounts.id` (D4).
    pub(super) fn id(&self) -> Uuid {
        Uuid::from_bytes(account_id(&self.key))
    }
}

/// A locked `budget_accounts` row (S3).
struct Locked {
    hard_limit: Option<Decimal>,
    soft_limit: Option<Decimal>,
    policy_version: i64,
    settled: Decimal,
    reserved: Decimal,
    adjustments: Decimal,
}

/// The limits an admission applies to a locked account (D5): a newer snapshot policy wins and
/// is written back by S4; otherwise the account's own copy is the authority.
struct Effective {
    newer: bool,
    hard_limit: Option<Decimal>,
    soft_limit: Option<Decimal>,
    policy_version: i64,
}

impl Effective {
    fn of(scope: &BudgetScope, row: &Locked) -> Result<Effective, AdmitError> {
        let snapshot = policy_version(scope.policy_version).map_err(persistence)?;
        Ok(if snapshot > row.policy_version {
            Effective {
                newer: true,
                hard_limit: scope.budget.hard_limit.map(|m| m.amount()),
                soft_limit: scope.budget.soft_limit.map(|m| m.amount()),
                policy_version: snapshot,
            }
        } else {
            Effective {
                newer: false,
                hard_limit: row.hard_limit,
                soft_limit: row.soft_limit,
                policy_version: row.policy_version,
            }
        })
    }
}

/// What S1 found for the batch.
enum S1Outcome {
    Inserted { anchor_us: i64 },
    Replayed,
}

pub(super) async fn admit(
    pool: &PgPool,
    ids: &dyn IdGen,
    cfg: BillingConfig,
    b: AdmissionBatch,
    n: &mut Statements,
) -> Result<Admitted, AdmitError> {
    let Some(prepared) = prepare(&b, ids, cfg)? else {
        return Ok(Admitted {
            ops: Vec::new(),
            effects: Vec::new(),
        });
    };
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match admit_in(&mut tx, &b, prepared, n).await {
        Ok(admitted) => {
            tx.commit().await.map_err(persistence)?;
            Ok(admitted)
        }
        Err(e) => rollback(tx, e).await,
    }
}

/// An admission batch that passed its checks: the column arrays of S1, the covered budget
/// scopes and the lease length of its new operations.
pub(super) struct Prepared<'a> {
    coverage: Vec<Coverage<'a>>,
    cols: OpColumns,
    ttl_us: i64,
}

/// The checks of `admit` before any statement; `None` for a batch with nothing to admit.
pub(super) fn prepare<'a>(
    b: &'a AdmissionBatch,
    ids: &dyn IdGen,
    cfg: BillingConfig,
) -> Result<Option<Prepared<'a>>, AdmitError> {
    if b.ops.is_empty() {
        return if b.effects.is_empty() {
            Ok(None)
        } else {
            Err(AdmitError::InvalidBatch("effects need operations"))
        };
    }
    Ok(Some(Prepared {
        coverage: validate(b)?,
        cols: OpColumns::of(b, ids)?,
        ttl_us: duration_to_micros(cfg.lease_ttl).map_err(persistence)?,
    }))
}

/// S1, the effects and the reservations of `b` inside the open transaction `tx`; the caller
/// commits or rolls back.
pub(super) async fn admit_in(
    tx: &mut Transaction<'static, Postgres>,
    b: &AdmissionBatch,
    prepared: Prepared<'_>,
    n: &mut Statements,
) -> Result<Admitted, AdmitError> {
    let Prepared {
        coverage,
        cols,
        ttl_us,
    } = prepared;
    n.sent();
    let (outcome, admitted) = s1(tx, b, &cols, ttl_us).await?;
    let effects = effects::admit_effects(tx, &b.effects, &admitted, n).await?;
    let S1Outcome::Inserted { anchor_us } = outcome else {
        return Ok(Admitted {
            ops: admitted,
            effects,
        });
    };
    if coverage.is_empty() {
        return Ok(Admitted {
            ops: admitted,
            effects,
        });
    }
    let loads: Vec<Load<'_>> = coverage
        .into_iter()
        .map(|c| Load {
            scope: c.scope,
            ops: c
                .ops
                .iter()
                .filter_map(|i| {
                    Some((
                        to_uuid(admitted.get(*i)?.id.ulid()),
                        b.ops.get(*i)?.bound.amount,
                    ))
                })
                .collect(),
            total: c.total,
        })
        .collect();
    reserve(tx, &loads, anchor_us, n).await?;
    Ok(Admitted {
        ops: admitted,
        effects,
    })
}

/// Rolls the transaction back and fails with `e`.
async fn rollback<T>(tx: Transaction<'static, Postgres>, e: AdmitError) -> Result<T, AdmitError> {
    tx.rollback().await.map_err(persistence)?;
    Err(e)
}

/// S1: creates every operation of the batch, or reads it back. One statement: the archive fence
/// (pruned to the request's ULID month), the root anchor (`PeriodAnchor::Root`), parent lookup
/// and the insert in operation-key order (concurrent identical batches lock rows in one order).
/// A new operation's lease runs `ttl_us` from PostgreSQL's clock (D7): a reserved operation
/// whose gateway stops renewing it is cancelled by recovery (D8). The attributed team is taken
/// `FOR KEY SHARE` and must still be live (the insert's foreign key takes the same lock): under
/// READ COMMITTED an admission that waited on a cascade's `FOR UPDATE` re-reads the row and
/// inserts nothing for a team the cascade deleted (ruling C2, Task 15/19 carry).
async fn s1(
    tx: &mut Transaction<'static, Postgres>,
    b: &AdmissionBatch,
    c: &OpColumns,
    ttl_us: i64,
) -> Result<(S1Outcome, Vec<AdmittedOp>), AdmitError> {
    let a = &b.attribution;
    let request = to_uuid(b.request_id.ulid());
    let request_ms = i64::try_from(b.request_id.timestamp_ms())
        .map_err(|_| persistence(DbError::IntegerOutOfRange("request_id timestamp")))?;
    let tags: Vec<String> = a.tags.iter().map(|(_, name)| name.clone()).collect();
    let tag_ids: Vec<Uuid> = a.tags.iter().map(|(id, _)| to_uuid(id.ulid())).collect();
    let rows = sqlx::query!(
        r#"WITH want AS (
             SELECT u.ord, u.id, u.event_id, u.attempt_index, u.part_index, u.slot, u.role,
                    u.attached_role, u.p_request, u.p_attempt, u.p_part, u.p_slot, u.charge_policy,
                    u.origin, u.settlement_contract, u.resource_kind, u.resource_id, u.deployment_id,
                    u.provider, u.catalog_version_id, u.overrides_revision, u.upper_bound,
                    u.bound_units, u.captured_model, u.priced_us, u.parent_resource_kind,
                    u.parent_resource_id
               FROM unnest($2::uuid[], $3::uuid[], $4::int4[], $5::int8[], $6::int4[], $7::text[],
                           $8::text[], $9::uuid[], $10::int4[], $11::int8[], $12::int4[],
                           $13::text[], $14::text[], $15::text[], $16::text[], $17::uuid[],
                           $18::uuid[], $19::text[], $20::uuid[], $21::int8[], $22::numeric[],
                           $23::jsonb[], $36::text[], $37::int8[], $38::text[], $39::uuid[])
                    WITH ORDINALITY AS u(id, event_id, attempt_index, part_index, slot, role,
                                         attached_role, p_request, p_attempt, p_part, p_slot,
                                         charge_policy, origin, settlement_contract, resource_kind,
                                         resource_id, deployment_id, provider, catalog_version_id,
                                         overrides_revision, upper_bound, bound_units, captured_model,
                                         priced_us, parent_resource_kind, parent_resource_id, ord)),
           root AS (
             SELECT period_anchor FROM billing_operations
              WHERE request_id = $1 ORDER BY created_at, id LIMIT 1),
           anchor AS (
             SELECT CASE WHEN $24::bool THEN (SELECT period_anchor FROM root)
                         ELSE transaction_timestamp() END AS at),
           team_live AS (
             SELECT t.id FROM teams t
              WHERE t.id = $27 AND t.org_id = $26 AND t.deleted_at IS NULL
                FOR KEY SHARE),
           fenced AS (
             SELECT 1 AS hit
               FROM billing_operations_archive x
               JOIN want w ON (x.attempt_index, x.part_index, x.slot)
                            = (w.attempt_index, w.part_index, w.slot)
              WHERE x.request_month = date_trunc('month',
                        (timestamptz 'epoch' + $25::bigint * interval '1 millisecond')
                        AT TIME ZONE 'UTC')::date
                AND x.request_id = $1),
           parents AS (
             SELECT w.ord, COALESCE(pe.id, pw.id) AS parent_id,
                    (w.p_request IS NOT NULL AND COALESCE(pe.id, pw.id) IS NULL) AS orphan
               FROM want w
               LEFT JOIN want pw
                      ON w.p_request = $1
                     AND (pw.attempt_index, pw.part_index, pw.slot)
                         = (w.p_attempt, w.p_part, w.p_slot)
               LEFT JOIN billing_operations pe
                      ON (pe.request_id, pe.attempt_index, pe.part_index, pe.slot)
                         = (w.p_request, w.p_attempt, w.p_part, w.p_slot)),
           ins AS (
             INSERT INTO billing_operations
               (id, request_id, attempt_index, part_index, slot, role, attached_role,
                parent_operation_id, charge_policy, origin, settlement_contract, state,
                org_id, team_id, project_id, key_id, user_id, end_user_id, membership_id, tags,
                tag_ids, resource_kind, resource_id, deployment_id, provider, catalog_version_id,
                overrides_revision, upper_bound, bound_units, period_anchor, event_id, event_at,
                lease_until, captured_model, priced_at, parent_resource_kind, parent_resource_id)
             SELECT w.id, $1, w.attempt_index, w.part_index, w.slot, w.role, w.attached_role,
                    p.parent_id, w.charge_policy, w.origin, w.settlement_contract, 'reserved',
                    $26, $27, $28, $29, $30, $31, $32, $33, $34, w.resource_kind, w.resource_id,
                    w.deployment_id, w.provider, w.catalog_version_id, w.overrides_revision,
                    w.upper_bound, w.bound_units, anchor.at, w.event_id, transaction_timestamp(),
                    clock_timestamp() + $35::bigint * interval '1 microsecond',
                    w.captured_model,
                    timestamptz 'epoch' + w.priced_us * interval '1 microsecond',
                    w.parent_resource_kind, w.parent_resource_id
               FROM want w JOIN parents p ON p.ord = w.ord CROSS JOIN anchor
              WHERE anchor.at IS NOT NULL
                AND EXISTS (SELECT 1 FROM team_live)
                AND NOT EXISTS (SELECT 1 FROM fenced)
                AND NOT EXISTS (SELECT 1 FROM parents WHERE orphan)
              ORDER BY w.attempt_index, w.part_index, w.slot
             ON CONFLICT (request_id, attempt_index, part_index, slot) DO NOTHING
             RETURNING id, attempt_index, part_index, slot, event_at, priced_at)
           SELECT COALESCE(i.id, e.id) AS id, (i.id IS NOT NULL) AS "inserted!",
                  (extract(epoch FROM COALESCE(i.event_at, e.event_at)) * 1000000)::bigint
                    AS event_at_us,
                  (extract(epoch FROM COALESCE(i.priced_at, e.priced_at)) * 1000000)::bigint
                    AS priced_at_us,
                  (SELECT count(*) FROM fenced) AS "fenced!",
                  (SELECT count(*) FROM parents WHERE orphan) AS "orphans!",
                  (SELECT count(*) FROM team_live) AS "team_live!",
                  (extract(epoch FROM (SELECT at FROM anchor)) * 1000000)::bigint AS anchor_us
             FROM want w
             LEFT JOIN ins i ON (i.attempt_index, i.part_index, i.slot)
                              = (w.attempt_index, w.part_index, w.slot)
             LEFT JOIN billing_operations e
                    ON e.request_id = $1
                   AND (e.attempt_index, e.part_index, e.slot)
                       = (w.attempt_index, w.part_index, w.slot)
            ORDER BY w.ord"#,
        request,
        &c.ids,
        &c.event_ids,
        &c.attempt,
        &c.part,
        &c.slot,
        &c.role,
        &c.attached as &[Option<String>],
        &c.parent_request as &[Option<Uuid>],
        &c.parent_attempt as &[Option<i32>],
        &c.parent_part as &[Option<i64>],
        &c.parent_slot as &[Option<i32>],
        &c.charge,
        &c.origin,
        &c.contract,
        &c.resource_kind,
        &c.resource_id,
        &c.deployment as &[Option<Uuid>],
        &c.provider as &[Option<String>],
        &c.catalog,
        &c.overrides,
        &c.upper_bound,
        &c.bound_units,
        b.anchor == PeriodAnchor::Root,
        request_ms,
        to_uuid(a.org.ulid()),
        to_uuid(a.team.ulid()),
        a.project.map(|id| to_uuid(id.ulid())),
        a.key.map(|id| to_uuid(id.ulid())),
        a.user.map(|id| to_uuid(id.ulid())),
        a.end_user.map(|id| to_uuid(id.ulid())),
        a.membership.map(|id| to_uuid(id.ulid())),
        &tags,
        &tag_ids,
        ttl_us,
        &c.captured as &[Option<String>],
        &c.priced_us,
        &c.parent_resource_kind as &[Option<String>],
        &c.parent_resource_id as &[Option<Uuid>]
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(persistence)?;
    let first = rows
        .first()
        .ok_or_else(|| persistence("admission returned no rows"))?;
    if first.fenced > 0 {
        return Err(AdmitError::Fenced);
    }
    let Some(anchor_us) = first.anchor_us else {
        return Err(AdmitError::RootMissing);
    };
    if first.orphans > 0 {
        return Err(AdmitError::InvalidBatch("parent operation not admitted"));
    }
    // A batch already admitted reads back whatever happened to the team since; a new one needs
    // the team live.
    if first.team_live == 0 && rows.iter().any(|row| row.id.is_none()) {
        return Err(AdmitError::TeamDeleted);
    }
    let inserted = rows.iter().filter(|row| row.inserted).count();
    let mut admitted = Vec::with_capacity(rows.len());
    for (spec, row) in b.ops.iter().zip(&rows) {
        let (Some(id), Some(event_at_us)) = (row.id, row.event_at_us) else {
            // Neither inserted nor visible: a concurrent admission of the same key is in flight.
            return Err(AdmitError::Conflict);
        };
        admitted.push(AdmittedOp {
            key: spec.key,
            id: OperationId::new(from_uuid(id)),
            event_at: ts_from_micros(event_at_us).map_err(persistence)?,
            priced_at: row
                .priced_at_us
                .map(ts_from_micros)
                .transpose()
                .map_err(persistence)?,
            replayed: !row.inserted,
        });
    }
    if inserted == rows.len() {
        Ok((S1Outcome::Inserted { anchor_us }, admitted))
    } else if inserted == 0 {
        Ok((S1Outcome::Replayed, admitted))
    } else {
        // One batch is created and replayed as a whole; a partial overlap is a racing batch.
        Err(AdmitError::Conflict)
    }
}

/// S2 (new period rows in id order), S3 (lock in the same order), domain budget check, S4.
async fn reserve(
    tx: &mut Transaction<'static, Postgres>,
    loads: &[Load<'_>],
    anchor_us: i64,
    n: &mut Statements,
) -> Result<(), AdmitError> {
    let anchor = ts_from_micros(anchor_us).map_err(persistence)?;
    let mut accounts: BTreeMap<Uuid, Account<'_, '_>> = BTreeMap::new();
    let mut scope_accounts = Vec::with_capacity(loads.len());
    for load in loads {
        let account = Account::of(load, anchor);
        let id = account.id();
        accounts.entry(id).or_insert(account);
        scope_accounts.push(id);
    }
    n.sent();
    insert_accounts(tx, &accounts).await.map_err(persistence)?;
    let ids: Vec<Uuid> = accounts.keys().copied().collect();
    n.sent_lock();
    let mut locked = lock_accounts(tx, &ids).await?;
    n.lock_acquired();
    if locked.len() != ids.len() {
        // The reclaim of an idle agent session account deleted a row `insert_accounts` found
        // present; no reservation can exist on it, so the account is created again, empty.
        n.sent();
        insert_accounts(tx, &accounts).await.map_err(persistence)?;
        n.sent_lock();
        locked = lock_accounts(tx, &ids).await?;
        n.lock_acquired();
    }
    for (load, id) in loads.iter().zip(&scope_accounts) {
        let row = locked
            .get(id)
            .ok_or_else(|| persistence("a budget account was not locked"))?;
        let effective = Effective::of(load.scope, row)?;
        let balance = AccountBalance {
            hard_limit: effective.hard_limit.map(Money::new),
            soft_limit: effective.soft_limit.map(Money::new),
            settled: Money::new(row.settled),
            reserved: Money::new(row.reserved),
            adjustments: Money::new(row.adjustments),
        };
        if let BudgetDecision::Exceeded { available } = check_reservation(&balance, load.total) {
            return Err(AdmitError::BudgetExceeded {
                scope: load.scope.scope.clone(),
                available,
            });
        }
    }
    n.sent();
    write_reservations(tx, &accounts, &locked).await?;
    Ok(())
}

/// S3: locks the existing rows of `ids` in id order.
async fn lock_accounts(
    tx: &mut Transaction<'static, Postgres>,
    ids: &[Uuid],
) -> Result<BTreeMap<Uuid, Locked>, AdmitError> {
    let rows = sqlx::query!(
        "SELECT id, hard_limit, soft_limit, policy_version, settled, reserved, adjustments
           FROM budget_accounts WHERE id = ANY($1) ORDER BY id FOR UPDATE",
        ids
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(persistence)?;
    Ok(rows
        .into_iter()
        .map(|row| {
            (
                row.id,
                Locked {
                    hard_limit: row.hard_limit,
                    soft_limit: row.soft_limit,
                    policy_version: row.policy_version,
                    settled: row.settled,
                    reserved: row.reserved,
                    adjustments: row.adjustments,
                },
            )
        })
        .collect())
}

/// S2: the batch's account rows, inserted in id order with the snapshot's limit copies; existing
/// rows are left untouched (their copies are reconciled under the lock). The conflict clause
/// names no constraint: the id is derived from the natural key, so a concurrent first insert of
/// the same account may surface on either unique index, and both must be arbiters (an `ON
/// CONFLICT (id)` arbiter leaves the natural-key index raising 23505).
pub(super) async fn insert_accounts(
    tx: &mut Transaction<'static, Postgres>,
    accounts: &BTreeMap<Uuid, Account<'_, '_>>,
) -> Result<(), DbError> {
    let mut ids = Vec::with_capacity(accounts.len());
    let mut kinds = Vec::with_capacity(accounts.len());
    let mut scope_ids = Vec::with_capacity(accounts.len());
    let mut resource_kinds = Vec::with_capacity(accounts.len());
    let mut resource_ids = Vec::with_capacity(accounts.len());
    let mut periods = Vec::with_capacity(accounts.len());
    let mut starts = Vec::with_capacity(accounts.len());
    let mut hard = Vec::with_capacity(accounts.len());
    let mut soft = Vec::with_capacity(accounts.len());
    let mut versions = Vec::with_capacity(accounts.len());
    for (id, account) in accounts {
        let (resource_kind, resource_id) = resource_columns(&account.key.scope);
        ids.push(*id);
        kinds.push(account.key.scope.kind.as_str().to_owned());
        scope_ids.push(account.key.scope.id.clone());
        resource_kinds.push(resource_kind);
        resource_ids.push(resource_id);
        periods.push(account.key.period.name().to_owned());
        starts.push(account.key.period_start.to_string());
        hard.push(account.load.scope.budget.hard_limit.map(|m| m.amount()));
        soft.push(account.load.scope.budget.soft_limit.map(|m| m.amount()));
        versions.push(policy_version(account.load.scope.policy_version)?);
    }
    sqlx::query!(
        "INSERT INTO budget_accounts
           (id, scope_kind, scope_id, resource_kind, resource_id, period_type, period_start,
            hard_limit, soft_limit, policy_version)
         SELECT a.id, a.scope_kind, a.scope_id, a.resource_kind, a.resource_id, a.period_type,
                a.period_start::date, a.hard_limit, a.soft_limit, a.policy_version
           FROM unnest($1::uuid[], $2::text[], $3::text[], $4::text[], $5::uuid[], $6::text[],
                       $7::text[], $8::numeric[], $9::numeric[], $10::int8[])
                AS a(id, scope_kind, scope_id, resource_kind, resource_id, period_type,
                     period_start, hard_limit, soft_limit, policy_version)
          ORDER BY a.id
         ON CONFLICT DO NOTHING",
        &ids,
        &kinds,
        &scope_ids,
        &resource_kinds as &[Option<String>],
        &resource_ids as &[Option<Uuid>],
        &periods,
        &starts,
        &hard as &[Option<Decimal>],
        &soft as &[Option<Decimal>],
        &versions
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// S4: raises `reserved` (and, for a newer snapshot policy, the limit copies) of every locked
/// account by the bounds of the operations it covers, and inserts one reservation per covered
/// (operation, account) pair.
async fn write_reservations(
    tx: &mut Transaction<'static, Postgres>,
    accounts: &BTreeMap<Uuid, Account<'_, '_>>,
    locked: &BTreeMap<Uuid, Locked>,
) -> Result<(), AdmitError> {
    let mut ids = Vec::with_capacity(accounts.len());
    let mut deltas = Vec::with_capacity(accounts.len());
    let mut newer = Vec::with_capacity(accounts.len());
    let mut hard = Vec::with_capacity(accounts.len());
    let mut soft = Vec::with_capacity(accounts.len());
    let mut versions = Vec::with_capacity(accounts.len());
    for (id, account) in accounts {
        let row = locked
            .get(id)
            .ok_or_else(|| persistence("a budget account was not locked"))?;
        let effective = Effective::of(account.load.scope, row)?;
        ids.push(*id);
        deltas.push(account.load.total.amount());
        newer.push(effective.newer);
        hard.push(effective.hard_limit);
        soft.push(effective.soft_limit);
        versions.push(effective.policy_version);
    }
    let mut res_ops = Vec::new();
    let mut res_accounts = Vec::new();
    let mut res_amounts = Vec::new();
    for (id, account) in accounts {
        for (op, bound) in &account.load.ops {
            res_ops.push(*op);
            res_accounts.push(*id);
            res_amounts.push(bound.amount());
        }
    }
    let written = sqlx::query!(
        r#"WITH acc AS (
             UPDATE budget_accounts a
                SET reserved = a.reserved + d.delta,
                    hard_limit = CASE WHEN d.newer THEN d.hard_limit ELSE a.hard_limit END,
                    soft_limit = CASE WHEN d.newer THEN d.soft_limit ELSE a.soft_limit END,
                    policy_version = GREATEST(a.policy_version, d.policy_version),
                    updated_at = clock_timestamp()
               FROM unnest($1::uuid[], $2::numeric[], $3::bool[], $4::numeric[], $5::numeric[],
                           $6::int8[]) AS d(id, delta, newer, hard_limit, soft_limit, policy_version)
              WHERE a.id = d.id
             RETURNING a.id),
           res AS (
             INSERT INTO budget_reservations (operation_id, account_id, amount)
             SELECT r.operation_id, r.account_id, r.amount
               FROM unnest($7::uuid[], $8::uuid[], $9::numeric[])
                    AS r(operation_id, account_id, amount)
              ORDER BY r.operation_id, r.account_id
             RETURNING operation_id)
           SELECT (SELECT count(*) FROM acc) AS "accounts!",
                  (SELECT count(*) FROM res) AS "reservations!""#,
        &ids,
        &deltas,
        &newer,
        &hard as &[Option<Decimal>],
        &soft as &[Option<Decimal>],
        &versions,
        &res_ops,
        &res_accounts,
        &res_amounts
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)?;
    let expected = (ids.len(), res_ops.len());
    let wrote = (
        usize::try_from(written.accounts).unwrap_or(usize::MAX),
        usize::try_from(written.reservations).unwrap_or(usize::MAX),
    );
    if wrote == expected {
        Ok(())
    } else {
        Err(persistence(format!(
            "reservation wrote {wrote:?} account and reservation rows, expected {expected:?}"
        )))
    }
}

/// `rebound` (§8.7.1 `Rebound`): `BEGIN` + S1 operation `FOR UPDATE` + S2 the accounts holding
/// its reservations `FOR UPDATE` (id order) + S3 one statement raising those accounts, the
/// reservations and the operation's bound by the increase. The increase is checked against each
/// account's own limit copies (the account is the authority under its lock, D5); the first
/// account in id order that cannot hold it fails the whole call. S2 is skipped when nothing is
/// reserved (an unchanged bound, a `MeteredOnly` operation).
pub(super) async fn rebound(
    pool: &PgPool,
    op: OperationId,
    new_bound: UpperBound,
    lease: Option<Lease>,
    n: &mut Statements,
) -> Result<(), AdmitError> {
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match rebound_in(&mut tx, op, new_bound, lease, n).await {
        Ok(()) => {
            tx.commit().await.map_err(persistence)?;
            Ok(())
        }
        Err(e) => rollback(tx, e).await,
    }
}

/// `continue_async_job`: `BEGIN` + the operation `FOR UPDATE` + the job `FOR UPDATE` (the order
/// settlement takes them in) + the bound of the next phase added to the operation's through
/// [`rebound_in`], which reserves only the increase on the accounts that hold it + the job back
/// to `running` one poll generation later. The job must be in `awaiting_input`.
pub(super) async fn continue_job(
    pool: &PgPool,
    op: OperationId,
    job: &ManagedId,
    request: ContinueJob,
    n: &mut Statements,
) -> Result<u64, AdmitError> {
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match continue_in(&mut tx, op, job, request, n).await {
        Ok(generation) => {
            tx.commit().await.map_err(persistence)?;
            Ok(generation)
        }
        Err(e) => rollback(tx, e).await,
    }
}

/// What a continuation changes about its job.
pub(super) struct ContinueJob {
    pub(super) phase: UpperBound,
    pub(super) deadline_at: Timestamp,
    pub(super) first_poll_in: Duration,
}

async fn continue_in(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    job: &ManagedId,
    request: ContinueJob,
    n: &mut Statements,
) -> Result<u64, AdmitError> {
    let id = to_uuid(op.ulid());
    n.sent();
    let held = sqlx::query!(
        r#"SELECT bound_units AS "bound_units!" FROM billing_operations WHERE id = $1 FOR UPDATE"#,
        id
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(persistence)?
    .ok_or(AdmitError::Billing(BillingError::NotFound(op)))?;
    n.sent();
    let locked = sqlx::query!(
        "SELECT state, operation_id FROM async_jobs WHERE job_id = $1 FOR UPDATE",
        job.as_str()
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(persistence)?
    .ok_or(AdmitError::InvalidBatch("the job does not exist"))?;
    if locked.operation_id != id {
        return Err(AdmitError::InvalidBatch(
            "the job belongs to another operation",
        ));
    }
    if locked.state != AsyncJobState::AwaitingInput.name() {
        return Err(AdmitError::Billing(BillingError::InvalidTransition {
            from: "not_awaiting_input",
            event: AsyncJobEvent::InputProvided.name(),
        }));
    }
    let to = job_transition(AsyncJobState::AwaitingInput, AsyncJobEvent::InputProvided)
        .map_err(persistence)?;
    let current: UpperBound = serde_json::from_value(held.bound_units).map_err(persistence)?;
    let total = current.checked_plus(&request.phase).map_err(|_| {
        AdmitError::InvalidBatch("the bound of the next phase does not add to the operation's")
    })?;
    rebound_in(tx, op, total, None, n).await?;
    n.sent();
    sqlx::query!(
        "UPDATE managed_resources SET metadata = metadata - 'stop_bound'
          WHERE id = $1",
        job.as_str()
    )
    .execute(&mut **tx)
    .await
    .map_err(persistence)?;
    n.sent();
    sqlx::query_scalar!(
        "UPDATE async_jobs
            SET state = $2, poll_generation = poll_generation + 1,
                state_changed_at = CASE WHEN state = $2 THEN state_changed_at ELSE now() END,
                deadline_at = timestamptz 'epoch' + $3::bigint * interval '1 microsecond',
                next_poll_at = clock_timestamp() + $4::bigint * interval '1 microsecond',
                poll_owner = NULL, poll_lease_until = NULL, last_error = NULL
          WHERE job_id = $1
      RETURNING poll_generation",
        job.as_str(),
        to.name(),
        ts_to_micros(request.deadline_at),
        duration_to_micros(request.first_poll_in).map_err(persistence)?
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)
    .and_then(|generation| {
        u64::try_from(generation).map_err(|_| persistence("async_jobs.poll_generation is negative"))
    })
}
async fn rebound_in(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    new_bound: UpperBound,
    lease: Option<Lease>,
    n: &mut Statements,
) -> Result<(), AdmitError> {
    let id = to_uuid(op.ulid());
    n.sent();
    let row = sqlx::query!(
        "SELECT state, settlement_contract, lease_generation, upper_bound, charge_policy,
                catalog_version_id, overrides_revision
           FROM billing_operations WHERE id = $1 FOR UPDATE",
        id
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(persistence)?
    .ok_or(AdmitError::Billing(BillingError::NotFound(op)))?;
    let from: BillingOpState = parse(&row.state, "billing_operations.state")?;
    let contract: SettlementContract = parse(
        &row.settlement_contract,
        "billing_operations.settlement_contract",
    )?;
    let invalid = BillingError::InvalidTransition {
        from: from.name(),
        event: BillingEvent::Rebound.name(),
    };
    match transition(Some(from), &BillingEvent::Rebound, contract) {
        Ok(BillingOutcome::Applied(step)) if step.effect == ReservationEffect::Increase => {}
        Ok(_) | Err(_) => return Err(AdmitError::Billing(invalid)),
    }
    let presented = fenced_generation(from, lease.map_or(0, |lease| lease.generation));
    let current = u64::try_from(row.lease_generation)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("lease_generation")))?;
    if fencing(Some(from), &BillingEvent::Rebound) == Fencing::LeaseGeneration
        && presented != current
    {
        return Err(AdmitError::Billing(BillingError::StaleGeneration {
            presented,
            current,
        }));
    }
    let admitted = PriceVersion {
        catalog: CatalogVersionId::new(from_uuid(row.catalog_version_id)),
        overrides: OverridesRevision(
            u64::try_from(row.overrides_revision)
                .map_err(|_| persistence(DbError::IntegerOutOfRange("overrides_revision")))?,
        ),
    };
    if new_bound.price_version != admitted {
        return Err(AdmitError::InvalidBatch(
            "the new bound is priced under another price version than the admission",
        ));
    }
    let delta = new_bound
        .amount
        .checked_sub(Money::new(row.upper_bound))
        .map_err(|_| AdmitError::InvalidBatch("upper bound overflows"))?;
    if delta.is_negative() {
        return Err(AdmitError::InvalidBatch("a rebound never lowers the bound"));
    }
    let charge: ChargePolicy = parse(&row.charge_policy, "billing_operations.charge_policy")?;
    let mut accounts = Vec::new();
    if charge.counts_toward_budget() && delta != Money::ZERO {
        n.sent_lock();
        let held = sqlx::query!(
            "SELECT a.id, a.scope_kind, a.scope_id, a.resource_kind, a.resource_id, a.hard_limit,
                    a.soft_limit, a.settled, a.reserved, a.adjustments
               FROM budget_reservations r JOIN budget_accounts a ON a.id = r.account_id
              WHERE r.operation_id = $1 AND r.state = 'held'
              ORDER BY a.id
                FOR UPDATE OF a",
            id
        )
        .fetch_all(&mut **tx)
        .await
        .map_err(persistence)?;
        n.lock_acquired();
        for a in held {
            let balance = AccountBalance {
                hard_limit: a.hard_limit.map(Money::new),
                soft_limit: a.soft_limit.map(Money::new),
                settled: Money::new(a.settled),
                reserved: Money::new(a.reserved),
                adjustments: Money::new(a.adjustments),
            };
            if let BudgetDecision::Exceeded { available } = check_reservation(&balance, delta) {
                return Err(AdmitError::BudgetExceeded {
                    scope: stored_scope(&a.scope_kind, a.scope_id, a.resource_kind, a.resource_id)?,
                    available,
                });
            }
            accounts.push(a.id);
        }
    }
    n.sent();
    let bound_units = serde_json::to_value(&new_bound).map_err(persistence)?;
    let written = sqlx::query!(
        r#"WITH acc AS (
             UPDATE budget_accounts
                SET reserved = reserved + $2, updated_at = clock_timestamp()
              WHERE id = ANY($3)
             RETURNING 1 AS one),
           res AS (
             UPDATE budget_reservations SET amount = amount + $2
              WHERE operation_id = $1 AND state = 'held' AND account_id = ANY($3)
             RETURNING 1 AS one),
           op AS (
             UPDATE billing_operations SET upper_bound = $4, bound_units = $5
              WHERE id = $1
             RETURNING 1 AS one)
           SELECT (SELECT count(*) FROM acc) AS "accounts!",
                  (SELECT count(*) FROM res) AS "reservations!",
                  (SELECT count(*) FROM op) AS "operations!""#,
        id,
        delta.amount(),
        &accounts,
        new_bound.amount.amount(),
        bound_units
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)?;
    let expected = (accounts.len(), accounts.len(), 1);
    let wrote = (
        usize::try_from(written.accounts).unwrap_or(usize::MAX),
        usize::try_from(written.reservations).unwrap_or(usize::MAX),
        usize::try_from(written.operations).unwrap_or(usize::MAX),
    );
    if wrote == expected {
        Ok(())
    } else {
        Err(persistence(format!(
            "rebound wrote {wrote:?} account, reservation and operation rows, expected \
             {expected:?}"
        )))
    }
}

/// The `LimitScope` of a stored account.
fn stored_scope(
    kind: &str,
    id: String,
    resource_kind: Option<String>,
    resource_id: Option<Uuid>,
) -> Result<LimitScope, AdmitError> {
    let resource = match (resource_kind, resource_id) {
        (Some(kind), Some(id)) => Some(ResourceRef::from_parts(
            parse(&kind, "budget_accounts.resource_kind")?,
            from_uuid(id),
        )),
        _ => None,
    };
    Ok(LimitScope {
        kind: parse(kind, "budget_accounts.scope_kind")?,
        id,
        resource,
    })
}

fn parse<T: std::str::FromStr>(value: &str, column: &'static str) -> Result<T, AdmitError> {
    value.parse().map_err(|_| {
        persistence(DbError::Unreadable {
            column,
            value: value.to_owned(),
        })
    })
}
/// One limit copy of a configuration write: the accounts of `scope` (a resource scope selects
/// that resource's accounts) take `budget` (`None` clears the copies: no limit).
#[derive(Debug, Clone, Copy)]
pub struct LimitCopy<'a> {
    pub scope: &'a LimitScope,
    pub budget: Option<Budget>,
}

/// Writes a configuration change's limit copies (D5) into every current-period account of every
/// scope of `copies` (all period types), inside the caller's entity-write transaction. One
/// statement locks all those accounts in global id order first — the order admission (S3) and
/// settlement (S2) lock them in — so a write covering an owner and its resources never deadlocks
/// with them (ruling C2, E-FR-1 ①). Accounts whose copy already carries `policy_version` or a
/// newer one are locked but left unchanged. Returns the number of accounts updated.
///
/// The current period start is computed in SQL from `transaction_timestamp()` and must equal
/// `domain::limits::period_start` at that instant (UTC day, ISO-Monday week, month, 1970-01-01
/// for total); the test `refresh_limit_copies_matches_domain_period_starts` pins the two together.
pub async fn refresh_limit_copies(
    tx: &mut PgConnection,
    copies: &[LimitCopy<'_>],
    policy_version_value: u64,
) -> Result<u64, DbError> {
    let mut kinds = Vec::with_capacity(copies.len());
    let mut scope_ids = Vec::with_capacity(copies.len());
    let mut resource_kinds = Vec::with_capacity(copies.len());
    let mut resource_ids = Vec::with_capacity(copies.len());
    let mut hard = Vec::with_capacity(copies.len());
    let mut soft = Vec::with_capacity(copies.len());
    for copy in copies {
        let (resource_kind, resource_id) = resource_columns(copy.scope);
        kinds.push(copy.scope.kind.as_str().to_owned());
        scope_ids.push(copy.scope.id.clone());
        resource_kinds.push(resource_kind);
        resource_ids.push(resource_id);
        hard.push(copy.budget.and_then(|b| b.hard_limit).map(|m| m.amount()));
        soft.push(copy.budget.and_then(|b| b.soft_limit).map(|m| m.amount()));
    }
    let updated = sqlx::query!(
        "WITH c AS (
           SELECT c.scope_kind, c.scope_id, c.resource_kind, c.resource_id, c.hard_limit,
                  c.soft_limit
             FROM unnest($1::text[], $2::text[], $3::text[], $4::uuid[], $5::numeric[],
                         $6::numeric[])
                  AS c(scope_kind, scope_id, resource_kind, resource_id, hard_limit, soft_limit)),
         locked AS (
           SELECT a.id, c.hard_limit, c.soft_limit
             FROM budget_accounts a
             JOIN c ON a.scope_kind = c.scope_kind AND a.scope_id = c.scope_id
                   AND a.resource_kind IS NOT DISTINCT FROM c.resource_kind
                   AND a.resource_id IS NOT DISTINCT FROM c.resource_id
            WHERE a.period_start = CASE a.period_type
                    WHEN 'day' THEN (transaction_timestamp() AT TIME ZONE 'UTC')::date
                    WHEN 'week' THEN date_trunc('week', transaction_timestamp() AT TIME ZONE 'UTC')::date
                    WHEN 'month' THEN date_trunc('month', transaction_timestamp() AT TIME ZONE 'UTC')::date
                    ELSE DATE '1970-01-01' END
            ORDER BY a.id
              FOR UPDATE OF a)
         UPDATE budget_accounts a
            SET hard_limit = locked.hard_limit, soft_limit = locked.soft_limit,
                policy_version = $7, updated_at = clock_timestamp()
           FROM locked
          WHERE a.id = locked.id AND a.policy_version < $7",
        &kinds,
        &scope_ids,
        &resource_kinds as &[Option<String>],
        &resource_ids as &[Option<Uuid>],
        &hard as &[Option<Decimal>],
        &soft as &[Option<Decimal>],
        policy_version(policy_version_value)?
    )
    .execute(&mut *tx)
    .await?;
    Ok(updated.rows_affected())
}

/// The `(resource_kind, resource_id)` columns of a scope.
fn resource_columns(scope: &LimitScope) -> (Option<String>, Option<Uuid>) {
    match &scope.resource {
        Some(resource) => (
            Some(resource.kind().as_str().to_owned()),
            Some(to_uuid(resource.id())),
        ),
        None => (None, None),
    }
}

fn policy_version(v: u64) -> Result<i64, DbError> {
    i64::try_from(v).map_err(|_| DbError::IntegerOutOfRange("policy_version"))
}

fn persistence(e: impl std::fmt::Display) -> AdmitError {
    AdmitError::Persistence(e.to_string())
}
