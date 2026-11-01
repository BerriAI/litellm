//! The billing ledger transactions (design §8.2, §8.7, §8.7.1, §8.11.3; plan D3–D7, D9, D21).
//!
//! Each `BillingRepo` method is one transaction on the admission pool with the statement
//! structure of D3 (adr_007 §1 caps, `BEGIN` counted, `COMMIT` not). The span of each
//! transaction (`billing.admit_txn`, `billing.dispatch_txn`, `billing.settle_txn`,
//! `billing.rebound_txn`, `billing.abort_txn`, `billing.accrue_txn`, `billing.evidence_txn`,
//! `billing.take_over_txn`, `billing.resolve_txn`, `billing.adjust_txn`) records
//! `db.statements`, `db.statements_after_lock` (statements after the `budget_accounts` lock) and
//! `db.lock_held_us` (from the return of the locking statement to the end of the transaction;
//! absent when no account was locked).

mod admit;
mod settle;

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use litellm_domain::billing::{BillingEvent, BillingOpState, SettlementBasis};
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::ids::{
    DeploymentId, EventId, InstanceId, OperationId, OrgId, ProjectId, TeamId, UserId,
};
use litellm_domain::limits::account::{AccountKey, account_id};
use litellm_domain::money::Money;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::billing::{
    Accrual, AdmissionBatch, AdmitError, Admitted, BillingError, BillingRepo, Dispatched, Lease,
    OperationScope, SettleOutcome, Settled, SettlementBatch,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use sqlx::PgPool;
use tracing::Instrument;
use tracing::field::Empty;
use uuid::Uuid;

use self::settle::{Item, Metered, Payload, Resolution};
use crate::error::DbError;
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit};

pub use admit::refresh_limit_copies;

/// `budget_adjustments.reason` length bound (DDL CHECK).
const REASON_MAX_CHARS: usize = 1000;

/// Billing settings of the repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BillingConfig {
    /// Lease length granted by `dispatch` and `take_over` (D7, `billing.lease_ttl`).
    pub lease_ttl: Duration,
}

/// [`BillingRepo`] over the admission pool.
#[derive(Debug, Clone)]
pub struct PgBillingRepo {
    pool: PgPool,
    cfg: BillingConfig,
}

impl PgBillingRepo {
    pub fn new(pools: &PgPools, cfg: BillingConfig) -> PgBillingRepo {
        PgBillingRepo {
            pool: pools.admission().clone(),
            cfg,
        }
    }
}

/// The span of one billing transaction; its statement fields are recorded when it ends.
macro_rules! txn_span {
    ($name:literal) => {
        tracing::info_span!(
            $name,
            db.statements = Empty,
            db.statements_after_lock = Empty,
            db.lock_held_us = Empty
        )
    };
}

/// Statements sent by one transaction, and how many of them came after the `budget_accounts`
/// lock (the locking statement itself excluded).
#[derive(Debug, Default)]
struct Statements {
    total: u64,
    after_lock: u64,
    locked: bool,
    /// When the locking statement returned.
    lock_acquired: Option<Instant>,
}

impl Statements {
    fn sent(&mut self) {
        self.total += 1;
        if self.locked {
            self.after_lock += 1;
        }
    }

    /// The statement that locks the `budget_accounts` rows.
    fn sent_lock(&mut self) {
        self.total += 1;
        self.locked = true;
    }

    /// The locking statement returned: the `budget_accounts` rows are held from here until the
    /// transaction ends.
    fn lock_acquired(&mut self) {
        self.lock_acquired = Some(Instant::now());
    }

    /// Records the counts, and how long the account lock was held, on the transaction's span,
    /// on success and on failure alike. Called after the transaction ended.
    fn record(&self, span: &tracing::Span) {
        span.record("db.statements", self.total);
        span.record("db.statements_after_lock", self.after_lock);
        if let Some(at) = self.lock_acquired {
            let held = u64::try_from(at.elapsed().as_micros()).unwrap_or(u64::MAX);
            span.record("db.lock_held_us", held);
        }
    }
}

impl BillingRepo for PgBillingRepo {
    async fn admit(&self, b: AdmissionBatch) -> Result<Admitted, AdmitError> {
        let span = txn_span!("billing.admit_txn");
        let mut n = Statements::default();
        let result = admit::admit(&self.pool, b, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn dispatch(
        &self,
        ops: &[OperationId],
        owner: InstanceId,
    ) -> Result<Dispatched, BillingError> {
        let span = txn_span!("billing.dispatch_txn");
        let mut n = Statements::default();
        let result = dispatch(&self.pool, self.cfg, ops, owner, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn settle(&self, b: SettlementBatch) -> Result<Settled, BillingError> {
        let span = txn_span!("billing.settle_txn");
        let mut n = Statements::default();
        let result = settle::settle(&self.pool, b, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn rebound(
        &self,
        op: OperationId,
        new_bound: UpperBound,
        lease: Option<Lease>,
    ) -> Result<(), AdmitError> {
        let span = txn_span!("billing.rebound_txn");
        let mut n = Statements::default();
        let result = admit::rebound(&self.pool, op, new_bound, lease, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn abort_before_dispatch(&self, ops: &[OperationId]) -> Result<Settled, BillingError> {
        let items = ops
            .iter()
            .map(|op| Item {
                op: *op,
                event: BillingEvent::AbortBeforeDispatch,
                payload: Payload::Bare,
            })
            .collect();
        self.transact(txn_span!("billing.abort_txn"), None, items)
            .await
    }

    async fn accrue(&self, a: Accrual) -> Result<Settled, BillingError> {
        let span = txn_span!("billing.accrue_txn");
        let mut n = Statements::default();
        let result = settle::accrue(&self.pool, a, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn submit_evidence(
        &self,
        op: OperationId,
        basis: SettlementBasis,
        detail: UsageDetail,
        cost: CostBreakdown,
        evidence: serde_json::Value,
    ) -> Result<SettleOutcome, BillingError> {
        let item = Item {
            op,
            event: BillingEvent::SubmitEvidence { basis },
            payload: Payload::Usage(Box::new(Metered {
                detail,
                cost,
                evidence: Some(evidence),
            })),
        };
        self.transact_one(txn_span!("billing.evidence_txn"), None, item)
            .await
    }

    async fn take_over(&self, op: OperationId, owner: InstanceId) -> Result<Lease, BillingError> {
        let span = txn_span!("billing.take_over_txn");
        let mut n = Statements::default();
        let result = take_over(&self.pool, self.cfg, op, owner, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn resolve(
        &self,
        op: OperationId,
        lease: Lease,
        verified: Money,
        evidence: serde_json::Value,
        actor: UserId,
    ) -> Result<SettleOutcome, BillingError> {
        let item = Item {
            op,
            event: BillingEvent::Resolve,
            payload: Payload::Resolution(Resolution {
                verified: Some(verified),
                evidence,
                actor,
            }),
        };
        self.transact_one(txn_span!("billing.resolve_txn"), Some(lease), item)
            .await
    }

    async fn resolve_not_executed(
        &self,
        op: OperationId,
        lease: Lease,
        evidence: serde_json::Value,
        actor: UserId,
    ) -> Result<SettleOutcome, BillingError> {
        let item = Item {
            op,
            event: BillingEvent::ResolveNotExecuted,
            payload: Payload::Resolution(Resolution {
                verified: None,
                evidence,
                actor,
            }),
        };
        self.transact_one(txn_span!("billing.resolve_txn"), Some(lease), item)
            .await
    }

    async fn adjust_budget(
        &self,
        account: AccountKey,
        amount: Money,
        reason: String,
        actor: UserId,
    ) -> Result<(), BillingError> {
        let span = txn_span!("billing.adjust_txn");
        let mut n = Statements::default();
        let result = adjust_budget(&self.pool, &account, amount, &reason, actor, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn contract_pauses(&self) -> Result<BTreeSet<DeploymentId>, BillingError> {
        let rows = sqlx::query_scalar!(
            "SELECT deployment_id FROM deployment_contract_pauses ORDER BY deployment_id"
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|id| DeploymentId::new(from_uuid(id)))
            .collect())
    }

    async fn clear_contract_pause(
        &self,
        deployment: DeploymentId,
        actor: UserId,
    ) -> Result<(), BillingError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let cleared = sqlx::query_scalar!(
            "DELETE FROM deployment_contract_pauses WHERE deployment_id = $1 RETURNING operation_id",
            to_uuid(deployment.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?;
        if cleared.is_some() {
            write_audit(
                &mut tx,
                &user_audit(actor),
                Audited {
                    action: "contract_pause.clear",
                    target_kind: "deployment",
                    target_id: deployment.to_string(),
                    org: None,
                    team: None,
                },
            )
            .await
            .map_err(persistence)?;
        }
        tx.commit().await.map_err(persistence)
    }

    async fn operation_scope(&self, op: OperationId) -> Result<OperationScope, BillingError> {
        let row = sqlx::query!(
            "SELECT org_id, team_id, project_id FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(BillingError::NotFound(op))?;
        Ok(OperationScope {
            org: OrgId::new(from_uuid(row.org_id)),
            team: TeamId::new(from_uuid(row.team_id)),
            project: row.project_id.map(|id| ProjectId::new(from_uuid(id))),
        })
    }
}

impl PgBillingRepo {
    /// One transition transaction of the settlement engine under `span`.
    async fn transact(
        &self,
        span: tracing::Span,
        lease: Option<Lease>,
        items: Vec<Item>,
    ) -> Result<Settled, BillingError> {
        let mut n = Statements::default();
        let result = settle::transact(&self.pool, lease, items, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    /// The outcome of a one-operation transition transaction.
    async fn transact_one(
        &self,
        span: tracing::Span,
        lease: Option<Lease>,
        item: Item,
    ) -> Result<SettleOutcome, BillingError> {
        let op = item.op;
        self.transact(span, lease, vec![item])
            .await?
            .items
            .into_iter()
            .find(|settled| settled.op == op)
            .map(|settled| settled.outcome)
            .ok_or_else(|| persistence(format!("no transition outcome for {op}")))
    }
}

/// The audit record of a billing write by `actor`.
fn user_audit(actor: UserId) -> AuditEntry {
    AuditEntry {
        id: EventId::new(ulid::Ulid::new()),
        actor_kind: AuditActorKind::User,
        actor_id: actor.to_string(),
    }
}

/// `BEGIN` + one `UPDATE … RETURNING`: every operation moves from reserved to dispatched under
/// one lease (generation = the batch's highest generation + 1), with `lease_until` and
/// `dispatched_at` taken from one `clock_timestamp()` (D7). The rows are locked in id order first,
/// so a concurrent dispatch of the same operations waits and then reports their committed state.
/// Any operation that cannot move rolls the whole batch back.
async fn dispatch(
    pool: &PgPool,
    cfg: BillingConfig,
    ops: &[OperationId],
    owner: InstanceId,
    n: &mut Statements,
) -> Result<Dispatched, BillingError> {
    let ids: Vec<Uuid> = ops.iter().map(|op| to_uuid(op.ulid())).collect();
    let ttl_us = duration_to_micros(cfg.lease_ttl).map_err(persistence)?;
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    n.sent();
    let rows = sqlx::query!(
        r#"WITH locked AS (SELECT id, state, lease_generation FROM billing_operations
                            WHERE id = ANY($1) ORDER BY id FOR UPDATE),
                now AS (SELECT clock_timestamp() AS t),
                gen AS (SELECT COALESCE(max(lease_generation), 0) + 1 AS g FROM locked),
                up AS (UPDATE billing_operations o
                          SET state = 'dispatched', lease_owner = $2, lease_generation = gen.g,
                              lease_until = now.t + $3::bigint * interval '1 microsecond',
                              dispatched_at = now.t
                         FROM locked, now, gen
                        WHERE o.id = locked.id AND locked.state = 'reserved'
                    RETURNING o.id, o.lease_generation, o.lease_until)
           SELECT w.id AS "id!", up.lease_generation AS "generation?",
                  (extract(epoch FROM up.lease_until) * 1000000)::bigint AS "lease_until_us?",
                  locked.state AS "state?"
             FROM unnest($1::uuid[]) WITH ORDINALITY AS w(id, ord)
             LEFT JOIN up ON up.id = w.id
             LEFT JOIN locked ON locked.id = w.id
            ORDER BY w.ord"#,
        &ids,
        to_uuid(owner.ulid()),
        ttl_us
    )
    .fetch_all(&mut *tx)
    .await
    .map_err(persistence)?;
    let mut granted = None;
    for row in &rows {
        let (Some(generation), Some(until)) = (row.generation, row.lease_until_us) else {
            tx.rollback().await.map_err(persistence)?;
            return Err(not_dispatchable(row.id, row.state.as_deref()));
        };
        granted = Some((generation, until));
    }
    let Some((generation, until)) = granted else {
        tx.rollback().await.map_err(persistence)?;
        return Err(BillingError::InvalidTransition {
            from: "none",
            event: "dispatch",
        });
    };
    tx.commit().await.map_err(persistence)?;
    Ok(Dispatched {
        lease: Lease {
            owner,
            generation: generation_of(generation)?,
        },
        lease_until: ts_from_micros(until).map_err(persistence)?,
    })
}

/// States whose lease can be taken over: a dispatched call (recovery, §8.7) and an uncertain
/// operation (manual resolution, §8.7.1). A reserved operation has no lease yet, an async one is
/// fenced by its poll generation, a final one has nothing left to write.
const TAKE_OVER_STATES: [BillingOpState; 2] =
    [BillingOpState::Dispatched, BillingOpState::Uncertain];

/// `BEGIN` + one statement: the operation's lease moves to `owner` with generation + 1 and a new
/// `lease_until` (D7), so every later write of the previous holder is fenced (§8.7.1).
async fn take_over(
    pool: &PgPool,
    cfg: BillingConfig,
    op: OperationId,
    owner: InstanceId,
    n: &mut Statements,
) -> Result<Lease, BillingError> {
    let ttl_us = duration_to_micros(cfg.lease_ttl).map_err(persistence)?;
    let states: Vec<String> = TAKE_OVER_STATES
        .iter()
        .map(|state| state.name().to_owned())
        .collect();
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    n.sent();
    let row = sqlx::query!(
        r#"WITH cur AS (SELECT id, state FROM billing_operations WHERE id = $1 FOR UPDATE),
                up AS (UPDATE billing_operations o
                          SET lease_owner = $2, lease_generation = o.lease_generation + 1,
                              lease_until = clock_timestamp() + $3::bigint * interval '1 microsecond'
                         FROM cur
                        WHERE o.id = cur.id AND cur.state = ANY($4)
                    RETURNING o.lease_generation)
           SELECT cur.state, (SELECT lease_generation FROM up) AS "generation?" FROM cur"#,
        to_uuid(op.ulid()),
        to_uuid(owner.ulid()),
        ttl_us,
        &states
    )
    .fetch_optional(&mut *tx)
    .await
    .map_err(persistence)?;
    let lease = match row {
        None => Err(BillingError::NotFound(op)),
        Some(row) => match row.generation {
            Some(generation) => {
                generation_of(generation).map(|generation| Lease { owner, generation })
            }
            None => match parse_state(&row.state) {
                Ok(state) => Err(BillingError::InvalidTransition {
                    from: state.name(),
                    event: "take_over",
                }),
                Err(e) => Err(persistence(e)),
            },
        },
    };
    match lease {
        Ok(lease) => {
            tx.commit().await.map_err(persistence)?;
            Ok(lease)
        }
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            Err(e)
        }
    }
}

/// `BEGIN` + S1 the account `FOR UPDATE` + S2 `adjustments += amount` with its
/// `budget_adjustments` row + S3 the audit record (§8.11.3). The limit copies and their policy
/// version are untouched: admission reads `adjustments` under the same lock (plan review 6). An
/// adjustment never creates an account (its limit copies would be unknown).
async fn adjust_budget(
    pool: &PgPool,
    account: &AccountKey,
    amount: Money,
    reason: &str,
    actor: UserId,
    n: &mut Statements,
) -> Result<(), BillingError> {
    if amount.is_negative() || amount == Money::ZERO {
        return Err(BillingError::InvalidBatch("an adjustment must be positive"));
    }
    if reason.is_empty() || reason.chars().count() > REASON_MAX_CHARS {
        return Err(BillingError::InvalidBatch(
            "an adjustment reason has 1 to 1000 characters",
        ));
    }
    let id = Uuid::from_bytes(account_id(account));
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    n.sent_lock();
    let locked = sqlx::query_scalar!(
        "SELECT id FROM budget_accounts WHERE id = $1 FOR UPDATE",
        id
    )
    .fetch_optional(&mut *tx)
    .await
    .map_err(persistence)?;
    n.lock_acquired();
    if locked.is_none() {
        tx.rollback().await.map_err(persistence)?;
        return Err(BillingError::AccountNotFound(account.canonical()));
    }
    n.sent();
    sqlx::query!(
        "WITH acc AS (
           UPDATE budget_accounts SET adjustments = adjustments + $2, updated_at = clock_timestamp()
            WHERE id = $1 RETURNING id)
         INSERT INTO budget_adjustments (id, account_id, amount, reason, actor_user_id)
         SELECT $3, acc.id, $2, $4, $5 FROM acc",
        id,
        amount.amount(),
        to_uuid(ulid::Ulid::new()),
        reason,
        to_uuid(actor.ulid())
    )
    .execute(&mut *tx)
    .await
    .map_err(persistence)?;
    n.sent();
    write_audit(
        &mut tx,
        &user_audit(actor),
        Audited {
            action: "budget.adjust",
            target_kind: "budget_account",
            target_id: id.to_string(),
            org: None,
            team: None,
        },
    )
    .await
    .map_err(persistence)?;
    tx.commit().await.map_err(persistence)
}

fn generation_of(generation: i64) -> Result<u64, BillingError> {
    u64::try_from(generation)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("lease_generation")))
}

/// Why `id` was not dispatched: it does not exist, or its state does not accept `dispatch`.
fn not_dispatchable(id: Uuid, state: Option<&str>) -> BillingError {
    let Some(state) = state else {
        return BillingError::NotFound(OperationId::new(from_uuid(id)));
    };
    match parse_state(state) {
        Ok(state) => BillingError::InvalidTransition {
            from: state.name(),
            event: "dispatch",
        },
        Err(e) => persistence(e),
    }
}

fn parse_state(state: &str) -> Result<BillingOpState, DbError> {
    state.parse().map_err(|_| DbError::Unreadable {
        column: "billing_operations.state",
        value: state.to_owned(),
    })
}

fn persistence(e: impl std::fmt::Display) -> BillingError {
    BillingError::Persistence(e.to_string())
}
