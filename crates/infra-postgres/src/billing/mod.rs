//! The billing ledger transactions (design §8.2, §8.7, §8.7.1; plan D3–D7).
//!
//! Each `BillingRepo` method is one transaction on the admission pool with the statement
//! structure of D3 (adr_007 §1 caps, `BEGIN` counted, `COMMIT` not). The span of each
//! transaction (`billing.admit_txn`, `billing.dispatch_txn`, `billing.settle_txn`) records
//! `db.statements`, `db.statements_after_lock` (statements after the `budget_accounts` lock) and
//! `db.lock_held_us` (from the return of the locking statement to the end of the transaction;
//! absent when no account was locked).

mod admit;
mod settle;

use std::time::{Duration, Instant};

use litellm_domain::billing::BillingOpState;
use litellm_domain::ids::{InstanceId, OperationId};
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, Admitted, BillingError, BillingRepo, Dispatched, Lease, Settled,
    SettlementBatch,
};
use sqlx::PgPool;
use tracing::Instrument;
use tracing::field::Empty;
use uuid::Uuid;

use crate::error::DbError;
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;

pub use admit::refresh_limit_copies;

/// Billing settings of the repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BillingConfig {
    /// Lease length granted by `dispatch` (D7, `billing.lease_ttl`).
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
        let span = tracing::info_span!(
            "billing.admit_txn",
            db.statements = Empty,
            db.statements_after_lock = Empty,
            db.lock_held_us = Empty
        );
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
        let span = tracing::info_span!(
            "billing.dispatch_txn",
            db.statements = Empty,
            db.statements_after_lock = Empty
        );
        let mut n = Statements::default();
        let result = dispatch(&self.pool, self.cfg, ops, owner, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn settle(&self, b: SettlementBatch) -> Result<Settled, BillingError> {
        let span = tracing::info_span!(
            "billing.settle_txn",
            db.statements = Empty,
            db.statements_after_lock = Empty,
            db.lock_held_us = Empty
        );
        let mut n = Statements::default();
        let result = settle::settle(&self.pool, b, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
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
            generation: u64::try_from(generation)
                .map_err(|_| persistence(DbError::IntegerOutOfRange("lease_generation")))?,
        },
        lease_until: ts_from_micros(until).map_err(persistence)?,
    })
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
