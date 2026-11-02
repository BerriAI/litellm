//! The billing archive (design §8.7.1 tombstone fence, §8.16; plan D23, R3, R9): final
//! operations past the fence age whose spend-event detail has expired leave the main table for
//! `billing_operations_archive` and `billing_operation_tombstones`, which admission S1 and the
//! settlement replay path S1b read.

use std::time::Duration;

use litellm_ports::billing::BillingError;
use litellm_ports::jobs::{JobError, LeaderLease};
use sqlx::PgPool;

use super::{Statements, persistence};
use crate::error::DbError;
use crate::ids::duration_to_micros;
use crate::jobs::fence;

/// `BEGIN` + the fence + one statement. The statement locks, oldest end first and skipping rows
/// locked elsewhere (`SKIP LOCKED`), up to `limit` operations that are final, ended before both
/// `now() − older_than` (the transaction timestamp, stable, so the bound is an index condition)
/// and the first attached monthly `spend_events` partition (so
/// `event_at ≤ terminal_at` also precedes it: its month was dropped past retention; checked
/// too, and no partition at all archives nothing) and whose spend event is gone. Ordering by
/// `terminal_at` follows the partial index `billing_operations_terminal`, so `LIMIT` stops at
/// the last eligible row instead of sorting every final operation (E-T12-1);
/// it deletes their reservations and rows and writes one archive row (`request_month` = the
/// request ULID's UTC month, D23) and one tombstone each. Returns how many moved.
pub(super) async fn archive_batch(
    pool: &PgPool,
    lease: &LeaderLease,
    older_than: Duration,
    limit: u32,
    n: &mut Statements,
) -> Result<u64, BillingError> {
    let older_than_us = duration_to_micros(older_than).map_err(persistence)?;
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    n.sent();
    fence(&mut tx, lease).await.map_err(|e| match e {
        fenced @ JobError::Fenced { .. } => BillingError::Fenced(fenced),
        other => persistence(other),
    })?;
    n.sent_lock();
    let archived = sqlx::query_scalar!(
        r#"WITH kept AS (
             SELECT min(to_date(right(c.relname, 6), 'YYYYMM'))::timestamp AT TIME ZONE 'UTC'
                      AS from_at
               FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
              WHERE inh.inhparent = 'spend_events'::regclass
                AND c.relname ~ '^spend_events_p[0-9]{6}$'),
           picked AS (
             SELECT o.id
               FROM billing_operations o
              WHERE o.state IN ('settled', 'cancelled')
                AND o.terminal_at < LEAST(now() - $1::bigint * interval '1 microsecond',
                                          (SELECT from_at FROM kept))
                AND o.event_at < (SELECT from_at FROM kept)
                AND NOT EXISTS (SELECT 1 FROM spend_events s
                                 WHERE s.event_at = o.event_at AND s.event_id = o.event_id)
              ORDER BY o.terminal_at
              LIMIT $2
                FOR UPDATE OF o SKIP LOCKED),
           released AS (
             DELETE FROM budget_reservations r USING picked p
              WHERE r.operation_id = p.id),
           moved AS (
             DELETE FROM billing_operations o USING picked p
              WHERE o.id = p.id
             RETURNING o.id, o.request_id, o.attempt_index, o.part_index, o.slot, o.state,
                       o.terminal_at, o.settled_amount,
                       date_trunc('month',
                         (timestamptz 'epoch'
                            + ('x' || left(replace(o.request_id::text, '-', ''), 12))::bit(48)::bigint
                              * interval '1 millisecond')
                         AT TIME ZONE 'UTC')::date AS request_month),
           archived AS (
             INSERT INTO billing_operations_archive
               (request_month, operation_id, request_id, attempt_index, part_index, slot,
                final_state, terminal_at)
             SELECT request_month, id, request_id, attempt_index, part_index, slot, state,
                    terminal_at
               FROM moved
             RETURNING operation_id),
           tombstoned AS (
             INSERT INTO billing_operation_tombstones
               (operation_id, request_month, final_state, settled_amount)
             SELECT id, request_month, state, settled_amount FROM moved)
           SELECT count(*) AS "archived!" FROM archived"#,
        older_than_us,
        i64::from(limit)
    )
    .fetch_one(&mut *tx)
    .await
    .map_err(persistence)?;
    n.lock_acquired();
    tx.commit().await.map_err(persistence)?;
    u64::try_from(archived)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("archived operations")))
}
