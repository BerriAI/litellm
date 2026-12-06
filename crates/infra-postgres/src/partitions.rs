//! Range-partition maintenance of the ledger tables (P1 D22, P2 D23). Partition names and
//! bounds are computed, so the partition DDL exists only in the plpgsql functions
//! `litellm_ensure_partitions` and `litellm_drop_partitions_before` of `scripts/schema.sql`;
//! this module calls them with one static statement. Ranges are UTC months or days per table.

use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_ports::clock::IdGen;
use litellm_ports::jobs::{JobError, LeaderLease};
pub use litellm_ports::partitions::PartitionedTable;
use litellm_ports::partitions::{PartitionMaintenanceRepo, PartitionSize};
use sqlx::{PgConnection, PgPool};
use tracing::Instrument;
use tracing::field::Empty;

use crate::billing::{Statements, txn_span};
use crate::error::DbError;
use crate::ids::{to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;

/// Creates the partitions of the current UTC month (day for day-partitioned tables) and the
/// `ahead` months (days) after it that do not exist yet, returning how many were created.
pub async fn ensure(
    conn: &mut PgConnection,
    t: PartitionedTable,
    ahead: i32,
) -> Result<i32, DbError> {
    let created = sqlx::query_scalar!(
        r#"SELECT litellm_ensure_partitions($1::text::regclass, $2, $3) AS "created!""#,
        t.name(),
        t.granularity().as_str(),
        ahead
    )
    .fetch_one(conn)
    .await?;
    Ok(created)
}

/// Detaches and drops every partition whose upper bound is at or before `cutoff`, returning how
/// many were dropped. The DEFAULT partition is never touched. The partition names come from the
/// catalog, never from the caller: the drop function acts on `<name>_pYYYYMM` and
/// `<name>_pYYYYMMDD` children, and this call refuses before any DDL when one of them does not
/// match the granularity of `t`.
pub async fn drop_before(
    conn: &mut PgConnection,
    t: PartitionedTable,
    cutoff: Timestamp,
) -> Result<i32, DbError> {
    let stray = sqlx::query_scalar!(
        r#"SELECT count(*) AS "stray!"
             FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
            WHERE inh.inhparent = $1::text::regclass
              AND left(c.relname, length($1::text) + 2) = $1::text || '_p'
              AND substr(c.relname, length($1::text) + 3) ~ '^([0-9]{6}|[0-9]{8})$'
              AND c.relname !~ $2::text"#,
        t.name(),
        t.partition_name_pattern()
    )
    .fetch_one(&mut *conn)
    .await?;
    if stray > 0 {
        return Err(DbError::PartitionName {
            table: t.name(),
            count: stray,
        });
    }
    let dropped = sqlx::query_scalar!(
        r#"SELECT litellm_drop_partitions_before($1::text::regclass,
             timestamptz 'epoch' + $2::bigint * interval '1 microsecond') AS "dropped!""#,
        t.name(),
        ts_to_micros(cutoff)
    )
    .fetch_one(conn)
    .await?;
    Ok(dropped)
}

/// Number of rows in the DEFAULT partition of `t`; any row there means a period had no
/// partition when it was written.
pub async fn default_rows(conn: &mut PgConnection, t: PartitionedTable) -> Result<i64, DbError> {
    let rows = match t {
        PartitionedTable::SpendEvents => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "rows!" FROM spend_events_default"#)
                .fetch_one(conn)
                .await?
        }
        PartitionedTable::BillingArchive => {
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "rows!" FROM billing_operations_archive_default"#
            )
            .fetch_one(conn)
            .await?
        }
        PartitionedTable::EventLog => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "rows!" FROM event_log_default"#)
                .fetch_one(conn)
                .await?
        }
        PartitionedTable::EventPayloads => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "rows!" FROM event_payloads_default"#)
                .fetch_one(conn)
                .await?
        }
        PartitionedTable::GuardrailResults => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "rows!" FROM guardrail_results_default"#)
                .fetch_one(conn)
                .await?
        }
        PartitionedTable::RequestLogs => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "rows!" FROM request_logs_default"#)
                .fetch_one(conn)
                .await?
        }
        PartitionedTable::RequestLogBodies => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "rows!" FROM request_log_bodies_default"#)
                .fetch_one(conn)
                .await?
        }
        PartitionedTable::RequestRollups => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "rows!" FROM request_rollups_default"#)
                .fetch_one(conn)
                .await?
        }
        PartitionedTable::ToolCallRollups => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "rows!" FROM tool_call_rollups_default"#)
                .fetch_one(conn)
                .await?
        }
        PartitionedTable::DeploymentHealthChecks => {
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "rows!" FROM deployment_health_checks_default"#
            )
            .fetch_one(conn)
            .await?
        }
    };
    Ok(rows)
}

/// Default `lock_timeout` of the maintenance transactions (`billing.partition_lock_timeout`,
/// E-T12-1): `CREATE … PARTITION OF` and `DETACH PARTITION` lock the parent table, so they must
/// not queue behind (and then block) settlement writes for long; a timeout fails the run and the
/// next run retries (D23).
pub const DEFAULT_LOCK_TIMEOUT: Duration = Duration::from_millis(500);

/// [`PartitionMaintenanceRepo`] over the jobs pool. Each write is one transaction that starts
/// with the lease's fence; its span (`partitions.ensure_txn`, `partitions.drop_txn`,
/// `partitions.alert_txn`) records `db.statements` (`BEGIN` counted), `db.statements_after_lock`
/// and `db.lock_held_us`, where the locking statement is the partition DDL call (it holds the
/// parent table's lock until the transaction ends). Alert ids come from `ids` (D5).
#[derive(Clone)]
pub struct PgPartitionMaintenance {
    pool: PgPool,
    /// `lock_timeout` setting of the DDL transactions (whole milliseconds, at least 1).
    lock_timeout: String,
    ids: Arc<dyn IdGen>,
}

impl std::fmt::Debug for PgPartitionMaintenance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgPartitionMaintenance")
            .field("lock_timeout", &self.lock_timeout)
            .finish_non_exhaustive()
    }
}

impl PgPartitionMaintenance {
    pub fn new(
        pools: &PgPools,
        lock_timeout: Duration,
        ids: Arc<dyn IdGen>,
    ) -> PgPartitionMaintenance {
        PgPartitionMaintenance {
            pool: pools.jobs().clone(),
            lock_timeout: format!("{}ms", lock_timeout.as_millis().max(1)),
            ids,
        }
    }

    /// Creates the partitions of the current UTC month (day) and the `ahead` months (days) after it
    /// for `t`, without a lease: the start-up `ensure` that runs before an instance takes traffic
    /// (E-T12-1). It only creates, and `litellm_ensure_partitions` serializes it with a leader's
    /// run on the table's advisory lock, so it needs no fence. `BEGIN` + `lock_timeout` + the
    /// partition function. Returns how many were created. Its span
    /// (`partitions.ensure_unfenced_txn`) records the same statement counts and lock hold time as
    /// the leader's transactions.
    pub async fn ensure_unfenced(&self, t: PartitionedTable, ahead: i32) -> Result<i32, DbError> {
        let span = txn_span!("partitions.ensure_unfenced_txn");
        let mut n = Statements::default();
        let result = self
            .unfenced_ddl(t, ahead, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    /// `BEGIN` + `lock_timeout` + the partition function.
    async fn unfenced_ddl(
        &self,
        t: PartitionedTable,
        ahead: i32,
        n: &mut Statements,
    ) -> Result<i32, DbError> {
        n.sent();
        let mut tx = self.pool.begin().await?;
        n.sent();
        set_lock_timeout(&mut tx, &self.lock_timeout).await?;
        n.sent_lock();
        let created = ensure(&mut tx, t, ahead).await?;
        n.lock_acquired();
        tx.commit().await?;
        Ok(created)
    }
}

/// Sets `lock_timeout` for the rest of the transaction.
pub(crate) async fn set_lock_timeout(
    conn: &mut PgConnection,
    lock_timeout: &str,
) -> Result<(), DbError> {
    sqlx::query_scalar!("SELECT set_config('lock_timeout', $1, true)", lock_timeout)
        .fetch_one(conn)
        .await?;
    Ok(())
}

fn job_db(e: impl std::fmt::Display) -> JobError {
    JobError::Db(e.to_string())
}

/// What one maintenance write transaction runs after its fence.
#[derive(Debug, Clone, Copy)]
enum Ddl {
    Ensure(i32),
    DropBefore(Timestamp),
}

impl PgPartitionMaintenance {
    /// `BEGIN` + the fence + `lock_timeout` + the partition function.
    async fn ddl(
        &self,
        lease: &LeaderLease,
        t: PartitionedTable,
        ddl: Ddl,
        n: &mut Statements,
    ) -> Result<i32, JobError> {
        n.sent();
        let mut tx = self.pool.begin().await.map_err(job_db)?;
        n.sent();
        fence(&mut tx, lease).await?;
        n.sent();
        set_lock_timeout(&mut tx, &self.lock_timeout)
            .await
            .map_err(job_db)?;
        n.sent_lock();
        let changed = match ddl {
            Ddl::Ensure(ahead) => ensure(&mut tx, t, ahead).await,
            Ddl::DropBefore(cutoff) => drop_before(&mut tx, t, cutoff).await,
        }
        .map_err(job_db)?;
        n.lock_acquired();
        tx.commit().await.map_err(job_db)?;
        Ok(changed)
    }

    /// `BEGIN` + the fence + the `ops` outbox row (deduplicated per table and UTC day).
    async fn alert(
        &self,
        lease: &LeaderLease,
        t: PartitionedTable,
        rows: i64,
        n: &mut Statements,
    ) -> Result<(), JobError> {
        n.sent();
        let mut tx = self.pool.begin().await.map_err(job_db)?;
        n.sent();
        fence(&mut tx, lease).await?;
        n.sent();
        sqlx::query!(
            r#"INSERT INTO event_outbox (event_id, kind, metadata, dedup_key)
               VALUES ($1, 'ops',
                       jsonb_build_object('alert', 'partition_default_has_rows',
                                          'table', $2::text, 'rows', $3::bigint),
                       'partition_default_has_rows:' || $2::text || ':'
                         || to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD'))
               ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING"#,
            to_uuid(self.ids.ulid()),
            t.name(),
            rows
        )
        .execute(&mut *tx)
        .await
        .map_err(job_db)?;
        tx.commit().await.map_err(job_db)
    }
}

impl PartitionMaintenanceRepo for PgPartitionMaintenance {
    async fn ensure(
        &self,
        lease: &LeaderLease,
        t: PartitionedTable,
        ahead: i32,
    ) -> Result<i32, JobError> {
        let span = txn_span!("partitions.ensure_txn");
        let mut n = Statements::default();
        let result = self
            .ddl(lease, t, Ddl::Ensure(ahead), &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn drop_before(
        &self,
        lease: &LeaderLease,
        t: PartitionedTable,
        cutoff: Timestamp,
    ) -> Result<i32, JobError> {
        let span = txn_span!("partitions.drop_txn");
        let mut n = Statements::default();
        let result = self
            .ddl(lease, t, Ddl::DropBefore(cutoff), &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn default_rows(&self, t: PartitionedTable) -> Result<i64, JobError> {
        let mut conn = self.pool.acquire().await.map_err(job_db)?;
        default_rows(&mut conn, t).await.map_err(job_db)
    }

    async fn report_default_rows(
        &self,
        lease: &LeaderLease,
        t: PartitionedTable,
        rows: i64,
    ) -> Result<(), JobError> {
        let span = txn_span!("partitions.alert_txn");
        let mut n = Statements::default();
        let result = self
            .alert(lease, t, rows, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn sizes(&self, t: PartitionedTable) -> Result<Vec<PartitionSize>, JobError> {
        let rows = sqlx::query!(
            r#"SELECT (extract(epoch FROM m::timestamp AT TIME ZONE 'UTC') * 1000000)::bigint
                        AS "from_us!",
                      (extract(epoch FROM (m + interval '1 month') AT TIME ZONE 'UTC')
                        * 1000000)::bigint AS "to_us!",
                      bytes AS "bytes!"
                 FROM (SELECT to_date(right(c.relname, 6), 'YYYYMM') AS m,
                              pg_total_relation_size(c.oid) AS bytes
                         FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
                        WHERE inh.inhparent = $1::text::regclass
                          AND c.relname ~ ('^' || $1::text || '_p[0-9]{6}$')) p
                ORDER BY m"#,
            t.name()
        )
        .fetch_all(&self.pool)
        .await
        .map_err(job_db)?;
        rows.into_iter()
            .map(|row| {
                Ok(PartitionSize {
                    from: ts_from_micros(row.from_us).map_err(job_db)?,
                    to: ts_from_micros(row.to_us).map_err(job_db)?,
                    bytes: u64::try_from(row.bytes)
                        .map_err(|_| job_db(DbError::IntegerOutOfRange("partition size")))?,
                })
            })
            .collect()
    }

    async fn open_operation_floor(&self) -> Result<Option<Timestamp>, JobError> {
        let floor = sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM min(event_at)) * 1000000)::bigint AS "floor_us"
                 FROM billing_operations
                WHERE state NOT IN ('settled', 'cancelled')"#
        )
        .fetch_one(&self.pool)
        .await
        .map_err(job_db)?;
        floor
            .map(|us| ts_from_micros(us).map_err(job_db))
            .transpose()
    }
}
