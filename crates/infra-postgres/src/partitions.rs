//! Range-partition maintenance of the ledger tables (P1 D22, P2 D23). Partition names and
//! bounds are computed, so the partition DDL exists only in the plpgsql functions
//! `litellm_ensure_partitions` and `litellm_drop_partitions_before` of `scripts/schema.sql`;
//! this module calls them with one static statement per table. Ranges are UTC months.

use jiff::Timestamp;
use sqlx::PgConnection;

use crate::error::DbError;
use crate::ids::ts_to_micros;

/// A table partitioned by UTC month, with a DEFAULT partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PartitionedTable {
    /// `spend_events`, partitioned on `event_at` (`timestamptz`).
    SpendEvents,
    /// `billing_operations_archive`, partitioned on `request_month` (`date`).
    BillingArchive,
}

impl PartitionedTable {
    /// The parent table name; partitions are named `<name>_pYYYYMM`.
    pub fn name(&self) -> &'static str {
        match self {
            PartitionedTable::SpendEvents => "spend_events",
            PartitionedTable::BillingArchive => "billing_operations_archive",
        }
    }
}

/// Creates the partitions of the current UTC month and the `ahead_months` months after it
/// that do not exist yet, returning how many were created.
pub async fn ensure(
    conn: &mut PgConnection,
    t: PartitionedTable,
    ahead_months: i32,
) -> Result<i32, DbError> {
    let created = match t {
        PartitionedTable::SpendEvents => {
            sqlx::query_scalar!(
                r#"SELECT litellm_ensure_partitions('spend_events'::regclass, 'month', $1) AS "created!""#,
                ahead_months
            )
            .fetch_one(conn)
            .await?
        }
        PartitionedTable::BillingArchive => {
            sqlx::query_scalar!(
                r#"SELECT litellm_ensure_partitions('billing_operations_archive'::regclass, 'month', $1) AS "created!""#,
                ahead_months
            )
            .fetch_one(conn)
            .await?
        }
    };
    Ok(created)
}

/// Detaches and drops every monthly partition whose upper bound is at or before `cutoff`,
/// returning how many were dropped. The DEFAULT partition is never touched.
pub async fn drop_before(
    conn: &mut PgConnection,
    t: PartitionedTable,
    cutoff: Timestamp,
) -> Result<i32, DbError> {
    let cutoff_us = ts_to_micros(cutoff);
    let dropped = match t {
        PartitionedTable::SpendEvents => {
            sqlx::query_scalar!(
                r#"SELECT litellm_drop_partitions_before('spend_events'::regclass,
                     timestamptz 'epoch' + $1::bigint * interval '1 microsecond') AS "dropped!""#,
                cutoff_us
            )
            .fetch_one(conn)
            .await?
        }
        PartitionedTable::BillingArchive => {
            sqlx::query_scalar!(
                r#"SELECT litellm_drop_partitions_before('billing_operations_archive'::regclass,
                     timestamptz 'epoch' + $1::bigint * interval '1 microsecond') AS "dropped!""#,
                cutoff_us
            )
            .fetch_one(conn)
            .await?
        }
    };
    Ok(dropped)
}

/// Number of rows in the DEFAULT partition of `t`; any row there means a month had no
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
    };
    Ok(rows)
}
