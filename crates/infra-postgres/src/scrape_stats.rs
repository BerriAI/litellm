//! The reads behind the ledger and background job gauges (design §8.9). They run on the analytics
//! pool, whose `statement_timeout` bounds a scrape, and every age is computed by the database
//! clock in the statement itself, so instance clock skew cannot move a gauge.

use futures_util::future::BoxFuture;
use litellm_ports::telemetry::{
    CursorLag, JobRunStat, JobRunStats, LedgerSnapshot, LedgerStats, OperationGauge, StatsError,
};
use sqlx::PgPool;

use crate::pools::PgPools;

#[derive(Clone)]
pub struct PgLedgerStats {
    pool: PgPool,
}

impl std::fmt::Debug for PgLedgerStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgLedgerStats").finish_non_exhaustive()
    }
}

impl PgLedgerStats {
    pub fn new(pools: &PgPools) -> PgLedgerStats {
        PgLedgerStats {
            pool: pools.analytics().clone(),
        }
    }

    async fn operations(&self) -> Result<Vec<OperationGauge>, StatsError> {
        let rows = sqlx::query!(
            r#"SELECT state AS "state!", count(*) AS "count!",
                      (max(extract(epoch FROM (now() - event_at))))::float8 AS "oldest_age_seconds"
                 FROM billing_operations
                WHERE state NOT IN ('settled', 'cancelled')
                GROUP BY state"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(stats_error)?;
        rows.into_iter()
            .map(|row| {
                Ok(OperationGauge {
                    state: row.state,
                    count: unsigned(row.count)?,
                    oldest_age_seconds: row.oldest_age_seconds,
                })
            })
            .collect()
    }

    async fn recovery_lag(&self) -> Result<f64, StatsError> {
        sqlx::query_scalar!(
            r#"SELECT COALESCE(extract(epoch FROM (now() - min(lease_until))), 0)::float8
                      AS "lag!"
                 FROM billing_operations
                WHERE state IN ('reserved', 'dispatched') AND lease_until < now()"#
        )
        .fetch_one(&self.pool)
        .await
        .map_err(stats_error)
    }

    async fn event_log_backlog(&self) -> Result<u64, StatsError> {
        let backlog = sqlx::query_scalar!(
            r#"SELECT GREATEST(w.high - COALESCE(
                        (SELECT min(c.cursor_seq)
                           FROM integration_cursors c
                           JOIN integrations i ON i.id = c.integration_id
                          WHERE c.state = 'active' AND i.status = 'active'), w.high), 0)::bigint
                      AS "backlog!"
                 FROM event_log_watermark w"#
        )
        .fetch_one(&self.pool)
        .await
        .map_err(stats_error)?;
        unsigned(backlog)
    }

    async fn cursor_lag(&self) -> Result<Vec<CursorLag>, StatsError> {
        let rows = sqlx::query!(
            r#"SELECT i.kind AS "kind!",
                      (max(extract(epoch FROM (now() - e.sequenced_at))))::float8 AS "seconds!"
                 FROM integration_cursors c
                 JOIN integrations i ON i.id = c.integration_id
                CROSS JOIN LATERAL (SELECT l.sequenced_at
                                      FROM event_log l
                                     WHERE l.seq > c.cursor_seq
                                     ORDER BY l.seq
                                     LIMIT 1) e
                WHERE c.state = 'active' AND i.status = 'active'
                GROUP BY i.kind"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(stats_error)?;
        Ok(rows
            .into_iter()
            .map(|row| CursorLag {
                kind: row.kind,
                seconds: row.seconds,
            })
            .collect())
    }

    async fn read(&self) -> Result<LedgerSnapshot, StatsError> {
        Ok(LedgerSnapshot {
            operations: self.operations().await?,
            recovery_lag_seconds: self.recovery_lag().await?,
            event_log_backlog: self.event_log_backlog().await?,
            cursor_lag: self.cursor_lag().await?,
        })
    }
}

impl LedgerStats for PgLedgerStats {
    fn snapshot(&self) -> BoxFuture<'_, Result<LedgerSnapshot, StatsError>> {
        Box::pin(self.read())
    }
}

#[derive(Clone)]
pub struct PgJobRunStats {
    pool: PgPool,
}

impl std::fmt::Debug for PgJobRunStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgJobRunStats").finish_non_exhaustive()
    }
}

impl PgJobRunStats {
    pub fn new(pools: &PgPools) -> PgJobRunStats {
        PgJobRunStats {
            pool: pools.analytics().clone(),
        }
    }

    async fn read(&self) -> Result<Vec<JobRunStat>, StatsError> {
        let rows = sqlx::query!(
            r#"SELECT job_name,
                      extract(epoch FROM last_success_at)::float8 AS last_success,
                      total_failures
                 FROM job_runs"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(stats_error)?;
        rows.into_iter()
            .map(|row| {
                Ok(JobRunStat {
                    job: row.job_name,
                    last_success_epoch_seconds: row.last_success,
                    total_failures: unsigned(row.total_failures)?,
                })
            })
            .collect()
    }
}

impl JobRunStats for PgJobRunStats {
    fn runs(&self) -> BoxFuture<'_, Result<Vec<JobRunStat>, StatsError>> {
        Box::pin(self.read())
    }
}

fn stats_error(error: impl std::fmt::Display) -> StatsError {
    StatsError(error.to_string())
}

fn unsigned(value: i64) -> Result<u64, StatsError> {
    u64::try_from(value).map_err(stats_error)
}
