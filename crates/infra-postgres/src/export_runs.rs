//! The storage of scheduled exports (design §8.19.1 FinOps): the run ledger `export_runs` and the
//! organization rollup rows a window is made of. A run is claimed and ended under the job's
//! fence, so a deposed leader writes nothing, and `(integration_id, window_start)` is the
//! idempotency key: a window is done once, or taken again only to refresh the open day.

use std::collections::BTreeSet;
use std::fmt::Display;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::{EventId, IntegrationId, OrgId};
use litellm_domain::integrations::export::{DayWindow, LastDone};
use litellm_ports::integration::{
    EXPORT_CLAIM_STALE, ExportOutcome, ExportRow, ExportRowSource, ExportRunStore, ExportStoreError,
};
use litellm_ports::jobs::LeaderLease;
use rust_decimal::Decimal;
use serde_json::json;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use crate::ids::{to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;

fn db(error: impl Display) -> ExportStoreError {
    ExportStoreError::Db(error.to_string())
}

/// [`ExportRunStore`] and [`ExportRowSource`] over the jobs pool.
#[derive(Debug, Clone)]
pub struct PgExports {
    pool: PgPool,
}

impl PgExports {
    pub fn new(pools: &PgPools) -> PgExports {
        PgExports {
            pool: pools.jobs().clone(),
        }
    }

    async fn last_done_row(&self, id: IntegrationId) -> Result<Option<LastDone>, ExportStoreError> {
        let row = sqlx::query!(
            r#"SELECT (extract(epoch FROM window_start) * 1000000)::bigint AS "start_micros!",
                      (extract(epoch FROM window_end) * 1000000)::bigint AS "end_micros!",
                      (extract(epoch FROM finished_at) * 1000000)::bigint AS "finished_micros!"
                 FROM export_runs
                WHERE integration_id = $1 AND status = 'done' AND finished_at IS NOT NULL
                ORDER BY window_start DESC LIMIT 1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|row| {
            Ok(LastDone {
                window: DayWindow {
                    start: ts_from_micros(row.start_micros).map_err(db)?,
                    end: ts_from_micros(row.end_micros).map_err(db)?,
                },
                finished_at: ts_from_micros(row.finished_micros).map_err(db)?,
            })
        })
        .transpose()
    }

    async fn claim_window(
        &self,
        lease: &LeaderLease,
        id: IntegrationId,
        window: DayWindow,
        refresh: bool,
        now: Timestamp,
    ) -> Result<bool, ExportStoreError> {
        let stale_before = now
            .checked_sub(jiff::SignedDuration::from_secs(
                i64::try_from(EXPORT_CLAIM_STALE.as_secs()).map_err(db)?,
            ))
            .map_err(db)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(ExportStoreError::Fenced)?;
        let claimed = sqlx::query_scalar!(
            r#"INSERT INTO export_runs (integration_id, window_start, window_end, status, started_at)
               VALUES ($1, timestamptz 'epoch' + $2::bigint * interval '1 microsecond',
                       timestamptz 'epoch' + $3::bigint * interval '1 microsecond', 'running',
                       timestamptz 'epoch' + $4::bigint * interval '1 microsecond')
               ON CONFLICT (integration_id, window_start) DO UPDATE
                  SET status = 'running', window_end = EXCLUDED.window_end,
                      started_at = EXCLUDED.started_at, finished_at = NULL
                WHERE export_runs.status = 'failed'
                   OR (export_runs.status = 'running'
                       AND export_runs.started_at < timestamptz 'epoch' + $5::bigint * interval '1 microsecond')
                   OR (export_runs.status = 'done' AND $6::boolean)
               RETURNING 1 AS "claimed!""#,
            to_uuid(id.ulid()),
            ts_to_micros(window.start),
            ts_to_micros(window.end),
            ts_to_micros(now),
            ts_to_micros(stale_before),
            refresh,
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(claimed.is_some())
    }

    async fn finish_window(
        &self,
        lease: &LeaderLease,
        id: IntegrationId,
        window: DayWindow,
        outcome: ExportOutcome,
        now: Timestamp,
    ) -> Result<(), ExportStoreError> {
        let (status, rows) = match outcome {
            ExportOutcome::Done { rows } => ("done", i64::try_from(rows).map_err(db)?),
            ExportOutcome::Failed => ("failed", 0),
        };
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(ExportStoreError::Fenced)?;
        sqlx::query!(
            r#"UPDATE export_runs
                  SET status = $3, row_count = $4,
                      finished_at = timestamptz 'epoch' + $5::bigint * interval '1 microsecond'
                WHERE integration_id = $1 AND status = 'running'
                  AND window_start = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'"#,
            to_uuid(id.ulid()),
            ts_to_micros(window.start),
            status,
            rows,
            ts_to_micros(now),
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn rollup_rows(
        &self,
        window: DayWindow,
        orgs: Option<&BTreeSet<OrgId>>,
    ) -> Result<Vec<ExportRow>, ExportStoreError> {
        let scope_ids: Option<Vec<String>> =
            orgs.map(|orgs| orgs.iter().map(|org| org.ulid().to_string()).collect());
        let rows = sqlx::query!(
            r#"SELECT scope_id, period_start::text AS "day!", resource_kind, resource_id, provider,
                      cost, metered_only_cost, input_tokens, output_tokens, cache_read_tokens,
                      cache_write_tokens, requests
                 FROM spend_rollups
                WHERE scope_type = 'org' AND period_type = 'day'
                  AND period_start = ((timestamptz 'epoch' + $1::bigint * interval '1 microsecond')
                                      AT TIME ZONE 'UTC')::date
                  AND ($2::text[] IS NULL OR scope_id = ANY($2))
                ORDER BY scope_id, resource_kind, resource_id, provider"#,
            ts_to_micros(window.start),
            scope_ids.as_deref(),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|row| {
                let cost: Decimal = row.cost;
                let metered: Decimal = row.metered_only_cost;
                ExportRow {
                    event_id: row_id(
                        &row.scope_id,
                        &row.day,
                        &row.resource_kind,
                        row.resource_id,
                        &row.provider,
                    ),
                    at: window.start,
                    values: json!({
                        "org_id": row.scope_id,
                        "day": row.day,
                        "resource_kind": row.resource_kind,
                        "resource_id": row.resource_id.to_string(),
                        "provider": row.provider,
                        "cost": cost.to_string(),
                        "metered_only_cost": metered.to_string(),
                        "input_tokens": row.input_tokens,
                        "output_tokens": row.output_tokens,
                        "cache_read_tokens": row.cache_read_tokens,
                        "cache_write_tokens": row.cache_write_tokens,
                        "requests": row.requests,
                    }),
                }
            })
            .collect())
    }
}

/// The id of a rollup row: a digest of its key, so the same row has the same id in every run.
fn row_id(org: &str, day: &str, kind: &str, resource: Uuid, provider: &str) -> EventId {
    let mut digest = Sha256::new();
    for part in [org, day, kind, &resource.to_string(), provider] {
        digest.update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_be_bytes());
        digest.update(part.as_bytes());
    }
    let hash = digest.finalize();
    let mut bytes = [0u8; 16];
    for (slot, byte) in bytes.iter_mut().zip(hash.iter()) {
        *slot = *byte;
    }
    EventId::new(Ulid::from(u128::from_be_bytes(bytes)))
}

impl ExportRunStore for PgExports {
    fn last_done<'a>(
        &'a self,
        id: IntegrationId,
    ) -> BoxFuture<'a, Result<Option<LastDone>, ExportStoreError>> {
        Box::pin(self.last_done_row(id))
    }

    fn claim<'a>(
        &'a self,
        lease: &'a LeaderLease,
        id: IntegrationId,
        window: DayWindow,
        refresh: bool,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<bool, ExportStoreError>> {
        Box::pin(self.claim_window(lease, id, window, refresh, now))
    }

    fn finish<'a>(
        &'a self,
        lease: &'a LeaderLease,
        id: IntegrationId,
        window: DayWindow,
        outcome: ExportOutcome,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<(), ExportStoreError>> {
        Box::pin(self.finish_window(lease, id, window, outcome, now))
    }
}

impl ExportRowSource for PgExports {
    fn org_rows<'a>(
        &'a self,
        window: DayWindow,
        orgs: Option<&'a BTreeSet<OrgId>>,
    ) -> BoxFuture<'a, Result<Vec<ExportRow>, ExportStoreError>> {
        Box::pin(self.rollup_rows(window, orgs))
    }
}
