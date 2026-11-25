//! The storage of scheduled exports (design §8.19.1 FinOps): the run ledger `export_runs` and the
//! organization rollup rows a window is made of. A run is claimed and ended under the job's
//! fence, so a deposed leader writes nothing, and `(integration_id, window_start)` is the
//! idempotency key: a window is done once, or taken again only to refresh the open day.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::{EventId, IntegrationId, OrgId};
use litellm_domain::integrations::export::{DayWindow, LastDone};
use litellm_ports::integration::{
    EXPORT_CLAIM_STALE, ExportOutcome, ExportRequestStore, ExportRequested, ExportRow,
    ExportRowSource, ExportRunStore, ExportStoreError,
};
use litellm_ports::jobs::LeaderLease;
use rust_decimal::Decimal;
use serde_json::json;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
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

    async fn queue_request(
        &self,
        id: IntegrationId,
        now: Timestamp,
    ) -> Result<ExportRequested, ExportStoreError> {
        let stale_secs = i64::try_from(EXPORT_CLAIM_STALE.as_secs()).map_err(db)?;
        let running = sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM export_runs
                              WHERE integration_id = $1 AND status = 'running'
                                AND started_at >= timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                                                  - $3::bigint * interval '1 second') AS "running!""#,
            to_uuid(id.ulid()),
            ts_to_micros(now),
            stale_secs,
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)?;
        if running {
            return Ok(ExportRequested::Running);
        }
        sqlx::query!(
            r#"INSERT INTO export_requests (integration_id) VALUES ($1)
               ON CONFLICT (integration_id) DO NOTHING"#,
            to_uuid(id.ulid()),
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(ExportRequested::Queued)
    }

    async fn take_requests(
        &self,
        lease: &LeaderLease,
    ) -> Result<Vec<IntegrationId>, ExportStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(ExportStoreError::Fenced)?;
        let taken = sqlx::query_scalar!(r#"DELETE FROM export_requests RETURNING integration_id"#)
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(taken
            .into_iter()
            .map(|id| IntegrationId::new(from_uuid(id)))
            .collect())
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
        let org_ids: Option<Vec<String>> =
            orgs.map(|orgs| orgs.iter().map(|org| org.ulid().to_string()).collect());
        let org_rows = sqlx::query!(
            r#"SELECT scope_id, period_start::text AS "day!", resource_kind, resource_id, provider,
                      cost, metered_only_cost, input_tokens, output_tokens, cache_read_tokens,
                      cache_write_tokens, requests
                 FROM spend_rollups
                WHERE scope_type = 'org' AND period_type = 'day'
                  AND period_start = ((timestamptz 'epoch' + $1::bigint * interval '1 microsecond')
                                      AT TIME ZONE 'UTC')::date
                  AND ($2::text[] IS NULL OR scope_id = ANY($2))"#,
            ts_to_micros(window.start),
            org_ids.as_deref(),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let team_rows = sqlx::query!(
            r#"SELECT scope_id, period_start::text AS "day!", resource_kind, resource_id, provider,
                      cost, metered_only_cost, input_tokens, output_tokens, cache_read_tokens,
                      cache_write_tokens, requests
                 FROM spend_rollups
                WHERE scope_type = 'org_team' AND period_type = 'day'
                  AND period_start = ((timestamptz 'epoch' + $1::bigint * interval '1 microsecond')
                                      AT TIME ZONE 'UTC')::date
                  AND ($2::text[] IS NULL OR split_part(scope_id, ':', 1) = ANY($2))"#,
            ts_to_micros(window.start),
            org_ids.as_deref(),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut remainder: BTreeMap<RowKey, Measures> = org_rows
            .into_iter()
            .map(|row| {
                (
                    RowKey::new(
                        &row.scope_id,
                        "",
                        &row.day,
                        &row.resource_kind,
                        row.resource_id,
                        &row.provider,
                    ),
                    Measures {
                        cost: row.cost,
                        metered: row.metered_only_cost,
                        input: row.input_tokens,
                        output: row.output_tokens,
                        cache_read: row.cache_read_tokens,
                        cache_write: row.cache_write_tokens,
                        requests: row.requests,
                    },
                )
            })
            .collect();
        let mut exported: BTreeMap<RowKey, Measures> = BTreeMap::new();
        for row in team_rows {
            let Some((org, team)) = row.scope_id.split_once(':') else {
                return Err(db("an org_team rollup row has no team in its scope id"));
            };
            let own = Measures {
                cost: row.cost,
                metered: row.metered_only_cost,
                input: row.input_tokens,
                output: row.output_tokens,
                cache_read: row.cache_read_tokens,
                cache_write: row.cache_write_tokens,
                requests: row.requests,
            };
            let org_key = RowKey::new(
                org,
                "",
                &row.day,
                &row.resource_kind,
                row.resource_id,
                &row.provider,
            );
            if let Some(whole) = remainder.get_mut(&org_key) {
                whole.take(&own);
            }
            exported.insert(
                RowKey::new(
                    org,
                    team,
                    &row.day,
                    &row.resource_kind,
                    row.resource_id,
                    &row.provider,
                ),
                own,
            );
        }
        exported.extend(remainder.into_iter().filter(|(_, left)| !left.is_zero()));
        Ok(exported
            .into_iter()
            .map(|(key, m)| ExportRow {
                event_id: key.id(),
                at: window.start,
                values: json!({
                    "org_id": key.org,
                    "team_id": key.team,
                    "day": key.day,
                    "resource_kind": key.kind,
                    "resource_id": key.resource.to_string(),
                    "provider": key.provider,
                    "cost": m.cost.to_string(),
                    "metered_only_cost": m.metered.to_string(),
                    "input_tokens": m.input,
                    "output_tokens": m.output,
                    "cache_read_tokens": m.cache_read,
                    "cache_write_tokens": m.cache_write,
                    "requests": m.requests,
                }),
            })
            .collect())
    }
}

/// One exported row: an organization, the team the spend belongs to (empty for spend settled
/// before the `org_team` rows existed), the day, the resource and the provider.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RowKey {
    org: String,
    team: String,
    day: String,
    kind: String,
    resource: Uuid,
    provider: String,
}

impl RowKey {
    fn new(org: &str, team: &str, day: &str, kind: &str, resource: Uuid, provider: &str) -> RowKey {
        RowKey {
            org: org.to_owned(),
            team: team.to_owned(),
            day: day.to_owned(),
            kind: kind.to_owned(),
            resource,
            provider: provider.to_owned(),
        }
    }

    /// A digest of the key, so the same row has the same id in every run.
    fn id(&self) -> EventId {
        let mut digest = Sha256::new();
        for part in [
            self.org.as_str(),
            self.team.as_str(),
            self.day.as_str(),
            self.kind.as_str(),
            &self.resource.to_string(),
            self.provider.as_str(),
        ] {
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
}

#[derive(Debug, Clone)]
struct Measures {
    cost: Decimal,
    metered: Decimal,
    input: i64,
    output: i64,
    cache_read: i64,
    cache_write: i64,
    requests: i64,
}

impl Measures {
    fn take(&mut self, other: &Measures) {
        self.cost -= other.cost;
        self.metered -= other.metered;
        self.input -= other.input;
        self.output -= other.output;
        self.cache_read -= other.cache_read;
        self.cache_write -= other.cache_write;
        self.requests -= other.requests;
    }

    fn is_zero(&self) -> bool {
        self.cost.is_zero()
            && self.metered.is_zero()
            && self.input == 0
            && self.output == 0
            && self.cache_read == 0
            && self.cache_write == 0
            && self.requests == 0
    }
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

impl ExportRequestStore for PgExports {
    fn request<'a>(
        &'a self,
        id: IntegrationId,
        now: Timestamp,
    ) -> BoxFuture<'a, Result<ExportRequested, ExportStoreError>> {
        Box::pin(self.queue_request(id, now))
    }

    fn take<'a>(
        &'a self,
        lease: &'a LeaderLease,
    ) -> BoxFuture<'a, Result<Vec<IntegrationId>, ExportStoreError>> {
        Box::pin(self.take_requests(lease))
    }
}
