//! Storage of asynchronous spend exports (design §8.11 exports, §8.16; plan P10 Task 25): the job
//! rows and the chunks of their artifacts. Creation runs on the admin pool, in one transaction
//! with the idempotency slot, the per-organization limit and the audit row; the leader's writes
//! run on the jobs pool and each starts with the lease's fence; the rows are read through the
//! analytics pool, which is the read replica when one is configured.

use litellm_domain::ids::OrgId;
use litellm_domain::money::Money;
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey};
use litellm_ports::jobs::LeaderLease;
use litellm_ports::spend_exports::{
    ARTIFACT_RETENTION_DAYS, ClaimedExport, CreateOutcome, ExportEnd, ExportError, ExportFormat,
    ExportPosition, ExportRow, ExportView, MAX_ACTIVE_PER_ORG, NewExport, SpendExportJobRepo,
    SpendExportRepo,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::{PgConnection, PgPool};
use ulid::Ulid;

use crate::idempotency::{claim, finish};
use crate::ids::{from_uuid, to_uuid};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

fn db(error: impl std::fmt::Display) -> ExportError {
    ExportError::Persistence(error.to_string())
}

/// Spend export storage over the admin, jobs and analytics pools.
#[derive(Debug, Clone)]
pub struct PgSpendExports {
    admin: PgPool,
    jobs: PgPool,
    analytics: PgPool,
}

impl PgSpendExports {
    pub fn new(pools: &PgPools) -> PgSpendExports {
        PgSpendExports {
            admin: pools.admin().clone(),
            jobs: pools.jobs().clone(),
            analytics: pools.analytics().clone(),
        }
    }
}

async fn view_of(conn: &mut PgConnection, id: Ulid) -> Result<Option<ExportView>, ExportError> {
    let row = sqlx::query!(
        r#"SELECT id, org_id, requested_by, format,
                  to_char(range_from AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS "range_from!",
                  to_char(range_to AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS "range_to!",
                  state, row_count, byte_count, error_code,
                  to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS "created_at!",
                  to_char(finished_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS finished_at,
                  to_char(expires_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS expires_at
             FROM spend_exports WHERE id = $1"#,
        to_uuid(id)
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    Ok(row.map(|r| ExportView {
        id: from_uuid(r.id),
        org: r.org_id.map(|org| OrgId::new(from_uuid(org))),
        requested_by: r.requested_by,
        format: r.format,
        from: r.range_from,
        to: r.range_to,
        state: r.state,
        row_count: r.row_count,
        byte_count: r.byte_count,
        error_code: r.error_code,
        created_at: r.created_at,
        finished_at: r.finished_at,
        expires_at: r.expires_at,
    }))
}

impl SpendExportRepo for PgSpendExports {
    async fn create(
        &self,
        new: &NewExport,
        idem: &IdempotencyKey,
        audit: &AuditEntry,
    ) -> Result<CreateOutcome, ExportError> {
        let mut tx = self.admin.begin().await.map_err(db)?;
        match claim(&mut tx, idem).await.map_err(db)? {
            IdemOutcome::Fresh => {}
            IdemOutcome::Mismatch => return Err(ExportError::IdempotencyMismatch),
            IdemOutcome::Replay {
                resource_id: Some(id),
                status,
                ..
            } if status != 0 => {
                let id: Ulid = id.parse().map_err(db)?;
                let view = view_of(&mut tx, id)
                    .await?
                    .ok_or_else(|| db("the export of a completed request is gone"))?;
                return Ok(CreateOutcome::Replayed(view));
            }
            IdemOutcome::Replay { .. } => return Err(ExportError::InProgress),
        }
        let org = to_uuid(new.org.ulid());
        sqlx::query!(
            "SELECT pg_advisory_xact_lock(hashtextextended('spend-export:' || $1::text, 0))",
            org.to_string()
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let active = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_exports
                WHERE org_id = $1 AND state IN ('queued', 'running')"#,
            org
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if active >= MAX_ACTIVE_PER_ORG {
            return Err(ExportError::TooManyActive);
        }
        sqlx::query!(
            "INSERT INTO spend_exports
               (id, org_id, requested_by, format, range_from, range_to, state, expires_at)
             VALUES ($1, $2, $3, $4, ($5::text || 'T00:00:00Z')::timestamptz,
                     ($6::text || 'T00:00:00Z')::timestamptz, 'queued',
                     now() + $7::bigint * interval '1 day')",
            to_uuid(new.id),
            org,
            new.requested_by,
            new.format.as_str(),
            new.from,
            new.to,
            ARTIFACT_RETENTION_DAYS
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "spend_export.create",
                target_kind: "spend_export",
                target_id: new.id.to_string(),
                org: Some(new.org),
                team: None,
            },
            &json!({"format": new.format.as_str(), "from": new.from, "to": new.to}),
        )
        .await
        .map_err(db)?;
        finish(&mut tx, idem, Some(&new.id.to_string()), 201, None)
            .await
            .map_err(db)?;
        let view = view_of(&mut tx, new.id)
            .await?
            .ok_or_else(|| db("the export just created is missing"))?;
        tx.commit().await.map_err(db)?;
        Ok(CreateOutcome::Created(view))
    }

    async fn get(&self, id: Ulid) -> Result<Option<ExportView>, ExportError> {
        let mut conn = self.admin.acquire().await.map_err(db)?;
        view_of(&mut conn, id).await
    }

    async fn chunk(&self, id: Ulid, seq: i32) -> Result<Option<Vec<u8>>, ExportError> {
        sqlx::query_scalar!(
            "SELECT c.content FROM spend_export_chunks c
               JOIN spend_exports e ON e.id = c.export_id
              WHERE c.export_id = $1 AND c.seq = $2 AND e.state = 'succeeded'
                AND (e.expires_at IS NULL OR e.expires_at > now())",
            to_uuid(id),
            seq
        )
        .fetch_optional(&self.admin)
        .await
        .map_err(db)
    }
}

async fn fenced_tx(
    pool: &PgPool,
    lease: &LeaderLease,
) -> Result<sqlx::Transaction<'static, sqlx::Postgres>, ExportError> {
    let mut tx = pool.begin().await.map_err(db)?;
    fence(&mut tx, lease).await.map_err(ExportError::Fenced)?;
    Ok(tx)
}

impl SpendExportJobRepo for PgSpendExports {
    async fn requeue_running(&self, lease: &LeaderLease) -> Result<u64, ExportError> {
        let mut tx = fenced_tx(&self.jobs, lease).await?;
        sqlx::query!(
            "DELETE FROM spend_export_chunks
              WHERE export_id IN (SELECT id FROM spend_exports WHERE state = 'running')"
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let requeued = sqlx::query!(
            "UPDATE spend_exports SET state = 'queued', row_count = 0, byte_count = 0,
                    version = version + 1
              WHERE state = 'running'"
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        tx.commit().await.map_err(db)?;
        Ok(requeued)
    }

    async fn claim_next(&self, lease: &LeaderLease) -> Result<Option<ClaimedExport>, ExportError> {
        let mut tx = fenced_tx(&self.jobs, lease).await?;
        let row = sqlx::query!(
            r#"UPDATE spend_exports SET state = 'running', version = version + 1
                WHERE id = (SELECT id FROM spend_exports WHERE state = 'queued'
                             ORDER BY created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED)
            RETURNING id, org_id, format,
                      to_char(range_from AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS "range_from!",
                      to_char(range_to AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS "range_to!""#
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(row) = row else {
            tx.commit().await.map_err(db)?;
            return Ok(None);
        };
        let org = row
            .org_id
            .ok_or_else(|| db("a queued export has no organization"))?;
        let format = ExportFormat::parse(&row.format)
            .ok_or_else(|| db("a queued export has an unknown format"))?;
        tx.commit().await.map_err(db)?;
        Ok(Some(ClaimedExport {
            id: from_uuid(row.id),
            org: OrgId::new(from_uuid(org)),
            format,
            from: row.range_from,
            to: row.range_to,
        }))
    }

    async fn read_rows(
        &self,
        export: &ClaimedExport,
        after: Option<&ExportPosition>,
        limit: u32,
    ) -> Result<Vec<ExportRow>, ExportError> {
        let rows = sqlx::query!(
            r#"SELECT scope_id, period_start::text AS "day!", resource_kind,
                      resource_id::text AS "resource_id!", provider, cost, metered_only_cost,
                      input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, requests
                 FROM spend_rollups
                WHERE scope_type = 'org_team' AND period_type = 'day'
                  AND split_part(scope_id, ':', 1) = $1
                  AND period_start >= $2::text::date AND period_start < $3::text::date
                  AND ($4::text IS NULL
                       OR (scope_id, period_start, resource_kind, resource_id, provider)
                          > ($4, $5::text::date, $6::text, $7::text::uuid, $8::text))
                ORDER BY scope_id, period_start, resource_kind, resource_id, provider
                LIMIT $9"#,
            export.org.to_string(),
            export.from,
            export.to,
            after.map(|p| p.scope_id.as_str()),
            after.map(|p| p.day.as_str()),
            after.map(|p| p.resource_kind.as_str()),
            after.map(|p| p.resource_id.as_str()),
            after.map(|p| p.provider.as_str()),
            i64::from(limit)
        )
        .fetch_all(&self.analytics)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                let (org, team) = r
                    .scope_id
                    .split_once(':')
                    .ok_or_else(|| db("an org_team rollup row has no team in its scope id"))?;
                Ok(ExportRow {
                    org_id: org.to_owned(),
                    team_id: team.to_owned(),
                    day: r.day,
                    resource_kind: r.resource_kind,
                    resource_id: r.resource_id,
                    provider: r.provider,
                    cost: Money::new(r.cost),
                    metered_only_cost: Money::new(r.metered_only_cost),
                    input_tokens: r.input_tokens,
                    output_tokens: r.output_tokens,
                    cache_read_tokens: r.cache_read_tokens,
                    cache_write_tokens: r.cache_write_tokens,
                    requests: r.requests,
                })
            })
            .collect()
    }

    async fn append_chunk(
        &self,
        lease: &LeaderLease,
        id: Ulid,
        seq: i32,
        content: &[u8],
    ) -> Result<(), ExportError> {
        let mut tx = fenced_tx(&self.jobs, lease).await?;
        let stored = sqlx::query!(
            "INSERT INTO spend_export_chunks (export_id, seq, content)
             SELECT $1, $2, $3
              WHERE EXISTS (SELECT 1 FROM spend_exports WHERE id = $1 AND state = 'running')",
            to_uuid(id),
            seq,
            content
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        if stored != 1 {
            return Err(db("the export is not running"));
        }
        tx.commit().await.map_err(db)
    }

    async fn finish(
        &self,
        lease: &LeaderLease,
        id: Ulid,
        end: &ExportEnd,
    ) -> Result<(), ExportError> {
        let mut tx = fenced_tx(&self.jobs, lease).await?;
        let ended = match end {
            ExportEnd::Succeeded { rows, bytes } => sqlx::query!(
                "UPDATE spend_exports SET state = 'succeeded', row_count = $2, byte_count = $3,
                            finished_at = now(), version = version + 1
                      WHERE id = $1 AND state = 'running'",
                to_uuid(id),
                rows,
                bytes
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?
            .rows_affected(),
            ExportEnd::Failed { code } => {
                sqlx::query!(
                    "DELETE FROM spend_export_chunks WHERE export_id = $1",
                    to_uuid(id)
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
                sqlx::query!(
                    "UPDATE spend_exports SET state = 'failed', error_code = $2,
                            finished_at = now(), version = version + 1
                      WHERE id = $1 AND state = 'running'",
                    to_uuid(id),
                    *code
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?
                .rows_affected()
            }
        };
        if ended != 1 {
            return Err(db("the export to end is not running"));
        }
        tx.commit().await.map_err(db)
    }

    async fn expire(&self, lease: &LeaderLease) -> Result<u64, ExportError> {
        let mut tx = fenced_tx(&self.jobs, lease).await?;
        sqlx::query!(
            "DELETE FROM spend_export_chunks
              WHERE export_id IN (SELECT id FROM spend_exports
                                   WHERE state IN ('succeeded', 'failed') AND expires_at < now())"
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let expired = sqlx::query!(
            "UPDATE spend_exports SET state = 'expired', version = version + 1
              WHERE state IN ('succeeded', 'failed') AND expires_at < now()"
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        tx.commit().await.map_err(db)?;
        Ok(expired)
    }
}
