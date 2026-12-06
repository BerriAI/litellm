//! The deletes of the request log jobs (design §8.16, §8.26.4, §8.26.5): organization and team
//! short retention, and the batches of an erasure. Every write is one transaction that starts with
//! the lease's fence.

use jiff::Timestamp;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::request_log::{ErasureStep, ErasureSubject, ErasureWork, RequestLogMaintenance};
use litellm_ports::tenancy::AuditEntry;
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgRequestLogMaintenance {
    pool: PgPool,
}

impl PgRequestLogMaintenance {
    pub fn new(pools: &PgPools) -> PgRequestLogMaintenance {
        PgRequestLogMaintenance {
            pool: pools.jobs().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> JobError {
    JobError::Db(e.to_string())
}

fn count(n: i64) -> u64 {
    u64::try_from(n).unwrap_or(0)
}

impl RequestLogMaintenance for PgRequestLogMaintenance {
    async fn short_retention_orgs(
        &self,
        platform_default_days: u32,
    ) -> Result<Vec<(OrgId, u32)>, JobError> {
        let rows = sqlx::query!(
            r#"SELECT id, request_log_retention_days AS "days!" FROM organizations
                WHERE deleted_at IS NULL AND request_log_retention_days IS NOT NULL
                  AND request_log_retention_days < $1"#,
            i32::try_from(platform_default_days).unwrap_or(i32::MAX)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|r| {
                (
                    OrgId::new(from_uuid(r.id)),
                    u32::try_from(r.days).unwrap_or(0),
                )
            })
            .collect())
    }

    async fn delete_org_details(
        &self,
        lease: &LeaderLease,
        org: OrgId,
        cutoff: Timestamp,
        batch: u32,
    ) -> Result<u64, JobError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await?;
        let deleted = sqlx::query_scalar!(
            r#"WITH gone AS (
                 DELETE FROM request_logs r USING (
                   SELECT started_at, request_id FROM request_logs
                    WHERE org_id = $1
                      AND started_at < timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                    ORDER BY started_at LIMIT $3) pick
                  WHERE r.started_at = pick.started_at AND r.request_id = pick.request_id
                  RETURNING r.started_at, r.request_id),
               bodies AS (
                 DELETE FROM request_log_bodies b USING gone
                  WHERE b.started_at = gone.started_at AND b.request_id = gone.request_id RETURNING 1)
               SELECT count(*) AS "deleted!" FROM gone"#,
            to_uuid(org.ulid()),
            cutoff.as_microsecond(),
            i64::from(batch)
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(count(deleted))
    }

    async fn team_body_retention(&self) -> Result<Vec<(TeamId, u32)>, JobError> {
        let rows = sqlx::query!(
            r#"SELECT id, body_retention_days AS "days!" FROM teams
                WHERE deleted_at IS NULL AND body_retention_days IS NOT NULL"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|r| {
                (
                    TeamId::new(from_uuid(r.id)),
                    u32::try_from(r.days).unwrap_or(0),
                )
            })
            .collect())
    }

    async fn delete_team_bodies(
        &self,
        lease: &LeaderLease,
        team: TeamId,
        cutoff: Timestamp,
        batch: u32,
    ) -> Result<u64, JobError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await?;
        let deleted = sqlx::query_scalar!(
            r#"WITH gone AS (
                 DELETE FROM request_log_bodies b USING (
                   SELECT started_at, request_id FROM request_log_bodies
                    WHERE team_id = $1
                      AND started_at < timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                    ORDER BY started_at LIMIT $3) pick
                  WHERE b.started_at = pick.started_at AND b.request_id = pick.request_id
                  RETURNING b.started_at, b.request_id),
               marked AS (
                 UPDATE request_logs r SET body_stored = false FROM gone
                  WHERE r.started_at = gone.started_at AND r.request_id = gone.request_id RETURNING 1)
               SELECT count(*) AS "deleted!" FROM gone"#,
            to_uuid(team.ulid()),
            cutoff.as_microsecond(),
            i64::from(batch)
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(count(deleted))
    }

    async fn open_erasures(&self) -> Result<Vec<ErasureWork>, JobError> {
        let rows = sqlx::query!(
            r#"SELECT id, requested_by, org_id, user_id, end_user_id FROM request_log_erasures
                WHERE state IN ('pending', 'running') ORDER BY created_at, id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                let subject = match (r.user_id, r.end_user_id) {
                    (Some(user), None) => ErasureSubject::User(from_uuid(user)),
                    (None, Some(end_user)) => ErasureSubject::EndUser(from_uuid(end_user)),
                    _ => {
                        return Err(JobError::Job(
                            "an erasure request has no single subject".to_owned(),
                        ));
                    }
                };
                Ok(ErasureWork {
                    id: from_uuid(r.id),
                    requested_by: r.requested_by,
                    org: r.org_id.map(|o| OrgId::new(from_uuid(o))),
                    subject,
                })
            })
            .collect()
    }

    async fn erase_batch(
        &self,
        lease: &LeaderLease,
        work: &ErasureWork,
        batch: u32,
    ) -> Result<ErasureStep, JobError> {
        let (user, end_user): (Option<Uuid>, Option<Uuid>) = match work.subject {
            ErasureSubject::User(u) => (Some(to_uuid(u)), None),
            ErasureSubject::EndUser(e) => (None, Some(to_uuid(e))),
        };
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await?;
        let step = sqlx::query!(
            r#"WITH hit AS (
                 SELECT started_at, request_id FROM request_logs
                  WHERE (($1::uuid IS NOT NULL AND (user_id = $1
                          OR key_id IN (SELECT id FROM api_keys WHERE owner_user_id = $1)))
                         OR ($2::uuid IS NOT NULL AND end_user_id = $2))
                    AND ($3::uuid IS NULL OR org_id = $3)
                  LIMIT $4),
               upd AS (
                 UPDATE request_logs r
                    SET user_id = NULL, end_user_id = NULL, client_ip = NULL, user_agent = NULL,
                        session_id = NULL, trace_id = NULL, tags = NULL, error_message = NULL,
                        key_id = CASE WHEN r.key_id IN (SELECT id FROM api_keys WHERE owner_user_id = $1)
                                      THEN NULL ELSE r.key_id END,
                        body_stored = false
                   FROM hit WHERE r.started_at = hit.started_at AND r.request_id = hit.request_id
                 RETURNING r.started_at, r.request_id),
               del AS (
                 DELETE FROM request_log_bodies b USING upd
                  WHERE b.started_at = upd.started_at AND b.request_id = upd.request_id RETURNING 1)
               SELECT (SELECT count(*) FROM upd) AS "rows!", (SELECT count(*) FROM del) AS "bodies!""#,
            user,
            end_user,
            work.org.map(|o| to_uuid(o.ulid())),
            i64::from(batch)
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "UPDATE request_log_erasures SET state = 'running', rows_done = rows_done + $2 WHERE id = $1",
            to_uuid(work.id),
            step.rows
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(ErasureStep {
            rows: count(step.rows),
            bodies: count(step.bodies),
        })
    }

    async fn finish_erasure(
        &self,
        lease: &LeaderLease,
        work: &ErasureWork,
        audit: &AuditEntry,
    ) -> Result<(), JobError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease).await?;
        scrub_rollups(&mut tx, work).await.map_err(db)?;
        let rows = sqlx::query_scalar!(
            r#"UPDATE request_log_erasures SET state = 'done', finished_at = now() WHERE id = $1
               RETURNING rows_done"#,
            to_uuid(work.id)
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "request_logs.erasure_done",
                target_kind: "request_log_erasure",
                target_id: to_uuid(work.id).to_string(),
                org: work.org,
                team: None,
            },
            &serde_json::json!({ "rows": rows }),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }
}

/// Removes the subject from `request_rollups` (`tool_call_rollups` has no user dimension): the
/// rows that carry the user, the end user or a key the user owns are moved to the same key without
/// that dimension, their counts added to the row already there (design §8.26.2: the rollup is
/// exact, so the counts stay and only the identity goes). Limited to the requested organization.
async fn scrub_rollups(
    conn: &mut sqlx::PgConnection,
    work: &ErasureWork,
) -> Result<(), sqlx::Error> {
    let (user, end_user): (Option<Uuid>, Option<Uuid>) = match work.subject {
        ErasureSubject::User(u) => (Some(to_uuid(u)), None),
        ErasureSubject::EndUser(e) => (None, Some(to_uuid(e))),
    };
    sqlx::query!(
        r#"WITH moved AS (
             DELETE FROM request_rollups
              WHERE ($3::uuid IS NULL OR org_id = $3)
                AND (($1::uuid IS NOT NULL AND (user_id = $1
                        OR key_id IN (SELECT id FROM api_keys WHERE owner_user_id = $1)))
                     OR ($2::uuid IS NOT NULL AND end_user_id = $2))
              RETURNING day, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id,
                        served_group_id, provider, deployment_id, route_family, http_status, cache_hit,
                        client_kind, requests, errors, sampled_logs, duration_ms_sum, ttft_ms_sum, ttft_count,
                        input_tokens, output_tokens, cache_read_tokens, cache_write_tokens),
           renamed AS (
             SELECT day, org_id, team_id, project_id,
                    CASE WHEN key_id IN (SELECT id FROM api_keys WHERE owner_user_id = $1) THEN NULL ELSE key_id END AS key_id,
                    CASE WHEN user_id = $1 THEN NULL ELSE user_id END AS user_id,
                    CASE WHEN end_user_id = $2 THEN NULL ELSE end_user_id END AS end_user_id,
                    agent_id, served_group_id, provider, deployment_id, route_family, http_status, cache_hit,
                    client_kind, requests, errors, sampled_logs, duration_ms_sum, ttft_ms_sum, ttft_count,
                    input_tokens, output_tokens, cache_read_tokens, cache_write_tokens
               FROM moved)
           INSERT INTO request_rollups (day, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id,
                 served_group_id, provider, deployment_id, route_family, http_status, cache_hit, client_kind,
                 requests, errors, sampled_logs, duration_ms_sum, ttft_ms_sum, ttft_count, input_tokens,
                 output_tokens, cache_read_tokens, cache_write_tokens)
           SELECT day, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id, served_group_id,
                  provider, deployment_id, route_family, http_status, cache_hit, client_kind,
                  sum(requests)::bigint, sum(errors)::bigint, sum(sampled_logs)::bigint,
                  sum(duration_ms_sum)::bigint, sum(ttft_ms_sum)::bigint, sum(ttft_count)::bigint,
                  sum(input_tokens)::bigint, sum(output_tokens)::bigint, sum(cache_read_tokens)::bigint,
                  sum(cache_write_tokens)::bigint
             FROM renamed
            GROUP BY day, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id, served_group_id,
                     provider, deployment_id, route_family, http_status, cache_hit, client_kind
           ON CONFLICT (day, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id, served_group_id,
                        provider, deployment_id, route_family, http_status, cache_hit, client_kind)
           DO UPDATE SET requests = request_rollups.requests + EXCLUDED.requests,
                         errors = request_rollups.errors + EXCLUDED.errors,
                         sampled_logs = request_rollups.sampled_logs + EXCLUDED.sampled_logs,
                         duration_ms_sum = request_rollups.duration_ms_sum + EXCLUDED.duration_ms_sum,
                         ttft_ms_sum = request_rollups.ttft_ms_sum + EXCLUDED.ttft_ms_sum,
                         ttft_count = request_rollups.ttft_count + EXCLUDED.ttft_count,
                         input_tokens = request_rollups.input_tokens + EXCLUDED.input_tokens,
                         output_tokens = request_rollups.output_tokens + EXCLUDED.output_tokens,
                         cache_read_tokens = request_rollups.cache_read_tokens + EXCLUDED.cache_read_tokens,
                         cache_write_tokens = request_rollups.cache_write_tokens + EXCLUDED.cache_write_tokens"#,
        user,
        end_user,
        work.org.map(|o| to_uuid(o.ulid()))
    )
    .execute(conn)
    .await?;
    Ok(())
}
