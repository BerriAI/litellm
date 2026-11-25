//! Storage of uploaded content filter files and the reads behind the guardrail usage API
//! (design §8.22.6).

use futures_util::future::BoxFuture;
use jiff::civil::Date;
use litellm_domain::ids::{ContentFilterListId, GuardrailId, OrgId, RequestId, TeamId};
use litellm_ports::guardrail::{
    ContentFilterListRepo, ContentFilterListRow, GuardrailUsageRepo, ResultLogCursor,
    ResultLogFilter, ResultLogRow, UsageBucket, UsageDayBucket, UsageTotals, UsageWindow,
};
use litellm_ports::integration::{RepoError, Visibility};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::integrations::{repo_db, write_error};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgContentFilterLists {
    admin: PgPool,
}

impl PgContentFilterLists {
    pub fn new(pools: &PgPools) -> PgContentFilterLists {
        PgContentFilterLists {
            admin: pools.admin().clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PgGuardrailUsage {
    admin: PgPool,
}

impl PgGuardrailUsage {
    pub fn new(pools: &PgPools) -> PgGuardrailUsage {
        PgGuardrailUsage {
            admin: pools.admin().clone(),
        }
    }
}

fn uuid(id: ContentFilterListId) -> Uuid {
    to_uuid(id.ulid())
}

fn orgs_of(visible: &Visibility) -> Vec<Uuid> {
    visible.orgs.iter().map(|o| to_uuid(o.ulid())).collect()
}

fn day_text(day: Option<Date>) -> Option<String> {
    day.map(|d| d.to_string())
}

fn count(value: i64) -> Result<u64, RepoError> {
    u64::try_from(value).map_err(repo_db)
}

fn totals(count_: i64, duration: i64, score: f64) -> Result<UsageTotals, RepoError> {
    Ok(UsageTotals {
        count: count(count_)?,
        duration_ms_sum: count(duration)?,
        score_sum: score,
    })
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    row: &ContentFilterListRow,
) -> Result<(), RepoError> {
    write_audit_details(
        conn,
        entry,
        Audited {
            action,
            target_kind: "content_filter_list",
            target_id: row.id.to_string(),
            org: row.owner_org,
            team: None,
        },
        &json!({ "name": row.name, "kind": row.kind, "sha256": row.sha256 }),
    )
    .await
    .map_err(repo_db)
}

struct ListRecord {
    id: Uuid,
    owner_org: Option<Uuid>,
    kind: String,
    name: String,
    content: Vec<u8>,
    sha256: String,
}

fn list_row(record: ListRecord) -> ContentFilterListRow {
    ContentFilterListRow {
        id: ContentFilterListId::new(from_uuid(record.id)),
        owner_org: record.owner_org.map(|o| OrgId::new(from_uuid(o))),
        kind: record.kind,
        name: record.name,
        content: record.content,
        sha256: record.sha256,
    }
}

impl PgContentFilterLists {
    async fn read(
        &self,
        id: ContentFilterListId,
    ) -> Result<Option<ContentFilterListRow>, RepoError> {
        Ok(sqlx::query_as!(
            ListRecord,
            "SELECT id, owner_org, kind, name, content, sha256 FROM content_filter_lists \
             WHERE id = $1",
            uuid(id)
        )
        .fetch_optional(&self.admin)
        .await
        .map_err(repo_db)?
        .map(list_row))
    }

    async fn list(
        &self,
        visible: &Visibility,
        after: Option<ContentFilterListId>,
        max: u32,
    ) -> Result<Vec<ContentFilterListRow>, RepoError> {
        Ok(sqlx::query_as!(
            ListRecord,
            "SELECT id, owner_org, kind, name, content, sha256 FROM content_filter_lists \
             WHERE ((owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2)) \
               AND ($3::uuid IS NULL OR id > $3) ORDER BY id LIMIT $4",
            visible.platform,
            &orgs_of(visible),
            after.map(uuid),
            i64::from(max)
        )
        .fetch_all(&self.admin)
        .await
        .map_err(repo_db)?
        .into_iter()
        .map(list_row)
        .collect())
    }

    async fn insert(
        &self,
        entry: &AuditEntry,
        row: &ContentFilterListRow,
    ) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        sqlx::query!(
            "INSERT INTO content_filter_lists (id, owner_org, kind, name, content, sha256) \
             VALUES ($1, $2, $3, $4, $5, $6)",
            uuid(row.id),
            row.owner_org.map(|o| to_uuid(o.ulid())),
            row.kind,
            row.name,
            row.content,
            row.sha256,
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        audit(&mut tx, entry, "content_filter_list.create", row).await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn remove(
        &self,
        entry: &AuditEntry,
        row: &ContentFilterListRow,
    ) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        let done = sqlx::query!(
            "DELETE FROM content_filter_lists WHERE id = $1",
            uuid(row.id)
        )
        .execute(&mut *tx)
        .await
        .map_err(repo_db)?;
        if done.rows_affected() == 0 {
            return Err(RepoError::NotFound);
        }
        audit(&mut tx, entry, "content_filter_list.delete", row).await?;
        tx.commit().await.map_err(repo_db)
    }
}

impl ContentFilterListRepo for PgContentFilterLists {
    fn by_id(
        &self,
        id: ContentFilterListId,
    ) -> BoxFuture<'_, Result<Option<ContentFilterListRow>, RepoError>> {
        Box::pin(self.read(id))
    }

    fn page<'a>(
        &'a self,
        visible: &'a Visibility,
        after: Option<ContentFilterListId>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<ContentFilterListRow>, RepoError>> {
        Box::pin(self.list(visible, after, limit))
    }

    fn create_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a ContentFilterListRow,
    ) -> BoxFuture<'a, Result<(), RepoError>> {
        Box::pin(self.insert(entry, row))
    }

    fn delete_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        row: &'a ContentFilterListRow,
    ) -> BoxFuture<'a, Result<(), RepoError>> {
        Box::pin(self.remove(entry, row))
    }
}

impl PgGuardrailUsage {
    async fn read_overview(
        &self,
        visible: &Visibility,
        window: UsageWindow,
    ) -> Result<Vec<UsageBucket>, RepoError> {
        sqlx::query!(
            r#"SELECT subject_id, decision, sum(count)::bigint AS "count!",
                      sum(duration_ms_sum)::bigint AS "duration_ms_sum!",
                      sum(score_sum)::float8 AS "score_sum!"
               FROM guardrail_rollups
               WHERE subject_kind = 'guardrail' AND ($1::boolean OR org_id = ANY($2))
                 AND day >= COALESCE($3::text::date, (now() AT TIME ZONE 'UTC')::date - 29)
                 AND day <= COALESCE($4::text::date, (now() AT TIME ZONE 'UTC')::date)
               GROUP BY subject_id, decision ORDER BY subject_id, decision"#,
            visible.platform,
            &orgs_of(visible),
            day_text(window.from),
            day_text(window.to),
        )
        .fetch_all(&self.admin)
        .await
        .map_err(repo_db)?
        .into_iter()
        .map(|r| {
            Ok(UsageBucket {
                guardrail: GuardrailId::new(from_uuid(r.subject_id)),
                decision: r.decision,
                totals: totals(r.count, r.duration_ms_sum, r.score_sum)?,
            })
        })
        .collect()
    }

    async fn read_daily(
        &self,
        visible: &Visibility,
        guardrail: GuardrailId,
        window: UsageWindow,
    ) -> Result<Vec<UsageDayBucket>, RepoError> {
        sqlx::query!(
            r#"SELECT day::text AS "day!", decision, sum(count)::bigint AS "count!",
                      sum(duration_ms_sum)::bigint AS "duration_ms_sum!",
                      sum(score_sum)::float8 AS "score_sum!"
               FROM guardrail_rollups
               WHERE subject_kind = 'guardrail' AND subject_id = $5
                 AND ($1::boolean OR org_id = ANY($2))
                 AND day >= COALESCE($3::text::date, (now() AT TIME ZONE 'UTC')::date - 29)
                 AND day <= COALESCE($4::text::date, (now() AT TIME ZONE 'UTC')::date)
               GROUP BY day, decision ORDER BY day, decision"#,
            visible.platform,
            &orgs_of(visible),
            day_text(window.from),
            day_text(window.to),
            to_uuid(guardrail.ulid()),
        )
        .fetch_all(&self.admin)
        .await
        .map_err(repo_db)?
        .into_iter()
        .map(|r| {
            Ok(UsageDayBucket {
                day: r.day.parse().map_err(repo_db)?,
                decision: r.decision,
                totals: totals(r.count, r.duration_ms_sum, r.score_sum)?,
            })
        })
        .collect()
    }

    async fn read_results(
        &self,
        visible: &Visibility,
        filter: &ResultLogFilter,
        window: UsageWindow,
        after: Option<&ResultLogCursor>,
        max: u32,
    ) -> Result<Vec<ResultLogRow>, RepoError> {
        sqlx::query!(
            r#"SELECT (extract(epoch from created_at) * 1000000)::bigint AS "created_micros!",
                      request_id, guardrail_id, mode, status, duration_ms,
                      cost::text AS "cost!", org_id, team_id
               FROM guardrail_results
               WHERE ($1::boolean OR org_id = ANY($2))
                 AND ($3::uuid IS NULL OR guardrail_id = $3)
                 AND ($4::uuid IS NULL OR request_id = $4)
                 AND created_at >= (COALESCE($5::text::date,
                       (now() AT TIME ZONE 'UTC')::date - 29)::timestamp AT TIME ZONE 'UTC')
                 AND created_at < ((COALESCE($6::text::date,
                       (now() AT TIME ZONE 'UTC')::date) + 1)::timestamp AT TIME ZONE 'UTC')
                 AND ($7::bigint IS NULL OR (created_at, request_id, guardrail_id, mode) <
                       (timestamptz 'epoch' + $7::bigint * interval '1 microsecond',
                        $8::uuid, $9::uuid, $10::text))
               ORDER BY created_at DESC, request_id DESC, guardrail_id DESC, mode DESC
               LIMIT $11"#,
            visible.platform,
            &orgs_of(visible),
            filter.guardrail.map(|g| to_uuid(g.ulid())),
            filter.request.map(|r| to_uuid(r.ulid())),
            day_text(window.from),
            day_text(window.to),
            after.map(|c| c.created_micros),
            after.map(|c| to_uuid(c.request_id.ulid())),
            after.map(|c| to_uuid(c.guardrail.ulid())),
            after.map(|c| c.mode.as_str()),
            i64::from(max),
        )
        .fetch_all(&self.admin)
        .await
        .map_err(repo_db)?
        .into_iter()
        .map(|r| {
            Ok(ResultLogRow {
                created_micros: r.created_micros,
                request_id: RequestId::from_ulid(from_uuid(r.request_id)),
                guardrail: GuardrailId::new(from_uuid(r.guardrail_id)),
                mode: r.mode,
                status: r.status,
                duration_ms: u32::try_from(r.duration_ms).map_err(repo_db)?,
                cost: r.cost,
                org: OrgId::new(from_uuid(r.org_id)),
                team: r.team_id.map(|t| TeamId::new(from_uuid(t))),
            })
        })
        .collect()
    }
}

impl GuardrailUsageRepo for PgGuardrailUsage {
    fn overview<'a>(
        &'a self,
        visible: &'a Visibility,
        window: UsageWindow,
    ) -> BoxFuture<'a, Result<Vec<UsageBucket>, RepoError>> {
        Box::pin(self.read_overview(visible, window))
    }

    fn daily<'a>(
        &'a self,
        visible: &'a Visibility,
        guardrail: GuardrailId,
        window: UsageWindow,
    ) -> BoxFuture<'a, Result<Vec<UsageDayBucket>, RepoError>> {
        Box::pin(self.read_daily(visible, guardrail, window))
    }

    fn results<'a>(
        &'a self,
        visible: &'a Visibility,
        filter: &'a ResultLogFilter,
        window: UsageWindow,
        after: Option<&'a ResultLogCursor>,
        limit: u32,
    ) -> BoxFuture<'a, Result<Vec<ResultLogRow>, RepoError>> {
        Box::pin(self.read_results(visible, filter, window, after, limit))
    }
}
