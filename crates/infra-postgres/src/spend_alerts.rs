//! What the spend and report detectors read (design §8.22.2): per-user spend from `spend_events`,
//! top-N spend from `spend_rollups`, fallbacks, unpriced events, the DEFAULT partition, budget
//! accounts for the projection, and the capture check rows.

use std::collections::BTreeMap;
use std::str::FromStr;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use jiff::civil::Date;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId, UserId};
use litellm_ports::alerting::{
    DeploymentDay, FallbackStat, ProjectedAccount, RankBy, SpendAlertSource, SpendRank, UserSpend,
};
use litellm_ports::integration::RepoError;
use rust_decimal::Decimal;
use sqlx::PgPool;
use ulid::Ulid;

use crate::ids::{from_uuid, to_uuid, ts_to_micros};
use crate::integrations::repo_db;
use crate::pools::PgPools;

pub struct PgSpendAlerts {
    pool: PgPool,
}

impl PgSpendAlerts {
    pub fn new(pools: &PgPools) -> PgSpendAlerts {
        PgSpendAlerts {
            pool: pools.jobs().clone(),
        }
    }
}

fn day_text(day: Date) -> String {
    day.to_string()
}

fn count(value: i64) -> Result<u64, RepoError> {
    u64::try_from(value).map_err(repo_db)
}

impl SpendAlertSource for PgSpendAlerts {
    fn user_spend(
        &self,
        day: Date,
        baseline_days: u32,
    ) -> BoxFuture<'_, Result<Vec<UserSpend>, RepoError>> {
        Box::pin(async move {
            let baseline = i32::try_from(baseline_days.max(1)).map_err(repo_db)?;
            let rows = sqlx::query!(
                r#"WITH b AS (
                     SELECT ($1::text::date)::timestamp AT TIME ZONE 'UTC' AS d0,
                            (date_trunc('month', $1::text::date))::timestamp AT TIME ZONE 'UTC' AS m0)
                   SELECT e.user_id AS "user_id!", e.org_id AS "org_id!",
                          COALESCE(sum(e.cost) FILTER (WHERE e.event_at >= b.d0), 0) AS "day!",
                          COALESCE(sum(e.cost) FILTER (WHERE e.event_at >= b.m0), 0) AS "month!",
                          COALESCE(sum(e.cost) FILTER (
                            WHERE e.event_at >= b.d0 - $2::int * interval '1 day'
                              AND e.event_at < b.d0), 0) / $2::int AS "baseline!"
                     FROM spend_events e, b
                    WHERE e.user_id IS NOT NULL
                      AND e.event_at >= LEAST(b.m0, b.d0 - $2::int * interval '1 day')
                      AND e.event_at < b.d0 + interval '1 day'
                    GROUP BY e.user_id, e.org_id
                    ORDER BY e.user_id"#,
                day_text(day),
                baseline
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(rows
                .into_iter()
                .map(|row| UserSpend {
                    user: UserId::new(from_uuid(row.user_id)),
                    org: OrgId::new(from_uuid(row.org_id)),
                    day: row.day,
                    month: row.month,
                    baseline_daily: row.baseline,
                })
                .collect())
        })
    }

    fn top_spend(
        &self,
        from: Date,
        to: Date,
        by: RankBy,
        limit: usize,
    ) -> BoxFuture<'_, Result<Vec<SpendRank>, RepoError>> {
        Box::pin(async move {
            let limit = i64::try_from(limit).map_err(repo_db)?;
            let (from, to) = (day_text(from), day_text(to));
            let ranks: Vec<(String, Decimal)> = match by {
                RankBy::Team => sqlx::query!(
                    r#"SELECT scope_id AS "id!", sum(cost) AS "cost!" FROM spend_rollups
                        WHERE scope_type = 'team' AND period_type = 'day'
                          AND period_start BETWEEN $1::text::date AND $2::text::date
                        GROUP BY scope_id ORDER BY 2 DESC, 1 LIMIT $3"#,
                    from,
                    to,
                    limit
                )
                .fetch_all(&self.pool)
                .await
                .map_err(repo_db)?
                .into_iter()
                .map(|row| (row.id, row.cost))
                .collect(),
                RankBy::Key => sqlx::query!(
                    r#"SELECT scope_id AS "id!", sum(cost) AS "cost!" FROM spend_rollups
                        WHERE scope_type = 'key' AND period_type = 'day'
                          AND period_start BETWEEN $1::text::date AND $2::text::date
                        GROUP BY scope_id ORDER BY 2 DESC, 1 LIMIT $3"#,
                    from,
                    to,
                    limit
                )
                .fetch_all(&self.pool)
                .await
                .map_err(repo_db)?
                .into_iter()
                .map(|row| (row.id, row.cost))
                .collect(),
                RankBy::ModelGroup => sqlx::query!(
                    r#"SELECT resource_id::text AS "id!", sum(cost) AS "cost!" FROM spend_rollups
                        WHERE scope_type = 'org_team' AND period_type = 'day'
                          AND resource_kind = 'model_group'
                          AND period_start BETWEEN $1::text::date AND $2::text::date
                        GROUP BY resource_id ORDER BY 2 DESC, 1 LIMIT $3"#,
                    from,
                    to,
                    limit
                )
                .fetch_all(&self.pool)
                .await
                .map_err(repo_db)?
                .into_iter()
                .map(|row| (row.id, row.cost))
                .collect(),
            };
            Ok(ranks
                .into_iter()
                .map(|(id, cost)| SpendRank { id, cost })
                .collect())
        })
    }

    fn fallbacks(&self, day: Date) -> BoxFuture<'_, Result<Vec<FallbackStat>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"WITH b AS (SELECT ($1::text::date)::timestamp AT TIME ZONE 'UTC' AS d0)
                   SELECT e.requested_group_id AS "requested!", e.served_group_id AS "served!",
                          count(*) AS "requests!"
                     FROM spend_events e, b
                    WHERE e.requested_group_id IS NOT NULL AND e.served_group_id IS NOT NULL
                      AND e.requested_group_id <> e.served_group_id
                      AND e.event_at >= b.d0 AND e.event_at < b.d0 + interval '1 day'
                    GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2"#,
                day_text(day)
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            rows.into_iter()
                .map(|row| {
                    Ok(FallbackStat {
                        requested: ModelGroupId::new(from_uuid(row.requested)),
                        served: ModelGroupId::new(from_uuid(row.served)),
                        requests: count(row.requests)?,
                    })
                })
                .collect()
        })
    }

    fn deployment_days(&self, day: Date) -> BoxFuture<'_, Result<Vec<DeploymentDay>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT deployment_id AS "deployment_id!",
                          COALESCE(sum(requests), 0)::bigint AS "requests!",
                          COALESCE(sum(errors), 0)::bigint AS "errors!",
                          COALESCE(sum(duration_ms_sum), 0)::bigint AS "duration_ms_sum!",
                          COALESCE(sum(output_tokens), 0)::bigint AS "output_tokens!"
                     FROM request_rollups
                    WHERE day = $1::text::date AND deployment_id IS NOT NULL
                    GROUP BY deployment_id
                   HAVING sum(requests) > 0
                    ORDER BY deployment_id"#,
                day_text(day)
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            rows.into_iter()
                .map(|row| {
                    Ok(DeploymentDay {
                        deployment: DeploymentId::new(from_uuid(row.deployment_id)),
                        requests: count(row.requests)?,
                        errors: count(row.errors)?,
                        duration_ms_sum: count(row.duration_ms_sum)?,
                        output_tokens: count(row.output_tokens)?,
                    })
                })
                .collect()
        })
    }

    fn price_missing_since(&self, since: Timestamp) -> BoxFuture<'_, Result<u64, RepoError>> {
        Box::pin(async move {
            let missing = sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM spend_events
                    WHERE price_missing
                      AND event_at >= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'"#,
                ts_to_micros(since)
            )
            .fetch_one(&self.pool)
            .await
            .map_err(repo_db)?;
            count(missing)
        })
    }

    fn default_partition_rows(&self) -> BoxFuture<'_, Result<u64, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events_default"#)
                .fetch_one(&self.pool)
                .await
                .map_err(repo_db)?;
            count(rows)
        })
    }

    fn accounts_with_hard_limit(
        &self,
        _today: Date,
    ) -> BoxFuture<'_, Result<Vec<ProjectedAccount>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT scope_kind, scope_id, period_type, period_start::text AS "period_start!",
                          settled, hard_limit AS "hard_limit!", adjustments
                     FROM budget_accounts
                    WHERE hard_limit IS NOT NULL AND period_type IN ('week', 'month')
                      AND resource_kind IS NULL
                    ORDER BY scope_kind, scope_id, period_start"#
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            let owners = self
                .owners(
                    &rows
                        .iter()
                        .map(|r| (&r.scope_kind[..], &r.scope_id[..]))
                        .collect::<Vec<_>>(),
                )
                .await?;
            rows.into_iter()
                .map(|row| {
                    let org = owners
                        .get(&(row.scope_kind.clone(), row.scope_id.clone()))
                        .copied();
                    Ok(ProjectedAccount {
                        period_start: Date::from_str(&row.period_start).map_err(repo_db)?,
                        scope_kind: row.scope_kind,
                        scope_id: row.scope_id,
                        period_type: row.period_type,
                        org,
                        settled: row.settled,
                        hard_limit: row.hard_limit + row.adjustments,
                    })
                })
                .collect()
        })
    }

    fn captured(&self, day: Date, provider: &str) -> BoxFuture<'_, Result<Decimal, RepoError>> {
        let provider = provider.to_owned();
        Box::pin(async move {
            sqlx::query_scalar!(
                r#"SELECT COALESCE(sum(cost), 0) AS "cost!" FROM spend_rollups
                    WHERE scope_type = 'org_team' AND period_type = 'day'
                      AND period_start = $1::text::date AND provider = $2"#,
                day_text(day),
                provider
            )
            .fetch_one(&self.pool)
            .await
            .map_err(repo_db)
        })
    }

    fn record_capture<'a>(
        &'a self,
        day: Date,
        provider: &'a str,
        captured: Decimal,
        billed: Decimal,
        ratio: Option<Decimal>,
    ) -> BoxFuture<'a, Result<(), RepoError>> {
        Box::pin(async move {
            sqlx::query!(
                "INSERT INTO spend_capture_checks (day, provider, captured, billed, ratio)
                 VALUES ($1::text::date, $2, $3, $4, $5)
                 ON CONFLICT (day, provider) DO UPDATE
                   SET captured = EXCLUDED.captured, billed = EXCLUDED.billed, ratio = EXCLUDED.ratio",
                day_text(day),
                provider,
                captured,
                billed,
                ratio
            )
            .execute(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(())
        })
    }
}

impl PgSpendAlerts {
    /// The organization that owns each `org`, `team` and `key` scope; other scopes have none.
    async fn owners(
        &self,
        scopes: &[(&str, &str)],
    ) -> Result<BTreeMap<(String, String), OrgId>, RepoError> {
        let ids = |kind: &str| -> Vec<(String, uuid::Uuid)> {
            scopes
                .iter()
                .filter(|(k, _)| *k == kind)
                .filter_map(|(_, id)| {
                    Ulid::from_string(id)
                        .ok()
                        .map(|u| ((*id).to_owned(), to_uuid(u)))
                })
                .collect()
        };
        let mut owners = BTreeMap::new();
        for (id, uuid) in ids("org") {
            owners.insert(("org".to_owned(), id), OrgId::new(from_uuid(uuid)));
        }
        let teams = ids("team");
        let team_rows = sqlx::query!(
            "SELECT id, org_id FROM teams WHERE id = ANY($1)",
            &teams.iter().map(|(_, u)| *u).collect::<Vec<_>>()
        )
        .fetch_all(&self.pool)
        .await
        .map_err(repo_db)?;
        for (id, uuid) in teams {
            if let Some(row) = team_rows.iter().find(|row| row.id == uuid) {
                owners.insert(("team".to_owned(), id), OrgId::new(from_uuid(row.org_id)));
            }
        }
        let keys = ids("key");
        let key_rows = sqlx::query!(
            "SELECT id, org_id FROM api_keys WHERE id = ANY($1)",
            &keys.iter().map(|(_, u)| *u).collect::<Vec<_>>()
        )
        .fetch_all(&self.pool)
        .await
        .map_err(repo_db)?;
        for (id, uuid) in keys {
            if let Some(row) = key_rows.iter().find(|row| row.id == uuid) {
                owners.insert(("key".to_owned(), id), OrgId::new(from_uuid(row.org_id)));
            }
        }
        Ok(owners)
    }
}
