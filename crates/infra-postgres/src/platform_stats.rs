//! The reads behind the scrape-time gauges of the platform (design §8.19.7): user and team counts
//! and the budget balance of an organization. They run on the analytics pool, whose
//! `statement_timeout` bounds a scrape.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::ids::OrgId;
use litellm_ports::telemetry::{OrgBudgetBalance, PlatformCounts, PlatformStats, StatsError};
use sqlx::PgPool;

use crate::pools::PgPools;

#[derive(Clone)]
pub struct PgPlatformStats {
    pool: PgPool,
}

impl std::fmt::Debug for PgPlatformStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgPlatformStats").finish_non_exhaustive()
    }
}

impl PgPlatformStats {
    pub fn new(pools: &PgPools) -> PgPlatformStats {
        PgPlatformStats {
            pool: pools.analytics().clone(),
        }
    }

    async fn read_counts(&self) -> Result<PlatformCounts, StatsError> {
        let row = sqlx::query!(
            r#"SELECT
                 (SELECT count(*) FROM users
                   WHERE deleted_at IS NULL AND status = 'active') AS "active_users!",
                 (SELECT count(*) FROM users WHERE deleted_at IS NULL) AS "total_users!",
                 (SELECT count(*) FROM teams
                   WHERE deleted_at IS NULL AND NOT is_system) AS "teams!",
                 (SELECT count(*) FROM memberships WHERE team_id IS NOT NULL) AS "team_members!""#
        )
        .fetch_one(&self.pool)
        .await
        .map_err(stats_error)?;
        Ok(PlatformCounts {
            active_users: count(row.active_users)?,
            total_users: count(row.total_users)?,
            teams: count(row.teams)?,
            team_members: count(row.team_members)?,
        })
    }

    async fn read_org_budgets(&self, orgs: &[OrgId]) -> Result<Vec<OrgBudgetBalance>, StatsError> {
        let by_scope: BTreeMap<String, OrgId> =
            orgs.iter().map(|org| (org.to_string(), *org)).collect();
        let scope_ids: Vec<String> = by_scope.keys().cloned().collect();
        let rows = sqlx::query!(
            r#"SELECT DISTINCT ON (a.scope_id)
                      a.scope_id,
                      a.hard_limit AS "hard_limit!",
                      (a.hard_limit + a.adjustments - a.settled - a.reserved) AS "remaining!",
                      (extract(epoch FROM (
                         (CASE a.period_type
                            WHEN 'day' THEN (a.period_start + 1)::timestamp
                            WHEN 'week' THEN (a.period_start + 7)::timestamp
                            WHEN 'month' THEN (a.period_start + interval '1 month')::timestamp
                          END) AT TIME ZONE 'UTC' - now())) / 3600)::float8 AS remaining_hours
                 FROM budget_accounts a
                WHERE a.scope_kind = 'org' AND a.resource_kind IS NULL
                  AND a.hard_limit IS NOT NULL AND a.scope_id = ANY($1)
                  AND a.period_start = CASE a.period_type
                        WHEN 'day' THEN (now() AT TIME ZONE 'UTC')::date
                        WHEN 'week' THEN date_trunc('week', now() AT TIME ZONE 'UTC')::date
                        WHEN 'month' THEN date_trunc('month', now() AT TIME ZONE 'UTC')::date
                        ELSE DATE '1970-01-01' END
                ORDER BY a.scope_id, (a.hard_limit + a.adjustments - a.settled - a.reserved)"#,
            &scope_ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(stats_error)?;
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                Some(OrgBudgetBalance {
                    org: *by_scope.get(&row.scope_id)?,
                    remaining: row.remaining,
                    max: row.hard_limit,
                    remaining_hours: row.remaining_hours,
                })
            })
            .collect())
    }
}

fn stats_error(error: impl std::fmt::Display) -> StatsError {
    StatsError(error.to_string())
}

fn count(value: i64) -> Result<u64, StatsError> {
    u64::try_from(value).map_err(stats_error)
}

impl PlatformStats for PgPlatformStats {
    fn counts(&self) -> BoxFuture<'_, Result<PlatformCounts, StatsError>> {
        Box::pin(self.read_counts())
    }

    fn org_budgets<'a>(
        &'a self,
        orgs: &'a [OrgId],
    ) -> BoxFuture<'a, Result<Vec<OrgBudgetBalance>, StatsError>> {
        Box::pin(self.read_org_budgets(orgs))
    }
}
