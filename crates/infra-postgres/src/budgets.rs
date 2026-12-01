//! Current budget balances (design §8.11 `budget-balances`; plan P10 Task 13).

use litellm_domain::ids::{ApiKeyId, UserId};
use litellm_domain::money::Money;
use litellm_ports::budgets::{BalanceReach, BalanceRow, BudgetReadRepo};
use litellm_ports::tenancy::TenancyError;
use sqlx::PgPool;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::tenancy::persistence;

/// Balance reads through the admin pool.
#[derive(Debug, Clone)]
pub struct PgBudgetReadRepo {
    pool: PgPool,
}

impl PgBudgetReadRepo {
    pub fn new(pools: &PgPools) -> PgBudgetReadRepo {
        PgBudgetReadRepo {
            pool: pools.admin().clone(),
        }
    }
}

impl BudgetReadRepo for PgBudgetReadRepo {
    async fn current_balances(
        &self,
        scope_kind: &str,
        scope_id: &str,
        resource_kind: Option<&str>,
    ) -> Result<Vec<BalanceRow>, TenancyError> {
        let rows = sqlx::query!(
            r#"SELECT scope_kind, scope_id, resource_kind, resource_id::text AS resource_id,
                      period_type, period_start::text AS "period_start!",
                      hard_limit, soft_limit, settled, reserved, adjustments
                 FROM budget_accounts
                WHERE scope_kind = $1 AND scope_id = $2
                  AND ($3::text IS NULL
                       OR ($3 = '-' AND resource_kind IS NULL) OR resource_kind = $3)
                  AND period_start = CASE period_type
                        WHEN 'day' THEN (now() AT TIME ZONE 'UTC')::date
                        WHEN 'week' THEN date_trunc('week', now() AT TIME ZONE 'UTC')::date
                        WHEN 'month' THEN date_trunc('month', now() AT TIME ZONE 'UTC')::date
                        ELSE DATE '1970-01-01' END
                ORDER BY period_type, resource_kind NULLS FIRST, resource_id"#,
            scope_kind,
            scope_id,
            resource_kind
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| BalanceRow {
                scope_kind: r.scope_kind,
                scope_id: r.scope_id,
                resource_kind: r.resource_kind,
                resource_id: r.resource_id,
                period: r.period_type,
                period_start: r.period_start,
                hard_limit: r.hard_limit.map(Money::new),
                soft_limit: r.soft_limit.map(Money::new),
                settled: Money::new(r.settled),
                reserved: Money::new(r.reserved),
                adjustments: Money::new(r.adjustments),
            })
            .collect())
    }

    async fn current_balances_of_key(
        &self,
        key: ApiKeyId,
        resource_kind: Option<&str>,
    ) -> Result<Vec<BalanceRow>, TenancyError> {
        // `scope_id` is the owner's id as text (ULID form): the lineage root is read first.
        let root = sqlx::query_scalar!(
            "SELECT lineage_root_id FROM api_keys WHERE id = $1",
            to_uuid(key.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?;
        let Some(root) = root else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            r#"SELECT a.scope_kind, a.scope_id, a.resource_kind, a.resource_id::text AS resource_id,
                      a.period_type, a.period_start::text AS "period_start!",
                      a.hard_limit, a.soft_limit, a.settled, a.reserved, a.adjustments
                 FROM budget_accounts a
                WHERE a.scope_kind = 'key'
                  AND a.scope_id = $1
                  AND ($2::text IS NULL
                       OR ($2 = '-' AND a.resource_kind IS NULL) OR a.resource_kind = $2)
                  AND a.period_start = CASE a.period_type
                        WHEN 'day' THEN (now() AT TIME ZONE 'UTC')::date
                        WHEN 'week' THEN date_trunc('week', now() AT TIME ZONE 'UTC')::date
                        WHEN 'month' THEN date_trunc('month', now() AT TIME ZONE 'UTC')::date
                        ELSE DATE '1970-01-01' END
                ORDER BY a.period_type, a.resource_kind NULLS FIRST"#,
            from_uuid(root).to_string(),
            resource_kind
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| BalanceRow {
                scope_kind: r.scope_kind,
                scope_id: r.scope_id,
                resource_kind: r.resource_kind,
                resource_id: r.resource_id,
                period: r.period_type,
                period_start: r.period_start,
                hard_limit: r.hard_limit.map(Money::new),
                soft_limit: r.soft_limit.map(Money::new),
                settled: Money::new(r.settled),
                reserved: Money::new(r.reserved),
                adjustments: Money::new(r.adjustments),
            })
            .collect())
    }

    async fn current_balances_of_user(
        &self,
        user: UserId,
        reach: &BalanceReach,
        resource_kind: Option<&str>,
    ) -> Result<Vec<BalanceRow>, TenancyError> {
        let orgs: Vec<uuid::Uuid> = reach.orgs.iter().map(|o| to_uuid(o.ulid())).collect();
        let teams: Vec<uuid::Uuid> = reach.teams.iter().map(|t| to_uuid(t.ulid())).collect();
        // A key's accounts belong to its lineage root; a membership's to the membership row. Both
        // are stored under the owner's id as text (ULID form), so the owners are read first.
        let owners = sqlx::query!(
            r#"SELECT 'membership' AS "kind!", id AS "id!" FROM memberships
                WHERE user_id = $1 AND ($2 OR org_id = ANY($3) OR team_id = ANY($4))
               UNION
               SELECT 'key', lineage_root_id FROM api_keys
                WHERE owner_user_id = $1 AND deleted_at IS NULL
                  AND ($2 OR org_id = ANY($3) OR team_id = ANY($4))"#,
            to_uuid(user.ulid()),
            reach.all,
            &orgs,
            &teams
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        let owned = |kind: &str| -> Vec<String> {
            owners
                .iter()
                .filter(|owner| owner.kind == kind)
                .map(|owner| from_uuid(owner.id).to_string())
                .collect()
        };
        let (memberships, keys) = (owned("membership"), owned("key"));
        let rows = sqlx::query!(
            r#"SELECT a.scope_kind, a.scope_id, a.resource_kind, a.resource_id::text AS resource_id,
                      a.period_type, a.period_start::text AS "period_start!",
                      a.hard_limit, a.soft_limit, a.settled, a.reserved, a.adjustments
                 FROM budget_accounts a
                WHERE (
                      (a.scope_kind = 'membership' AND a.scope_id = ANY($1))
                   OR (a.scope_kind = 'key' AND a.scope_id = ANY($2))
                      )
                  AND ($3::text IS NULL
                       OR ($3 = '-' AND a.resource_kind IS NULL) OR a.resource_kind = $3)
                  AND a.period_start = CASE a.period_type
                        WHEN 'day' THEN (now() AT TIME ZONE 'UTC')::date
                        WHEN 'week' THEN date_trunc('week', now() AT TIME ZONE 'UTC')::date
                        WHEN 'month' THEN date_trunc('month', now() AT TIME ZONE 'UTC')::date
                        ELSE DATE '1970-01-01' END
                ORDER BY a.scope_kind, a.scope_id, a.period_type, a.resource_kind NULLS FIRST"#,
            &memberships,
            &keys,
            resource_kind
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| BalanceRow {
                scope_kind: r.scope_kind,
                scope_id: r.scope_id,
                resource_kind: r.resource_kind,
                resource_id: r.resource_id,
                period: r.period_type,
                period_start: r.period_start,
                hard_limit: r.hard_limit.map(Money::new),
                soft_limit: r.soft_limit.map(Money::new),
                settled: Money::new(r.settled),
                reserved: Money::new(r.reserved),
                adjustments: Money::new(r.adjustments),
            })
            .collect())
    }
}
