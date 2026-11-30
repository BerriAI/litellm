//! Current budget balances (design §8.11 `budget-balances`; plan P10 Task 13).

use litellm_domain::money::Money;
use litellm_ports::budgets::{BalanceRow, BudgetReadRepo};
use litellm_ports::tenancy::TenancyError;
use sqlx::PgPool;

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
    ) -> Result<Vec<BalanceRow>, TenancyError> {
        let rows = sqlx::query!(
            r#"SELECT scope_kind, scope_id, resource_kind, resource_id::text AS resource_id,
                      period_type, period_start::text AS "period_start!",
                      hard_limit, soft_limit, settled, reserved, adjustments
                 FROM budget_accounts
                WHERE scope_kind = $1 AND scope_id = $2
                  AND period_start = CASE period_type
                        WHEN 'day' THEN (now() AT TIME ZONE 'UTC')::date
                        WHEN 'week' THEN date_trunc('week', now() AT TIME ZONE 'UTC')::date
                        WHEN 'month' THEN date_trunc('month', now() AT TIME ZONE 'UTC')::date
                        ELSE DATE '1970-01-01' END
                ORDER BY period_type, resource_kind NULLS FIRST, resource_id"#,
            scope_kind,
            scope_id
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
