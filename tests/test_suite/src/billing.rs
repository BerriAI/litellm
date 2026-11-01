//! Test-side fault injection on the billing ledger (plan D6). PostgreSQL time cannot be set in a
//! test, so a cross-period case moves an admitted operation into an earlier period instead.

use jiff::Timestamp;
use litellm_domain::ids::OperationId;
use litellm_domain::limits::account::{AccountKey, account_id};
use litellm_domain::limits::{BudgetPeriod, LimitScope, ScopeKind, period_start};
use litellm_domain::resource::{ResourceKind, ResourceRef};
use litellm_infra_postgres::ids::{from_uuid, to_uuid, ts_to_micros};
use sqlx::PgPool;
use sqlx::types::Uuid;

use crate::SupportError;

/// Moves an admitted operation to the period containing `to`: its `period_anchor` and
/// `event_at` become `to`, and each of its reservations moves from its account to the same
/// scope's account of the period containing `to` (created with the source account's limit
/// copies when missing, id per D4), carrying the reserved amount along. One transaction.
pub async fn backdate_admitted_operation(
    pool: &PgPool,
    op: OperationId,
    to: Timestamp,
) -> Result<(), SupportError> {
    let op_id = to_uuid(op.ulid());
    let mut tx = pool.begin().await?;
    let moved = sqlx::query!(
        "UPDATE billing_operations
            SET period_anchor = timestamptz 'epoch' + $2::bigint * interval '1 microsecond',
                event_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
          WHERE id = $1",
        op_id,
        ts_to_micros(to)
    )
    .execute(&mut *tx)
    .await?
    .rows_affected();
    if moved != 1 {
        return Err(SupportError::Fixture(format!("operation {op} not found")));
    }
    let held = sqlx::query!(
        "SELECT r.account_id, r.amount, a.scope_kind, a.scope_id, a.resource_kind, a.resource_id,
                a.period_type, a.hard_limit, a.soft_limit, a.policy_version
           FROM budget_reservations r JOIN budget_accounts a ON a.id = r.account_id
          WHERE r.operation_id = $1
          ORDER BY a.id
            FOR UPDATE OF a",
        op_id
    )
    .fetch_all(&mut *tx)
    .await?;
    for row in held {
        let scope = LimitScope {
            kind: parse::<ScopeKind>(&row.scope_kind)?,
            id: row.scope_id.clone(),
            resource: match (&row.resource_kind, row.resource_id) {
                (Some(kind), Some(id)) => Some(ResourceRef::from_parts(
                    parse::<ResourceKind>(kind)?,
                    from_uuid(id),
                )),
                _ => None,
            },
        };
        let period = parse::<BudgetPeriod>(&row.period_type)?;
        let start = period_start(period, to);
        let target = Uuid::from_bytes(account_id(&AccountKey {
            scope,
            period,
            period_start: start,
        }));
        if target == row.account_id {
            continue;
        }
        sqlx::query!(
            "INSERT INTO budget_accounts
               (id, scope_kind, scope_id, resource_kind, resource_id, period_type, period_start,
                hard_limit, soft_limit, policy_version)
             VALUES ($1, $2, $3, $4, $5, $6, $7::text::date, $8, $9, $10)
             ON CONFLICT (id) DO NOTHING",
            target,
            row.scope_kind,
            row.scope_id,
            row.resource_kind,
            row.resource_id,
            row.period_type,
            start.to_string(),
            row.hard_limit,
            row.soft_limit,
            row.policy_version
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "UPDATE budget_accounts
                SET reserved = reserved + CASE WHEN id = $2 THEN $3::numeric ELSE -$3::numeric END
              WHERE id IN ($1, $2)",
            row.account_id,
            target,
            row.amount
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "UPDATE budget_reservations SET account_id = $3
              WHERE operation_id = $1 AND account_id = $2",
            op_id,
            row.account_id,
            target
        )
        .execute(&mut *tx)
        .await?;
    }
    tx.commit().await?;
    Ok(())
}

fn parse<T: std::str::FromStr>(value: &str) -> Result<T, SupportError> {
    value
        .parse()
        .map_err(|_| SupportError::Fixture(format!("unreadable ledger value `{value}`")))
}
