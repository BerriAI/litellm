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

/// The reservation a legacy price-missing call is admitted at: settled at it (ruling 39), every
/// amount the ledger writes for the call is zero, as a settlement before ruling 39 wrote.
pub const LEGACY_PRICE_MISSING_BOUND: &str = "0";

/// Turns the settled `price_missing` operations `ops`, each admitted at
/// [`LEGACY_PRICE_MISSING_BOUND`], into legacy events: each settled at zero before ruling 39, the
/// only kind the price backfill handles (ruling 41). The settlement already wrote zero to the
/// operation, its spend event, the accounts and the rollups; what is left is the `settled_by`
/// evidence ruling 39 adds, which a legacy settlement never wrote. One statement per table, so a
/// mass fixture stays one transaction; refuses when any operation is not a zero reserved
/// settlement.
pub async fn as_legacy_zero_settled(
    pool: &PgPool,
    ops: &[OperationId],
) -> Result<(), SupportError> {
    let ids: Vec<Uuid> = ops.iter().map(|op| to_uuid(op.ulid())).collect();
    let mut tx = pool.begin().await?;
    let events = sqlx::query!(
        "UPDATE spend_events SET evidence = NULL
          WHERE operation_id = ANY($1) AND kind = 'usage' AND price_missing AND cost = 0
            AND evidence ->> 'settled_by' = 'price_missing_reserved'",
        &ids
    )
    .execute(&mut *tx)
    .await?
    .rows_affected();
    if usize::try_from(events).ok() != Some(ids.len()) {
        return Err(SupportError::Fixture(format!(
            "{events} of {} operations have a zero price_missing_reserved usage event",
            ids.len()
        )));
    }
    sqlx::query!(
        "UPDATE billing_operations SET evidence = NULL WHERE id = ANY($1)",
        &ids
    )
    .execute(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(())
}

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

/// What the `billing_probe` crash-point driver admits (plan D10): one primary operation of a new
/// request of the fixture tenant on `deployment` of `group`, with bound `bound` against a monthly
/// team budget of `team_budget`, priced under catalog version `catalog_version` (overrides
/// revision 0), leased for `lease_ttl_ms`. Ids are ULID strings, amounts decimal strings.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProbeFixture {
    pub org: String,
    pub team: String,
    pub key: String,
    pub group: String,
    pub deployment: String,
    pub catalog_version: String,
    pub team_budget: String,
    pub bound: String,
    pub lease_ttl_ms: u64,
}

/// Where `billing_probe` stops and waits to be killed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopAfter {
    /// The admission committed; nothing was dispatched.
    Reserved,
    /// The dispatch committed; the upstream call would be in flight.
    Dispatched,
    /// The upstream call completed (its usage printed as a `USAGE <json>` evidence line) and was
    /// not settled.
    UpstreamComplete,
}

impl StopAfter {
    pub fn name(self) -> &'static str {
        match self {
            StopAfter::Reserved => "reserved",
            StopAfter::Dispatched => "dispatched",
            StopAfter::UpstreamComplete => "upstream-complete",
        }
    }
}

impl std::str::FromStr for StopAfter {
    type Err = SupportError;

    fn from_str(s: &str) -> Result<StopAfter, SupportError> {
        [
            StopAfter::Reserved,
            StopAfter::Dispatched,
            StopAfter::UpstreamComplete,
        ]
        .into_iter()
        .find(|stop| stop.name() == s)
        .ok_or_else(|| SupportError::Fixture(format!("unknown stop point `{s}`")))
    }
}
