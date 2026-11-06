//! Price backfill over PostgreSQL (design §8.4.2.3, plan D37): `price_missing` usage events get a
//! `spend_adjustment` event once an override version prices their model. The original event is
//! never written again; `price_backfill_applied` holds the `(event, revision)` keys that make
//! every adjustment happen once, and `price_backfill_state` the last revision a run finished.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Duration;

use litellm_domain::billing::ChargePolicy;
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, EventId};
use litellm_domain::money::Money;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::billing::{
    AdjustmentItem, AppliedAdjustments, BackfillCandidate, EventCursor, LatestOverrides,
    PricingError, PricingRepo,
};
use litellm_ports::jobs::{JobError, LeaderLease};
use rust_decimal::Decimal;
use serde_json::Value;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::billing::{RollupKey, RollupSource, rollup_keys};
use crate::error::DbError;
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;

/// [`PricingRepo`] on the jobs pool.
#[derive(Debug, Clone)]
pub struct PgPricingRepo {
    pool: PgPool,
}

impl PgPricingRepo {
    pub fn new(pools: &PgPools) -> PgPricingRepo {
        PgPricingRepo {
            pool: pools.jobs().clone(),
        }
    }
}

fn persistence(e: impl std::fmt::Display) -> PricingError {
    PricingError::Persistence(e.to_string())
}

fn out_of_range(what: &'static str) -> PricingError {
    persistence(DbError::IntegerOutOfRange(what))
}

async fn fenced(conn: &mut PgConnection, lease: &LeaderLease) -> Result<(), PricingError> {
    fence(conn, lease).await.map_err(|e| match e {
        fenced @ JobError::Fenced { .. } => PricingError::Fenced(fenced),
        other => persistence(other),
    })
}

/// The model a wildcard deployment captured, when the event records it as `captured_model`, and
/// the detail without it.
fn split_captured(mut detail: Value) -> Result<(UsageDetail, Option<String>), PricingError> {
    let captured = detail
        .as_object_mut()
        .and_then(|fields| fields.remove("captured_model"))
        .and_then(|model| model.as_str().map(str::to_owned));
    let detail = serde_json::from_value(detail).map_err(persistence)?;
    Ok((detail, captured))
}

fn revision_to_db(revision: u64) -> Result<i64, PricingError> {
    i64::try_from(revision).map_err(|_| out_of_range("overrides_revision"))
}

impl PricingRepo for PgPricingRepo {
    async fn latest_overrides(&self) -> Result<Option<LatestOverrides>, PricingError> {
        let row = sqlx::query!(
            r#"SELECT v.revision, v.content, v.revision <= s.overrides_revision AS "finished!"
                 FROM price_override_versions v, price_backfill_state s
                WHERE s.id = 1
                  AND v.revision = (SELECT max(revision) FROM price_override_versions)"#
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?;
        row.map(|r| {
            Ok(LatestOverrides {
                revision: u64::try_from(r.revision).map_err(|_| out_of_range("revision"))?,
                content: r.content,
                finished: r.finished,
            })
        })
        .transpose()
    }

    async fn missing_since(
        &self,
        revision: u64,
        retention: Duration,
        after: Option<EventCursor>,
        limit: u32,
    ) -> Result<Vec<BackfillCandidate>, PricingError> {
        // A resolved event has no price lines (`row_cost`), so none of them is price_missing.
        let rows = sqlx::query!(
            r#"SELECT (extract(epoch FROM s.event_at) * 1000000)::bigint AS "event_at_us!",
                      s.event_id, s.detail, s.cost_breakdown, s.catalog_version_id,
                      s.overrides_revision, s.provider, d.upstream_model AS "upstream_model?",
                      COALESCE((SELECT sum(a.cost) FROM spend_events a
                                 WHERE a.event_at = s.event_at AND a.adjusts_event_id = s.event_id),
                               0) AS "adjusted!"
                 FROM spend_events s
                 LEFT JOIN deployments d ON d.id = s.deployment_id
                WHERE s.kind = 'usage' AND s.price_missing
                  AND s.event_at >= now() - $1::bigint * interval '1 microsecond'
                  AND ($2::bigint IS NULL
                       OR (s.event_at, s.event_id)
                          > (timestamptz 'epoch' + $2::bigint * interval '1 microsecond', $3::uuid))
                  AND NOT EXISTS (SELECT 1 FROM price_backfill_applied p
                                   WHERE p.adjusts_event_id = s.event_id
                                     AND p.overrides_revision = $4)
                ORDER BY s.event_at, s.event_id
                LIMIT $5"#,
            duration_to_micros(retention).map_err(persistence)?,
            after.map(|c| ts_to_micros(c.event_at)),
            after.map(|c| to_uuid(c.event_id.ulid())),
            revision_to_db(revision)?,
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                let breakdown: CostBreakdown =
                    serde_json::from_value(r.cost_breakdown).map_err(persistence)?;
                let (detail, captured_model) = split_captured(r.detail)?;
                Ok(BackfillCandidate {
                    at: EventCursor {
                        event_at: ts_from_micros(r.event_at_us).map_err(persistence)?,
                        event_id: EventId::new(from_uuid(r.event_id)),
                    },
                    detail,
                    missing: breakdown.price_missing,
                    price_version: PriceVersion {
                        catalog: CatalogVersionId::new(from_uuid(r.catalog_version_id)),
                        overrides: OverridesRevision(
                            u64::try_from(r.overrides_revision)
                                .map_err(|_| out_of_range("overrides_revision"))?,
                        ),
                    },
                    provider: r.provider,
                    upstream_model: r.upstream_model,
                    captured_model,
                    adjusted: Money::new(r.adjusted),
                })
            })
            .collect()
    }

    async fn apply_adjustments(
        &self,
        lease: &LeaderLease,
        revision: u64,
        items: Vec<AdjustmentItem>,
    ) -> Result<AppliedAdjustments, PricingError> {
        validate(&items)?;
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        match apply(&mut tx, lease, revision_to_db(revision)?, &items).await {
            Ok(applied) => {
                tx.commit().await.map_err(persistence)?;
                Ok(applied)
            }
            Err(e) => {
                tx.rollback().await.map_err(persistence)?;
                Err(e)
            }
        }
    }

    async fn mark_revision(&self, lease: &LeaderLease, revision: u64) -> Result<(), PricingError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        fenced(&mut tx, lease).await?;
        sqlx::query!(
            "UPDATE price_backfill_state SET overrides_revision = $1, updated_at = now()
              WHERE id = 1 AND overrides_revision < $1",
            revision_to_db(revision)?
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        tx.commit().await.map_err(persistence)
    }
}

/// Checks that the batch names each adjusted event once and adds a positive amount.
fn validate(items: &[AdjustmentItem]) -> Result<(), PricingError> {
    let mut adjusted = HashSet::new();
    for item in items {
        if !adjusted.insert(item.adjusts) {
            return Err(PricingError::InvalidBatch("an event is adjusted twice"));
        }
        if item.amount <= Money::ZERO {
            return Err(PricingError::InvalidBatch(
                "an adjustment adds a positive amount",
            ));
        }
    }
    Ok(())
}

/// The facts of an adjusted event the books follow.
struct Source {
    operation: Uuid,
    billable: bool,
    keys: Vec<RollupKey>,
}

/// `fence`, the idempotency keys, the adjusted events' sources, the account locks in id order,
/// then one statement for the accounts, the events and the rollups.
async fn apply(
    tx: &mut PgConnection,
    lease: &LeaderLease,
    revision: i64,
    items: &[AdjustmentItem],
) -> Result<AppliedAdjustments, PricingError> {
    fenced(tx, lease).await?;
    let recorded = record(tx, revision, items).await?;
    let kept: Vec<&AdjustmentItem> = items
        .iter()
        .filter(|item| recorded.contains(&to_uuid(item.adjusts.ulid())))
        .collect();
    let already_applied =
        u32::try_from(items.len() - kept.len()).map_err(|_| out_of_range("adjustment count"))?;
    let applied = u32::try_from(kept.len()).map_err(|_| out_of_range("adjustment count"))?;
    if kept.is_empty() {
        return Ok(AppliedAdjustments {
            applied,
            already_applied,
        });
    }
    let sources = sources(tx, &kept).await?;
    let accounts = lock_accounts(tx, &kept, &sources).await?;
    write(tx, revision, &kept, &sources, &accounts).await?;
    Ok(AppliedAdjustments {
        applied,
        already_applied,
    })
}

/// Records `(adjusts, revision)` for every item, in event order so that concurrent batches queue
/// on the unique index in one order; the events recorded now (the others were recorded before).
async fn record(
    tx: &mut PgConnection,
    revision: i64,
    items: &[AdjustmentItem],
) -> Result<HashSet<Uuid>, PricingError> {
    let adjusts: Vec<Uuid> = items.iter().map(|i| to_uuid(i.adjusts.ulid())).collect();
    let adjustments: Vec<Uuid> = items.iter().map(|i| to_uuid(i.event_id.ulid())).collect();
    let recorded = sqlx::query_scalar!(
        r#"INSERT INTO price_backfill_applied (adjusts_event_id, overrides_revision,
                                               adjustment_event_id)
           SELECT i.adjusts, $1, i.adjustment
             FROM unnest($2::uuid[], $3::uuid[]) AS i(adjusts, adjustment)
            ORDER BY i.adjusts
           ON CONFLICT (adjusts_event_id, overrides_revision) DO NOTHING
           RETURNING adjusts_event_id"#,
        revision,
        &adjusts,
        &adjustments
    )
    .fetch_all(&mut *tx)
    .await
    .map_err(persistence)?;
    Ok(recorded.into_iter().collect())
}

async fn sources(
    tx: &mut PgConnection,
    kept: &[&AdjustmentItem],
) -> Result<HashMap<Uuid, Source>, PricingError> {
    let at: Vec<i64> = kept.iter().map(|i| ts_to_micros(i.event_at)).collect();
    let ids: Vec<Uuid> = kept.iter().map(|i| to_uuid(i.adjusts.ulid())).collect();
    let rows = sqlx::query!(
        r#"SELECT s.event_id, s.operation_id, s.charge_policy, s.resource_kind, s.resource_id,
                  s.provider, (extract(epoch FROM s.event_at) * 1000000)::bigint AS "event_at_us!",
                  o.team_id, o.org_id, o.key_id, o.project_id, o.membership_id, o.end_user_id,
                  o.tag_ids
             FROM unnest($1::bigint[], $2::uuid[]) AS k(event_at_us, event_id)
             JOIN spend_events s
               ON s.event_at = timestamptz 'epoch' + k.event_at_us * interval '1 microsecond'
              AND s.event_id = k.event_id
             JOIN billing_operations o ON o.id = s.operation_id
            WHERE s.kind = 'usage'"#,
        &at,
        &ids
    )
    .fetch_all(&mut *tx)
    .await
    .map_err(persistence)?;
    if rows.len() != kept.len() {
        return Err(PricingError::InvalidBatch(
            "an adjusted event or its operation no longer exists",
        ));
    }
    rows.into_iter()
        .map(|r| {
            let billable = if r.charge_policy == ChargePolicy::Billable.name() {
                true
            } else if r.charge_policy == ChargePolicy::MeteredOnly.name() {
                false
            } else {
                return Err(persistence(DbError::Unreadable {
                    column: "spend_events.charge_policy",
                    value: r.charge_policy,
                }));
            };
            let keys = rollup_keys(&RollupSource {
                team: r.team_id,
                org: r.org_id,
                key: r.key_id,
                project: r.project_id,
                membership: r.membership_id,
                end_user: r.end_user_id,
                tags: &r.tag_ids,
                resource_kind: &r.resource_kind,
                resource_id: r.resource_id,
                provider: r.provider.as_deref(),
                event_at: ts_from_micros(r.event_at_us).map_err(persistence)?,
            });
            Ok((
                r.event_id,
                Source {
                    operation: r.operation_id,
                    billable,
                    keys,
                },
            ))
        })
        .collect()
}

fn add(a: Decimal, b: Decimal) -> Result<Decimal, PricingError> {
    a.checked_add(b)
        .ok_or_else(|| persistence("adjustment amount overflow"))
}

/// Locks, in account id order, the accounts holding the adjusted operations' settled
/// reservations and returns the amount each takes. An operation without a settled reservation
/// (metered only) takes none.
async fn lock_accounts(
    tx: &mut PgConnection,
    kept: &[&AdjustmentItem],
    sources: &HashMap<Uuid, Source>,
) -> Result<BTreeMap<Uuid, Decimal>, PricingError> {
    let mut amounts: HashMap<Uuid, Decimal> = HashMap::new();
    for item in kept {
        let source =
            sources
                .get(&to_uuid(item.adjusts.ulid()))
                .ok_or(PricingError::InvalidBatch(
                    "an adjusted event has no source",
                ))?;
        amounts.insert(source.operation, item.amount.amount());
    }
    let operations: Vec<Uuid> = amounts.keys().copied().collect();
    let held = sqlx::query!(
        r#"SELECT a.id AS account_id, r.operation_id
             FROM budget_reservations r
             JOIN budget_accounts a ON a.id = r.account_id
            WHERE r.operation_id = ANY($1) AND r.state = 'settled'
            ORDER BY a.id, r.operation_id
              FOR UPDATE OF a"#,
        &operations
    )
    .fetch_all(&mut *tx)
    .await
    .map_err(persistence)?;
    let mut accounts = BTreeMap::new();
    for row in held {
        let amount = amounts
            .get(&row.operation_id)
            .copied()
            .ok_or_else(|| persistence("a reservation of an unknown operation was locked"))?;
        let total = accounts.entry(row.account_id).or_insert(Decimal::ZERO);
        *total = add(*total, amount)?;
    }
    Ok(accounts)
}

/// Adds each rollup row's amount to `cost`, or to `metered_only_cost` for a metered-only call.
fn rollup_deltas(
    kept: &[&AdjustmentItem],
    sources: &HashMap<Uuid, Source>,
) -> Result<BTreeMap<RollupKey, (Decimal, Decimal)>, PricingError> {
    let mut rollups: BTreeMap<RollupKey, (Decimal, Decimal)> = BTreeMap::new();
    for item in kept {
        let source =
            sources
                .get(&to_uuid(item.adjusts.ulid()))
                .ok_or(PricingError::InvalidBatch(
                    "an adjusted event has no source",
                ))?;
        for key in &source.keys {
            let (cost, metered_only) = rollups
                .entry(key.clone())
                .or_insert((Decimal::ZERO, Decimal::ZERO));
            let column = if source.billable { cost } else { metered_only };
            *column = add(*column, item.amount.amount())?;
        }
    }
    Ok(rollups)
}

async fn write(
    tx: &mut PgConnection,
    revision: i64,
    kept: &[&AdjustmentItem],
    sources: &HashMap<Uuid, Source>,
    accounts: &BTreeMap<Uuid, Decimal>,
) -> Result<(), PricingError> {
    let account_ids: Vec<Uuid> = accounts.keys().copied().collect();
    let account_amounts: Vec<Decimal> = accounts.values().copied().collect();
    let at: Vec<i64> = kept.iter().map(|i| ts_to_micros(i.event_at)).collect();
    let adjusts: Vec<Uuid> = kept.iter().map(|i| to_uuid(i.adjusts.ulid())).collect();
    let ids: Vec<Uuid> = kept.iter().map(|i| to_uuid(i.event_id.ulid())).collect();
    let amounts: Vec<Decimal> = kept.iter().map(|i| i.amount.amount()).collect();
    let breakdowns = kept
        .iter()
        .map(|i| serde_json::to_value(&i.breakdown))
        .collect::<Result<Vec<Value>, _>>()
        .map_err(persistence)?;
    let incomplete: Vec<bool> = kept.iter().map(|i| !i.breakdown.is_complete()).collect();
    let rollups = rollup_deltas(kept, sources)?;
    let scope_type: Vec<String> = rollups.keys().map(|k| k.scope_type.to_owned()).collect();
    let scope_id: Vec<String> = rollups.keys().map(|k| k.scope_id.clone()).collect();
    let period_type: Vec<String> = rollups.keys().map(|k| k.period_type.to_owned()).collect();
    let period_start: Vec<String> = rollups.keys().map(|k| k.period_start.clone()).collect();
    let resource_kind: Vec<String> = rollups.keys().map(|k| k.resource_kind.clone()).collect();
    let resource_id: Vec<Uuid> = rollups.keys().map(|k| k.resource_id).collect();
    let provider: Vec<String> = rollups.keys().map(|k| k.provider.clone()).collect();
    let cost: Vec<Decimal> = rollups.values().map(|d| d.0).collect();
    let metered_only: Vec<Decimal> = rollups.values().map(|d| d.1).collect();
    let written = sqlx::query!(
        r#"WITH acc AS (
             UPDATE budget_accounts a
                SET settled = a.settled + d.amount, updated_at = clock_timestamp()
               FROM unnest($1::uuid[], $2::numeric[]) AS d(id, amount)
              WHERE a.id = d.id
             RETURNING a.id),
           ev AS (
             INSERT INTO spend_events
               (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot,
                role, attached_role, origin, parent_operation_id, parent_request_id, org_id,
                team_id, project_id, key_id, user_id, end_user_id, tags, resource_kind,
                resource_id, deployment_id, provider, charge_policy, settlement_basis, status,
                catalog_version_id, overrides_revision, cost, price_missing, detail,
                cost_breakdown, evidence, credential_source, controls_used, kind,
                adjusts_event_id, requested_group_id, served_group_id, cache_hit, mock,
                routing_decision)
             SELECT s.event_at, d.event_id, s.operation_id, s.request_id, s.attempt_index,
                    s.part_index, s.slot, s.role, s.attached_role, s.origin,
                    s.parent_operation_id, s.parent_request_id, s.org_id, s.team_id,
                    s.project_id, s.key_id, s.user_id, s.end_user_id, s.tags, s.resource_kind,
                    s.resource_id, s.deployment_id, s.provider, s.charge_policy,
                    s.settlement_basis, s.status, s.catalog_version_id, $3::bigint, d.amount,
                    d.price_missing, s.detail, d.breakdown, NULL::jsonb, s.credential_source,
                    s.controls_used, 'spend_adjustment', s.event_id, s.requested_group_id,
                    s.served_group_id, false, false, s.routing_decision
               FROM unnest($4::bigint[], $5::uuid[], $6::uuid[], $7::numeric[], $8::jsonb[],
                           $9::bool[])
                    AS d(event_at_us, adjusts, event_id, amount, breakdown, price_missing)
               JOIN spend_events s
                 ON s.event_at = timestamptz 'epoch' + d.event_at_us * interval '1 microsecond'
                AND s.event_id = d.adjusts
              WHERE s.kind = 'usage'
             RETURNING 1 AS one),
           ru AS (
             INSERT INTO spend_rollups
               (scope_type, scope_id, period_type, period_start, resource_kind, resource_id,
                provider, cost, metered_only_cost)
             SELECT k.scope_type, k.scope_id, k.period_type, k.period_start::date,
                    k.resource_kind, k.resource_id, k.provider, k.cost, k.metered_only_cost
               FROM unnest($10::text[], $11::text[], $12::text[], $13::text[], $14::text[],
                           $15::uuid[], $16::text[], $17::numeric[], $18::numeric[])
                    AS k(scope_type, scope_id, period_type, period_start, resource_kind,
                         resource_id, provider, cost, metered_only_cost)
              ORDER BY k.scope_type, k.scope_id, k.period_type, k.period_start::date,
                       k.resource_kind, k.resource_id, k.provider
             ON CONFLICT (scope_type, scope_id, period_type, period_start, resource_kind,
                          resource_id, provider)
             DO UPDATE SET cost = spend_rollups.cost + EXCLUDED.cost,
                           metered_only_cost = spend_rollups.metered_only_cost
                                               + EXCLUDED.metered_only_cost
             RETURNING 1 AS one)
           SELECT (SELECT count(*) FROM acc) AS "accounts!",
                  (SELECT count(*) FROM ev) AS "events!",
                  (SELECT count(*) FROM ru) AS "rollups!""#,
        &account_ids,
        &account_amounts,
        revision,
        &at,
        &adjusts,
        &ids,
        &amounts,
        &breakdowns,
        &incomplete,
        &scope_type,
        &scope_id,
        &period_type,
        &period_start,
        &resource_kind,
        &resource_id,
        &provider,
        &cost,
        &metered_only
    )
    .fetch_one(&mut *tx)
    .await
    .map_err(persistence)?;
    let expected = [account_ids.len(), kept.len(), scope_type.len()];
    let wrote = [written.accounts, written.events, written.rollups]
        .map(|count| usize::try_from(count).unwrap_or(usize::MAX));
    if wrote == expected {
        Ok(())
    } else {
        Err(persistence(format!(
            "adjustments wrote {wrote:?} account, event and rollup rows, expected {expected:?}"
        )))
    }
}
