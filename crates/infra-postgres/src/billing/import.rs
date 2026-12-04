//! The ledger import transaction (design §8.7, §13.1): one settled operation with its spend
//! event, written idempotently by the original `operation_id` and `event_id`.
//!
//! One transaction per record: the operation (already settled), the spend event, the rollup rows
//! of D22 (the keys and token columns the settlement path uses) and the `settled` amount of the
//! budget accounts of the operation's owners, then the `billing.import` audit row. A record whose
//! keys are taken by other content writes nothing but the audit row. Accounts and rollups are
//! never touched by a repeat: the existing row decides before any write.

use std::collections::BTreeMap;

use litellm_domain::billing::{ChargePolicy, OperationRole, SettlementBasis, Slot, UsageOrigin};
use litellm_domain::ids::{EventId, OperationId, RequestId};
use litellm_domain::limits::{BudgetPeriod, period_start};
use litellm_domain::resource::{ResourceKind, ResourceRef};
use litellm_domain::usage::event::{UsageEvent, UsageEventStatus};
use litellm_ports::billing_import::{
    BillingImportRepo, ImportConflict, ImportError, ImportOutcome, ImportedOperation, ImportedScope,
};
use litellm_ports::tenancy::AuditEntry;
use rust_decimal::Decimal;
use serde_json::json;
use sqlx::{Postgres, Transaction};
use uuid::Uuid;

use super::PgBillingRepo;
use super::settle::{RollupKey, RollupSource, group_columns, rollup_keys, token_columns};
use crate::ids::{to_uuid, ts_to_micros};
use crate::tenancy::{Audited, write_audit_details};

/// `CHECK` and numeric-range violations: the record carries a value the schema cannot store.
const SQLSTATE_FOREIGN_KEY: &str = "23503";
const SQLSTATE_CHECK: &str = "23514";
const SQLSTATE_NUMERIC_RANGE: &str = "22003";

/// The stored row that shares a key with the record.
struct Existing {
    id: Uuid,
    request_id: Uuid,
    attempt_index: i32,
    part_index: i64,
    slot: i32,
    event_id: Uuid,
    state: String,
    settlement_basis: Option<String>,
    settled_amount: Option<Decimal>,
    charge_policy: String,
    origin: String,
    settlement_contract: String,
    role: String,
    attached_role: Option<String>,
    org_id: Uuid,
    team_id: Uuid,
    project_id: Option<Uuid>,
    key_id: Option<Uuid>,
    user_id: Option<Uuid>,
    end_user_id: Option<Uuid>,
    membership_id: Option<Uuid>,
    tag_ids: Vec<Uuid>,
    resource_kind: String,
    resource_id: Uuid,
    deployment_id: Option<Uuid>,
    provider: Option<String>,
    catalog_version_id: Uuid,
    overrides_revision: i64,
    upper_bound: Decimal,
    event_at_us: i64,
    period_anchor_us: i64,
}

fn failure(error: impl std::fmt::Display) -> ImportError {
    ImportError::Persistence(error.to_string())
}

/// The error of a write: a missing referenced row and an out-of-range value are the record's
/// fault, anything else is storage trouble.
fn write_failure(error: sqlx::Error) -> ImportError {
    if let sqlx::Error::Database(db) = &error {
        match db.code().as_deref() {
            Some(SQLSTATE_FOREIGN_KEY) => {
                return ImportError::UnknownReference("team, deployment or price version");
            }
            Some(SQLSTATE_CHECK | SQLSTATE_NUMERIC_RANGE) => {
                return ImportError::Rejected("a value is outside what the ledger stores");
            }
            _ => {}
        }
    }
    failure(error)
}

/// The fields every key owner compares: the record and the stored row describe one operation.
fn same_content(row: &Existing, item: &ImportedOperation) -> bool {
    row.id == to_uuid(item.operation_id.ulid())
        && row.event_id == to_uuid(item.event_id.ulid())
        && row.request_id == to_uuid(item.request_id.ulid())
        && row.attempt_index == i32::from(item.attempt_index)
        && row.part_index == i64::from(item.part_index)
        && row.slot == i32::from(item.slot)
        && row.state == "settled"
        && row.settlement_basis == item.settlement_basis
        && row.settled_amount == Some(item.amount.amount())
        && row.charge_policy == item.charge_policy
        && row.origin == item.origin
        && row.settlement_contract == item.settlement_contract
        && row.role == item.role
        && row.attached_role == item.attached_role
        && row.org_id == to_uuid(item.org.ulid())
        && row.team_id == to_uuid(item.team.ulid())
        && row.project_id == item.project.map(|id| to_uuid(id.ulid()))
        && row.key_id == item.key.map(|id| to_uuid(id.ulid()))
        && row.user_id == item.user.map(|id| to_uuid(id.ulid()))
        && row.end_user_id == item.end_user.map(|id| to_uuid(id.ulid()))
        && row.membership_id == item.membership.map(|id| to_uuid(id.ulid()))
        && row.tag_ids == tag_ids(item)
        && row.resource_kind == item.resource_kind
        && row.resource_id == to_uuid(item.resource_id)
        && row.deployment_id == item.deployment.map(|id| to_uuid(id.ulid()))
        && row.provider == item.provider
        && row.catalog_version_id == to_uuid(item.price_version.catalog.ulid())
        && i64::try_from(item.price_version.overrides.0).is_ok_and(|o| o == row.overrides_revision)
        && row.upper_bound == item.upper_bound.amount()
        && row.event_at_us == ts_to_micros(item.event_at)
        && row.period_anchor_us == ts_to_micros(item.period_anchor)
}

fn tag_ids(item: &ImportedOperation) -> Vec<Uuid> {
    item.tags.iter().map(|t| to_uuid(t.id.ulid())).collect()
}

/// The `spend_rollups` rows the record adds to, with their deltas (the settlement path's rule:
/// a billable amount goes to `cost`, a metered-only one to `metered_only_cost`; only a
/// user-originated operation counts as a request).
fn rollup_rows(
    item: &ImportedOperation,
    charge: ChargePolicy,
    origin: UsageOrigin,
) -> Result<BTreeMap<RollupKey, Delta>, ImportError> {
    let tokens = item
        .detail
        .usage()
        .map(token_columns)
        .transpose()
        .map_err(failure)?
        .unwrap_or_default();
    let amount = item.amount.amount();
    let (cost, metered_only_cost) = match charge {
        ChargePolicy::Billable => (amount, Decimal::ZERO),
        ChargePolicy::MeteredOnly => (Decimal::ZERO, amount),
    };
    let tag_ids = tag_ids(item);
    let provider = item.provider.as_deref();
    let kind = item.resource_kind.as_str();
    let source = RollupSource {
        team: to_uuid(item.team.ulid()),
        org: to_uuid(item.org.ulid()),
        key: item.key.map(|id| to_uuid(id.ulid())),
        project: item.project.map(|id| to_uuid(id.ulid())),
        membership: item.membership.map(|id| to_uuid(id.ulid())),
        end_user: item.end_user.map(|id| to_uuid(id.ulid())),
        tags: &tag_ids,
        resource_kind: kind,
        resource_id: to_uuid(item.resource_id),
        provider,
        event_at: item.event_at,
    };
    Ok(rollup_keys(&source)
        .into_iter()
        .map(|key| {
            (
                key,
                Delta {
                    cost,
                    metered_only_cost,
                    input_tokens: tokens.input,
                    output_tokens: tokens.output,
                    cache_read_tokens: tokens.cache_read,
                    cache_write_tokens: tokens.cache_write,
                    requests: i64::from(origin.counts_as_request()),
                },
            )
        })
        .collect())
}

struct Delta {
    cost: Decimal,
    metered_only_cost: Decimal,
    input_tokens: i64,
    output_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
    requests: i64,
}

/// The `(scope_kind, scope_id)` pairs of the operation's owners: the budgets an admission of it
/// would have held.
fn owner_scopes(item: &ImportedOperation) -> (Vec<String>, Vec<String>) {
    let mut kinds = vec!["team", "org"];
    let mut ids = vec![item.team.to_string(), item.org.to_string()];
    for (kind, id) in [
        ("key", item.key.map(|id| id.to_string())),
        ("project", item.project.map(|id| id.to_string())),
        ("membership", item.membership.map(|id| id.to_string())),
        ("end_user", item.end_user.map(|id| id.to_string())),
    ] {
        if let Some(id) = id {
            kinds.push(kind);
            ids.push(id);
        }
    }
    for tag in &item.tags {
        kinds.push("tag");
        ids.push(tag.id.to_string());
    }
    for scope in &item.extra_scopes {
        kinds.push(scope.kind.as_str());
        ids.push(scope.id.clone());
    }
    (kinds.into_iter().map(str::to_owned).collect(), ids)
}

impl BillingImportRepo for PgBillingRepo {
    async fn import_operation(
        &self,
        audit: &AuditEntry,
        item: &ImportedOperation,
    ) -> Result<ImportOutcome, ImportError> {
        let mut tx = self.jobs.begin().await.map_err(failure)?;
        let outcome = match write(&mut tx, item).await {
            Ok(outcome) => outcome,
            Err(error) => {
                tx.rollback().await.map_err(failure)?;
                return Err(error);
            }
        };
        let label = match &outcome {
            ImportOutcome::Imported => "imported",
            ImportOutcome::AlreadyImported => "already_imported",
            ImportOutcome::Conflict(conflict) => conflict.code(),
        };
        let what = Audited {
            action: "billing.import",
            target_kind: "billing_operation",
            target_id: item.operation_id.to_string(),
            org: Some(item.org),
            team: Some(item.team),
        };
        let details = json!({
            "outcome": label,
            "event_id": item.event_id.to_string(),
            "request_id": item.request_id.to_string(),
            "amount": item.amount.amount().to_string(),
        });
        write_audit_details(&mut tx, audit, what, &details)
            .await
            .map_err(failure)?;
        tx.commit().await.map_err(failure)?;
        Ok(outcome)
    }

    async fn active_platform_admin(
        &self,
        email: &str,
    ) -> Result<Option<litellm_domain::ids::UserId>, ImportError> {
        let id = sqlx::query_scalar!(
            "SELECT id FROM users
              WHERE lower(email) = lower($1) AND deleted_at IS NULL AND status = 'active'
                AND platform_role = 'platform_admin'",
            email
        )
        .fetch_optional(&self.jobs)
        .await
        .map_err(failure)?;
        Ok(id.map(|id| litellm_domain::ids::UserId::new(crate::ids::from_uuid(id))))
    }
}

/// Everything but the audit row: the existing-row decision and, for a new record, the writes.
async fn write(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
) -> Result<ImportOutcome, ImportError> {
    let id = to_uuid(item.operation_id.ulid());
    sqlx::query_scalar!(
        r#"SELECT 1 AS "one!" FROM (SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))) AS l"#,
        id.to_string()
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(failure)?;
    if let Some(outcome) = decided_by_existing(tx, item).await? {
        return Ok(outcome);
    }
    require_partition(tx, item).await?;
    require_scopes(tx, item).await?;
    insert_operation(tx, item).await?;
    insert_spend_event(tx, item).await?;
    insert_record_digest(tx, item).await?;
    let charge = item
        .charge_policy
        .parse::<ChargePolicy>()
        .map_err(|_| ImportError::Rejected("charge_policy is not a charge policy"))?;
    let origin = item
        .origin
        .parse::<UsageOrigin>()
        .map_err(|_| ImportError::Rejected("origin is not a usage origin"))?;
    add_rollups(tx, &rollup_rows(item, charge, origin)?).await?;
    if charge.counts_toward_budget() {
        add_to_accounts(tx, item).await?;
    }
    insert_usage_event(tx, item, charge, origin).await?;
    Ok(ImportOutcome::Imported)
}

/// `Some` when a stored row or tombstone already answers: the same content is
/// `AlreadyImported`, other content a `Conflict`.
async fn decided_by_existing(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
) -> Result<Option<ImportOutcome>, ImportError> {
    let id = to_uuid(item.operation_id.ulid());
    let rows = sqlx::query_as!(
        Existing,
        r#"SELECT o.id, o.request_id, o.attempt_index, o.part_index, o.slot, o.event_id, o.state,
                  o.settlement_basis, o.settled_amount, o.charge_policy, o.origin,
                  o.settlement_contract, o.role, o.attached_role, o.org_id, o.team_id,
                  o.project_id, o.key_id, o.user_id, o.end_user_id, o.membership_id, o.tag_ids,
                  o.resource_kind, o.resource_id, o.deployment_id, o.provider,
                  o.catalog_version_id, o.overrides_revision, o.upper_bound,
                  (extract(epoch FROM o.event_at) * 1000000)::bigint AS "event_at_us!",
                  (extract(epoch FROM o.period_anchor) * 1000000)::bigint AS "period_anchor_us!"
             FROM billing_operations o
            WHERE o.id = $1 OR o.event_id = $2
               OR (o.request_id = $3 AND o.attempt_index = $4 AND o.part_index = $5
                   AND o.slot = $6)
            ORDER BY o.id
              FOR UPDATE OF o"#,
        id,
        to_uuid(item.event_id.ulid()),
        to_uuid(item.request_id.ulid()),
        i32::from(item.attempt_index),
        i64::from(item.part_index),
        i32::from(item.slot)
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(failure)?;
    if let Some(own) = rows.iter().find(|row| row.id == id) {
        // The record's own operation: identical content is a repeat, anything else a conflict
        // (the stored row is never overwritten).
        // The digest covers what the operation row cannot hold (the extra scopes); an operation
        // settled by the gateway itself has none and is compared by its row alone.
        let stored = sqlx::query_scalar!(
            "SELECT record_sha256 FROM billing_import_records WHERE operation_id = $1",
            id
        )
        .fetch_optional(&mut **tx)
        .await
        .map_err(failure)?;
        let digest_matches = match stored {
            Some(stored) => stored == item.digest().map_err(failure)?,
            None => true,
        };
        return Ok(Some(if same_content(own, item) && digest_matches {
            ImportOutcome::AlreadyImported
        } else {
            ImportOutcome::Conflict(ImportConflict::OperationContent)
        }));
    }
    if let Some(other) = rows.first() {
        let conflict = if other.event_id == to_uuid(item.event_id.ulid()) {
            ImportConflict::EventId
        } else {
            ImportConflict::RequestKey
        };
        return Ok(Some(ImportOutcome::Conflict(conflict)));
    }
    let tombstone = sqlx::query!(
        "SELECT final_state, settled_amount FROM billing_operation_tombstones
          WHERE operation_id = $1",
        id
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(failure)?;
    Ok(tombstone.map(|t| {
        if t.final_state == "settled" && t.settled_amount == Some(item.amount.amount()) {
            ImportOutcome::AlreadyImported
        } else {
            ImportOutcome::Conflict(ImportConflict::OperationContent)
        }
    }))
}

async fn insert_operation(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
) -> Result<(), ImportError> {
    let tags: Vec<String> = item.tags.iter().map(|t| t.name.clone()).collect();
    let overrides = i64::try_from(item.price_version.overrides.0)
        .map_err(|_| ImportError::Rejected("the overrides revision is out of range"))?;
    let bound_units = serde_json::to_value(&item.bound_units).map_err(failure)?;
    sqlx::query!(
        r#"INSERT INTO billing_operations
             (id, request_id, attempt_index, part_index, slot, role, attached_role,
              parent_operation_id, charge_policy, origin, settlement_contract, state,
              settlement_basis, resolved_by_resolution, org_id, team_id, project_id, key_id,
              user_id, end_user_id, membership_id, tags, tag_ids, resource_kind, resource_id,
              deployment_id, provider, catalog_version_id, overrides_revision, upper_bound,
              bound_units, period_anchor, event_id, event_at, terminal_at, settled_amount,
              evidence)
           VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, 'settled', $12, $13, $14, $15,
                   $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27, $28, $29, $30,
                   timestamptz 'epoch' + $31::bigint * interval '1 microsecond', $32,
                   timestamptz 'epoch' + $33::bigint * interval '1 microsecond',
                   timestamptz 'epoch' + $34::bigint * interval '1 microsecond', $35, $36)"#,
        to_uuid(item.operation_id.ulid()),
        to_uuid(item.request_id.ulid()),
        i32::from(item.attempt_index),
        i64::from(item.part_index),
        i32::from(item.slot),
        item.role,
        item.attached_role,
        item.parent_operation_id.map(|id| to_uuid(id.ulid())),
        item.charge_policy,
        item.origin,
        item.settlement_contract,
        item.settlement_basis,
        item.status == "resolved",
        to_uuid(item.org.ulid()),
        to_uuid(item.team.ulid()),
        item.project.map(|id| to_uuid(id.ulid())),
        item.key.map(|id| to_uuid(id.ulid())),
        item.user.map(|id| to_uuid(id.ulid())),
        item.end_user.map(|id| to_uuid(id.ulid())),
        item.membership.map(|id| to_uuid(id.ulid())),
        &tags,
        &tag_ids(item),
        item.resource_kind,
        to_uuid(item.resource_id),
        item.deployment.map(|id| to_uuid(id.ulid())),
        item.provider,
        to_uuid(item.price_version.catalog.ulid()),
        overrides,
        item.upper_bound.amount(),
        bound_units,
        ts_to_micros(item.period_anchor),
        to_uuid(item.event_id.ulid()),
        ts_to_micros(item.event_at),
        ts_to_micros(item.terminal_at),
        item.amount.amount(),
        item.evidence
    )
    .execute(&mut **tx)
    .await
    .map_err(write_failure)?;
    Ok(())
}

async fn insert_spend_event(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
) -> Result<(), ImportError> {
    let tags: Vec<String> = item.tags.iter().map(|t| t.name.clone()).collect();
    let overrides = i64::try_from(item.price_version.overrides.0)
        .map_err(|_| ImportError::Rejected("the overrides revision is out of range"))?;
    let detail = serde_json::to_value(&item.detail).map_err(failure)?;
    let breakdown = serde_json::to_value(&item.cost).map_err(failure)?;
    let (requested_group, served_group, cache_hit) = group_columns(&item.detail);
    sqlx::query!(
        r#"INSERT INTO spend_events
             (event_at, event_id, operation_id, request_id, attempt_index, part_index, slot,
              role, attached_role, origin, parent_operation_id, parent_request_id, org_id,
              team_id, project_id, key_id, user_id, end_user_id, tags, resource_kind,
              resource_id, deployment_id, provider, charge_policy, settlement_basis, status,
              catalog_version_id, overrides_revision, cost, price_missing, detail,
              cost_breakdown, evidence, requested_group_id, served_group_id, cache_hit)
           SELECT timestamptz 'epoch' + $1::bigint * interval '1 microsecond', $2, $3, $4, $5,
                  $6, $7, $8, $9, $10, $11,
                  (SELECT p.request_id FROM billing_operations p WHERE p.id = $11::uuid),
                  $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26,
                  $27, $28, $29, $30, $31, $32, $33, $34, $35"#,
        ts_to_micros(item.event_at),
        to_uuid(item.event_id.ulid()),
        to_uuid(item.operation_id.ulid()),
        to_uuid(item.request_id.ulid()),
        i32::from(item.attempt_index),
        i64::from(item.part_index),
        i32::from(item.slot),
        item.role,
        item.attached_role,
        item.origin,
        item.parent_operation_id.map(|id| to_uuid(id.ulid())),
        to_uuid(item.org.ulid()),
        to_uuid(item.team.ulid()),
        item.project.map(|id| to_uuid(id.ulid())),
        item.key.map(|id| to_uuid(id.ulid())),
        item.user.map(|id| to_uuid(id.ulid())),
        item.end_user.map(|id| to_uuid(id.ulid())),
        &tags,
        item.resource_kind,
        to_uuid(item.resource_id),
        item.deployment.map(|id| to_uuid(id.ulid())),
        item.provider,
        item.charge_policy,
        item.settlement_basis,
        item.status,
        to_uuid(item.price_version.catalog.ulid()),
        overrides,
        item.amount.amount(),
        !item.cost.is_complete(),
        detail,
        breakdown,
        item.evidence,
        requested_group,
        served_group,
        cache_hit
    )
    .execute(&mut **tx)
    .await
    .map_err(write_failure)?;
    Ok(())
}

/// The rollup rows, upserted in primary-key order (D22) so that concurrent writers lock them in
/// one order.
async fn add_rollups(
    tx: &mut Transaction<'static, Postgres>,
    rows: &BTreeMap<RollupKey, Delta>,
) -> Result<(), ImportError> {
    let mut scope_types = Vec::new();
    let mut scope_ids = Vec::new();
    let mut period_types = Vec::new();
    let mut period_starts = Vec::new();
    let mut resource_kinds = Vec::new();
    let mut resource_ids = Vec::new();
    let mut providers = Vec::new();
    let mut costs = Vec::new();
    let mut metered = Vec::new();
    let (mut input, mut output, mut cache_read, mut cache_write, mut requests) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (key, delta) in rows {
        scope_types.push(key.scope_type.to_owned());
        scope_ids.push(key.scope_id.clone());
        period_types.push(key.period_type.to_owned());
        period_starts.push(key.period_start.clone());
        resource_kinds.push(key.resource_kind.clone());
        resource_ids.push(key.resource_id);
        providers.push(key.provider.clone());
        costs.push(delta.cost);
        metered.push(delta.metered_only_cost);
        input.push(delta.input_tokens);
        output.push(delta.output_tokens);
        cache_read.push(delta.cache_read_tokens);
        cache_write.push(delta.cache_write_tokens);
        requests.push(delta.requests);
    }
    sqlx::query!(
        r#"INSERT INTO spend_rollups
             (scope_type, scope_id, period_type, period_start, resource_kind, resource_id,
              provider, cost, metered_only_cost, input_tokens, output_tokens,
              cache_read_tokens, cache_write_tokens, requests)
           SELECT k.scope_type, k.scope_id, k.period_type, k.period_start::date, k.resource_kind,
                  k.resource_id, k.provider, k.cost, k.metered_only_cost, k.input_tokens,
                  k.output_tokens, k.cache_read_tokens, k.cache_write_tokens, k.requests
             FROM unnest($1::text[], $2::text[], $3::text[], $4::text[], $5::text[],
                         $6::uuid[], $7::text[], $8::numeric[], $9::numeric[], $10::int8[],
                         $11::int8[], $12::int8[], $13::int8[], $14::int8[])
                  AS k(scope_type, scope_id, period_type, period_start, resource_kind,
                       resource_id, provider, cost, metered_only_cost, input_tokens,
                       output_tokens, cache_read_tokens, cache_write_tokens, requests)
            ORDER BY k.scope_type, k.scope_id, k.period_type, k.period_start::date,
                     k.resource_kind, k.resource_id, k.provider
           ON CONFLICT (scope_type, scope_id, period_type, period_start, resource_kind,
                        resource_id, provider)
           DO UPDATE SET cost = spend_rollups.cost + EXCLUDED.cost,
                         metered_only_cost = spend_rollups.metered_only_cost
                                             + EXCLUDED.metered_only_cost,
                         input_tokens = spend_rollups.input_tokens + EXCLUDED.input_tokens,
                         output_tokens = spend_rollups.output_tokens + EXCLUDED.output_tokens,
                         cache_read_tokens = spend_rollups.cache_read_tokens
                                             + EXCLUDED.cache_read_tokens,
                         cache_write_tokens = spend_rollups.cache_write_tokens
                                              + EXCLUDED.cache_write_tokens,
                         requests = spend_rollups.requests + EXCLUDED.requests"#,
        &scope_types,
        &scope_ids,
        &period_types,
        &period_starts,
        &resource_kinds,
        &resource_ids,
        &providers,
        &costs,
        &metered,
        &input,
        &output,
        &cache_read,
        &cache_write,
        &requests
    )
    .execute(&mut **tx)
    .await
    .map_err(write_failure)?;
    Ok(())
}

/// Adds the settled amount to the existing budget accounts of the operation's owners, in every
/// period that contains its period anchor; the accounts are locked in id order first, like the
/// settlement path locks them. An owner without an account at that period had no budget then
/// and gets none now: an import never creates an account.
async fn add_to_accounts(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
) -> Result<(), ImportError> {
    let amount = item.amount.amount();
    if amount == Decimal::ZERO {
        return Ok(());
    }
    let (kinds, scope_ids) = owner_scopes(item);
    let periods = [
        ("day", BudgetPeriod::Day),
        ("week", BudgetPeriod::Week),
        ("month", BudgetPeriod::Month),
        ("total", BudgetPeriod::Total),
    ];
    let period_types: Vec<String> = periods.iter().map(|(name, _)| (*name).to_owned()).collect();
    let starts: Vec<String> = periods
        .iter()
        .map(|(_, period)| period_start(*period, item.period_anchor).to_string())
        .collect();
    let resource_id = to_uuid(item.resource_id);
    let held = sqlx::query_scalar!(
        r#"SELECT a.id AS "id!"
             FROM budget_accounts a
             JOIN unnest($1::text[], $2::text[]) AS s(kind, id)
               ON a.scope_kind = s.kind AND a.scope_id = s.id
             JOIN unnest($3::text[], $4::text[]) AS p(period, start)
               ON a.period_type = p.period AND a.period_start = p.start::date
            WHERE a.resource_kind IS NULL
               OR (a.resource_kind = $5 AND a.resource_id = $6)
            ORDER BY a.id
              FOR UPDATE OF a"#,
        &kinds,
        &scope_ids,
        &period_types,
        &starts,
        item.resource_kind,
        resource_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(failure)?;
    sqlx::query!(
        "UPDATE budget_accounts SET settled = settled + $1, updated_at = clock_timestamp()
          WHERE id = ANY($2)",
        amount,
        &held
    )
    .execute(&mut **tx)
    .await
    .map_err(write_failure)?;
    Ok(())
}

/// A record is never written into the DEFAULT partition of `spend_events`: that would make the
/// later creation of its month's partition fail for good. The month's partition must exist
/// (the restored database has the past ones; startup and the command line ensure the current
/// and coming ones).
async fn require_partition(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
) -> Result<(), ImportError> {
    let exists = sqlx::query_scalar!(
        r#"SELECT EXISTS (
             SELECT 1 FROM pg_inherits inh JOIN pg_class c ON c.oid = inh.inhrelid
              WHERE inh.inhparent = 'spend_events'::regclass
                AND c.relname = 'spend_events_p'
                    || to_char((timestamptz 'epoch' + $1::bigint * interval '1 microsecond')
                               AT TIME ZONE 'UTC', 'YYYYMM')) AS "exists!""#,
        ts_to_micros(item.event_at)
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(failure)?;
    if exists {
        Ok(())
    } else {
        Err(ImportError::Rejected(
            "no spend_events partition covers the month of event_at",
        ))
    }
}

/// The `usage` outbox event of the settlement path (same shape: `UsageEvent` as metadata), so
/// the destinations and rollup readers see an imported operation like a settled one. A repeat
/// never reaches here, and the unique `event_id` of the outbox backs that up.
async fn insert_usage_event(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
    charge: ChargePolicy,
    origin: UsageOrigin,
) -> Result<(), ImportError> {
    let role = OperationRole::from_parts(&item.role, item.attached_role.as_deref())
        .map_err(|_| ImportError::Rejected("role is not an operation role"))?;
    let kind = item
        .resource_kind
        .parse::<ResourceKind>()
        .map_err(|_| ImportError::Rejected("resource_kind is not a resource kind"))?;
    let basis = item
        .settlement_basis
        .as_deref()
        .map(str::parse::<SettlementBasis>)
        .transpose()
        .map_err(|_| ImportError::Rejected("settlement_basis is not a settlement basis"))?;
    let status = if item.status == "resolved" {
        UsageEventStatus::Resolved
    } else {
        UsageEventStatus::Settled
    };
    let parent_request_id = match item.parent_operation_id {
        Some(parent) => sqlx::query_scalar!(
            "SELECT request_id FROM billing_operations WHERE id = $1",
            to_uuid(parent.ulid())
        )
        .fetch_optional(&mut **tx)
        .await
        .map_err(failure)?
        .map(|id| RequestId::from_ulid(crate::ids::from_uuid(id))),
        None => None,
    };
    let event = UsageEvent {
        event_id: EventId::new(item.event_id.ulid()),
        operation_id: OperationId::new(item.operation_id.ulid()),
        request_id: item.request_id,
        attempt_index: item.attempt_index,
        part_index: item.part_index,
        slot: Slot(item.slot),
        role,
        origin,
        parent_operation_id: item.parent_operation_id,
        parent_request_id,
        org: item.org,
        team: item.team,
        project: item.project,
        key: item.key,
        user: item.user,
        end_user: item.end_user,
        tags: item.tags.iter().map(|t| t.name.clone()).collect(),
        resource: ResourceRef::from_parts(kind, item.resource_id),
        charge,
        settlement_basis: basis,
        price_version: item.price_version,
        cost: item.amount,
        price_missing: !item.cost.is_complete(),
        status,
        detail: item.detail.clone(),
        session_id: None,
        credential_source: None,
        event_at: item.event_at,
        trace: None,
        timeline: None,
        error: None,
        adjusts_event_id: None,
        agent_actor_id: None,
        agent_target_id: None,
        agent_billing_id: None,
        controls: None,
        // The row keeps the original `event_id`, the id the pre-restore delivery used.
        imported: true,
    };
    let metadata = serde_json::to_value(&event).map_err(failure)?;
    sqlx::query!(
        "INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata)
         VALUES ($1, 'usage', $2, $3, $4)",
        to_uuid(item.event_id.ulid()),
        to_uuid(item.org.ulid()),
        to_uuid(item.team.ulid()),
        metadata
    )
    .execute(&mut **tx)
    .await
    .map_err(write_failure)?;
    Ok(())
}

/// Every extra scope names a row this database has: a record naming one that does not exist is
/// refused, so no account is charged for a scope nobody can see.
async fn require_scopes(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
) -> Result<(), ImportError> {
    for scope in &item.extra_scopes {
        if !scope_exists(tx, item, scope).await? {
            return Err(ImportError::Rejected("a charged scope does not exist"));
        }
    }
    Ok(())
}

async fn scope_exists(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
    scope: &ImportedScope,
) -> Result<bool, ImportError> {
    let ulid = |text: &str| text.parse::<ulid::Ulid>().ok().map(to_uuid);
    let exists = match scope.kind.as_str() {
        "model_group" => match ulid(&scope.id) {
            Some(id) => sqlx::query_scalar!(
                r#"SELECT EXISTS (SELECT 1 FROM model_groups WHERE id = $1) AS "e!""#,
                id
            )
            .fetch_one(&mut **tx)
            .await
            .map_err(failure)?,
            None => false,
        },
        "mcp_server" => match ulid(&scope.id) {
            Some(id) => sqlx::query_scalar!(
                r#"SELECT EXISTS (SELECT 1 FROM mcp_servers WHERE id = $1) AS "e!""#,
                id
            )
            .fetch_one(&mut **tx)
            .await
            .map_err(failure)?,
            None => false,
        },
        "shadow_eval_job" => match ulid(&scope.id) {
            Some(id) => sqlx::query_scalar!(
                r#"SELECT EXISTS (SELECT 1 FROM shadow_eval_jobs WHERE id = $1) AS "e!""#,
                id
            )
            .fetch_one(&mut **tx)
            .await
            .map_err(failure)?,
            None => false,
        },
        // `<org>:<session>`: the organization is the record's own.
        "agent_session" => match scope
            .id
            .split_once(':')
            .filter(|(org, _)| *org == item.org.to_string())
            .and_then(|(_, session)| ulid(session))
        {
            Some(id) => sqlx::query_scalar!(
                r#"SELECT EXISTS (SELECT 1 FROM harness_sessions WHERE id = $1) AS "e!""#,
                id
            )
            .fetch_one(&mut **tx)
            .await
            .map_err(failure)?,
            None => false,
        },
        _ => false,
    };
    Ok(exists)
}

/// Keeps the digest of the whole record, so a repeat with other content (other extra scopes,
/// which the operation row does not store) is a conflict.
async fn insert_record_digest(
    tx: &mut Transaction<'static, Postgres>,
    item: &ImportedOperation,
) -> Result<(), ImportError> {
    let digest = item.digest().map_err(failure)?;
    sqlx::query!(
        "INSERT INTO billing_import_records (operation_id, record_sha256) VALUES ($1, $2)",
        to_uuid(item.operation_id.ulid()),
        digest.as_slice()
    )
    .execute(&mut **tx)
    .await
    .map_err(write_failure)?;
    Ok(())
}
