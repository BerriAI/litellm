//! The queued-token side of a batch in the ledger transactions (design §8.18.6.4, appendix A.3.3
//! `batch_enqueued_tokens`): the check that the file a batch was priced from is still the one on
//! record, the reservation against the per-scope caps, and its release.
//!
//! A reservation counts while it is open and its operation can still produce work: an operation
//! the ledger has settled or cancelled stops counting by itself, so a path that never reached the
//! release effect cannot hold a quota for good.

use std::fmt::Display;

use litellm_domain::ids::{ModelGroupId, OperationId};
use litellm_domain::jobs::bounds::{BatchEndpoint, GroupBound, bounds_digest};
use litellm_domain::limits::ScopeKind;
use litellm_domain::managed::ManagedId;
use litellm_ports::billing::{AdmitError, AdmittedOp, BillingError, EffectError, EnqueuedQuota};
use sqlx::{Postgres, Transaction};

use super::{Statements, persistence};
use crate::ids::{from_uuid, to_uuid};

fn failed(e: impl Display) -> AdmitError {
    AdmitError::Persistence(e.to_string())
}

fn unsigned(value: i64, column: &'static str) -> Result<u64, AdmitError> {
    u64::try_from(value).map_err(|_| failed(format!("batch_input_bounds.{column} is negative")))
}

/// Locks the file `FOR SHARE`, so that a delete waits for this admission, and compares its stored
/// bounds with `expected`. A file that is gone or no longer active is a changed input.
pub(super) async fn verify_bounds(
    tx: &mut Transaction<'static, Postgres>,
    file: &ManagedId,
    expected: &str,
    n: &mut Statements,
) -> Result<(), AdmitError> {
    n.sent();
    let state = sqlx::query_scalar!(
        "SELECT state FROM managed_resources WHERE id = $1 FOR SHARE",
        file.as_str()
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(failed)?;
    if state.as_deref() != Some("active") {
        return Err(AdmitError::Effect(EffectError::BatchInputChanged));
    }
    n.sent();
    let rows = sqlx::query!(
        "SELECT endpoint, model_group_id, line_count, input_token_bound, output_token_bound,
                image_units_bound, computed_with
           FROM batch_input_bounds WHERE file_id = $1",
        file.as_str()
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(failed)?;
    let mut bounds = Vec::with_capacity(rows.len());
    for row in rows {
        bounds.push(GroupBound {
            endpoint: BatchEndpoint::from_url(&row.endpoint)
                .ok_or_else(|| failed("batch_input_bounds.endpoint is not a batch endpoint"))?,
            model_group: ModelGroupId::new(from_uuid(row.model_group_id)),
            line_count: unsigned(row.line_count, "line_count")?,
            input_tokens: unsigned(row.input_token_bound, "input_token_bound")?,
            output_tokens: unsigned(row.output_token_bound, "output_token_bound")?,
            image_units: unsigned(row.image_units_bound, "image_units_bound")?,
            computed_with: row.computed_with,
        });
    }
    if bounds_digest(&bounds) == expected {
        Ok(())
    } else {
        Err(AdmitError::Effect(EffectError::BatchInputChanged))
    }
}

fn quota_scope(quota: &EnqueuedQuota) -> Result<(&'static str, &str), AdmitError> {
    match quota.scope.kind {
        ScopeKind::Key => Ok(("key", quota.scope.id.as_str())),
        ScopeKind::Team => Ok(("team", quota.scope.id.as_str())),
        _ => Err(AdmitError::InvalidBatch(
            "queued tokens are capped per key or team",
        )),
    }
}

/// Reserves `tokens` of the batch's one operation against every quota. A scope's quota is judged
/// under its own advisory lock, so two batches of one key cannot both pass on the same free
/// room. An operation that already holds its reservation (a replayed admission) keeps it.
pub(super) async fn reserve(
    tx: &mut Transaction<'static, Postgres>,
    admitted: &[AdmittedOp],
    quotas: &[EnqueuedQuota],
    tokens: u64,
    n: &mut Statements,
) -> Result<(), AdmitError> {
    let [op] = admitted else {
        return Err(AdmitError::InvalidBatch(
            "queued tokens are reserved for one operation",
        ));
    };
    let op = to_uuid(op.id.ulid());
    let amount = i64::try_from(tokens)
        .map_err(|_| AdmitError::InvalidBatch("the queued tokens overflow"))?;
    for quota in quotas {
        let (kind, id) = quota_scope(quota)?;
        n.sent();
        sqlx::query!(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            format!("enqueued_tokens:{kind}:{id}")
        )
        .execute(&mut **tx)
        .await
        .map_err(failed)?;
        n.sent();
        let held = sqlx::query!(
            r#"SELECT COALESCE(SUM(r.tokens) FILTER (WHERE r.operation_id <> $3), 0)::bigint AS "others!",
                      COALESCE(bool_or(r.operation_id = $3), false) AS "mine!"
                 FROM enqueued_token_reservations r
                WHERE r.scope_kind = $1 AND r.scope_id = $2 AND r.released_at IS NULL
                  AND EXISTS (SELECT 1 FROM billing_operations o
                               WHERE o.id = r.operation_id
                                 AND o.state IN ('reserved', 'dispatched', 'async_pending', 'uncertain'))"#,
            kind,
            id,
            op
        )
        .fetch_one(&mut **tx)
        .await
        .map_err(failed)?;
        if held.mine {
            continue;
        }
        let others = u64::try_from(held.others)
            .map_err(|_| failed("the open queued tokens are negative"))?;
        if others.saturating_add(tokens) > quota.cap {
            return Err(AdmitError::Effect(EffectError::EnqueuedExceeded {
                scope: quota.scope.clone(),
                cap: quota.cap,
            }));
        }
        n.sent();
        sqlx::query!(
            "INSERT INTO enqueued_token_reservations (operation_id, scope_kind, scope_id, tokens)
             VALUES ($1, $2, $3, $4)
             ON CONFLICT (operation_id, scope_kind, scope_id) DO NOTHING",
            op,
            kind,
            id,
            amount
        )
        .execute(&mut **tx)
        .await
        .map_err(failed)?;
    }
    Ok(())
}

/// Closes every open reservation of `op` with the transaction's clock.
pub(super) async fn release(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    n: &mut Statements,
) -> Result<(), BillingError> {
    n.sent();
    sqlx::query!(
        "UPDATE enqueued_token_reservations SET released_at = now()
          WHERE operation_id = $1 AND released_at IS NULL",
        to_uuid(op.ulid())
    )
    .execute(&mut **tx)
    .await
    .map(drop)
    .map_err(persistence)
}
