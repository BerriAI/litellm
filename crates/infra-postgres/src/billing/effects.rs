//! The typed effects the admission and settlement transactions carry (design §8.15, §4.2 steps 5
//! and 8; plan P4 Task 6). They run on the transaction of the ledger statement that owns them, so
//! a rollback discards them, and they run before any budget account is locked: the lock order is
//! operation rows, then response rows, then budget accounts, the order the admission already
//! has, which keeps a settlement from waiting on a response row while an admission holds it and
//! waits for the same account.

use litellm_domain::billing::BillingOpState;
use litellm_ports::billing::{
    AdmitEffect, AdmitEffectResult, AdmitError, AdmittedOp, BillingError, EffectError, SettleEffect,
};
use litellm_ports::responses::ResponseRecord;
use sqlx::{PgPool, Postgres, Transaction};

use super::{Statements, async_jobs, enqueued, persistence};
use crate::ids::to_uuid;
use crate::responses::{
    ParentLock, insert_queued, lock_parent, persist_terminal_in, record_conversation_in,
};
use litellm_domain::ids::OperationId;
use litellm_domain::managed::ManagedId;

/// Runs the admission effects in order; the results are in the same order. `admitted` are the
/// operations of the batch, the ones a `BindResponse` marks.
pub(super) async fn admit_effects(
    tx: &mut Transaction<'static, Postgres>,
    effects: &[AdmitEffect],
    admitted: &[AdmittedOp],
    n: &mut Statements,
) -> Result<Vec<AdmitEffectResult>, AdmitError> {
    let mut results = Vec::with_capacity(effects.len());
    for effect in effects {
        n.sent();
        let result = match effect {
            AdmitEffect::LockParentResponse { id, viewer } => {
                match lock_parent(tx, id, viewer).await {
                    Ok(ParentLock::Locked(parent)) => AdmitEffectResult::ParentLocked(parent),
                    Ok(ParentLock::NotFound) => {
                        return Err(AdmitError::Effect(EffectError::ParentNotFound));
                    }
                    Ok(ParentLock::NotCompleted) => {
                        return Err(AdmitError::Effect(EffectError::ParentNotCompleted));
                    }
                    Err(e) => return Err(AdmitError::Persistence(e.to_string())),
                }
            }
            AdmitEffect::InsertQueuedResponse(row) => {
                let inserted = insert_queued(tx, row)
                    .await
                    .map_err(|e| AdmitError::Persistence(e.to_string()))?;
                AdmitEffectResult::QueuedInserted { inserted }
            }
            AdmitEffect::BindResponse { id } => {
                let ops: Vec<_> = admitted.iter().map(|op| to_uuid(op.id.ulid())).collect();
                sqlx::query!(
                    "UPDATE billing_operations SET response_id = $2 WHERE id = ANY($1)",
                    &ops,
                    id.to_string()
                )
                .execute(&mut **tx)
                .await
                .map_err(|e| AdmitError::Persistence(e.to_string()))?;
                AdmitEffectResult::Bound
            }
            AdmitEffect::StoreEventControls { controls } => {
                let ops: Vec<_> = admitted.iter().map(|op| to_uuid(op.id.ulid())).collect();
                sqlx::query!(
                    "UPDATE billing_operations SET event_controls = $2 WHERE id = ANY($1)",
                    &ops,
                    serde_json::to_value(controls)
                        .map_err(|e| AdmitError::Persistence(e.to_string()))?
                )
                .execute(&mut **tx)
                .await
                .map_err(|e| AdmitError::Persistence(e.to_string()))?;
                AdmitEffectResult::EventControlsStored
            }
            AdmitEffect::VerifyBatchBounds { file, expected } => {
                enqueued::verify_bounds(tx, file, expected, n).await?;
                AdmitEffectResult::BoundsVerified
            }
            AdmitEffect::ReserveEnqueued { quotas, tokens } => {
                enqueued::reserve(tx, admitted, quotas, *tokens, n).await?;
                AdmitEffectResult::EnqueuedReserved
            }
        };
        results.push(result);
    }
    Ok(results)
}

/// Runs the settlement effects in order on `tx`.
pub(super) async fn settle_effects(
    tx: &mut Transaction<'static, Postgres>,
    effects: &[SettleEffect],
    n: &mut Statements,
) -> Result<(), BillingError> {
    for effect in effects {
        match effect {
            SettleEffect::SaveResponse { op, record } => save_response(tx, *op, record, n).await?,
            SettleEffect::RecordConversation(record) => {
                n.sent();
                record_conversation_in(tx, record)
                    .await
                    .map_err(persistence)?;
            }
            SettleEffect::ActivateResource { op, resource } => {
                activate_resource(tx, *op, resource, n).await?;
            }
            SettleEffect::FinishAsyncJob {
                op,
                job,
                poll_generation,
                provider_status,
                derived,
            } => {
                async_jobs::finish_job(tx, *op, job, *poll_generation, provider_status, derived, n)
                    .await?;
            }
            SettleEffect::SuspendAsyncJob {
                op,
                job,
                poll_generation,
                cause,
            } => {
                async_jobs::suspend_job(tx, *op, job, *poll_generation, *cause, n).await?;
            }
            SettleEffect::RecordStreamedRun { op, run } => {
                async_jobs::record_streamed_run(tx, *op, run, n).await?;
            }
            SettleEffect::ReleaseEnqueued { op } => enqueued::release(tx, *op, n).await?,
        }
    }
    Ok(())
}

/// Activates `resource` when `op` is a live operation (present and not cancelled) and the
/// resource still is `creating` with at least `min_bindings` active bindings, all in the
/// settlement transaction. The version check and the state check are the statement's own
/// predicates, so a concurrent delete or timeout wins or loses atomically.
async fn activate_resource(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    resource: &ManagedId,
    n: &mut Statements,
) -> Result<(), BillingError> {
    n.sent();
    sqlx::query!(
        "UPDATE managed_resources r SET state = 'active', version = r.version + 1
          WHERE r.id = $2 AND r.state = 'creating'
            AND EXISTS (SELECT 1 FROM billing_operations o WHERE o.id = $1 AND o.state <> 'cancelled')
            AND (SELECT count(*) FROM managed_resource_bindings b
                  WHERE b.resource_id = r.id AND b.state = 'active') >= r.min_bindings",
        to_uuid(op.ulid()),
        resource.as_str()
    )
    .execute(&mut **tx)
    .await
    .map(drop)
    .map_err(persistence)
}

/// One transaction applying `effects` with no operation transition (`BillingRepo::apply_effects`).
pub(super) async fn apply(
    pool: &PgPool,
    effects: &[SettleEffect],
    n: &mut Statements,
) -> Result<(), BillingError> {
    if effects.is_empty() {
        return Ok(());
    }
    if effects.iter().any(|effect| {
        matches!(
            effect,
            SettleEffect::FinishAsyncJob { .. } | SettleEffect::SuspendAsyncJob { .. }
        )
    }) {
        return Err(BillingError::InvalidBatch(
            "a job effect needs the transition of its operation",
        ));
    }
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match settle_effects(&mut tx, effects, n).await {
        Ok(()) => tx.commit().await.map_err(persistence),
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            Err(e)
        }
    }
}

/// Saves `record` for `op` and sets the operation's `response_saved` flag in the same
/// transaction. The flag is the record that the response was saved once: an operation that has
/// it, or that was cancelled, or that no longer exists (archived behind its tombstone) writes
/// nothing, so a late settlement cannot recreate a response that was deleted, expired or swept.
async fn save_response(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    record: &ResponseRecord,
    n: &mut Statements,
) -> Result<(), BillingError> {
    let id = to_uuid(op.ulid());
    n.sent();
    let Some(row) = sqlx::query!(
        "SELECT state, response_saved FROM billing_operations WHERE id = $1 FOR UPDATE",
        id
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(persistence)?
    else {
        return Ok(());
    };
    if row.response_saved || row.state == BillingOpState::Cancelled.name() {
        return Ok(());
    }
    n.sent();
    sqlx::query!(
        "UPDATE billing_operations SET response_saved = true WHERE id = $1",
        id
    )
    .execute(&mut **tx)
    .await
    .map_err(persistence)?;
    n.sent();
    persist_terminal_in(tx, record)
        .await
        .map(drop)
        .map_err(persistence)
}
