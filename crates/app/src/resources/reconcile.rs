//! The compensation of managed resources (design §8.18.7.2): the deletion of provider copies with
//! retries, and the pass that takes over resources a crashed uploader left `creating`, deletes
//! the expired ones and keeps retrying what is `deleting` or `orphaned`.
//!
//! Every instance runs its own loop. Instances do not elect a leader: a binding attempt is
//! claimed by bumping the binding's attempt counter, and a write of an attempt that another
//! instance superseded is refused, so a slow instance cannot undo a faster one.

use std::sync::Arc;

use futures_util::future::join_all;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::managed::binding::{backoff, compensation_backoff};
use litellm_domain::state::managed_resource::{BindingState, ResourceEvent, ResourceState};
use litellm_ports::provider::{DeleteOutcome, ProviderResourceRef};
use litellm_ports::resources::{BindingRow, LostCopyEnd, LostCopyRow, ResourceRow};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use super::{BindingDeleter, BindingTarget, ManagedResourceService, lost_copy_aad, store_error};
use crate::error::AppError;
use crate::router::deployment_row;

/// Where the deletion of a resource stands after one drive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeletionProgress {
    Deleted,
    Orphaned,
    Pending,
}

/// What one compensation pass did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReconcileReport {
    pub timed_out: usize,
    pub expired: usize,
    pub deleted: usize,
    pub orphaned: usize,
    pub pending: usize,
    /// Lost provider copies deleted on retry, and those whose retry budget ran out (user
    /// ruling 80).
    pub lost_deleted: usize,
    pub lost_exhausted: usize,
}

impl ManagedResourceService {
    /// Tries the due `deleting` bindings of `row` once and moves the resource on: `deleted` when
    /// none is left, `orphaned` when one has used up its retry budget. With `honor_backoff` a
    /// binding that failed recently is left for later.
    pub(super) async fn drive_deletion(
        &self,
        deleter: &dyn BindingDeleter,
        row: &ResourceRow,
        honor_backoff: bool,
    ) -> Result<DeletionProgress, AppError> {
        let now = self.clock.now();
        let first = row.deleted_at.unwrap_or(row.created_at);
        let bindings = self.repo.bindings(&row.id).await.map_err(store_error)?;
        let due: Vec<&BindingRow> = bindings
            .iter()
            .filter(|b| b.state == BindingState::Deleting)
            .filter(|b| !honor_backoff || due_at(b) <= now)
            .collect();
        join_all(due.iter().map(|b| self.attempt(deleter, row, b))).await;
        let remaining: Vec<BindingRow> = self
            .repo
            .bindings(&row.id)
            .await
            .map_err(store_error)?
            .into_iter()
            .filter(|b| b.state == BindingState::Deleting)
            .collect();
        if remaining.is_empty() {
            let event = match row.state {
                ResourceState::Orphaned => ResourceEvent::ReconcileDeleted,
                _ => ResourceEvent::AllBindingsGone,
            };
            self.move_or_conflict(row, event).await?;
            return Ok(DeletionProgress::Deleted);
        }
        let exhausted = remaining
            .iter()
            .any(|b| compensation_backoff(b.attempts, first, now).is_none());
        if exhausted && row.state == ResourceState::Deleting {
            self.move_or_conflict(row, ResourceEvent::RetriesExhausted)
                .await?;
            tracing::warn!(event = "managed_resource_orphaned", resource = %row.id,
                kind = %row.kind, team = %row.owner.team, bindings_left = remaining.len());
            return Ok(DeletionProgress::Orphaned);
        }
        Ok(DeletionProgress::Pending)
    }

    async fn attempt(&self, deleter: &dyn BindingDeleter, row: &ResourceRow, binding: &BindingRow) {
        if let Err(error) = self.try_delete(deleter, row, binding).await {
            tracing::error!(event = "binding_delete_attempt_failed", resource = %row.id,
                deployment = %binding.deployment, %error);
        }
    }

    async fn try_delete(
        &self,
        deleter: &dyn BindingDeleter,
        row: &ResourceRow,
        binding: &BindingRow,
    ) -> Result<(), AppError> {
        let Some(claimed) = self
            .repo
            .claim_binding(&row.id, binding.deployment, binding.attempts)
            .await
            .map_err(store_error)?
        else {
            return Ok(());
        };
        let snapshot = self.snapshot.load();
        let Some(deployment) = deployment_row(&snapshot, row.owner.org, binding.deployment) else {
            return self
                .fail_binding(row, binding, claimed, "the deployment is not configured")
                .await;
        };
        let provider = match self.open_ref(row, binding).await {
            Ok(provider) => provider,
            Err(error) => {
                tracing::error!(event = "binding_reference_unreadable", resource = %row.id, %error);
                return self
                    .fail_binding(
                        row,
                        binding,
                        claimed,
                        "the provider reference is unreadable",
                    )
                    .await;
            }
        };
        let target = BindingTarget {
            deployment,
            org: row.owner.org,
        };
        match deleter.delete_binding(&target, &provider).await {
            Ok(DeleteOutcome::Deleted | DeleteOutcome::AlreadyGone) => {
                self.finish(row, binding, claimed, BindingState::Deleted, None)
                    .await
            }
            Err(error) => {
                tracing::warn!(event = "binding_delete_failed", resource = %row.id,
                    deployment = %binding.deployment, class = ?error.class, status = ?error.status);
                let text = AppError::Upstream(error).client_message();
                self.fail_binding(row, binding, claimed, &text).await
            }
        }
    }

    async fn fail_binding(
        &self,
        row: &ResourceRow,
        binding: &BindingRow,
        claimed: u32,
        text: &str,
    ) -> Result<(), AppError> {
        self.finish(row, binding, claimed, BindingState::Deleting, Some(text))
            .await
    }

    /// Ends attempt `claimed` of a binding. A newer attempt that took over refuses the write, which
    /// is logged: the newer attempt decides the binding.
    async fn finish(
        &self,
        row: &ResourceRow,
        binding: &BindingRow,
        claimed: u32,
        to: BindingState,
        text: Option<&str>,
    ) -> Result<(), AppError> {
        let written = self
            .repo
            .finish_binding(&row.id, binding.deployment, claimed, to, text)
            .await
            .map_err(store_error)?;
        if !written {
            tracing::warn!(event = "binding_attempt_superseded", resource = %row.id,
                deployment = %binding.deployment, claimed);
        }
        Ok(())
    }

    /// One compensation pass: stale `creating` and expired resources go to `deleting`, then every
    /// `deleting` and `orphaned` resource gets a drive of its due bindings.
    pub async fn reconcile_pass(&self) -> Result<ReconcileReport, AppError> {
        let now = self.clock.now();
        let mut report = ReconcileReport::default();
        for (rows, event) in [
            (
                self.stale_creating(now).await?,
                ResourceEvent::CreatingTimedOut,
            ),
            (
                self.repo
                    .expired_active(now, self.cfg.batch)
                    .await
                    .map_err(store_error)?,
                ResourceEvent::Expired,
            ),
        ] {
            for row in rows {
                if self.move_to(&row, event).await? {
                    match event {
                        ResourceEvent::CreatingTimedOut => report.timed_out += 1,
                        _ => report.expired += 1,
                    }
                }
            }
        }
        let pending = self
            .repo
            .pending_delete(self.cfg.batch)
            .await
            .map_err(store_error)?;
        for row in pending {
            let Some(deleter) = self.deleter_of(&row.kind) else {
                if self.orphan_without_deleter(&row, now).await? {
                    report.orphaned += 1;
                } else {
                    report.pending += 1;
                }
                continue;
            };
            match self.drive_deletion(deleter, &row, true).await? {
                DeletionProgress::Deleted => report.deleted += 1,
                DeletionProgress::Orphaned => report.orphaned += 1,
                DeletionProgress::Pending => report.pending += 1,
            }
        }
        self.retry_lost_copies(now, &mut report).await?;
        Ok(report)
    }

    /// A resource whose kind has no deleter on this instance waits `no_deleter_timeout` (another
    /// instance of a rolling deployment may serve the kind) and then goes to `orphaned` with an
    /// alert. Whether it was orphaned just now is returned. An orphan stays one and is deleted
    /// as soon as a deleter exists.
    async fn orphan_without_deleter(
        &self,
        row: &ResourceRow,
        now: Timestamp,
    ) -> Result<bool, AppError> {
        let timeout = SignedDuration::try_from(self.cfg.no_deleter_timeout)
            .map_err(|_| AppError::Internal("the no-deleter timeout is out of range"))?;
        let before = now
            .checked_sub(timeout)
            .map_err(|_| AppError::Internal("the no-deleter timeout is out of range"))?;
        let since = row.deleted_at.unwrap_or(row.created_at);
        if row.state != ResourceState::Deleting || since > before {
            tracing::warn!(event = "no_deleter_for_kind", kind = %row.kind, resource = %row.id);
            return Ok(false);
        }
        self.move_or_conflict(row, ResourceEvent::RetriesExhausted)
            .await?;
        tracing::error!(event = "managed_resource_orphaned_without_deleter", resource = %row.id,
            kind = %row.kind, team = %row.owner.team);
        Ok(true)
    }

    /// Retries the due lost provider copies (user ruling 80): each attempt is claimed by its
    /// attempt count, deleted through the kind's deleter on the copy's deployment (credentials
    /// of that deployment, never a fallback), and ended as `deleted` (with an audit row), tried
    /// again after the binding backoff, or `exhausted` with an alert once the budget of 24
    /// attempts or 7 days is spent.
    async fn retry_lost_copies(
        &self,
        now: Timestamp,
        report: &mut ReconcileReport,
    ) -> Result<(), AppError> {
        let due = self
            .repo
            .due_lost_copies(now, self.cfg.batch)
            .await
            .map_err(store_error)?;
        for lost in due {
            match self.retry_lost_copy(&lost, now).await {
                Ok(Some(LostCopyEnd::Deleted)) => report.lost_deleted += 1,
                Ok(Some(LostCopyEnd::Exhausted { .. })) => report.lost_exhausted += 1,
                Ok(_) => {}
                Err(error) => {
                    tracing::error!(event = "lost_copy_retry_failed", resource = %lost.resource,
                        deployment = %lost.deployment, %error);
                }
            }
        }
        Ok(())
    }

    /// One attempt on `lost`; the end it wrote, `None` when another instance holds the attempt.
    async fn retry_lost_copy(
        &self,
        lost: &LostCopyRow,
        now: Timestamp,
    ) -> Result<Option<LostCopyEnd>, AppError> {
        let Some(claimed) = self
            .repo
            .claim_lost_copy(lost.id, lost.attempts)
            .await
            .map_err(store_error)?
        else {
            return Ok(None);
        };
        let outcome = self.delete_lost_copy(lost).await;
        let end = match outcome {
            Ok(()) => LostCopyEnd::Deleted,
            Err(error) => match compensation_backoff(claimed, lost.created_at, now) {
                Some(wait) => LostCopyEnd::Retry {
                    next_attempt_at: now
                        .checked_add(SignedDuration::try_from(wait).unwrap_or(SignedDuration::MAX))
                        .unwrap_or(Timestamp::MAX),
                    error,
                },
                None => LostCopyEnd::Exhausted { error },
            },
        };
        let written = self
            .repo
            .finish_lost_copy(lost.id, claimed, &end)
            .await
            .map_err(store_error)?;
        if !written {
            tracing::warn!(event = "lost_copy_attempt_superseded", resource = %lost.resource,
                deployment = %lost.deployment, claimed);
            return Ok(None);
        }
        if matches!(end, LostCopyEnd::Exhausted { .. }) {
            tracing::error!(event = "lost_provider_copy_exhausted", resource = %lost.resource,
                kind = %lost.kind, deployment = %lost.deployment, team = %lost.team,
                attempts = claimed);
        }
        Ok(Some(end))
    }

    /// Deletes the copy on its deployment; the failure is the text a client may read.
    async fn delete_lost_copy(&self, lost: &LostCopyRow) -> Result<(), String> {
        let Some(deleter) = self.deleter_of(&lost.kind) else {
            return Err("the resource kind has no deleter here".to_owned());
        };
        let provider = self
            .sealer
            .open(
                lost.team,
                &lost_copy_aad(&lost.resource, lost.deployment),
                lost.provider_ref.as_slice(),
            )
            .await
            .map_err(|error| {
                tracing::error!(event = "lost_copy_reference_unreadable",
                    resource = %lost.resource, %error);
                "the provider reference is unreadable".to_owned()
            })?;
        let provider = String::from_utf8(provider.to_vec())
            .map_err(|_| "the provider reference is unreadable".to_owned())?;
        let snapshot = self.snapshot.load();
        let deployment = deployment_row(&snapshot, lost.org, lost.deployment)
            .ok_or_else(|| "the deployment is not configured".to_owned())?;
        let target = BindingTarget {
            deployment,
            org: lost.org,
        };
        match deleter
            .delete_binding(&target, &ProviderResourceRef::new(provider))
            .await
        {
            Ok(DeleteOutcome::Deleted | DeleteOutcome::AlreadyGone) => Ok(()),
            Err(error) => {
                tracing::warn!(event = "lost_copy_delete_failed", resource = %lost.resource,
                    deployment = %lost.deployment, class = ?error.class, status = ?error.status);
                Err(AppError::Upstream(error).client_message())
            }
        }
    }

    async fn stale_creating(&self, now: Timestamp) -> Result<Vec<ResourceRow>, AppError> {
        let timeout = SignedDuration::try_from(self.cfg.creating_timeout)
            .map_err(|_| AppError::Internal("the creating timeout is out of range"))?;
        let before = now
            .checked_sub(timeout)
            .map_err(|_| AppError::Internal("the creating timeout is out of range"))?;
        self.repo
            .stale_creating(before, self.cfg.batch)
            .await
            .map_err(store_error)
    }
}

/// When the next attempt of a failed binding is due: at once for one never tried, otherwise
/// the backoff of its last failure after it.
fn due_at(binding: &BindingRow) -> Timestamp {
    let Some(failures) = binding.attempts.checked_sub(1) else {
        return binding.updated_at;
    };
    let wait = SignedDuration::try_from(backoff(failures)).unwrap_or(SignedDuration::MAX);
    binding
        .updated_at
        .checked_add(wait)
        .unwrap_or(Timestamp::MAX)
}

/// The per-instance compensation loop.
#[derive(Debug, Clone, Copy)]
pub struct ManagedResourceReconcile;

impl ManagedResourceReconcile {
    /// Runs a pass at once and then every `reconcile_interval` until `shutdown`.
    pub async fn run(service: Arc<ManagedResourceService>, shutdown: CancellationToken) {
        let mut ticker = tokio::time::interval(
            service
                .cfg
                .reconcile_interval
                .max(std::time::Duration::from_millis(10)),
        );
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = shutdown.cancelled() => return,
                _ = ticker.tick() => {}
            }
            match service.reconcile_pass().await {
                Ok(report) => tracing::debug!(event = "managed_resource_reconcile", ?report),
                Err(error) => tracing::error!(event = "managed_resource_reconcile_failed", %error),
            }
        }
    }
}
