//! The poller of asynchronous provider jobs (design §8.18.6.3). Every instance runs one; instances
//! do not elect a leader. A claim raises the job's `poll_generation`, and every write of the claim,
//! including the settlement, carries it: a poller whose job was claimed by another meanwhile finds
//! its writes refused, so a stale poll result never overwrites newer state.

use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use litellm_domain::alerting::AlertType;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::ids::{EventId, InstanceId};
use litellm_domain::jobs::{JobTerminal, backoff};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::state::async_job::{AsyncJobEvent, AsyncJobState};
use litellm_domain::state::managed_resource::MinBindings;
use litellm_domain::usage::Usage;
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::async_jobs::{
    Advance, AsyncJobRepo, ClaimedJob, JobMetrics, LastError, NewDerivedResource, OperationFacts,
    Park, PollOutcome, Write,
};
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::billing::{
    BillingError, ReservationReason, SettleEffect, SettleOutcome, SettlementBatch, Suspension,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{CancelAck, UpstreamError, within_request};
use litellm_ports::resources::NewResource;
use litellm_ports::tenancy::AuditActorKind;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::async_jobs::{
    Awaiting, DerivedSpec, DriverPoll, Finalized, JobAccess, JobCharge, JobDriver, JobDrivers,
    JobLedger, JobsConfig, OpenJob, job_store_error, sanitize_status, service_detail,
};
use crate::billing::settle_item_for_job;
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::inference::{CredentialResolver, OwnedPricing};
use crate::pricing::versions::PriceBook;
use crate::resources::BindingSealer;

const REQUIRES_ACTION: &str = "requires_action";

/// What one pass of the poller found.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassReport {
    pub claimed: usize,
}

/// What an [`AsyncJobPoller`] runs on.
pub struct PollerParts {
    pub repo: Arc<dyn AsyncJobRepo>,
    pub ledger: Arc<dyn JobLedger>,
    pub drivers: JobDrivers,
    pub snapshot: SnapshotHandle,
    /// The prices of the version an operation was admitted under, which it settles under.
    pub prices: Arc<dyn PriceBook>,
    pub credentials: Arc<dyn CredentialResolver>,
    pub sealer: Arc<dyn BindingSealer>,
    pub instance: InstanceId,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    pub metrics: Arc<dyn JobMetrics>,
    pub audit: Arc<dyn AuditSink>,
    pub ops: Arc<dyn OpsAlertWriter>,
}

pub struct AsyncJobPoller {
    repo: Arc<dyn AsyncJobRepo>,
    ledger: Arc<dyn JobLedger>,
    drivers: JobDrivers,
    access: JobAccess,
    snapshot: SnapshotHandle,
    prices: Arc<dyn PriceBook>,
    instance: InstanceId,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
    metrics: Arc<dyn JobMetrics>,
    audit: Arc<dyn AuditSink>,
    ops: Arc<dyn OpsAlertWriter>,
    cfg: JobsConfig,
}

/// Where a poll of a live job goes next.
enum Next {
    Done,
    Finalize {
        terminal: JobTerminal,
        status: super::async_jobs::Observed,
        label: String,
        anomaly: Option<Value>,
    },
}

impl AsyncJobPoller {
    pub fn new(parts: PollerParts, cfg: JobsConfig) -> AsyncJobPoller {
        AsyncJobPoller {
            repo: parts.repo,
            ledger: parts.ledger,
            drivers: parts.drivers,
            access: JobAccess::new(parts.snapshot.clone(), parts.credentials, parts.sealer),
            snapshot: parts.snapshot,
            prices: parts.prices,
            instance: parts.instance,
            clock: parts.clock,
            ids: parts.ids,
            metrics: parts.metrics,
            audit: parts.audit,
            ops: parts.ops,
            cfg,
        }
    }

    /// Polls until `shutdown`.
    pub async fn run(&self, shutdown: CancellationToken) {
        loop {
            if shutdown.is_cancelled() {
                return;
            }
            if self.pass().await.claimed > 0 {
                continue;
            }
            tokio::select! {
                () = shutdown.cancelled() => return,
                () = tokio::time::sleep(self.cfg.poll_interval) => {}
            }
        }
    }

    /// Claims the jobs that are due and polls them, at most `concurrency` at once.
    pub async fn pass(&self) -> PassReport {
        let claims = match self
            .repo
            .claim(self.instance, self.cfg.claim_batch, self.cfg.poll_lease)
            .await
        {
            Ok(claims) => claims,
            Err(error) => {
                tracing::error!(event = "job_claim_failed", %error);
                return PassReport::default();
            }
        };
        let claimed = claims.len();
        futures_util::stream::iter(claims)
            .for_each_concurrent(self.cfg.concurrency.max(1), |claim| self.poll_one(claim))
            .await;
        PassReport { claimed }
    }

    /// Every provider call of the poll (poll, cancel, finalize) runs within the request that
    /// submitted the job, so a recording names the polls after their submit.
    async fn poll_one(&self, claim: ClaimedJob) {
        if let Err(error) = within_request(claim.request, self.drive(&claim)).await {
            tracing::error!(event = "job_poll_failed", job = %claim.row.job,
                kind = claim.row.kind.name(), %error);
        }
    }

    fn wait(claim: &ClaimedJob) -> Duration {
        let attempt =
            u32::try_from(claim.row.poll_generation.saturating_sub(1)).unwrap_or(u32::MAX);
        backoff::next(claim.row.kind, attempt)
    }

    async fn drive(&self, claim: &ClaimedJob) -> Result<(), AppError> {
        let row = &claim.row;
        let live = matches!(
            row.state,
            AsyncJobState::Running | AsyncJobState::Cancelling | AsyncJobState::Finalizing
        );
        if live && self.expired(claim) {
            return self.suspend(claim, Suspension::DeadlinePassed).await;
        }
        let Some(driver) = self.drivers.of(row.kind) else {
            tracing::error!(event = "job_kind_not_served", job = %row.job, kind = row.kind.name());
            return self
                .record(claim, Self::wait(claim), "the job kind is not served here")
                .await;
        };
        let open = match self.access.open(row).await {
            Ok(open) => open,
            Err(error) => return self.fail(claim, &error, Self::wait(claim)).await,
        };
        if row.state == AsyncJobState::TimedOut {
            return self.poll_timed_out(claim, driver, &open).await;
        }
        self.poll_live(claim, driver, &open).await
    }

    fn expired(&self, claim: &ClaimedJob) -> bool {
        self.clock.now() >= claim.row.deadline_at
    }

    /// Records a failure of the job's own machinery in its last error, as a client may read it.
    async fn fail(
        &self,
        claim: &ClaimedJob,
        error: &AppError,
        wait: Duration,
    ) -> Result<(), AppError> {
        tracing::error!(event = "job_poll_unavailable", job = %claim.row.job, %error);
        self.record(claim, wait, &error.client_message()).await
    }

    async fn record(&self, claim: &ClaimedJob, wait: Duration, text: &str) -> Result<(), AppError> {
        self.repo
            .reschedule(claim, wait, LastError::Set(text.to_owned()))
            .await
            .map(drop)
            .map_err(job_store_error)
    }

    /// A provider call failed: the failure is kept in the last error and the poll is retried. A
    /// refused credential is an alert and nothing else, the billing state does not change.
    async fn provider_failed(
        &self,
        claim: &ClaimedJob,
        error: &UpstreamError,
        wait: Duration,
    ) -> Result<(), AppError> {
        if matches!(error.status, Some(401 | 403)) {
            tracing::error!(event = "job_credential_refused", job = %claim.row.job,
                kind = claim.row.kind.name(), deployment = %claim.row.deployment,
                status = ?error.status);
        } else {
            tracing::warn!(event = "job_provider_call_failed", job = %claim.row.job,
                class = ?error.class, status = ?error.status);
        }
        self.record(
            claim,
            wait,
            &AppError::Upstream(error.clone()).client_message(),
        )
        .await
    }

    async fn suspend(&self, claim: &ClaimedJob, cause: Suspension) -> Result<(), AppError> {
        self.suspend_applied(claim, cause).await.map(drop)
    }

    /// [`suspend`](Self::suspend), telling whether the job was suspended by this call.
    async fn suspend_applied(
        &self,
        claim: &ClaimedJob,
        cause: Suspension,
    ) -> Result<bool, AppError> {
        let row = &claim.row;
        match self
            .ledger
            .suspend(row.operation, row.job.clone(), row.poll_generation, cause)
            .await
        {
            Ok(()) => {
                tracing::warn!(event = "async_job_suspended", job = %row.job,
                    kind = row.kind.name(), operation = %row.operation, ?cause);
                Ok(true)
            }
            Err(BillingError::StaleGeneration { current, .. }) => {
                tracing::info!(event = "job_poll_superseded", job = %row.job, current);
                Ok(false)
            }
            Err(error) => {
                tracing::error!(event = "job_suspend_failed", job = %row.job, %error);
                self.record(claim, Self::wait(claim), "the job could not be suspended")
                    .await
                    .map(|()| false)
            }
        }
    }

    /// The provider reports a stop for input. A running job is parked until the client answers or
    /// the wait ends, whichever the ttl or the provider's expiry makes first. A job that was
    /// parked and whose wait has ended is abandoned.
    #[allow(clippy::too_many_arguments)]
    async fn on_input_required(
        &self,
        claim: &ClaimedJob,
        driver: &Arc<dyn JobDriver>,
        open: &OpenJob,
        state: AsyncJobState,
        label: &str,
        awaiting: Awaiting,
        wait: Duration,
    ) -> Result<(), AppError> {
        let row = &claim.row;
        match state {
            AsyncJobState::Running => {
                let abandon_at = self.cfg.abandon_at(self.clock.now(), awaiting.expires_at);
                let park = Park {
                    provider_status: sanitize_status(label),
                    abandon_at,
                    stop_bound: claim.facts.reserved,
                    observed_usage: awaiting.observed_usage,
                };
                match self.repo.park(claim, park).await.map_err(job_store_error)? {
                    Write::Applied(_) => {
                        tracing::info!(event = "async_job_awaiting_input", job = %row.job,
                            kind = row.kind.name(), %abandon_at);
                    }
                    Write::Stale { current } => {
                        tracing::info!(event = "job_poll_superseded", job = %row.job, current);
                    }
                }
                Ok(())
            }
            AsyncJobState::AwaitingInput if self.expired(claim) => {
                self.abandon(claim, driver, open, true).await
            }
            _ => self.reschedule(claim, wait).await,
        }
    }

    /// A run nobody went on with is stopped upstream, then charged what it reserved when it
    /// stopped (design §8.18.6.8 item 4): the job times out, the operation turns uncertain, and
    /// the evidence settles it.
    async fn abandon(
        &self,
        claim: &ClaimedJob,
        driver: &Arc<dyn JobDriver>,
        open: &OpenJob,
        upstream_has_run: bool,
    ) -> Result<(), AppError> {
        let row = &claim.row;
        if upstream_has_run && let Err(error) = driver.cancel(&open.target(), &open.reference).await
        {
            tracing::warn!(event = "job_cancel_failed", job = %row.job,
                class = ?error.class, status = ?error.status);
        }
        if !self
            .suspend_applied(claim, Suspension::DeadlinePassed)
            .await?
        {
            return Ok(());
        }
        self.charge_abandoned(claim, open).await
    }

    /// What an abandoned run is charged: the bound the operation held when the run stopped.
    fn stop_bound(row: &litellm_ports::async_jobs::AsyncJobRow, facts: &OperationFacts) -> Money {
        row.metadata
            .get("stop_bound")
            .and_then(Value::as_str)
            .and_then(|text| Decimal::from_str(text).ok())
            .map_or(facts.reserved, Money::new)
    }

    /// Settles the operation of a run that was abandoned while it waited for input, on partial
    /// evidence at its stop bound, and finishes the job. A second pass finds the operation settled
    /// and charges nothing again.
    async fn charge_abandoned(&self, claim: &ClaimedJob, open: &OpenJob) -> Result<(), AppError> {
        let row = &claim.row;
        let wait = Self::wait(claim);
        let charge = Self::stop_bound(row, &claim.facts);
        let cost = CostBreakdown {
            total: charge,
            lines: Vec::new(),
            price_missing: BTreeSet::new(),
            price_tier_fallback: BTreeSet::new(),
            price_version: claim.facts.price_version,
        };
        let evidence = json!({
            "source": "abandoned_at_requires_action",
            "reserved": charge.amount().to_string(),
            "ttl_s": self.cfg.assistants_run_input_ttl.as_secs(),
            "deadline_at": row.deadline_at.to_string(),
        });
        let settled = self
            .ledger
            .submit_evidence(
                row.operation,
                SettlementBasis::PartialEvidence,
                service_detail(row.kind, &open.deployment, Usage::default()),
                cost,
                evidence,
            )
            .await;
        let outcome = match settled {
            Ok(outcome) => outcome,
            Err(error) => {
                tracing::error!(event = "job_abandoned_charge_failed", job = %row.job, %error);
                return self
                    .record(claim, wait, "the job could not be settled yet")
                    .await;
            }
        };
        match self
            .repo
            .finish_late(claim, sanitize_status(REQUIRES_ACTION), Vec::new())
            .await
            .map_err(job_store_error)?
        {
            Write::Applied(_) => {
                tracing::info!(event = "async_job_abandoned_charged", job = %row.job,
                    kind = row.kind.name(), operation = %row.operation);
            }
            Write::Stale { current } => {
                tracing::info!(event = "job_poll_superseded", job = %row.job, current);
            }
        }
        if matches!(outcome, SettleOutcome::Applied { .. }) {
            let details = json!({
                "operation": row.operation.to_string(),
                "amount": charge.amount().to_string(),
                "ttl_s": self.cfg.assistants_run_input_ttl.as_secs(),
            });
            self.announce(row, "async_job_abandoned_charged", details)
                .await;
        }
        Ok(())
    }

    /// The audit record and the alert of a charge the gateway made on its own account. Neither
    /// carries content, and a failure to write one is logged, never a reason to undo the charge.
    async fn announce(
        &self,
        row: &litellm_ports::async_jobs::AsyncJobRow,
        action: &'static str,
        details: Value,
    ) {
        let entry = AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::System,
            actor_id: "async_job_poller".to_owned(),
            action,
            target_kind: "async_job",
            target_id: row.job.to_string(),
            org: Some(row.owner.org),
            details: details.clone(),
        };
        if let Err(error) = self.audit.record(entry).await {
            tracing::error!(event = "job_audit_failed", job = %row.job, action, %error);
        }
        let alert = OpsAlert {
            alert_type: AlertType::JobFailed,
            level: AlertType::JobFailed.default_level(),
            org: Some(row.owner.org),
            summary: action.to_owned(),
            detail: json!({
                "event": action,
                "job": row.job.to_string(),
                "team": row.owner.team.to_string(),
                "details": details,
            }),
        };
        if let Err(error) = self.ops.emit(&alert).await {
            tracing::error!(event = "job_alert_failed", job = %row.job, action, %error);
        }
    }

    async fn poll_live(
        &self,
        claim: &ClaimedJob,
        driver: &Arc<dyn JobDriver>,
        open: &OpenJob,
    ) -> Result<(), AppError> {
        let row = &claim.row;
        let target = open.target();
        let mut state = row.state;
        if row.cancel_requested_at.is_some()
            && matches!(state, AsyncJobState::Running | AsyncJobState::AwaitingInput)
        {
            match driver.cancel(&target, &open.reference).await {
                Ok(ack) => {
                    let event = AsyncJobEvent::CancelRequested {
                        provider_terminal: ack == CancelAck::AlreadyTerminal,
                    };
                    match self.advance(claim, event, None, Duration::ZERO).await? {
                        Some(next) => state = next,
                        None => return Ok(()),
                    }
                }
                Err(error) => {
                    tracing::warn!(event = "job_cancel_failed", job = %row.job,
                        class = ?error.class, status = ?error.status);
                }
            }
        }
        let wait = Self::wait(claim);
        let polled = driver.poll(&target, &open.reference).await;
        let next = match polled {
            Err(error) => {
                self.metrics.poll(row.kind, PollOutcome::Error);
                self.provider_failed(claim, &error, wait).await?;
                Next::Done
            }
            Ok(DriverPoll::NotFound) => {
                self.metrics.poll(row.kind, PollOutcome::NotFound);
                if state == AsyncJobState::AwaitingInput && self.expired(claim) {
                    self.abandon(claim, driver, open, false).await?;
                } else if matches!(state, AsyncJobState::Running | AsyncJobState::Cancelling) {
                    self.suspend(claim, Suspension::ProviderLost).await?;
                } else {
                    self.record(claim, wait, Suspension::ProviderLost.reason())
                        .await?;
                }
                Next::Done
            }
            Ok(DriverPoll::AwaitingInput { label, awaiting }) => {
                self.metrics.poll(row.kind, PollOutcome::Running);
                self.on_input_required(claim, driver, open, state, &label, awaiting, wait)
                    .await?;
                Next::Done
            }
            Ok(DriverPoll::Running { label }) => {
                self.metrics.poll(row.kind, PollOutcome::Running);
                if state == AsyncJobState::AwaitingInput && self.expired(claim) {
                    self.abandon(claim, driver, open, true).await?;
                } else if matches!(
                    state,
                    AsyncJobState::Finalizing | AsyncJobState::AwaitingInput
                ) {
                    self.reschedule(claim, wait).await?;
                } else {
                    self.advance(
                        claim,
                        AsyncJobEvent::PollRunning,
                        Some(sanitize_status(&label)),
                        wait,
                    )
                    .await?;
                }
                Next::Done
            }
            Ok(DriverPoll::Terminal {
                label,
                terminal,
                status,
            }) => {
                self.metrics.poll(row.kind, PollOutcome::Terminal);
                let anomaly = driver.anomaly(&status, &row.metadata);
                if state != AsyncJobState::Finalizing
                    && self
                        .advance(
                            claim,
                            AsyncJobEvent::PollTerminal,
                            Some(sanitize_status(&label)),
                            Duration::ZERO,
                        )
                        .await?
                        .is_none()
                {
                    return Ok(());
                }
                Next::Finalize {
                    terminal,
                    status,
                    label,
                    anomaly,
                }
            }
        };
        match next {
            Next::Done => Ok(()),
            Next::Finalize {
                terminal,
                status,
                label,
                anomaly,
            } => {
                let finalized = driver
                    .finalize(&target, &open.reference, &status, terminal)
                    .await;
                self.settle_end(claim, open, (terminal, &label), finalized, anomaly, wait)
                    .await
            }
        }
    }

    async fn reschedule(&self, claim: &ClaimedJob, wait: Duration) -> Result<(), AppError> {
        self.repo
            .reschedule(claim, wait, LastError::Keep)
            .await
            .map(drop)
            .map_err(job_store_error)
    }

    /// Applies `event` to the job; the state it moved to, or `None` when the claim was
    /// superseded and nothing was written.
    async fn advance(
        &self,
        claim: &ClaimedJob,
        event: AsyncJobEvent,
        provider_status: Option<String>,
        wait: Duration,
    ) -> Result<Option<AsyncJobState>, AppError> {
        let last_error = match event {
            AsyncJobEvent::PollRunning | AsyncJobEvent::CancelRequested { .. } => LastError::Clear,
            _ => LastError::Keep,
        };
        match self
            .repo
            .advance(
                claim,
                Advance {
                    event,
                    provider_status,
                    next_poll_in: wait,
                    last_error,
                },
            )
            .await
            .map_err(job_store_error)?
        {
            Write::Applied(state) => Ok(Some(state)),
            Write::Stale { current } => {
                tracing::info!(event = "job_poll_superseded", job = %claim.row.job, current);
                Ok(None)
            }
        }
    }

    /// The end of a terminal job: its usage settles the operation in the transaction that finishes
    /// the job. A failed finalization stays in `finalizing` and is tried again until the deadline.
    async fn settle_end(
        &self,
        claim: &ClaimedJob,
        open: &OpenJob,
        (terminal, label): (JobTerminal, &str),
        finalized: Result<Finalized, UpstreamError>,
        anomaly: Option<Value>,
        wait: Duration,
    ) -> Result<(), AppError> {
        let row = &claim.row;
        let finalized = match finalized {
            Ok(finalized) => finalized,
            Err(error) => return self.finalize_failed(claim, &error, wait).await,
        };
        let item = match self.settlement(claim, open, terminal, &finalized).await {
            Ok(item) => item,
            Err(error) => {
                tracing::error!(event = "job_usage_unsettleable", job = %row.job, %error);
                return self
                    .advance_failed(claim, "the usage of the job cannot be settled yet", wait)
                    .await;
            }
        };
        let charged = match finalized.charge {
            Some(JobCharge::Amount(amount)) => Some(amount),
            Some(JobCharge::Reserved) | None => None,
        };
        let derived = self.derived(claim, open, &finalized.derived).await?;
        let batch = SettlementBatch {
            lease: None,
            items: vec![item],
            release: Vec::new(),
            effects: vec![
                SettleEffect::FinishAsyncJob {
                    op: row.operation,
                    job: row.job.clone(),
                    poll_generation: row.poll_generation,
                    provider_status: sanitize_status(label),
                    derived,
                },
                SettleEffect::ReleaseEnqueued { op: row.operation },
            ],
        };
        match self.ledger.settle(batch).await {
            Ok(settled) => {
                tracing::info!(event = "async_job_finished", job = %row.job,
                    kind = row.kind.name(), operation = %row.operation);
                let applied = settled
                    .items
                    .iter()
                    .any(|item| matches!(item.outcome, SettleOutcome::Applied { .. }));
                if let Some(details) = anomaly.filter(|_| applied) {
                    self.announce(row, "async_job_usage_anomaly", details).await;
                }
                if let Some(amount) = charged.filter(|_| applied) {
                    let details = json!({
                        "operation": row.operation.to_string(),
                        "amount": amount.amount().to_string(),
                        "source": "ended_at_requires_action",
                    });
                    self.announce(row, "async_job_abandoned_charged", details)
                        .await;
                }
                Ok(())
            }
            Err(BillingError::StaleGeneration { current, .. }) => {
                tracing::info!(event = "job_poll_superseded", job = %row.job, current);
                Ok(())
            }
            Err(error) => {
                tracing::error!(event = "job_settlement_failed", job = %row.job, %error);
                self.record(claim, wait, "the job could not be settled yet")
                    .await
            }
        }
    }

    async fn finalize_failed(
        &self,
        claim: &ClaimedJob,
        error: &UpstreamError,
        wait: Duration,
    ) -> Result<(), AppError> {
        tracing::warn!(event = "job_finalize_failed", job = %claim.row.job,
            class = ?error.class, status = ?error.status);
        self.advance_failed(
            claim,
            &AppError::Upstream(error.clone()).client_message(),
            wait,
        )
        .await
    }

    async fn advance_failed(
        &self,
        claim: &ClaimedJob,
        text: &str,
        wait: Duration,
    ) -> Result<(), AppError> {
        self.repo
            .advance(
                claim,
                Advance {
                    event: AsyncJobEvent::FinalizeFailed,
                    provider_status: None,
                    next_poll_in: wait,
                    last_error: LastError::Set(text.to_owned()),
                },
            )
            .await
            .map(drop)
            .map_err(job_store_error)
    }

    async fn settlement(
        &self,
        claim: &ClaimedJob,
        open: &OpenJob,
        terminal: JobTerminal,
        finalized: &Finalized,
    ) -> Result<litellm_ports::billing::SettleItem, BillingError> {
        // The job settles under the prices of the version its bound was priced under, whenever it
        // is polled; a version that cannot be had leaves it unsettled, never settled at today's prices.
        let snapshot = self
            .prices
            .at(&self.snapshot.load(), claim.facts.price_version)
            .await
            .map_err(|error| {
                tracing::error!(event = "job_price_version_unavailable", job = %claim.row.job, %error);
                BillingError::InvalidBatch("the price version of the job is not available")
            })?;
        // The job settles under the adjustment its bound was priced under.
        let entry = snapshot.priced_entry(
            &open.deployment,
            &open.deployment.upstream_model,
            claim.row.priced_at.unwrap_or(claim.facts.event_at),
        );
        let owned = OwnedPricing::new(
            entry.as_ref(),
            claim.facts.event_at,
            claim.facts.price_version,
        );
        let mut item = settle_item_for_job(
            claim.row.operation,
            terminal,
            finalized.basis,
            service_detail(claim.row.kind, &open.deployment, finalized.usage.clone()),
            finalized.evidence.clone(),
            &owned.view(),
        )?;
        match finalized.charge {
            Some(JobCharge::Amount(total)) => {
                item.cost = CostBreakdown {
                    total,
                    lines: Vec::new(),
                    price_missing: BTreeSet::new(),
                    price_tier_fallback: BTreeSet::new(),
                    price_version: claim.facts.price_version,
                };
            }
            // The ledger settles it at the reservation and records why (`reserved_cost`, user
            // ruling 2026-12-05); the priced usage is kept as what was reported.
            Some(JobCharge::Reserved) => {
                item.settle_at_reservation = Some(ReservationReason::UnreadableUsage);
            }
            None => {}
        }
        // User ruling 2026-12-06: a job reserved at zero (admitted on a placeholder bound for a
        // reason other than a missing price) whose settlement would be at its reservation would be
        // billed 0. It is left unsettled, as a job whose price version cannot be had is, never
        // settled at 0.
        let at_reservation = !item.cost.is_complete() || item.settle_at_reservation.is_some();
        if at_reservation && claim.facts.reserved == Money::ZERO {
            tracing::error!(event = "job_unpriced_on_zero_reservation", job = %claim.row.job,
                operation = %claim.row.operation);
            return Err(BillingError::InvalidBatch(
                "a job reserved at zero cannot settle at its reservation",
            ));
        }
        Ok(item)
    }

    async fn derived(
        &self,
        claim: &ClaimedJob,
        open: &OpenJob,
        specs: &[DerivedSpec],
    ) -> Result<Vec<NewDerivedResource>, AppError> {
        let row = &claim.row;
        let mut derived = Vec::with_capacity(specs.len());
        for spec in specs {
            let id = ManagedId::generate(spec.prefix, self.ids.ulid())
                .map_err(|_| AppError::Internal("a derived resource id could not be generated"))?;
            let provider_ref = self
                .access
                .seal_derived(row.owner.team, &id, open.deployment.id, &spec.provider_ref)
                .await?;
            derived.push(NewDerivedResource {
                resource: NewResource {
                    id,
                    internal_id: self.ids.ulid(),
                    kind: spec.kind.to_owned(),
                    parent: Some(row.job.clone()),
                    owner: row.owner,
                    key: row.key,
                    placement: Vec::new(),
                    min: MinBindings::All,
                    required: 1,
                    purpose: None,
                    metadata: spec.metadata.clone(),
                    bytes: spec.bytes,
                    expires_at: None,
                },
                deployment: open.deployment.id,
                provider_ref,
            });
        }
        Ok(derived)
    }

    /// A job that timed out is still polled, rarely: when the provider reports its usage after
    /// all, the evidence settles the operation and the job finishes.
    async fn poll_timed_out(
        &self,
        claim: &ClaimedJob,
        driver: &Arc<dyn JobDriver>,
        open: &OpenJob,
    ) -> Result<(), AppError> {
        let row = &claim.row;
        let target = open.target();
        let wait = backoff::TIMED_OUT_INTERVAL;
        match driver.poll(&target, &open.reference).await {
            Err(error) => {
                self.metrics.poll(row.kind, PollOutcome::Error);
                self.provider_failed(claim, &error, wait).await
            }
            Ok(DriverPoll::NotFound) => {
                self.metrics.poll(row.kind, PollOutcome::NotFound);
                self.reschedule(claim, wait).await
            }
            Ok(DriverPoll::Running { .. }) => {
                self.metrics.poll(row.kind, PollOutcome::Running);
                self.reschedule(claim, wait).await
            }
            Ok(DriverPoll::AwaitingInput { .. }) => {
                self.metrics.poll(row.kind, PollOutcome::Running);
                self.charge_abandoned(claim, open).await
            }
            Ok(DriverPoll::Terminal {
                label,
                terminal,
                status,
            }) => {
                self.metrics.poll(row.kind, PollOutcome::Terminal);
                let finalized = match driver
                    .finalize(&target, &open.reference, &status, terminal)
                    .await
                {
                    Ok(finalized) => finalized,
                    Err(error) => return self.provider_failed(claim, &error, wait).await,
                };
                self.late_evidence(claim, open, terminal, &label, finalized, wait)
                    .await
            }
        }
    }

    async fn late_evidence(
        &self,
        claim: &ClaimedJob,
        open: &OpenJob,
        terminal: JobTerminal,
        label: &str,
        mut finalized: Finalized,
        wait: Duration,
    ) -> Result<(), AppError> {
        let row = &claim.row;
        finalized.basis = match finalized.basis {
            SettlementBasis::Authoritative | SettlementBasis::ProvenZero => {
                SettlementBasis::Authoritative
            }
            SettlementBasis::PartialEvidence => SettlementBasis::PartialEvidence,
            SettlementBasis::ContractEstimated | SettlementBasis::Unknown => {
                return self
                    .record(claim, wait, "the provider has not reported the usage yet")
                    .await;
            }
        };
        let item = match self.settlement(claim, open, terminal, &finalized).await {
            Ok(item) => item,
            Err(error) => {
                tracing::error!(event = "job_usage_unsettleable", job = %row.job, %error);
                return self
                    .record(claim, wait, "the usage of the job cannot be settled yet")
                    .await;
            }
        };
        let evidence = item
            .evidence
            .clone()
            .unwrap_or_else(|| serde_json::json!({ "source": "late_poll" }));
        if let Err(error) = self
            .ledger
            .submit_evidence(
                row.operation,
                finalized.basis,
                item.usage_detail,
                item.cost,
                evidence,
            )
            .await
        {
            tracing::error!(event = "job_evidence_failed", job = %row.job, %error);
            return self
                .record(claim, wait, "the job could not be settled yet")
                .await;
        }
        let derived = self.derived(claim, open, &finalized.derived).await?;
        match self
            .repo
            .finish_late(claim, sanitize_status(label), derived)
            .await
            .map_err(job_store_error)?
        {
            Write::Applied(_) => {
                tracing::info!(event = "late_usage_settled", job = %row.job,
                    kind = row.kind.name(), operation = %row.operation);
                Ok(())
            }
            Write::Stale { current } => {
                tracing::info!(event = "job_poll_superseded", job = %row.job, current);
                Ok(())
            }
        }
    }
}
