//! The billing ledger transactions (design §8.2, §8.7, §8.7.1, §8.11.3; plan D3–D7, D9, D21).
//!
//! Each `BillingRepo` method is one transaction on the admission pool with the statement
//! structure of D3 (adr_007 §1 caps, `BEGIN` counted, `COMMIT` not). The span of each
//! transaction (`billing.admit_txn`, `billing.dispatch_txn`, `billing.settle_txn`,
//! `billing.rebound_txn`, `billing.abort_txn`, `billing.accrue_txn`, `billing.evidence_txn`,
//! `billing.take_over_txn`, `billing.effects_txn`, `billing.resolve_txn`, `billing.adjust_txn`, `billing.renew_txn`,
//! `billing.claim_txn`, `billing.expire_txn`, `billing.backlog_txn`, `billing.archive_txn`) records
//! `db.statements`, `db.statements_after_lock` (statements after the `budget_accounts` lock) and
//! `db.lock_held_us` (from the return of the locking statement to the end of the transaction;
//! absent when no account was locked). The archive locks no account; its locking statement is the
//! one that locks and moves the operation rows.

mod admit;
mod archive;
mod arm;
mod async_jobs;
mod effects;
mod enqueued;
mod import;
mod lease;
mod ptu;
mod settle;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::billing::{
    BillingEvent, BillingOpState, SettlementBasis, TakeOver, take_over as domain_take_over,
};
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::ids::{
    DeploymentId, EventId, InstanceId, OperationId, OrgId, ProjectId, TeamId, UserId,
};
use litellm_domain::limits::ScopeKind;
use litellm_domain::limits::account::{AccountKey, account_id};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::async_jobs::{NewAsyncJob, StreamedRun};
use litellm_ports::billing::{
    Accrual, AdjustOutcome, AdmissionAlert, AdmissionBatch, AdmitError, Admitted, ArmedTurn,
    BacklogSnapshot, BillingError, BillingRepo, Dispatched, ExpireOutcome, ExpiredOp, Lease,
    OperationScope, SettleEffect, SettleOutcome, Settled, SettlementBatch, Suspension,
};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey};
use litellm_ports::jobs::LeaderLease;
use litellm_ports::responses::SealedBytes;
use litellm_ports::telemetry::{NoopPlatformMetrics, PlatformMetrics};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use sqlx::PgPool;
use tracing::Instrument;
use tracing::field::Empty;
use uuid::Uuid;

use self::settle::{Item, Metered, Payload, Resolution};
use crate::error::DbError;
use crate::idempotency::{claim, finish};
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit, write_audit_details};

pub use admit::{LimitCopy, refresh_limit_copies};
pub(crate) use async_jobs::register_derived;
pub(crate) use settle::{RollupKey, RollupSource, rollup_keys};

/// `budget_adjustments.reason` length bound (DDL CHECK).
const REASON_MAX_CHARS: usize = 1000;

/// Billing settings of the repository.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BillingConfig {
    /// Lease length granted by `dispatch` and `take_over` (D7, `billing.lease_ttl`).
    pub lease_ttl: Duration,
    /// How many UTC days before the current one an accrual's period anchor may lie (E-T22-1);
    /// the PTU job's lookback must not exceed it.
    pub accrual_lookback_days: u32,
}

/// [`BillingRepo`]: admit and dispatch run on the admission pool, whose statement timeout bounds the
/// time before a call is dispatched; settlement, lease renewal, takeover and recovery wait on hot
/// account row locks as long as they must and run on the jobs pool (E-T26-3), as does the archive
/// job (E-T12-1). Every id it writes (operations and their
/// events, outbox rows, resolutions, adjustments, audit records) comes from `ids` (D5).
#[derive(Clone)]
pub struct PgBillingRepo {
    pool: PgPool,
    jobs: PgPool,
    cfg: BillingConfig,
    ids: Arc<dyn IdGen>,
    metrics: Arc<dyn PlatformMetrics>,
}

impl std::fmt::Debug for PgBillingRepo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgBillingRepo")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

impl PgBillingRepo {
    pub fn new(pools: &PgPools, cfg: BillingConfig, ids: Arc<dyn IdGen>) -> PgBillingRepo {
        PgBillingRepo {
            pool: pools.admission().clone(),
            jobs: pools.jobs().clone(),
            cfg,
            ids,
            metrics: Arc::new(NoopPlatformMetrics),
        }
    }

    /// Reports the admission and settlement transaction times, the account lock waits and the
    /// operations settled without a price to `metrics`.
    pub fn with_metrics(mut self, metrics: Arc<dyn PlatformMetrics>) -> PgBillingRepo {
        self.metrics = metrics;
        self
    }
}

/// The span of one billing transaction; its statement fields are recorded when it ends.
macro_rules! txn_span {
    ($name:literal) => {
        tracing::info_span!(
            $name,
            db.statements = Empty,
            db.statements_after_lock = Empty,
            db.lock_held_us = Empty
        )
    };
}
pub(crate) use txn_span;

/// Statements sent by one transaction, and how many of them came after its locking statement
/// (the `budget_accounts` lock in the ledger transactions; itself excluded).
#[derive(Debug, Default)]
pub(crate) struct Statements {
    total: u64,
    after_lock: u64,
    locked: bool,
    /// When the locking statement was sent.
    lock_requested: Option<Instant>,
    /// When the locking statement returned.
    lock_acquired: Option<Instant>,
}

impl Statements {
    pub(crate) fn sent(&mut self) {
        self.total += 1;
        if self.locked {
            self.after_lock += 1;
        }
    }

    /// The statement that locks the `budget_accounts` rows.
    pub(crate) fn sent_lock(&mut self) {
        self.total += 1;
        self.locked = true;
        self.lock_requested = Some(Instant::now());
    }

    /// How long the locking statement took to return, `None` when the transaction locked no
    /// account or the statement failed.
    pub(crate) fn lock_wait(&self) -> Option<Duration> {
        Some(self.lock_acquired?.duration_since(self.lock_requested?))
    }

    /// The locking statement returned: the `budget_accounts` rows are held from here until the
    /// transaction ends.
    pub(crate) fn lock_acquired(&mut self) {
        self.lock_acquired = Some(Instant::now());
    }

    /// Records the counts, and how long the account lock was held, on the transaction's span,
    /// on success and on failure alike. Called after the transaction ended.
    pub(crate) fn record(&self, span: &tracing::Span) {
        span.record("db.statements", self.total);
        span.record("db.statements_after_lock", self.after_lock);
        if let Some(at) = self.lock_acquired {
            let held = u64::try_from(at.elapsed().as_micros()).unwrap_or(u64::MAX);
            span.record("db.lock_held_us", held);
        }
    }
}

impl litellm_ports::billing_ops::AuditedResolver for PgBillingRepo {
    async fn resolve_audited(
        &self,
        op: OperationId,
        lease: Lease,
        verified: Option<Money>,
        evidence: serde_json::Value,
        actor: UserId,
        record: &litellm_ports::billing_ops::ResolveRecord<'_>,
    ) -> Result<litellm_ports::billing_ops::ResolveOutcome, BillingError> {
        let event = if verified.is_some() {
            BillingEvent::Resolve
        } else {
            BillingEvent::ResolveNotExecuted
        };
        let item = Item {
            op,
            event,
            claim: None,
            payload: Payload::Resolution(Resolution {
                verified,
                evidence,
                actor,
            }),
        };
        let span = txn_span!("billing.resolve_txn");
        let mut n = Statements::default();
        let result =
            settle::transact_resolution(&self.jobs, &*self.ids, lease, item, record, &mut n)
                .instrument(span.clone())
                .await;
        n.record(&span);
        result
    }
}

impl BillingRepo for PgBillingRepo {
    fn lease_ttl(&self) -> Duration {
        self.cfg.lease_ttl
    }

    async fn admit(&self, b: AdmissionBatch) -> Result<Admitted, AdmitError> {
        let span = txn_span!("billing.admit_txn");
        let mut n = Statements::default();
        let started = Instant::now();
        let result = admit::admit(&self.pool, &*self.ids, self.cfg, b, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        self.metrics.admission_took(started.elapsed());
        if let Some(waited) = n.lock_wait() {
            self.metrics.lock_wait(waited);
        }
        result
    }

    async fn dispatch(
        &self,
        ops: &[OperationId],
        owner: InstanceId,
    ) -> Result<Dispatched, BillingError> {
        let span = txn_span!("billing.dispatch_txn");
        let mut n = Statements::default();
        let result = dispatch(&self.pool, self.cfg, ops, owner, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn settle_and_arm(
        &self,
        settlement: SettlementBatch,
        next: AdmissionBatch,
        owner: InstanceId,
    ) -> Result<ArmedTurn, AdmitError> {
        let span = txn_span!("billing.session_turn_txn");
        let mut n = Statements::default();
        let result = arm::settle_and_arm(
            &self.pool, &*self.ids, self.cfg, settlement, &next, owner, &mut n,
        )
        .instrument(span.clone())
        .await;
        n.record(&span);
        result
    }

    async fn settle(&self, b: SettlementBatch) -> Result<Settled, BillingError> {
        let span = txn_span!("billing.settle_txn");
        let mut n = Statements::default();
        let unpriced: BTreeSet<OperationId> = b
            .items
            .iter()
            .filter(|item| !item.cost.is_complete())
            .map(|item| item.op)
            .collect();
        let started = Instant::now();
        let result = settle::settle(&self.jobs, &*self.ids, b, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        self.metrics.settlement_took(started.elapsed());
        if let Some(waited) = n.lock_wait() {
            self.metrics.lock_wait(waited);
        }
        if let Ok(settled) = &result {
            let applied = settled
                .items
                .iter()
                .filter(|item| {
                    matches!(item.outcome, SettleOutcome::Applied { .. })
                        && unpriced.contains(&item.op)
                })
                .count();
            self.metrics
                .price_missing(u64::try_from(applied).unwrap_or(u64::MAX));
        }
        result
    }

    async fn rebound(
        &self,
        op: OperationId,
        new_bound: UpperBound,
        lease: Option<Lease>,
    ) -> Result<(), AdmitError> {
        let span = txn_span!("billing.rebound_txn");
        let mut n = Statements::default();
        let result = admit::rebound(&self.pool, op, new_bound, lease, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn apply_effects(&self, effects: Vec<SettleEffect>) -> Result<(), BillingError> {
        let span = txn_span!("billing.effects_txn");
        let mut n = Statements::default();
        let result = effects::apply(&self.jobs, &effects, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn accept_async(
        &self,
        op: OperationId,
        job: NewAsyncJob,
        lease: Lease,
    ) -> Result<ManagedId, BillingError> {
        let span = txn_span!("billing.accept_async_txn");
        let mut n = Statements::default();
        let result = async_jobs::accept_async(
            &self.pool,
            op,
            job,
            async_jobs::Entry::Running,
            lease,
            &mut n,
        )
        .instrument(span.clone())
        .await;
        n.record(&span);
        result
    }

    async fn accept_stopped_run(
        &self,
        op: OperationId,
        run: StreamedRun,
        abandon_at: jiff::Timestamp,
        observed_usage: Option<serde_json::Value>,
        lease: Lease,
    ) -> Result<ManagedId, BillingError> {
        let span = txn_span!("billing.accept_stopped_run_txn");
        let mut n = Statements::default();
        let entry = async_jobs::Entry::Waiting {
            provider_status: &run.provider_status,
            abandon_at,
            observed_usage: observed_usage.as_ref(),
        };
        let result =
            async_jobs::accept_async(&self.pool, op, run.job.clone(), entry, lease, &mut n)
                .instrument(span.clone())
                .await;
        n.record(&span);
        result
    }

    async fn record_provider_job(
        &self,
        op: OperationId,
        lease: Lease,
        sealed: SealedBytes,
    ) -> Result<(), BillingError> {
        let span = txn_span!("billing.record_job_txn");
        let mut n = Statements::default();
        let result = async_jobs::record_provider_job(&self.pool, op, lease, &sealed, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn suspend_async_job(
        &self,
        op: OperationId,
        job: ManagedId,
        poll_generation: u64,
        cause: Suspension,
    ) -> Result<(), BillingError> {
        let event = match cause {
            Suspension::DeadlinePassed => BillingEvent::AsyncJobTimeout,
            Suspension::ProviderLost => BillingEvent::AsyncJobLost,
        };
        let item = Item {
            op,
            event,
            claim: None,
            payload: Payload::Expiry,
        };
        let effects = [
            SettleEffect::SuspendAsyncJob {
                op,
                job,
                poll_generation,
                cause,
            },
            SettleEffect::ReleaseEnqueued { op },
        ];
        let span = txn_span!("billing.suspend_job_txn");
        let mut n = Statements::default();
        let result = settle::transact(&self.jobs, &*self.ids, None, vec![item], &effects, &mut n)
            .instrument(span.clone())
            .await
            .map(drop);
        n.record(&span);
        result
    }

    async fn continue_async_job(
        &self,
        op: OperationId,
        job: ManagedId,
        phase: UpperBound,
        deadline_at: jiff::Timestamp,
        first_poll_in: Duration,
    ) -> Result<u64, AdmitError> {
        let span = txn_span!("billing.continue_job_txn");
        let mut n = Statements::default();
        let request = admit::ContinueJob {
            phase,
            deadline_at,
            first_poll_in,
        };
        let result = admit::continue_job(&self.pool, op, &job, request, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn abort_before_dispatch(&self, ops: &[OperationId]) -> Result<Settled, BillingError> {
        let items = ops
            .iter()
            .map(|op| Item {
                op: *op,
                event: BillingEvent::AbortBeforeDispatch,
                claim: None,
                payload: Payload::Bare,
            })
            .collect();
        self.transact(txn_span!("billing.abort_txn"), None, items)
            .await
    }

    async fn accrue(&self, a: Accrual) -> Result<Settled, BillingError> {
        let span = txn_span!("billing.accrue_txn");
        let mut n = Statements::default();
        let result = settle::accrue(
            &self.pool,
            &*self.ids,
            a,
            self.cfg.accrual_lookback_days,
            &mut n,
        )
        .instrument(span.clone())
        .await;
        n.record(&span);
        result
    }

    async fn submit_evidence(
        &self,
        op: OperationId,
        basis: SettlementBasis,
        detail: UsageDetail,
        cost: CostBreakdown,
        evidence: serde_json::Value,
    ) -> Result<SettleOutcome, BillingError> {
        let item = Item {
            op,
            event: BillingEvent::SubmitEvidence { basis },
            claim: None,
            payload: Payload::Usage(Box::new(Metered {
                detail,
                cost,
                evidence: Some(evidence),
                meta: litellm_ports::billing::EventMeta::default(),
                settle_at_reservation: None,
            })),
        };
        self.transact_one(txn_span!("billing.evidence_txn"), None, item)
            .await
    }

    async fn take_over(&self, op: OperationId, owner: InstanceId) -> Result<Lease, BillingError> {
        let span = txn_span!("billing.take_over_txn");
        let mut n = Statements::default();
        let result = take_over(&self.jobs, self.cfg, op, owner, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn resolve(
        &self,
        op: OperationId,
        lease: Lease,
        verified: Money,
        evidence: serde_json::Value,
        actor: UserId,
    ) -> Result<SettleOutcome, BillingError> {
        let item = Item {
            op,
            event: BillingEvent::Resolve,
            claim: None,
            payload: Payload::Resolution(Resolution {
                verified: Some(verified),
                evidence,
                actor,
            }),
        };
        self.transact_one(txn_span!("billing.resolve_txn"), Some(lease), item)
            .await
    }

    async fn resolve_not_executed(
        &self,
        op: OperationId,
        lease: Lease,
        evidence: serde_json::Value,
        actor: UserId,
    ) -> Result<SettleOutcome, BillingError> {
        let item = Item {
            op,
            event: BillingEvent::ResolveNotExecuted,
            claim: None,
            payload: Payload::Resolution(Resolution {
                verified: None,
                evidence,
                actor,
            }),
        };
        self.transact_one(txn_span!("billing.resolve_txn"), Some(lease), item)
            .await
    }

    async fn adjust_budget(
        &self,
        account: AccountKey,
        amount: Money,
        reason: String,
        actor: UserId,
        idem: Option<&IdempotencyKey>,
    ) -> Result<AdjustOutcome, BillingError> {
        let span = txn_span!("billing.adjust_txn");
        let mut n = Statements::default();
        let result = adjust_budget(
            &self.pool, &*self.ids, &account, amount, &reason, actor, idem, &mut n,
        )
        .instrument(span.clone())
        .await;
        n.record(&span);
        result
    }

    async fn contract_pauses(&self) -> Result<BTreeSet<DeploymentId>, BillingError> {
        let rows = sqlx::query_scalar!(
            "SELECT deployment_id FROM deployment_contract_pauses ORDER BY deployment_id"
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|id| DeploymentId::new(from_uuid(id)))
            .collect())
    }

    async fn clear_contract_pause(
        &self,
        deployment: DeploymentId,
        actor: UserId,
    ) -> Result<(), BillingError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let cleared = sqlx::query_scalar!(
            "DELETE FROM deployment_contract_pauses WHERE deployment_id = $1 RETURNING operation_id",
            to_uuid(deployment.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?;
        if cleared.is_some() {
            write_audit(
                &mut tx,
                &user_audit(&*self.ids, actor),
                Audited {
                    action: "contract_pause.clear",
                    target_kind: "deployment",
                    target_id: deployment.to_string(),
                    org: None,
                    team: None,
                },
            )
            .await
            .map_err(persistence)?;
        }
        tx.commit().await.map_err(persistence)
    }

    async fn operation_scope(&self, op: OperationId) -> Result<OperationScope, BillingError> {
        let row = sqlx::query!(
            "SELECT org_id, team_id, project_id FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(BillingError::NotFound(op))?;
        Ok(OperationScope {
            org: OrgId::new(from_uuid(row.org_id)),
            team: TeamId::new(from_uuid(row.team_id)),
            project: row.project_id.map(|id| ProjectId::new(from_uuid(id))),
        })
    }

    async fn renew(
        &self,
        ops: &[OperationId],
        lease: Lease,
    ) -> Result<jiff::Timestamp, BillingError> {
        let span = txn_span!("billing.renew_txn");
        let mut n = Statements::default();
        let result = lease::renew(&self.jobs, self.cfg, ops, lease, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn claim_expired(
        &self,
        limit: u32,
        skip_dispatched: bool,
        retry_after: Duration,
    ) -> Result<Vec<ExpiredOp>, BillingError> {
        let span = txn_span!("billing.claim_txn");
        let mut n = Statements::default();
        let result = lease::claim_expired(&self.jobs, limit, skip_dispatched, retry_after, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn expire(
        &self,
        op: OperationId,
        observed_generation: u64,
        owner: InstanceId,
    ) -> Result<ExpireOutcome, BillingError> {
        let span = txn_span!("billing.expire_txn");
        let mut n = Statements::default();
        let result = settle::expire(
            &self.pool,
            &*self.ids,
            self.cfg,
            op,
            observed_generation,
            owner,
            &mut n,
        )
        .instrument(span.clone())
        .await;
        n.record(&span);
        result
    }

    async fn backlog(
        &self,
        org_threshold: u64,
        platform_threshold: u64,
    ) -> Result<BacklogSnapshot, BillingError> {
        let span = txn_span!("billing.backlog_txn");
        let mut n = Statements::default();
        let result = lease::backlog(&self.pool, org_threshold, platform_threshold, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    async fn alert(&self, alert: AdmissionAlert) -> Result<(), BillingError> {
        let (kind, org, subject, metadata) = match alert {
            AdmissionAlert::UncertainBacklog {
                org: Some(org),
                deployment,
            } => (
                "uncertain_backlog",
                Some(org),
                format!("org:{org}:{deployment}"),
                serde_json::json!({
                    "scope": "org",
                    "org_id": org.to_string(),
                    "deployment_id": deployment.to_string(),
                }),
            ),
            AdmissionAlert::UncertainBacklog {
                org: None,
                deployment,
            } => (
                "uncertain_backlog",
                None,
                format!("platform:{deployment}"),
                serde_json::json!({
                    "scope": "platform",
                    "deployment_id": deployment.to_string(),
                }),
            ),
            AdmissionAlert::UncertainBacklogOrg { org } => (
                "uncertain_backlog",
                Some(org),
                format!("org:{org}"),
                serde_json::json!({
                    "scope": "org",
                    "org_id": org.to_string(),
                }),
            ),
            AdmissionAlert::RateLimitDegraded { instance } => (
                "ops",
                None,
                format!("ratelimit_degraded:{instance}"),
                serde_json::json!({
                    "event": "ratelimit_degraded",
                    "instance_id": instance.to_string(),
                }),
            ),
        };
        sqlx::query!(
            r#"INSERT INTO event_outbox (event_id, kind, org_id, metadata, dedup_key)
               VALUES ($1, $2, $3, $4,
                       $2 || ':' || $5 || ':'
                         || to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24'))
               ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING"#,
            to_uuid(self.ids.ulid()),
            kind,
            org.map(|org| to_uuid(org.ulid())),
            metadata,
            subject
        )
        .execute(&self.pool)
        .await
        .map(drop)
        .map_err(persistence)
    }

    async fn archive_batch(
        &self,
        lease: &LeaderLease,
        older_than: Duration,
        limit: u32,
    ) -> Result<u64, BillingError> {
        let span = txn_span!("billing.archive_txn");
        let mut n = Statements::default();
        let result = archive::archive_batch(&self.jobs, lease, older_than, limit, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }
}

impl litellm_ports::billing::SessionBudgetReclaim for PgBillingRepo {
    async fn reclaim_idle_session_accounts(
        &self,
        lease: &LeaderLease,
        idle: Duration,
        limit: u32,
    ) -> Result<u64, BillingError> {
        let span = txn_span!("billing.reclaim_session_accounts_txn");
        let mut n = Statements::default();
        let result = archive::reclaim_idle_sessions(&self.jobs, lease, idle, limit, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }
}

impl PgBillingRepo {
    /// One transition transaction of the settlement engine under `span`.
    async fn transact(
        &self,
        span: tracing::Span,
        lease: Option<Lease>,
        items: Vec<Item>,
    ) -> Result<Settled, BillingError> {
        let mut n = Statements::default();
        let result = settle::transact(&self.jobs, &*self.ids, lease, items, &[], &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }

    /// The outcome of a one-operation transition transaction.
    async fn transact_one(
        &self,
        span: tracing::Span,
        lease: Option<Lease>,
        item: Item,
    ) -> Result<SettleOutcome, BillingError> {
        let op = item.op;
        self.transact(span, lease, vec![item])
            .await?
            .items
            .into_iter()
            .find(|settled| settled.op == op)
            .map(|settled| settled.outcome)
            .ok_or_else(|| persistence(format!("no transition outcome for {op}")))
    }
}

/// The audit record of a billing write by `actor`.
fn user_audit(ids: &dyn IdGen, actor: UserId) -> AuditEntry {
    AuditEntry {
        id: EventId::new(ids.ulid()),
        actor_kind: AuditActorKind::User,
        actor_id: actor.to_string(),
    }
}

/// `BEGIN` + one `UPDATE … RETURNING`: every operation moves from reserved to dispatched under
/// one lease (generation = the batch's highest generation + 1), with `lease_until` and
/// `dispatched_at` taken from one `clock_timestamp()` (D7). The rows are locked in id order first,
/// so a concurrent dispatch of the same operations waits and then reports their committed state.
/// Any operation that cannot move rolls the whole batch back.
async fn dispatch(
    pool: &PgPool,
    cfg: BillingConfig,
    ops: &[OperationId],
    owner: InstanceId,
    n: &mut Statements,
) -> Result<Dispatched, BillingError> {
    let ttl_us = duration_to_micros(cfg.lease_ttl).map_err(persistence)?;
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match dispatch_in(&mut tx, ttl_us, ops, owner, n).await {
        Ok(dispatched) => {
            tx.commit().await.map_err(persistence)?;
            Ok(dispatched)
        }
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            Err(e)
        }
    }
}

/// The dispatch statement inside the open transaction `tx`; the caller commits or rolls back.
async fn dispatch_in(
    tx: &mut sqlx::Transaction<'static, sqlx::Postgres>,
    ttl_us: i64,
    ops: &[OperationId],
    owner: InstanceId,
    n: &mut Statements,
) -> Result<Dispatched, BillingError> {
    let ids: Vec<Uuid> = ops.iter().map(|op| to_uuid(op.ulid())).collect();
    n.sent();
    let rows = sqlx::query!(
        r#"WITH locked AS (SELECT id, state, lease_generation FROM billing_operations
                            WHERE id = ANY($1) ORDER BY id FOR UPDATE),
                now AS (SELECT clock_timestamp() AS t),
                gen AS (SELECT COALESCE(max(lease_generation), 0) + 1 AS g FROM locked),
                up AS (UPDATE billing_operations o
                          SET state = 'dispatched', lease_owner = $2, lease_generation = gen.g,
                              lease_until = now.t + $3::bigint * interval '1 microsecond',
                              dispatched_at = now.t
                         FROM locked, now, gen
                        WHERE o.id = locked.id AND locked.state = 'reserved'
                    RETURNING o.id, o.lease_generation, o.lease_until)
           SELECT w.id AS "id!", up.lease_generation AS "generation?",
                  (extract(epoch FROM up.lease_until) * 1000000)::bigint AS "lease_until_us?",
                  locked.state AS "state?"
             FROM unnest($1::uuid[]) WITH ORDINALITY AS w(id, ord)
             LEFT JOIN up ON up.id = w.id
             LEFT JOIN locked ON locked.id = w.id
            ORDER BY w.ord"#,
        &ids,
        to_uuid(owner.ulid()),
        ttl_us
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(persistence)?;
    let mut granted = None;
    for row in &rows {
        let (Some(generation), Some(until)) = (row.generation, row.lease_until_us) else {
            return Err(not_dispatchable(row.id, row.state.as_deref()));
        };
        granted = Some((generation, until));
    }
    let Some((generation, until)) = granted else {
        return Err(BillingError::InvalidTransition {
            from: "none",
            event: "dispatch",
        });
    };
    Ok(Dispatched {
        lease: Lease {
            owner,
            generation: generation_of(generation)?,
        },
        lease_until: ts_from_micros(until).map_err(persistence)?,
    })
}

/// `BEGIN` + S1 the operation `FOR UPDATE` + S2 the take-over: when the domain allows it
/// (`billing::take_over`, only an uncertain operation in P2) the lease moves to `owner` with
/// generation + 1 and a new `lease_until` (D7), so every later write of the previous holder is
/// fenced (§8.7.1). A refused take-over writes nothing.
async fn take_over(
    pool: &PgPool,
    cfg: BillingConfig,
    op: OperationId,
    owner: InstanceId,
    n: &mut Statements,
) -> Result<Lease, BillingError> {
    let ttl_us = duration_to_micros(cfg.lease_ttl).map_err(persistence)?;
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    let lease = take_over_in(&mut tx, ttl_us, op, owner, n).await;
    match lease {
        Ok(lease) => {
            tx.commit().await.map_err(persistence)?;
            Ok(lease)
        }
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            Err(e)
        }
    }
}

async fn take_over_in(
    tx: &mut sqlx::Transaction<'static, sqlx::Postgres>,
    ttl_us: i64,
    op: OperationId,
    owner: InstanceId,
    n: &mut Statements,
) -> Result<Lease, BillingError> {
    let id = to_uuid(op.ulid());
    n.sent();
    let state = sqlx::query_scalar!(
        "SELECT state FROM billing_operations WHERE id = $1 FOR UPDATE",
        id
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(persistence)?
    .ok_or(BillingError::NotFound(op))?;
    let from = parse_state(&state).map_err(persistence)?;
    domain_take_over(from, TakeOver::Resolution).map_err(|e| BillingError::InvalidTransition {
        from: e.from,
        event: e.event,
    })?;
    n.sent();
    let generation = bump_lease(tx, ttl_us, id, owner).await?;
    Ok(Lease { owner, generation })
}

/// One statement: the lease of the locked operation `id` moves to `owner` with generation + 1
/// and `lease_until = clock_timestamp() + ttl` (D7); returns the new generation.
pub(super) async fn bump_lease(
    tx: &mut sqlx::Transaction<'static, sqlx::Postgres>,
    ttl_us: i64,
    id: Uuid,
    owner: InstanceId,
) -> Result<u64, BillingError> {
    let generation = sqlx::query_scalar!(
        "UPDATE billing_operations
            SET lease_owner = $2, lease_generation = lease_generation + 1,
                lease_until = clock_timestamp() + $3::bigint * interval '1 microsecond',
                taken_over_from = COALESCE(taken_over_from, lease_owner),
                taken_over_at = COALESCE(taken_over_at, clock_timestamp())
          WHERE id = $1
         RETURNING lease_generation",
        id,
        to_uuid(owner.ulid()),
        ttl_us
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)?;
    generation_of(generation)
}

/// `BEGIN` + S1 the account `FOR UPDATE` + S2 `adjustments += amount` with its
/// `budget_adjustments` row, reading the org (and team) owning the account's scope + S3 the audit
/// record with the amount and reason (§8.11.3). Scopes without an owning org row (tags, model
/// groups, ...) audit without org. The limit copies and their policy
/// version are untouched: admission reads `adjustments` under the same lock (plan review 6). An
/// adjustment never creates an account (its limit copies would be unknown).
#[allow(clippy::too_many_arguments)] // the transaction's collaborators, the account, the amount, its reason, actor and idempotency key
async fn adjust_budget(
    pool: &PgPool,
    ids: &dyn IdGen,
    account: &AccountKey,
    amount: Money,
    reason: &str,
    actor: UserId,
    idem: Option<&IdempotencyKey>,
    n: &mut Statements,
) -> Result<AdjustOutcome, BillingError> {
    if amount.is_negative() || amount == Money::ZERO {
        return Err(BillingError::InvalidBatch("an adjustment must be positive"));
    }
    if reason.is_empty() || reason.chars().count() > REASON_MAX_CHARS {
        return Err(BillingError::InvalidBatch(
            "an adjustment reason has 1 to 1000 characters",
        ));
    }
    let scope_id = owner_entity_id(account)?;
    let id = Uuid::from_bytes(account_id(account));
    let adjustment_ulid = ids.ulid();
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    if let Some(key) = idem {
        match claim(&mut tx, key).await.map_err(persistence)? {
            IdemOutcome::Fresh => {}
            IdemOutcome::Mismatch => {
                tx.rollback().await.map_err(persistence)?;
                return Err(BillingError::IdempotencyMismatch);
            }
            IdemOutcome::Replay { resource_id, .. } => {
                tx.rollback().await.map_err(persistence)?;
                return Ok(AdjustOutcome::Replayed {
                    adjustment_id: resource_id,
                });
            }
        }
    }
    n.sent_lock();
    let locked = sqlx::query_scalar!(
        "SELECT id FROM budget_accounts WHERE id = $1 FOR UPDATE",
        id
    )
    .fetch_optional(&mut *tx)
    .await
    .map_err(persistence)?;
    n.lock_acquired();
    if locked.is_none() {
        tx.rollback().await.map_err(persistence)?;
        return Err(BillingError::AccountNotFound(account.canonical()));
    }
    n.sent();
    let owner = sqlx::query!(
        r#"WITH acc AS (
             UPDATE budget_accounts SET adjustments = adjustments + $2, updated_at = clock_timestamp()
              WHERE id = $1 RETURNING id),
           adj AS (
             INSERT INTO budget_adjustments (id, account_id, amount, reason, actor_user_id)
             SELECT $3, acc.id, $2, $4, $5 FROM acc RETURNING 1 AS one)
           SELECT (SELECT count(*) FROM adj) AS "adjusted!",
                  CASE $6::text
                    WHEN 'org' THEN $7::uuid
                    WHEN 'team' THEN (SELECT org_id FROM teams WHERE id = $7::uuid)
                    WHEN 'project' THEN (SELECT org_id FROM projects WHERE id = $7::uuid)
                    WHEN 'key' THEN (SELECT org_id FROM api_keys WHERE id = $7::uuid)
                    WHEN 'membership' THEN (SELECT org_id FROM memberships WHERE id = $7::uuid)
                    WHEN 'end_user' THEN (SELECT org_id FROM end_users WHERE id = $7::uuid)
                  END AS "org_id?",
                  CASE $6::text
                    WHEN 'team' THEN $7::uuid
                    WHEN 'project' THEN (SELECT team_id FROM projects WHERE id = $7::uuid)
                    WHEN 'key' THEN (SELECT team_id FROM api_keys WHERE id = $7::uuid)
                    WHEN 'membership' THEN (SELECT team_id FROM memberships WHERE id = $7::uuid)
                  END AS "team_id?""#,
        id,
        amount.amount(),
        to_uuid(adjustment_ulid),
        reason,
        to_uuid(actor.ulid()),
        account.scope.kind.as_str(),
        scope_id
    )
    .fetch_one(&mut *tx)
    .await
    .map_err(persistence)?;
    if owner.adjusted != 1 {
        tx.rollback().await.map_err(persistence)?;
        return Err(persistence(format!(
            "the adjustment wrote {} rows, expected 1",
            owner.adjusted
        )));
    }
    n.sent();
    write_audit_details(
        &mut tx,
        &user_audit(ids, actor),
        Audited {
            action: "budget.adjust",
            target_kind: "budget_account",
            target_id: id.to_string(),
            org: owner.org_id.map(|org| OrgId::new(from_uuid(org))),
            team: owner.team_id.map(|team| TeamId::new(from_uuid(team))),
        },
        &serde_json::json!({
            "account": account.canonical(),
            "amount": amount,
            "reason": reason,
        }),
    )
    .await
    .map_err(persistence)?;
    let adjustment_id = adjustment_ulid.to_string();
    if let Some(key) = idem {
        finish(
            &mut tx,
            key,
            Some(&adjustment_id),
            201,
            Some(&serde_json::json!({"adjustment_id": adjustment_id})),
        )
        .await
        .map_err(persistence)?;
    }
    tx.commit().await.map_err(persistence)?;
    Ok(AdjustOutcome::Applied { adjustment_id })
}

/// The entity id of an account whose owner is an org, team, project, key, membership or end
/// user (the scopes whose owning org the audit record names); `None` for other scopes. A
/// malformed id of such a scope is rejected before anything is written.
fn owner_entity_id(account: &AccountKey) -> Result<Option<Uuid>, BillingError> {
    match account.scope.kind {
        ScopeKind::Org
        | ScopeKind::Team
        | ScopeKind::Project
        | ScopeKind::Key
        | ScopeKind::Membership
        | ScopeKind::EndUser => account
            .scope
            .id
            .parse::<ulid::Ulid>()
            .map(|id| Some(to_uuid(id)))
            .map_err(|_| BillingError::InvalidBatch("the account's owner id is not an entity id")),
        ScopeKind::Tag
        | ScopeKind::ModelGroup
        | ScopeKind::AgentSession
        | ScopeKind::McpServer
        | ScopeKind::ShadowEvalJob
        | ScopeKind::EnqueuedTokens => Ok(None),
    }
}

fn generation_of(generation: i64) -> Result<u64, BillingError> {
    u64::try_from(generation)
        .map_err(|_| persistence(DbError::IntegerOutOfRange("lease_generation")))
}

/// Why `id` was not dispatched: it does not exist, or its state does not accept `dispatch`.
fn not_dispatchable(id: Uuid, state: Option<&str>) -> BillingError {
    let Some(state) = state else {
        return BillingError::NotFound(OperationId::new(from_uuid(id)));
    };
    match parse_state(state) {
        Ok(state) => BillingError::InvalidTransition {
            from: state.name(),
            event: "dispatch",
        },
        Err(e) => persistence(e),
    }
}

fn parse_state(state: &str) -> Result<BillingOpState, DbError> {
    state.parse().map_err(|_| DbError::Unreadable {
        column: "billing_operations.state",
        value: state.to_owned(),
    })
}

fn persistence(e: impl std::fmt::Display) -> BillingError {
    BillingError::Persistence(e.to_string())
}

impl litellm_ports::billing::BillingScopes for PgBillingRepo {
    fn scope_of<'a>(
        &'a self,
        request: litellm_domain::ids::RequestId,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<Option<litellm_ports::billing::BillingScope>, BillingError>,
    > {
        Box::pin(async move {
            let row = sqlx::query!(
                r#"SELECT o.org_id, o.team_id, o.project_id, o.key_id, o.user_id, o.end_user_id,
                          r.id AS "root_id?", COALESCE(r.limit_policy, rt.policy) AS "limit_policy?",
                          r.limit_version AS "limit_version?", e.external_id AS "end_user_external?"
                     FROM (SELECT org_id, team_id, project_id, key_id, user_id, end_user_id
                             FROM billing_operations
                            WHERE request_id = $1 AND role = 'primary'
                            ORDER BY attempt_index, part_index, slot LIMIT 1) o
                     LEFT JOIN api_keys k ON k.id = o.key_id
                     LEFT JOIN api_keys r ON r.id = k.lineage_root_id
                     LEFT JOIN limit_policy_templates rt
                            ON rt.id = r.limit_template_id AND rt.deleted_at IS NULL
                     LEFT JOIN end_users e ON e.id = o.end_user_id"#,
                crate::ids::to_uuid(request.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(persistence)?;
            let Some(r) = row else {
                return Ok(None);
            };
            // A request attributed to a key whose limits cannot be read has no scope: its
            // budget could not be applied, so nothing is billed to it.
            if r.end_user_id.is_some() && r.end_user_external.is_none() {
                return Ok(None);
            }
            let key_limits = match (r.key_id, r.root_id, r.limit_version) {
                (None, _, _) => None,
                (Some(_), Some(root), Some(version)) => Some(litellm_ports::billing::KeyLimits {
                    lineage_root: litellm_domain::ids::ApiKeyId::new(crate::ids::from_uuid(root)),
                    policy: r
                        .limit_policy
                        .map(serde_json::from_value::<litellm_domain::limits::LimitPolicy>)
                        .transpose()
                        .map_err(persistence)?,
                    version: u64::try_from(version).map_err(persistence)?,
                }),
                (Some(_), _, _) => return Ok(None),
            };
            Ok(Some(litellm_ports::billing::BillingScope {
                key_limits,
                end_user_external: r.end_user_external,
                org: litellm_domain::ids::OrgId::new(crate::ids::from_uuid(r.org_id)),
                team: litellm_domain::ids::TeamId::new(crate::ids::from_uuid(r.team_id)),
                project: r
                    .project_id
                    .map(|id| litellm_domain::ids::ProjectId::new(crate::ids::from_uuid(id))),
                key: r
                    .key_id
                    .map(|id| litellm_domain::ids::ApiKeyId::new(crate::ids::from_uuid(id))),
                user: r
                    .user_id
                    .map(|id| litellm_domain::ids::UserId::new(crate::ids::from_uuid(id))),
                end_user: r
                    .end_user_id
                    .map(|id| litellm_domain::ids::EndUserId::new(crate::ids::from_uuid(id))),
            }))
        })
    }
}
