//! Harness billing (design §8.23.6, §8.7.1): one reservation of the session's upper bound that
//! lives in the ledger, not in a process, and is settled turn by turn.
//!
//! The reservation is one dispatched operation whose lease belongs to the session, not to a
//! gateway instance, so any instance can renew it and a restart loses nothing. Each turn report
//! settles that operation on the seconds the runner reports, clamped to what is left of the
//! reservation, and arms the next operation on the rest in the same transaction. Every
//! operation of a session is one part (`part_index` = turn number) of one request whose id is the
//! session id, so a report that arrives twice reads the same operations back.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

use jiff::Timestamp;
use litellm_domain::admission::scopes::{principal_scopes, resource_budget_scopes};
use litellm_domain::billing::{
    BillingEvent, ChargePolicy, OperationRole, SettlementBasis, SettlementContract, Slot,
    UsageOrigin,
};
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::bound::{PRICE_MISSING, Unboundable, UpperBound, price_upper_bound};
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{HarnessSessionId, InstanceId, OperationId, RequestId, SandboxProfileId};
use litellm_domain::money::Quantity;
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, Attribution, BillingError, BillingRepo, BudgetScope, EventMeta,
    Lease, OperationKey, OperationSpec, PeriodAnchor, SettleItem, SettlementBatch,
};
use litellm_ports::clock::Clock;
use litellm_ports::platform::{SessionBillingState, StoredHarnessSession};
use litellm_ports::provider::{PriceLookup, ProviderId};

use super::session::SessionCaller;
use crate::config::SnapshotHandle;

const PRICE_PROVIDER: &str = "sandbox_profile";
const LEASE_GENERATION: u64 = 1;
const UNPRICED: Unboundable = Unboundable {
    unit: "sandbox",
    reason: PRICE_MISSING,
};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SandboxBillingError {
    #[error("the hard budget cannot hold the session")]
    BudgetExceeded,
    #[error("the sandbox profile cannot be priced: {0}")]
    Unpriced(Unboundable),
    #[error("not permitted")]
    Forbidden,
    #[error("turn {got} was reported while turn {expected} is the next to settle")]
    OutOfOrder { expected: u32, got: u32 },
    #[error("the session holds no reservation")]
    NoReservation,
    #[error("billing is not ready")]
    NotReady,
    #[error("billing is unavailable")]
    Unavailable,
}

fn ledger_failure(error: &impl std::fmt::Display) -> SandboxBillingError {
    tracing::error!(event = "sandbox_billing_ledger_failed", error = %error);
    SandboxBillingError::Unavailable
}

/// Who is billed and against which budgets, as the session's principal resolves them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BillingScope {
    pub attribution: Attribution,
    pub budgets: Vec<BudgetScope>,
}

impl BillingScope {
    pub fn of(
        caller: &SessionCaller,
        profile: SandboxProfileId,
    ) -> Result<BillingScope, SandboxBillingError> {
        let own = principal_scopes(&caller.facts).map_err(|_| SandboxBillingError::Forbidden)?;
        let budgets = own
            .into_iter()
            .chain(resource_budget_scopes(
                &caller.facts,
                ResourceRef::SandboxProfile(profile),
            ))
            .filter_map(|scope| {
                scope.budget.map(|budget| BudgetScope {
                    scope: scope.scope,
                    budget,
                    policy_version: scope.policy_version,
                })
            })
            .collect();
        Ok(BillingScope {
            attribution: Attribution {
                org: caller.org,
                team: caller.team,
                project: caller.project,
                key: caller.key,
                user: caller.user,
                membership: caller.membership,
                end_user: None,
                tags: Vec::new(),
            },
            budgets,
        })
    }
}

/// What the profile says about the session's cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SandboxTerms {
    pub profile: SandboxProfileId,
    pub max_session_seconds: u32,
}

/// The seconds the runner reports for turn `turn` (counted from 0).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnReport {
    pub turn: u32,
    pub seconds: u64,
    pub runner_instance: String,
    pub interrupted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnSettlement {
    Settled {
        charged_seconds: u64,
        clamped: bool,
        /// The operation that now reserves what is left, `None` when nothing is left or the
        /// hard budget cannot hold it.
        next: Option<SessionBillingState>,
        budget_exhausted: bool,
    },
    Duplicate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEnd {
    Closed,
    Expired,
    Lost,
}

pub trait SessionBilling: Send + Sync {
    fn reserve(
        &self,
        scope: &BillingScope,
        terms: &SandboxTerms,
        session: HarnessSessionId,
    ) -> impl Future<Output = Result<SessionBillingState, SandboxBillingError>> + Send;

    /// Gives back the reservation of a session that never started.
    fn release(
        &self,
        terms: &SandboxTerms,
        session: HarnessSessionId,
        state: &SessionBillingState,
    ) -> impl Future<Output = Result<(), SandboxBillingError>> + Send;

    fn settle_turn(
        &self,
        scope: &BillingScope,
        terms: &SandboxTerms,
        session: &StoredHarnessSession,
        report: &TurnReport,
    ) -> impl Future<Output = Result<TurnSettlement, SandboxBillingError>> + Send;

    fn settle_end(
        &self,
        terms: &SandboxTerms,
        session: &StoredHarnessSession,
        end: SessionEnd,
    ) -> impl Future<Output = Result<(), SandboxBillingError>> + Send;

    /// Extends the lease of the reservations of the live sessions; returns how many were renewed.
    fn renew(&self, live: &[(HarnessSessionId, OperationId)])
    -> impl Future<Output = usize> + Send;
}

/// The price version new operations are admitted under.
pub trait PriceVersionSource: Send + Sync {
    fn current(&self) -> Option<PriceVersion>;
}

impl PriceVersionSource for SnapshotHandle {
    fn current(&self) -> Option<PriceVersion> {
        let snapshot = self.load();
        let catalog = snapshot.global.active_catalog.as_ref()?;
        Some(PriceVersion {
            catalog: catalog.id,
            overrides: OverridesRevision(snapshot.global.overrides_revision),
        })
    }
}

pub struct SandboxBilling<B, C> {
    ledger: B,
    prices: Arc<dyn PriceLookup>,
    versions: Arc<dyn PriceVersionSource>,
    clock: C,
}

fn owner_of(session: HarnessSessionId) -> InstanceId {
    InstanceId::new(session.ulid())
}

fn lease_of(session: HarnessSessionId) -> Lease {
    Lease {
        owner: owner_of(session),
        generation: LEASE_GENERATION,
    }
}

fn units(seconds: u64, sessions: u64) -> Usage {
    Usage {
        service: BTreeMap::from([
            (ServiceUnit::SandboxSeconds, Quantity::from_u64(seconds)),
            (ServiceUnit::SandboxSessions, Quantity::from_u64(sessions)),
        ]),
        ..Usage::default()
    }
}

fn admit_failure(error: AdmitError) -> SandboxBillingError {
    match error {
        AdmitError::BudgetExceeded { .. } => SandboxBillingError::BudgetExceeded,
        other => ledger_failure(&other),
    }
}

impl<B: BillingRepo, C: Clock> SandboxBilling<B, C> {
    pub fn new(
        ledger: B,
        prices: Arc<dyn PriceLookup>,
        versions: Arc<dyn PriceVersionSource>,
        clock: C,
    ) -> SandboxBilling<B, C> {
        SandboxBilling {
            ledger,
            prices,
            versions,
            clock,
        }
    }

    fn entry(
        &self,
        profile: SandboxProfileId,
        version: &PriceVersion,
        at: Timestamp,
    ) -> Result<Arc<CatalogEntry>, SandboxBillingError> {
        self.prices
            .model_at(
                version,
                &ProviderId(PRICE_PROVIDER.to_owned()),
                &profile.to_string(),
                at,
            )
            .ok_or(SandboxBillingError::Unpriced(UNPRICED))
    }

    fn bound(
        &self,
        profile: SandboxProfileId,
        version: PriceVersion,
        at: Timestamp,
        seconds: u64,
        sessions: u64,
    ) -> Result<UpperBound, SandboxBillingError> {
        let entry = self.entry(profile, &version, at)?;
        let ctx = PricingContext {
            at,
            explicit_cache: false,
            price_version: version,
        };
        let usage = Usage {
            usage_source: litellm_domain::usage::UsageSource::Estimated,
            ..units(seconds, sessions)
        };
        price_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        )
        .map_err(SandboxBillingError::Unpriced)
    }

    fn batch(
        &self,
        scope: &BillingScope,
        session: HarnessSessionId,
        part: u32,
        profile: SandboxProfileId,
        (bound, priced_at): (UpperBound, Timestamp),
    ) -> AdmissionBatch {
        let request = RequestId::from_ulid(session.ulid());
        AdmissionBatch {
            request_id: request,
            anchor: if part == 0 {
                PeriodAnchor::Transaction
            } else {
                PeriodAnchor::Root
            },
            attribution: scope.attribution.clone(),
            budgets: scope.budgets.clone(),
            ops: vec![OperationSpec {
                key: OperationKey {
                    request_id: request,
                    attempt_index: 0,
                    part_index: part,
                    slot: Slot::PRIMARY,
                },
                role: OperationRole::Primary,
                parent: None,
                origin: UsageOrigin::Harness,
                resource: ResourceRef::SandboxProfile(profile),
                deployment: None,
                provider: None,
                captured_model: None,
                parent_resource: None,
                contract: SettlementContract::Metered,
                charge: ChargePolicy::Billable,
                bound,
                priced_at,
            }],
            effects: Vec::new(),
        }
    }

    fn item(
        &self,
        terms: &SandboxTerms,
        state: &SessionBillingState,
        event: BillingEvent,
        usage: Usage,
        evidence: Option<serde_json::Value>,
    ) -> Result<SettleItem, SandboxBillingError> {
        let entry = self.entry(
            terms.profile,
            &state.price_version,
            state.priced_at.unwrap_or(state.event_at),
        )?;
        let ctx = PricingContext {
            at: state.event_at,
            explicit_cache: false,
            price_version: state.price_version,
        };
        let cost = apply(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        )
        .map_err(|error| ledger_failure(&error))?;
        if !cost.price_missing.is_empty() {
            return Err(SandboxBillingError::Unpriced(UNPRICED));
        }
        Ok(SettleItem {
            op: state.op,
            event,
            usage_detail: UsageDetail::Service {
                family: EndpointFamily::Sandbox,
                target: TargetRef::SandboxProfile(terms.profile),
                deployment: None,
                provider: String::new(),
                usage,
            },
            cost,
            evidence,
            meta: EventMeta::default(),
            free_quota: None,
            settle_at_reservation: None,
        })
    }

    async fn settle_alone(
        &self,
        session: HarnessSessionId,
        item: SettleItem,
    ) -> Result<(), SandboxBillingError> {
        self.ledger
            .settle(SettlementBatch {
                lease: Some(lease_of(session)),
                items: vec![item],
                release: Vec::new(),
                effects: Vec::new(),
            })
            .await
            .map(|_| ())
            .map_err(|error| ledger_failure(&error))
    }

    /// Settles `item` and arms `batch`. A report that was settled and armed before but never
    /// recorded finds its operation final and its successor dispatched, so the transaction is
    /// refused at the dispatch and the result is read back instead.
    async fn settle_and_arm(
        &self,
        session: HarnessSessionId,
        item: SettleItem,
        batch: AdmissionBatch,
        version: PriceVersion,
    ) -> Result<Option<SessionBillingState>, SandboxBillingError> {
        let settlement = SettlementBatch {
            lease: Some(lease_of(session)),
            items: vec![item.clone()],
            release: Vec::new(),
            effects: Vec::new(),
        };
        match self
            .ledger
            .settle_and_arm(settlement, batch.clone(), owner_of(session))
            .await
        {
            Ok(armed) => Ok(armed.admitted.ops.first().map(|op| SessionBillingState {
                op: op.id,
                event_at: op.event_at,
                priced_at: op.priced_at,
                price_version: version,
            })),
            Err(AdmitError::BudgetExceeded { .. }) => {
                self.settle_alone(session, item).await?;
                Ok(None)
            }
            Err(AdmitError::Billing(BillingError::InvalidTransition {
                event: "dispatch", ..
            })) => {
                self.settle_alone(session, item).await?;
                let admitted = self.ledger.admit(batch).await.map_err(admit_failure)?;
                Ok(admitted.ops.first().map(|op| SessionBillingState {
                    op: op.id,
                    event_at: op.event_at,
                    priced_at: op.priced_at,
                    price_version: version,
                }))
            }
            Err(other) => Err(admit_failure(other)),
        }
    }

    /// The seconds a turn that never reported ran, up to the runner's last heartbeat (the same
    /// instant whoever settles the session and whenever it does). `None` without a turn in flight.
    fn running_seconds(session: &StoredHarnessSession) -> Option<u64> {
        let started = session.turn_started_at?;
        if session.last_turn_at.is_some_and(|ended| ended >= started) {
            return None;
        }
        let until = session.heartbeat_at.unwrap_or(started);
        let elapsed = until.duration_since(started).as_secs();
        Some(u64::try_from(elapsed).unwrap_or(0))
    }
}

impl<B: BillingRepo, C: Clock> SessionBilling for SandboxBilling<B, C> {
    async fn reserve(
        &self,
        scope: &BillingScope,
        terms: &SandboxTerms,
        session: HarnessSessionId,
    ) -> Result<SessionBillingState, SandboxBillingError> {
        let version = self
            .versions
            .current()
            .ok_or(SandboxBillingError::NotReady)?;
        let priced_at = self.clock.now();
        let bound = self.bound(
            terms.profile,
            version,
            priced_at,
            u64::from(terms.max_session_seconds),
            1,
        )?;
        let batch = self.batch(scope, session, 0, terms.profile, (bound, priced_at));
        let admitted = self.ledger.admit(batch).await.map_err(admit_failure)?;
        let op = admitted
            .ops
            .first()
            .ok_or(SandboxBillingError::Unavailable)?;
        let state = SessionBillingState {
            op: op.id,
            event_at: op.event_at,
            priced_at: op.priced_at,
            price_version: version,
        };
        if let Err(error) = self.ledger.dispatch(&[op.id], owner_of(session)).await {
            if let Err(abort) = self.ledger.abort_before_dispatch(&[op.id]).await {
                tracing::error!(event = "sandbox_reservation_abort_failed", error = %abort);
            }
            return Err(ledger_failure(&error));
        }
        Ok(state)
    }

    async fn release(
        &self,
        terms: &SandboxTerms,
        session: HarnessSessionId,
        state: &SessionBillingState,
    ) -> Result<(), SandboxBillingError> {
        let item = self.item(
            terms,
            state,
            BillingEvent::SettleNotInvoked,
            Usage::default(),
            None,
        )?;
        self.settle_alone(session, item).await
    }

    async fn settle_turn(
        &self,
        scope: &BillingScope,
        terms: &SandboxTerms,
        session: &StoredHarnessSession,
        report: &TurnReport,
    ) -> Result<TurnSettlement, SandboxBillingError> {
        if report.turn < session.billed_turns {
            return Ok(TurnSettlement::Duplicate);
        }
        if report.turn > session.billed_turns {
            return Err(SandboxBillingError::OutOfOrder {
                expected: session.billed_turns,
                got: report.turn,
            });
        }
        let state = session
            .billing
            .as_ref()
            .ok_or(SandboxBillingError::NoReservation)?;
        let remaining = u64::from(terms.max_session_seconds).saturating_sub(session.billed_seconds);
        let charged = report.seconds.min(remaining);
        let clamped = report.seconds > remaining;
        if clamped {
            tracing::warn!(
                event = "sandbox_report_clamped",
                session = %session.id,
                turn = report.turn,
                reported = report.seconds,
                charged,
                runner = %report.runner_instance
            );
        }
        let first = u64::from(report.turn == 0);
        let (basis, evidence) = if report.interrupted {
            let evidence = serde_json::json!({
                "reason": "client_disconnected",
                "turn": report.turn,
                "turn_started_at": session.turn_started_at.map(|at| at.to_string()),
            });
            (SettlementBasis::PartialEvidence, Some(evidence))
        } else {
            (SettlementBasis::Authoritative, None)
        };
        let item = self.item(
            terms,
            state,
            BillingEvent::Settle { basis },
            units(charged, first),
            evidence,
        )?;
        let left = remaining - charged;
        let next_part = report
            .turn
            .checked_add(1)
            .ok_or(SandboxBillingError::Unavailable)?;
        let next = if left == 0 {
            self.settle_alone(session.id, item).await?;
            None
        } else {
            let version = self
                .versions
                .current()
                .ok_or(SandboxBillingError::NotReady)?;
            let priced_at = self.clock.now();
            let bound = self.bound(terms.profile, version, priced_at, left, 0)?;
            let batch = self.batch(
                scope,
                session.id,
                next_part,
                terms.profile,
                (bound, priced_at),
            );
            self.settle_and_arm(session.id, item, batch, version)
                .await?
        };
        Ok(TurnSettlement::Settled {
            charged_seconds: charged,
            clamped,
            next,
            budget_exhausted: left > 0 && next.is_none(),
        })
    }

    async fn settle_end(
        &self,
        terms: &SandboxTerms,
        session: &StoredHarnessSession,
        end: SessionEnd,
    ) -> Result<(), SandboxBillingError> {
        let Some(state) = session.billing.as_ref() else {
            return Ok(());
        };
        let first = u64::from(session.billed_turns == 0);
        let item = match Self::running_seconds(session) {
            Some(elapsed) => {
                let remaining =
                    u64::from(terms.max_session_seconds).saturating_sub(session.billed_seconds);
                let evidence = serde_json::json!({
                    "reason": match end {
                        SessionEnd::Lost => "runner_lost",
                        SessionEnd::Closed => "closed_while_running",
                        SessionEnd::Expired => "expired_while_running",
                    },
                    "last_heartbeat": session.heartbeat_at.map(|at| at.to_string()),
                    "turn_started_at": session.turn_started_at.map(|at| at.to_string()),
                });
                self.item(
                    terms,
                    state,
                    BillingEvent::Settle {
                        basis: SettlementBasis::PartialEvidence,
                    },
                    units(elapsed.min(remaining), first),
                    Some(evidence),
                )?
            }
            None if first == 1 => self.item(
                terms,
                state,
                BillingEvent::Settle {
                    basis: SettlementBasis::Authoritative,
                },
                units(0, 1),
                None,
            )?,
            None => self.item(
                terms,
                state,
                BillingEvent::SettleNotInvoked,
                Usage::default(),
                None,
            )?,
        };
        self.settle_alone(session.id, item).await
    }

    async fn renew(&self, live: &[(HarnessSessionId, OperationId)]) -> usize {
        let mut renewed = 0;
        for (session, op) in live {
            match self.ledger.renew(&[*op], lease_of(*session)).await {
                Ok(_) => renewed += 1,
                Err(error) => tracing::error!(
                    event = "sandbox_reservation_renew_failed",
                    session = %session,
                    error = %error
                ),
            }
        }
        renewed
    }
}

/// Where one code execution is billed: the request it belongs to, the principal's budgets and the
/// sandbox profile that carries its price.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionScope {
    pub request: RequestId,
    pub scope: BillingScope,
    pub profile: SandboxProfileId,
}

/// What an execution cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionCharge {
    /// The runner ran the code for this many seconds.
    Seconds(u64),
    /// The runner never ran it.
    NotRun,
}

/// The operation slot of an execution next to the model call of the same part.
const EXECUTION_SLOT: Slot = Slot(1);

fn execution_lease(request: RequestId) -> Lease {
    Lease {
        owner: InstanceId::new(request.ulid()),
        generation: LEASE_GENERATION,
    }
}

impl<B: BillingRepo, C: Clock> SandboxBilling<B, C> {
    /// Reserves the upper bound of one execution of at most `max_seconds` as part `part` of the
    /// request, next to the model call of that part. A profile without a price is refused here,
    /// before anything runs.
    pub async fn reserve_execution(
        &self,
        target: &ExecutionScope,
        part: u32,
        max_seconds: u32,
    ) -> Result<SessionBillingState, SandboxBillingError> {
        let version = self
            .versions
            .current()
            .ok_or(SandboxBillingError::NotReady)?;
        let priced_at = self.clock.now();
        let bound = self.bound(
            target.profile,
            version,
            priced_at,
            u64::from(max_seconds),
            0,
        )?;
        let key = OperationKey {
            request_id: target.request,
            attempt_index: 0,
            part_index: part,
            slot: EXECUTION_SLOT,
        };
        let batch = AdmissionBatch {
            request_id: target.request,
            anchor: PeriodAnchor::Root,
            attribution: target.scope.attribution.clone(),
            budgets: target.scope.budgets.clone(),
            ops: vec![OperationSpec {
                key,
                role: OperationRole::Primary,
                parent: None,
                origin: UsageOrigin::Harness,
                resource: ResourceRef::SandboxProfile(target.profile),
                deployment: None,
                provider: None,
                captured_model: None,
                parent_resource: None,
                contract: SettlementContract::Metered,
                charge: ChargePolicy::Billable,
                bound,
                priced_at,
            }],
            effects: Vec::new(),
        };
        let admitted = self.ledger.admit(batch).await.map_err(admit_failure)?;
        let op = admitted
            .ops
            .first()
            .ok_or(SandboxBillingError::Unavailable)?;
        let state = SessionBillingState {
            op: op.id,
            event_at: op.event_at,
            priced_at: op.priced_at,
            price_version: version,
        };
        let lease_owner = execution_lease(target.request).owner;
        if let Err(error) = self.ledger.dispatch(&[op.id], lease_owner).await {
            if let Err(abort) = self.ledger.abort_before_dispatch(&[op.id]).await {
                tracing::error!(event = "sandbox_execution_abort_failed", error = %abort);
            }
            return Err(ledger_failure(&error));
        }
        Ok(state)
    }

    /// Settles the reservation of [`Self::reserve_execution`] on what the execution cost, clamped
    /// to what was reserved.
    pub async fn settle_execution(
        &self,
        target: &ExecutionScope,
        reserved_seconds: u32,
        state: &SessionBillingState,
        charge: ExecutionCharge,
    ) -> Result<(), SandboxBillingError> {
        let terms = SandboxTerms {
            profile: target.profile,
            max_session_seconds: reserved_seconds,
        };
        let (event, usage) = match charge {
            ExecutionCharge::Seconds(seconds) => (
                BillingEvent::Settle {
                    basis: SettlementBasis::Authoritative,
                },
                units(seconds.min(u64::from(reserved_seconds)), 0),
            ),
            ExecutionCharge::NotRun => (BillingEvent::SettleNotInvoked, Usage::default()),
        };
        let item = self.item(&terms, state, event, usage, None)?;
        self.ledger
            .settle(SettlementBatch {
                lease: Some(execution_lease(target.request)),
                items: vec![item],
                release: Vec::new(),
                effects: Vec::new(),
            })
            .await
            .map(|_| ())
            .map_err(|error| ledger_failure(&error))
    }
}
