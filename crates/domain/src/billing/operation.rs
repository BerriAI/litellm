//! Billing operation state machine (§8.7.1 transition table). Each legal
//! transition carries its reservation effect and the settlement basis it
//! records; `Settled` and `Cancelled` are final and absorb every event.

use serde::{Deserialize, Serialize};

use std::str::FromStr;

use super::settlement::SettlementBasis;
use crate::UnknownVariant;
use crate::state::InvalidTransition;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BillingOpState {
    Reserved,
    Dispatched,
    AsyncPending,
    Uncertain,
    Settled,
    Cancelled,
}

impl BillingOpState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Reserved => "reserved",
            Self::Dispatched => "dispatched",
            Self::AsyncPending => "async_pending",
            Self::Uncertain => "uncertain",
            Self::Settled => "settled",
            Self::Cancelled => "cancelled",
        }
    }
}

impl FromStr for BillingOpState {
    type Err = UnknownVariant;

    fn from_str(s: &str) -> Result<BillingOpState, UnknownVariant> {
        [
            Self::Reserved,
            Self::Dispatched,
            Self::AsyncPending,
            Self::Uncertain,
            Self::Settled,
            Self::Cancelled,
        ]
        .into_iter()
        .find(|state| state.name() == s)
        .ok_or_else(|| UnknownVariant(s.to_owned()))
    }
}

/// How the operation's price is determined. `PriceContract` is a priced MCP
/// tool call (§8.10.16): every dispatched outcome is billed at the price-table
/// amount as `Authoritative`, so the operation never becomes uncertain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettlementContract {
    Metered,
    PriceContract,
}

impl SettlementContract {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Metered => "metered",
            Self::PriceContract => "price_contract",
        }
    }
}

impl FromStr for SettlementContract {
    type Err = UnknownVariant;

    fn from_str(s: &str) -> Result<SettlementContract, UnknownVariant> {
        [Self::Metered, Self::PriceContract]
            .into_iter()
            .find(|contract| contract.name() == s)
            .ok_or_else(|| UnknownVariant(s.to_owned()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BillingEvent {
    Admit,
    Accrue { basis: SettlementBasis },
    Dispatch,
    Rebound,
    CacheHitSettle,
    AbortBeforeDispatch,
    LeaseExpired,
    Settle { basis: SettlementBasis },
    SettleNotInvoked,
    AsyncJobAccepted,
    AsyncCancelRequested,
    AsyncJobFinished { basis: SettlementBasis },
    AsyncJobTimeout,
    AsyncJobLost,
    SubmitEvidence { basis: SettlementBasis },
    Resolve,
    ResolveNotExecuted,
}

impl BillingEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Admit => "admit",
            Self::Accrue { .. } => "accrue",
            Self::Dispatch => "dispatch",
            Self::Rebound => "rebound",
            Self::CacheHitSettle => "cache_hit_settle",
            Self::AbortBeforeDispatch => "abort_before_dispatch",
            Self::LeaseExpired => "lease_expired",
            Self::Settle { .. } => "settle",
            Self::SettleNotInvoked => "settle_not_invoked",
            Self::AsyncJobAccepted => "async_job_accepted",
            Self::AsyncCancelRequested => "async_cancel_requested",
            Self::AsyncJobFinished { .. } => "async_job_finished",
            Self::AsyncJobTimeout => "async_job_timeout",
            Self::AsyncJobLost => "async_job_lost",
            Self::SubmitEvidence { .. } => "submit_evidence",
            Self::Resolve => "resolve",
            Self::ResolveNotExecuted => "resolve_not_executed",
        }
    }
}

/// What the transition does to the operation's budget reservations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReservationEffect {
    Reserve,
    Increase,
    Keep,
    ConvertToSettled,
    Release,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BillingStep {
    pub to: BillingOpState,
    pub effect: ReservationEffect,
    /// Basis recorded by a settling step; `None` for non-settling steps and
    /// for manual `Resolve`: its basis lives in `billing_resolutions`, which is
    /// why the operation's basis column is nullable (§8.7.1 write-back).
    pub basis: Option<SettlementBasis>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BillingOutcome {
    Applied(BillingStep),
    /// The operation is already final; the existing result stands and no
    /// account or rollup is touched again.
    AlreadyFinal(BillingOpState),
}

impl BillingOutcome {
    /// A repeated terminal event is an idempotent success: the caller returns
    /// the existing result instead of treating it as an invalid transition (M2).
    pub fn is_already_final(&self) -> bool {
        matches!(self, Self::AlreadyFinal(_))
    }
}

/// `from = None` means the operation does not exist yet.
///
/// Under `SettlementContract::PriceContract` (priced MCP tool, §8.10.16) every
/// dispatched outcome settles as `Authoritative`: an unknown outcome or an
/// expired lease is settled at the price-table amount instead of becoming
/// uncertain, and a dispatched settle claiming any other basis, a
/// `SettleNotInvoked`, or an async hand-off is rejected.
pub fn transition(
    from: Option<BillingOpState>,
    event: &BillingEvent,
    contract: SettlementContract,
) -> Result<BillingOutcome, InvalidTransition> {
    use BillingEvent as E;
    use BillingOpState as S;
    use ReservationEffect as R;
    use SettlementBasis as B;

    let metered = contract == SettlementContract::Metered;
    let step = |to, effect, basis| Ok(BillingOutcome::Applied(BillingStep { to, effect, basis }));
    match (from, *event) {
        (Some(s @ (S::Settled | S::Cancelled)), _) => Ok(BillingOutcome::AlreadyFinal(s)),
        (None, E::Admit) => step(S::Reserved, R::Reserve, None),
        (
            None,
            E::Accrue {
                basis: B::ContractEstimated,
            },
        ) => step(S::Settled, R::ConvertToSettled, Some(B::ContractEstimated)),
        (Some(S::Reserved), E::Dispatch) => step(S::Dispatched, R::Keep, None),
        (Some(s @ (S::Reserved | S::Dispatched)), E::Rebound) => step(s, R::Increase, None),
        (Some(S::Reserved), E::CacheHitSettle) => {
            step(S::Settled, R::ConvertToSettled, Some(B::ProvenZero))
        }
        (Some(S::Reserved), E::AbortBeforeDispatch | E::LeaseExpired) => {
            step(S::Cancelled, R::Release, None)
        }
        (
            Some(S::Dispatched),
            E::Settle {
                basis: B::Authoritative,
            },
        ) => step(S::Settled, R::ConvertToSettled, Some(B::Authoritative)),
        (
            Some(S::Dispatched),
            E::Settle {
                basis: basis @ (B::ProvenZero | B::ContractEstimated | B::PartialEvidence),
            },
        ) if metered => step(S::Settled, R::ConvertToSettled, Some(basis)),
        (Some(S::Dispatched), E::SettleNotInvoked) if metered => {
            step(S::Settled, R::ConvertToSettled, Some(B::ProvenZero))
        }
        (Some(S::Dispatched), E::Settle { basis: B::Unknown } | E::LeaseExpired) => {
            match contract {
                SettlementContract::Metered => step(S::Uncertain, R::Keep, None),
                SettlementContract::PriceContract => {
                    step(S::Settled, R::ConvertToSettled, Some(B::Authoritative))
                }
            }
        }
        (Some(S::Dispatched), E::AsyncJobAccepted) if metered => {
            step(S::AsyncPending, R::Keep, None)
        }
        (Some(S::AsyncPending), E::AsyncCancelRequested) => step(S::AsyncPending, R::Keep, None),
        (Some(S::AsyncPending), E::Rebound) => step(S::AsyncPending, R::Increase, None),
        (
            Some(S::AsyncPending),
            E::AsyncJobFinished {
                basis: basis @ (B::Authoritative | B::ProvenZero | B::PartialEvidence),
            },
        ) => step(S::Settled, R::ConvertToSettled, Some(basis)),
        (Some(S::AsyncPending), E::AsyncJobTimeout | E::AsyncJobLost) => {
            step(S::Uncertain, R::Keep, None)
        }
        (
            Some(S::Uncertain),
            E::SubmitEvidence {
                basis: basis @ (B::Authoritative | B::PartialEvidence),
            },
        ) => step(S::Settled, R::ConvertToSettled, Some(basis)),
        // The verified amount and evidence go to `billing_resolutions`.
        (Some(S::Uncertain), E::Resolve) => step(S::Settled, R::ConvertToSettled, None),
        (Some(S::Uncertain), E::ResolveNotExecuted) => step(S::Cancelled, R::Release, None),
        _ => Err(InvalidTransition {
            from: from.map_or("none", |s| s.name()),
            event: event.name(),
        }),
    }
}

/// Which generation a write must present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fencing {
    None,
    LeaseGeneration,
    PollGeneration,
    EvidenceOnly,
}

/// All writes check the lease generation, except `submit_evidence` (checked
/// against evidence) and writes on `async_pending` (checked against
/// `async_jobs.poll_generation`); creating an operation has nothing to fence.
///
/// This only names the generation; the repository compares the generation the
/// writer presents against the stored one in the same conditional update and
/// rejects a stale writer. A manual resolve takes over the lease first (bumping
/// the lease generation), so a late write from the original holder is fenced.
pub fn fencing(from: Option<BillingOpState>, event: &BillingEvent) -> Fencing {
    match (from, event) {
        (None, _) => Fencing::None,
        (_, BillingEvent::SubmitEvidence { .. }) => Fencing::EvidenceOnly,
        (Some(BillingOpState::AsyncPending), _) => Fencing::PollGeneration,
        _ => Fencing::LeaseGeneration,
    }
}

/// The lease generation an operation in `from` is fenced against when its write presents
/// `presented` (ruling E-FR-1 ④: a batch is fenced per operation). A reserved operation was never
/// dispatched, so it never held a lease: it is judged at generation 0 whatever lease the batch
/// carries for its dispatched operations (recovery cancels it when taking it over, so a reserved
/// operation is always at generation 0).
pub fn fenced_generation(from: BillingOpState, presented: u64) -> u64 {
    if from == BillingOpState::Reserved {
        0
    } else {
        presented
    }
}

/// The basis of the `SubmitEvidence` that stands in for `event` once its operation became
/// uncertain (§8.7, E-FR-1 ⑤: a holder whose lease was taken over settles a late result through
/// evidence): a settlement on authoritative or partial evidence. Any other outcome carries no
/// evidence (`None`); its operation waits for a manual resolution.
pub fn evidence_basis(event: &BillingEvent) -> Option<SettlementBasis> {
    match event {
        BillingEvent::Settle {
            basis: basis @ (SettlementBasis::Authoritative | SettlementBasis::PartialEvidence),
        } => Some(*basis),
        _ => None,
    }
}

/// Who takes over an operation's lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TakeOver {
    /// A manual resolution (§8.7.1, `billing:resolve`).
    Resolution,
    /// The billing recovery loop (§8.7, plan D8); `lease_expired` is PostgreSQL's
    /// `lease_until < clock_timestamp()` read under the operation's lock (D7).
    Recovery { lease_expired: bool },
}

/// Whether an operation's lease may be taken over by another writer (generation + 1, which
/// fences every later write of the previous holder, §8.7.1).
///
/// A manual resolution takes over only an uncertain operation: a dispatched call is still owned
/// by its gateway, even when its lease has expired (E-T10-2). Recovery takes over a reserved or
/// dispatched operation whose lease has expired (its owner stopped renewing), and nothing else:
/// an async one is fenced by its poll generation, an uncertain one waits for evidence or a
/// resolution and a final one has nothing left to write.
pub fn take_over(from: BillingOpState, by: TakeOver) -> Result<(), InvalidTransition> {
    let allowed = match by {
        TakeOver::Resolution => from == BillingOpState::Uncertain,
        TakeOver::Recovery { lease_expired } => {
            lease_expired && matches!(from, BillingOpState::Reserved | BillingOpState::Dispatched)
        }
    };
    if allowed {
        Ok(())
    } else {
        Err(InvalidTransition {
            from: from.name(),
            event: "take_over",
        })
    }
}
