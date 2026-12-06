//! Candidate selection (§8.3, ADR-017) in its single fixed order: ① authorization →
//! ② continuity domain → ③ enabled / health / capacity → ④ protocol, tags, region,
//! context window → ⑤ affinity → ⑥ strategy. Tag routing runs after authorization so an
//! unregistered tag can never reach a deployment the caller may not use (A.3.13.1).

use rust_decimal::Decimal;

use crate::ids::{CredentialId, DeploymentId};

use super::continuity::ContinuityDomain;
use super::health::Admission;
use super::strategy::Strategy;

/// Everything selection needs to know about one deployment of the group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateFacts {
    pub deployment: DeploymentId,
    pub credential: Option<CredentialId>,
    pub provider_family: String,
    pub authorized: bool,
    pub enabled: bool,
    pub health: Admission,
    pub capacity_ok: bool,
    pub protocols_reachable: bool,
    pub tags: Vec<String>,
    pub region: Option<String>,
    pub context_window: Option<u64>,
    pub weight: u32,
    pub in_flight: u64,
    pub ewma_latency_ms: Option<u64>,
    pub remaining_rpm: Option<u64>,
    pub remaining_tpm: Option<u64>,
    pub unit_cost: Option<Decimal>,
    /// The deployment type LAR-1 routing matches (§8.24.6).
    pub lar1_type: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectionInput {
    pub candidates: Vec<CandidateFacts>,
    pub continuity: Option<ContinuityDomain>,
    pub region: Option<String>,
    pub estimated_tokens: u64,
    /// The deployment that served the stored parent Response the request continues (appendix
    /// A.3.6 `responses_api_deployment`): chosen ahead of affinity when it passes ①–④, otherwise
    /// ignored, so it never widens the candidates.
    pub origin_target: Option<DeploymentId>,
    pub affinity_target: Option<DeploymentId>,
    pub strategy: Strategy,
    /// The deployment type the LAR-1 strategy looks for, from the request's `metadata.lar1`.
    pub lar1_target: Option<&'static str>,
}

/// The first step that rejected a candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterReason {
    Unauthorized,
    OutsideContinuityDomain,
    Disabled,
    CoolingDown { retry_at_ms: u64 },
    CapacityExhausted,
    ProtocolUnreachable,
    RegionMismatch,
    ContextWindowExceeded,
    UsageExhausted,
}

impl FilterReason {
    fn is_availability(self) -> bool {
        !matches!(
            self,
            FilterReason::Unauthorized | FilterReason::OutsideContinuityDomain
        )
    }

    fn is_rate_limit(self) -> bool {
        matches!(
            self,
            FilterReason::CoolingDown { .. }
                | FilterReason::CapacityExhausted
                | FilterReason::UsageExhausted
        )
    }
}

/// `filtered`/`reasons` list every rejected candidate in input order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selection {
    Chosen {
        deployment: DeploymentId,
        affinity_hit: bool,
        filtered: Vec<(DeploymentId, FilterReason)>,
    },
    /// `earliest_recovery_ms`: the soonest cooldown end of a candidate that only its cooldown
    /// keeps out. `all_rate_limited`: every candidate that passed ① and ② was rejected for cooldown or capacity
    /// (§8.3: any all-cooldown group is rate limited, whatever tripped the breakers, E-T6-1).
    Empty {
        reasons: Vec<(DeploymentId, FilterReason)>,
        earliest_recovery_ms: Option<u64>,
        all_rate_limited: bool,
    },
}

pub fn select(input: &SelectionInput, draw: u64) -> Selection {
    let screened: Vec<(&CandidateFacts, Result<(), FilterReason>)> = input
        .candidates
        .iter()
        .map(|c| (c, screen(input, c)))
        .collect();
    let admitted = |target: Option<DeploymentId>| {
        target.filter(|target| {
            screened
                .iter()
                .any(|(c, verdict)| c.deployment == *target && verdict.is_ok())
        })
    };
    if let Some(deployment) = admitted(input.origin_target) {
        return Selection::Chosen {
            deployment,
            affinity_hit: false,
            filtered: rejected(&screened),
        };
    }
    if let Some(deployment) = admitted(input.affinity_target) {
        return Selection::Chosen {
            deployment,
            affinity_hit: true,
            filtered: rejected(&screened),
        };
    }
    let verdicts: Vec<(&CandidateFacts, Result<(), FilterReason>)> = screened
        .into_iter()
        .map(|(c, verdict)| (c, verdict.and_then(|()| strategy_admits(input, c))))
        .collect();
    let pool: Vec<&CandidateFacts> = verdicts
        .iter()
        .filter(|(_, verdict)| verdict.is_ok())
        .map(|(c, _)| *c)
        .collect();
    let filtered = rejected(&verdicts);
    match input.strategy.pick(&pool, draw, input.lar1_target) {
        Some(deployment) => Selection::Chosen {
            deployment,
            affinity_hit: false,
            filtered,
        },
        None => empty(input, filtered),
    }
}

/// The cooldown end of a candidate that every step except health would admit.
pub(crate) fn recovers_at(input: &SelectionInput, c: &CandidateFacts) -> Option<u64> {
    let Admission::Reject { retry_at_ms } = c.health else {
        return None;
    };
    steps(input, c, Ok(()))
        .and_then(|()| strategy_admits(input, c))
        .ok()
        .map(|()| retry_at_ms)
}

fn empty(input: &SelectionInput, reasons: Vec<(DeploymentId, FilterReason)>) -> Selection {
    let mut availability = reasons
        .iter()
        .map(|(_, reason)| *reason)
        .filter(|reason| reason.is_availability())
        .peekable();
    let any_available = availability.peek().is_some();
    let all_rate_limited = any_available && availability.all(FilterReason::is_rate_limit);
    Selection::Empty {
        earliest_recovery_ms: input
            .candidates
            .iter()
            .filter_map(|c| recovers_at(input, c))
            .min(),
        reasons,
        all_rate_limited,
    }
}

fn rejected(
    verdicts: &[(&CandidateFacts, Result<(), FilterReason>)],
) -> Vec<(DeploymentId, FilterReason)> {
    verdicts
        .iter()
        .filter_map(|(c, verdict)| verdict.err().map(|reason| (c.deployment, reason)))
        .collect()
}

/// Steps ①–④.
fn screen(input: &SelectionInput, c: &CandidateFacts) -> Result<(), FilterReason> {
    steps(input, c, health(c))
}

fn steps(
    input: &SelectionInput,
    c: &CandidateFacts,
    health: Result<(), FilterReason>,
) -> Result<(), FilterReason> {
    authorization(c)?;
    continuity(input, c)?;
    enabled(c)?;
    health?;
    capacity(c)?;
    shape(input, c)
}

fn require(ok: bool, reason: FilterReason) -> Result<(), FilterReason> {
    if ok { Ok(()) } else { Err(reason) }
}

fn authorization(c: &CandidateFacts) -> Result<(), FilterReason> {
    require(c.authorized, FilterReason::Unauthorized)
}

fn continuity(input: &SelectionInput, c: &CandidateFacts) -> Result<(), FilterReason> {
    require(
        input
            .continuity
            .as_ref()
            .is_none_or(|domain| domain.contains(c)),
        FilterReason::OutsideContinuityDomain,
    )
}

fn enabled(c: &CandidateFacts) -> Result<(), FilterReason> {
    require(c.enabled, FilterReason::Disabled)
}

fn health(c: &CandidateFacts) -> Result<(), FilterReason> {
    match c.health {
        Admission::Admit | Admission::Probe => Ok(()),
        Admission::Reject { retry_at_ms } => Err(FilterReason::CoolingDown { retry_at_ms }),
    }
}

fn capacity(c: &CandidateFacts) -> Result<(), FilterReason> {
    require(c.capacity_ok, FilterReason::CapacityExhausted)
}

/// Step ④: the protocol, the region and the context window (tags are filtered before selection, by
/// the router's tag routing).
fn shape(input: &SelectionInput, c: &CandidateFacts) -> Result<(), FilterReason> {
    require(c.protocols_reachable, FilterReason::ProtocolUnreachable)?;
    require(
        input.region.is_none() || input.region == c.region,
        FilterReason::RegionMismatch,
    )?;
    require(
        c.context_window
            .is_none_or(|window| input.estimated_tokens <= window),
        FilterReason::ContextWindowExceeded,
    )
}

fn strategy_admits(input: &SelectionInput, c: &CandidateFacts) -> Result<(), FilterReason> {
    require(
        input.strategy.admits(c, input.estimated_tokens),
        FilterReason::UsageExhausted,
    )
}
