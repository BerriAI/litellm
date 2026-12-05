//! How a realtime turn window ends and on what basis it settles (design §8.18.5.4): the seven
//! rows of the table as one total function.

use serde::Serialize;

use super::limits::LimitHit;
use crate::billing::SettlementBasis;

/// What the gateway observed of the window it is settling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WindowFacts {
    /// `response.created` was seen and its `response.done` was not.
    pub turn_in_flight: bool,
    /// A transcription completed in the window and reported its usage.
    pub transcription_usage: bool,
    /// `response.created` or a transcription event was observed in the window.
    pub billing_event_seen: bool,
    /// The upstream connection was closed by the gateway before the window settled.
    pub upstream_closed_by_gateway: bool,
    /// The session only transcribes, billed by the second.
    pub transcription_only: bool,
    /// The client sent input audio in the window.
    pub audio_forwarded: bool,
}

/// How the window ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Situation {
    /// `response.done`; `cancelled` is its `cancelled` status, `usage` whether it carried usage.
    ResponseDone {
        usage: bool,
        cancelled: bool,
    },
    ClientDisconnected(WindowFacts),
    UpstreamEnded(WindowFacts),
    InstanceCrashed,
    /// The session reached a limit: the client got an error event first, then it settles as a
    /// client disconnect.
    LimitReached {
        hit: LimitHit,
        facts: WindowFacts,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Ending {
    ResponseDone,
    ResponseCancelled,
    ClientDisconnected,
    UpstreamEnded,
    InstanceCrashed,
    LimitReached,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Finding {
    UsageReported,
    ResponseDoneWithoutUsage,
    TurnInFlight,
    TranscriptionUsage,
    /// No `response.created` and no transcription event in the window, and the gateway closed
    /// the upstream: nothing was billed.
    NoBillingEvent,
    /// A billing event was observed but no usage came with it.
    BillingEventWithoutUsage,
    /// A transcription-only window that took audio or saw a billing event ended from the gateway
    /// side without usage: it settles on the seconds the gateway measured it open, capped at its
    /// bound (user ruling 2026-12-04).
    WallClockSeconds,
    /// Nothing was observed, but the upstream was not closed by the gateway, so it may have
    /// billed after the last event.
    UpstreamNotClosedByGateway,
    CrashedHolder,
}

/// The evidence saved with the settlement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Evidence {
    pub ending: Ending,
    pub finding: Finding,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<LimitHit>,
}

fn evidence(ending: Ending, finding: Finding, limit: Option<LimitHit>) -> Evidence {
    Evidence {
        ending,
        finding,
        limit,
    }
}

/// The settlement basis and evidence of a window that ended as `situation`. Zero is proven only
/// when the window saw no billing event and the gateway closed the upstream itself; a crash, a
/// response without usage and every unproven disconnect keep the reservation (`Unknown`), except
/// a transcription-only window that ends from the gateway side, which is estimated on its
/// wall-clock seconds ([`Finding::WallClockSeconds`]).
pub fn disposition(situation: &Situation) -> (SettlementBasis, Evidence) {
    match *situation {
        Situation::ResponseDone {
            usage: true,
            cancelled: false,
        } => (
            SettlementBasis::Authoritative,
            evidence(Ending::ResponseDone, Finding::UsageReported, None),
        ),
        Situation::ResponseDone {
            usage: true,
            cancelled: true,
        } => (
            SettlementBasis::Authoritative,
            evidence(Ending::ResponseCancelled, Finding::UsageReported, None),
        ),
        Situation::ResponseDone {
            usage: false,
            cancelled,
        } => (
            SettlementBasis::Unknown,
            evidence(
                if cancelled {
                    Ending::ResponseCancelled
                } else {
                    Ending::ResponseDone
                },
                Finding::ResponseDoneWithoutUsage,
                None,
            ),
        ),
        Situation::ClientDisconnected(facts) => {
            by_facts(Ending::ClientDisconnected, None, facts, true)
        }
        Situation::UpstreamEnded(facts) => by_facts(Ending::UpstreamEnded, None, facts, false),
        Situation::InstanceCrashed => (
            SettlementBasis::Unknown,
            evidence(Ending::InstanceCrashed, Finding::CrashedHolder, None),
        ),
        Situation::LimitReached { hit, facts } => {
            by_facts(Ending::LimitReached, Some(hit), facts, true)
        }
    }
}

/// The rows "client disconnected" with and without a turn in flight, which an upstream
/// disconnect or a reached limit follow by what was observed. `gateway_closes` is false when the
/// upstream is the side that ended, so it can never count as closed by the gateway.
fn by_facts(
    ending: Ending,
    limit: Option<LimitHit>,
    facts: WindowFacts,
    gateway_closes: bool,
) -> (SettlementBasis, Evidence) {
    let (basis, finding) = if facts.turn_in_flight {
        (SettlementBasis::PartialEvidence, Finding::TurnInFlight)
    } else if facts.transcription_usage {
        (SettlementBasis::Authoritative, Finding::TranscriptionUsage)
    } else if gateway_closes
        && facts.transcription_only
        && (facts.audio_forwarded || facts.billing_event_seen)
    {
        (
            SettlementBasis::ContractEstimated,
            Finding::WallClockSeconds,
        )
    } else if facts.billing_event_seen {
        (SettlementBasis::Unknown, Finding::BillingEventWithoutUsage)
    } else if gateway_closes && facts.upstream_closed_by_gateway {
        (SettlementBasis::ProvenZero, Finding::NoBillingEvent)
    } else {
        (
            SettlementBasis::Unknown,
            Finding::UpstreamNotClosedByGateway,
        )
    };
    (basis, evidence(ending, finding, limit))
}
