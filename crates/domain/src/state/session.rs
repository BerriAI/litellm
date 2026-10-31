//! Realtime / WebSocket session and per-turn window lifecycle (§6.6, §8.18.5).

use serde::{Deserialize, Serialize};

use super::InvalidTransition;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    Connecting,
    Open,
    Closing,
    Closed,
}

impl SessionState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Connecting => "connecting",
            Self::Open => "open",
            Self::Closing => "closing",
            Self::Closed => "closed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEvent {
    Established,
    ConnectFailed,
    CloseRequested,
    UpstreamClosedAndSettled,
}

impl SessionEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Established => "established",
            Self::ConnectFailed => "connect_failed",
            Self::CloseRequested => "close_requested",
            Self::UpstreamClosedAndSettled => "upstream_closed_and_settled",
        }
    }
}

pub fn transition(
    from: SessionState,
    event: SessionEvent,
) -> Result<SessionState, InvalidTransition> {
    use SessionEvent as E;
    use SessionState as S;
    match (from, event) {
        (S::Connecting, E::Established) => Ok(S::Open),
        (S::Connecting, E::ConnectFailed) => Ok(S::Closed),
        (S::Open, E::CloseRequested) => Ok(S::Closing),
        (S::Closing, E::UpstreamClosedAndSettled) => Ok(S::Closed),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnState {
    Armed,
    Active,
    Settling,
    Settled,
}

impl TurnState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Armed => "armed",
            Self::Active => "active",
            Self::Settling => "settling",
            Self::Settled => "settled",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnEvent {
    ResponseCreated,
    TranscriptionStarted,
    ResponseDone,
    TranscriptionDone,
    WindowExpired,
    SessionClosed,
    SettlementCommitted,
}

impl TurnEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::ResponseCreated => "response_created",
            Self::TranscriptionStarted => "transcription_started",
            Self::ResponseDone => "response_done",
            Self::TranscriptionDone => "transcription_done",
            Self::WindowExpired => "window_expired",
            Self::SessionClosed => "session_closed",
            Self::SettlementCommitted => "settlement_committed",
        }
    }
}

pub fn turn_transition(from: TurnState, event: TurnEvent) -> Result<TurnState, InvalidTransition> {
    use TurnEvent as E;
    use TurnState as S;
    match (from, event) {
        (S::Armed, E::ResponseCreated | E::TranscriptionStarted) => Ok(S::Active),
        (
            S::Armed | S::Active,
            E::ResponseDone | E::TranscriptionDone | E::WindowExpired | E::SessionClosed,
        ) => Ok(S::Settling),
        (S::Settling, E::SettlementCommitted) => Ok(S::Settled),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}
