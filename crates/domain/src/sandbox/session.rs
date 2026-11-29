//! Harness session lifecycle (design §8.23.6). `Terminated`, `Lost` and `Expired` are final: a
//! session that ended is never revived, a new one is a new session.

use std::str::FromStr;

use crate::state::InvalidTransition;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HarnessSessionState {
    Creating,
    Ready,
    Running,
    Idle,
    Terminated,
    Lost,
    Expired,
}

impl HarnessSessionState {
    pub const ALL: &'static [HarnessSessionState] = &[
        HarnessSessionState::Creating,
        HarnessSessionState::Ready,
        HarnessSessionState::Running,
        HarnessSessionState::Idle,
        HarnessSessionState::Terminated,
        HarnessSessionState::Lost,
        HarnessSessionState::Expired,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            Self::Creating => "creating",
            Self::Ready => "ready",
            Self::Running => "running",
            Self::Idle => "idle",
            Self::Terminated => "terminated",
            Self::Lost => "lost",
            Self::Expired => "expired",
        }
    }

    pub fn is_final(&self) -> bool {
        matches!(self, Self::Terminated | Self::Lost | Self::Expired)
    }
}

impl FromStr for HarnessSessionState {
    type Err = ();

    fn from_str(text: &str) -> Result<HarnessSessionState, ()> {
        HarnessSessionState::ALL
            .iter()
            .find(|state| state.name() == text)
            .copied()
            .ok_or(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEvent {
    Created,
    CreateFailed,
    TurnStarted,
    TurnEnded,
    Interrupted,
    Closed,
    HeartbeatTimeout,
    DeadlineReached,
}

impl SessionEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::CreateFailed => "create_failed",
            Self::TurnStarted => "turn_started",
            Self::TurnEnded => "turn_ended",
            Self::Interrupted => "interrupted",
            Self::Closed => "closed",
            Self::HeartbeatTimeout => "heartbeat_timeout",
            Self::DeadlineReached => "deadline_reached",
        }
    }
}

pub fn transition(
    from: HarnessSessionState,
    event: SessionEvent,
) -> Result<HarnessSessionState, InvalidTransition> {
    use HarnessSessionState as S;
    use SessionEvent as E;
    match (from, event) {
        (S::Creating, E::Created) => Ok(S::Ready),
        (S::Creating, E::CreateFailed) => Ok(S::Terminated),
        (S::Ready | S::Idle, E::TurnStarted) => Ok(S::Running),
        (S::Running, E::TurnEnded | E::Interrupted) => Ok(S::Idle),
        (S::Ready | S::Idle | S::Running, E::Closed) => Ok(S::Terminated),
        (S::Creating | S::Ready | S::Idle | S::Running, E::HeartbeatTimeout) => Ok(S::Lost),
        (S::Ready | S::Idle | S::Running, E::DeadlineReached) => Ok(S::Expired),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the session declares no model its parent key may use")]
pub struct NoModelInCommon;

/// The models a session key may call: what the parent key authorizes narrowed to what the session
/// declares. An empty list means "no restriction of its own", so an empty result of two non-empty
/// lists is refused instead of widening the key.
pub fn session_models(
    parent: &[String],
    declared: &[String],
) -> Result<Vec<String>, NoModelInCommon> {
    match (parent.is_empty(), declared.is_empty()) {
        (true, _) => Ok(declared.to_vec()),
        (false, true) => Ok(parent.to_vec()),
        (false, false) => {
            let common: Vec<String> = declared
                .iter()
                .filter(|model| parent.contains(model))
                .cloned()
                .collect();
            if common.is_empty() {
                Err(NoModelInCommon)
            } else {
                Ok(common)
            }
        }
    }
}

/// Whether the key and its team both allow `harness`; an empty list does not restrict.
pub fn harness_permitted(
    key: &[String],
    team: &[String],
    harness: crate::sandbox::harness::Harness,
) -> bool {
    let listed = |list: &[String]| list.is_empty() || list.iter().any(|h| h == harness.as_str());
    listed(key) && listed(team)
}
