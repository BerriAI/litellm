//! Runner instance lifecycle. `Gone` is final: a new process is a new instance.

use crate::state::InvalidTransition;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceState {
    Starting,
    Running,
    Failed,
    Recycling,
    Gone,
}

impl InstanceState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Running => "running",
            Self::Failed => "failed",
            Self::Recycling => "recycling",
            Self::Gone => "gone",
        }
    }

    pub fn parse(name: &str) -> Option<InstanceState> {
        [
            Self::Starting,
            Self::Running,
            Self::Failed,
            Self::Recycling,
            Self::Gone,
        ]
        .into_iter()
        .find(|s| s.name() == name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceEvent {
    Started,
    StartFailed,
    Exited,
    Recycle,
    Reaped,
}

impl InstanceEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Started => "started",
            Self::StartFailed => "start_failed",
            Self::Exited => "exited",
            Self::Recycle => "recycle",
            Self::Reaped => "reaped",
        }
    }
}

pub fn transition(
    from: InstanceState,
    event: InstanceEvent,
) -> Result<InstanceState, InvalidTransition> {
    use InstanceEvent as E;
    use InstanceState as S;
    match (from, event) {
        (S::Starting, E::Started) => Ok(S::Running),
        (S::Starting, E::StartFailed | E::Exited) | (S::Running, E::Exited) => Ok(S::Failed),
        (S::Starting | S::Running | S::Failed, E::Recycle) => Ok(S::Recycling),
        (S::Recycling | S::Failed, E::Reaped) => Ok(S::Gone),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}
