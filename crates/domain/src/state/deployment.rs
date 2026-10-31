//! Deployment administrative state (§6.6); health is tracked separately.

use serde::{Deserialize, Serialize};

use super::InvalidTransition;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdminState {
    Enabled,
    Disabled,
}

impl AdminState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Enabled => "enabled",
            Self::Disabled => "disabled",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdminEvent {
    Enable,
    Disable,
}

impl AdminEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Enable => "enable",
            Self::Disable => "disable",
        }
    }
}

pub fn transition(from: AdminState, event: AdminEvent) -> Result<AdminState, InvalidTransition> {
    match (from, event) {
        (AdminState::Enabled, AdminEvent::Disable) => Ok(AdminState::Disabled),
        (AdminState::Disabled, AdminEvent::Enable) => Ok(AdminState::Enabled),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}
