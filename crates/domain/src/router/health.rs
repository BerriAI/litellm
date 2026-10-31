//! Deployment health FSM (§8.3, §6.6): a circuit breaker, separate from the admin state in
//! `state::deployment`. Times are epoch milliseconds supplied by the caller.

use crate::state::InvalidTransition;

pub const DEFAULT_COOLDOWN_MS: u64 = 5_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthState {
    Healthy,
    CoolingDown { until_ms: u64 },
    Probing,
}

impl HealthState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::CoolingDown { .. } => "cooling_down",
            Self::Probing => "probing",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthEvent {
    Trip { now_ms: u64, cooldown_ms: u64 },
    ProbeGranted { now_ms: u64 },
    ProbeSucceeded,
    ProbeFailed { now_ms: u64, cooldown_ms: u64 },
}

impl HealthEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Trip { .. } => "trip",
            Self::ProbeGranted { .. } => "probe_granted",
            Self::ProbeSucceeded => "probe_succeeded",
            Self::ProbeFailed { .. } => "probe_failed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    Admit,
    Probe,
    Reject { retry_at_ms: u64 },
}

/// Apply `event`; an illegal pair or an unrepresentable cooldown end (`now + cooldown`
/// overflowing `u64`) is reported as `InvalidTransition`.
pub fn transition(
    from: &HealthState,
    event: &HealthEvent,
) -> Result<HealthState, InvalidTransition> {
    let invalid = || InvalidTransition {
        from: from.name(),
        event: event.name(),
    };
    let cooling = |now_ms: u64, cooldown_ms: u64| {
        now_ms
            .checked_add(cooldown_ms)
            .map(|until_ms| HealthState::CoolingDown { until_ms })
            .ok_or_else(invalid)
    };
    match (*from, *event) {
        (
            HealthState::Healthy,
            HealthEvent::Trip {
                now_ms,
                cooldown_ms,
            },
        )
        | (
            HealthState::Probing,
            HealthEvent::ProbeFailed {
                now_ms,
                cooldown_ms,
            },
        ) => cooling(now_ms, cooldown_ms),
        (
            HealthState::CoolingDown { until_ms },
            HealthEvent::Trip {
                now_ms,
                cooldown_ms,
            },
        ) => match cooling(now_ms, cooldown_ms)? {
            HealthState::CoolingDown { until_ms: new } => Ok(HealthState::CoolingDown {
                until_ms: until_ms.max(new),
            }),
            other => Ok(other),
        },
        (HealthState::CoolingDown { until_ms }, HealthEvent::ProbeGranted { now_ms })
            if now_ms >= until_ms =>
        {
            Ok(HealthState::Probing)
        }
        (HealthState::Probing, HealthEvent::ProbeSucceeded) => Ok(HealthState::Healthy),
        _ => Err(invalid()),
    }
}

/// Whether a request may reach the deployment. Only the holder of the probe right
/// (`probe_right`, the Redis `SET NX` winner) is admitted after the cooldown expires.
pub fn admission(state: &HealthState, now_ms: u64, probe_right: bool) -> Admission {
    match *state {
        HealthState::Healthy => Admission::Admit,
        HealthState::CoolingDown { until_ms } if now_ms < until_ms => Admission::Reject {
            retry_at_ms: until_ms,
        },
        HealthState::CoolingDown { .. } if probe_right => Admission::Probe,
        HealthState::CoolingDown { until_ms } => Admission::Reject {
            retry_at_ms: until_ms.max(now_ms),
        },
        HealthState::Probing => Admission::Reject {
            retry_at_ms: now_ms,
        },
    }
}
