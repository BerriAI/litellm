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

impl HealthState {
    /// The state that blocks more: a cooldown beats a probe beats healthy, and of two cooldowns
    /// the later end wins. Used where one request answers to several breaker scopes.
    pub fn most_restrictive(self, other: HealthState) -> HealthState {
        match (self, other) {
            (
                HealthState::CoolingDown { until_ms: a },
                HealthState::CoolingDown { until_ms: b },
            ) => HealthState::CoolingDown { until_ms: a.max(b) },
            (cooling @ HealthState::CoolingDown { .. }, _)
            | (_, cooling @ HealthState::CoolingDown { .. }) => cooling,
            (HealthState::Probing, _) | (_, HealthState::Probing) => HealthState::Probing,
            (HealthState::Healthy, HealthState::Healthy) => HealthState::Healthy,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealthEvent {
    Trip { now_ms: u64, cooldown_ms: u64 },
    ProbeGranted { now_ms: u64 },
    ProbeSucceeded,
    ProbeFailed { now_ms: u64, cooldown_ms: u64 },
    ProbeExpired { now_ms: u64, cooldown_ms: u64 },
}

impl HealthEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Trip { .. } => "trip",
            Self::ProbeGranted { .. } => "probe_granted",
            Self::ProbeSucceeded => "probe_succeeded",
            Self::ProbeFailed { .. } => "probe_failed",
            Self::ProbeExpired { .. } => "probe_expired",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    Admit,
    Probe,
    Reject { retry_at_ms: u64 },
}

/// Apply `event`; an illegal pair is reported as `InvalidTransition`.
///
/// A cooldown end is `now_ms.saturating_add(cooldown_ms)`: if it is not representable the
/// deployment is cooled until the maximum instant. That fails closed (no traffic), never open.
///
/// A `Trip` while `Probing` is `Err`: it is a stale in-flight failure, so the caller logs it
/// and keeps the state. `ProbeExpired` (probe key TTL elapsed without a result) is the only
/// way out of `Probing` besides `ProbeSucceeded`/`ProbeFailed`.
pub fn transition(
    from: &HealthState,
    event: &HealthEvent,
) -> Result<HealthState, InvalidTransition> {
    let cooling = |now_ms: u64, cooldown_ms: u64| HealthState::CoolingDown {
        until_ms: now_ms.saturating_add(cooldown_ms),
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
            }
            | HealthEvent::ProbeExpired {
                now_ms,
                cooldown_ms,
            },
        ) => Ok(cooling(now_ms, cooldown_ms)),
        (
            HealthState::CoolingDown { until_ms },
            HealthEvent::Trip {
                now_ms,
                cooldown_ms,
            },
        ) => Ok(HealthState::CoolingDown {
            until_ms: until_ms.max(now_ms.saturating_add(cooldown_ms)),
        }),
        (HealthState::CoolingDown { until_ms }, HealthEvent::ProbeGranted { now_ms })
            if now_ms >= until_ms =>
        {
            Ok(HealthState::Probing)
        }
        (HealthState::Probing, HealthEvent::ProbeSucceeded) => Ok(HealthState::Healthy),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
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
