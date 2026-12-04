//! The circuit breaker of one classifier (§8.24.3), ported from the reference
//! `_ClassifierCircuitBreaker`. It is the router health FSM ([`HealthState`]: healthy, cooling
//! down, probing) plus a generation, so a call that was admitted before a trip cannot undo it when
//! it finishes late. The breaker opens on a timeout, not on any other failure; after the cooldown
//! exactly one call is let through as the recovery probe; only that probe's success closes it and
//! its failure reopens it. Persisting the state atomically is the store's job; these are the
//! transitions.

use crate::router::health::{HealthEvent, HealthState, transition};

pub const DEFAULT_COOLDOWN_MS: u64 = 30_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakerState {
    pub health: HealthState,
    pub generation: u64,
}

impl Default for BreakerState {
    fn default() -> BreakerState {
        BreakerState {
            health: HealthState::Healthy,
            generation: 0,
        }
    }
}

/// Proof that a call was admitted, valid for the generation it was admitted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Permit {
    pub generation: u64,
}

impl BreakerState {
    /// A permit while closed; once the cooldown is over the first caller becomes the probe and
    /// takes the state to probing; every other caller (open, or a probe in flight) gets none.
    pub fn acquire(&self, now_ms: u64) -> (BreakerState, Option<Permit>) {
        let permit = Permit {
            generation: self.generation,
        };
        match self.health {
            HealthState::Healthy => (*self, Some(permit)),
            HealthState::Probing => (*self, None),
            HealthState::CoolingDown { .. } => {
                match transition(&self.health, &HealthEvent::ProbeGranted { now_ms }) {
                    Ok(health) => (
                        BreakerState {
                            health,
                            generation: self.generation,
                        },
                        Some(permit),
                    ),
                    Err(_) => (*self, None),
                }
            }
        }
    }

    /// Closes the breaker when the probe of the current generation succeeded; anything else is
    /// stale or irrelevant and changes nothing.
    pub fn record_success(&self, permit: Permit) -> BreakerState {
        if permit.generation != self.generation {
            return *self;
        }
        match transition(&self.health, &HealthEvent::ProbeSucceeded) {
            Ok(health) => BreakerState {
                health,
                generation: self.generation,
            },
            Err(_) => *self,
        }
    }

    /// Hands a probe back when its call ended without saying anything about the classifier (the
    /// request was cancelled): the breaker returns to cooling down with the cooldown already over,
    /// so the next caller becomes the probe. A closed breaker, a stale permit and an open one change
    /// nothing.
    pub fn release(&self, permit: Permit) -> BreakerState {
        if permit.generation != self.generation || self.health != HealthState::Probing {
            return *self;
        }
        BreakerState {
            health: HealthState::CoolingDown { until_ms: 0 },
            generation: self.generation,
        }
    }

    /// Opens on a timeout while closed, reopens when the probe fails (timeout or not); a stale
    /// permit, a non-timeout failure while closed and a failure while open change nothing. Each
    /// opening starts a new generation.
    pub fn record_failure(
        &self,
        permit: Permit,
        is_timeout: bool,
        now_ms: u64,
        cooldown_ms: u64,
    ) -> BreakerState {
        if permit.generation != self.generation {
            return *self;
        }
        let event = match self.health {
            HealthState::Healthy if is_timeout => HealthEvent::Trip {
                now_ms,
                cooldown_ms,
            },
            HealthState::Probing => HealthEvent::ProbeFailed {
                now_ms,
                cooldown_ms,
            },
            HealthState::Healthy | HealthState::CoolingDown { .. } => return *self,
        };
        match transition(&self.health, &event) {
            Ok(health) => BreakerState {
                health,
                generation: self.generation + 1,
            },
            Err(_) => *self,
        }
    }
}
