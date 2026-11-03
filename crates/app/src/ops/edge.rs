//! The operational services behind the unauthenticated and health routes of the inference
//! surface (plan Task 25): the `event_logging` throttle (design §8.23.13) and the shared-status
//! report of `/health/shared-status` (D34).

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::{BoxFuture, join_all};
use litellm_domain::ratelimit::LimitCheck;
use litellm_domain::router::health::HealthState;
use litellm_ports::health::HealthKey;
use litellm_ports::limits::{AuthFailureScope, RateLimiter};

use crate::config::SnapshotHandle;
use crate::ops::ReadinessHandle;
use crate::router::health::HealthView;

const REDIS_CHECK: &str = "redis";
const REDIS_UP: &str = "ok";

/// The answer of the `event_logging` throttle for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventLogVerdict {
    Admit,
    /// Over the limit; `retry_after` is when the window frees a slot, when it is known.
    Limited {
        retry_after: Option<Duration>,
    },
    /// The counter could not be read; the request is refused (fail closed).
    Unavailable,
}

/// The per-IP request throttle of the unauthenticated `event_logging` route.
pub trait EventLogGate: Send + Sync {
    fn check(&self, ip: IpAddr) -> BoxFuture<'_, EventLogVerdict>;
}

/// [`EventLogGate`] over the limiter's windowed counters: at most `per_minute` requests per IP
/// in a sliding minute, counted apart from the authentication failures of that IP.
pub struct EventLogThrottle<L: RateLimiter> {
    limiter: Arc<L>,
    per_minute: u64,
}

impl<L: RateLimiter> EventLogThrottle<L> {
    pub fn new(limiter: Arc<L>, per_minute: u64) -> EventLogThrottle<L> {
        EventLogThrottle {
            limiter,
            per_minute,
        }
    }
}

impl<L: RateLimiter + 'static> EventLogGate for EventLogThrottle<L> {
    fn check(&self, ip: IpAddr) -> BoxFuture<'_, EventLogVerdict> {
        Box::pin(async move {
            let scope = AuthFailureScope::EventLoggingIp(ip);
            match self.limiter.hit_counter(&scope, self.per_minute).await {
                Ok(LimitCheck::Admit) => EventLogVerdict::Admit,
                Ok(LimitCheck::LimitIsZero) => EventLogVerdict::Limited { retry_after: None },
                Ok(LimitCheck::Rejected { retry_after_ms }) => EventLogVerdict::Limited {
                    retry_after: retry_after_ms.map(Duration::from_millis),
                },
                Err(error) => {
                    tracing::warn!(%error, "the event_logging throttle is unavailable, refusing");
                    EventLogVerdict::Unavailable
                }
            }
        })
    }
}

/// What `/health/shared-status` reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedStatusReport {
    pub shared_health_enabled: bool,
    pub redis_available: bool,
    pub cooling_deployments: usize,
}

/// The shared health picture of this instance: whether the breaker state is shared through
/// Redis, whether Redis answers, and how many deployments are cooling down (deployment-wide
/// scope, as the shared store holds them).
pub struct SharedStatus {
    snapshot: SnapshotHandle,
    health: Arc<HealthView>,
    readiness: ReadinessHandle,
    shared_health_enabled: bool,
}

impl SharedStatus {
    pub fn new(
        snapshot: SnapshotHandle,
        health: Arc<HealthView>,
        readiness: ReadinessHandle,
        shared_health_enabled: bool,
    ) -> SharedStatus {
        SharedStatus {
            snapshot,
            health,
            readiness,
            shared_health_enabled,
        }
    }

    pub async fn report(&self) -> SharedStatusReport {
        let snapshot = self.snapshot.load();
        let org_deployments = snapshot
            .orgs
            .values()
            .flat_map(|org| org.deployments.iter());
        let keys: Vec<HealthKey> = snapshot
            .global
            .deployments
            .iter()
            .chain(org_deployments)
            .filter(|deployment| deployment.enabled)
            .map(|deployment| HealthKey {
                deployment: deployment.id,
                captured: None,
                org: None,
            })
            .collect();
        let states = join_all(keys.iter().map(|key| self.health.state(key))).await;
        SharedStatusReport {
            shared_health_enabled: self.shared_health_enabled,
            redis_available: self.readiness.report().checks.get(REDIS_CHECK).copied()
                == Some(REDIS_UP),
            cooling_deployments: states
                .iter()
                .filter(|state| matches!(state, HealthState::CoolingDown { .. }))
                .count(),
        }
    }
}
