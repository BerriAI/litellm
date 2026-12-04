//! The per-principal rate limit of the management API (design §8.11; plan P10 Task 6, OD-6, D6).
//! Reads, writes and expensive calls have a counter each, per principal, in a sliding minute. A
//! limiter that cannot answer refuses the call: the limit fails closed.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ratelimit::LimitCheck;
pub use litellm_ports::limits::AdminCallClass;
use litellm_ports::limits::{AuthFailureScope, RateLimiter};
use sha2::{Digest, Sha256};

use super::failure::AdminFailure;

/// Calls per minute per principal, by class (`[admin.rate_limit]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdminThrottleConfig {
    pub read_per_min: u64,
    pub write_per_min: u64,
    pub expensive_per_min: u64,
    pub invitation_per_min: u64,
}

impl Default for AdminThrottleConfig {
    fn default() -> AdminThrottleConfig {
        AdminThrottleConfig {
            read_per_min: 600,
            write_per_min: 120,
            expensive_per_min: 10,
            invitation_per_min: 30,
        }
    }
}

impl AdminThrottleConfig {
    fn limit(&self, class: AdminCallClass) -> u64 {
        match class {
            AdminCallClass::Read => self.read_per_min,
            AdminCallClass::Write => self.write_per_min,
            AdminCallClass::Expensive => self.expensive_per_min,
            AdminCallClass::Invitation => self.invitation_per_min,
        }
    }
}

/// The retry hint when the limiter gives none: the window is one minute.
const DEFAULT_RETRY_AFTER_SECS: u64 = 60;

pub struct AdminThrottle<L: RateLimiter> {
    limiter: Arc<L>,
    config: AdminThrottleConfig,
}

impl<L: RateLimiter> AdminThrottle<L> {
    pub fn new(limiter: Arc<L>, config: AdminThrottleConfig) -> AdminThrottle<L> {
        AdminThrottle { limiter, config }
    }

    /// Counts one call of `principal_id` (see [`litellm_ports::idempotency::principal_id`]) in
    /// `class`; over the limit is `RateLimited` with the seconds to wait.
    pub async fn check(
        &self,
        principal_id: &str,
        class: AdminCallClass,
    ) -> Result<(), AdminFailure> {
        let digest = Sha256::digest(principal_id.as_bytes());
        let principal: [u8; 16] = digest.first_chunk().copied().unwrap_or_default();
        let scope = AuthFailureScope::AdminPrincipal { principal, class };
        match self
            .limiter
            .hit_counter(&scope, self.config.limit(class))
            .await
        {
            Ok(LimitCheck::Admit) => Ok(()),
            Ok(LimitCheck::LimitIsZero) => Err(AdminFailure::RateLimited {
                retry_after: DEFAULT_RETRY_AFTER_SECS,
            }),
            Ok(LimitCheck::Rejected { retry_after_ms }) => Err(AdminFailure::RateLimited {
                retry_after: retry_after_ms
                    .map(Duration::from_millis)
                    .map_or(DEFAULT_RETRY_AFTER_SECS, |d| d.as_secs().max(1)),
            }),
            Err(error) => {
                tracing::error!(%error, "the management rate limiter is unavailable, refusing");
                Err(AdminFailure::Persistence)
            }
        }
    }
}

/// What the management API's authentication needs from the throttle: one call per request.
pub trait AdminRateGate: Send + Sync {
    fn check<'a>(
        &'a self,
        principal_id: &'a str,
        class: AdminCallClass,
    ) -> futures_util::future::BoxFuture<'a, Result<(), AdminFailure>>;
}

impl<L: RateLimiter + 'static> AdminRateGate for AdminThrottle<L> {
    fn check<'a>(
        &'a self,
        principal_id: &'a str,
        class: AdminCallClass,
    ) -> futures_util::future::BoxFuture<'a, Result<(), AdminFailure>> {
        Box::pin(AdminThrottle::check(self, principal_id, class))
    }
}
