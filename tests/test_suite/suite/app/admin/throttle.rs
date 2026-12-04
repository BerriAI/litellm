//! The per-principal management throttle and the self-lockout guard (plan P10 Task 6).

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Arc, Mutex};

use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::lockout::{LockoutRisk, guard};
use litellm_app::admin::throttle::{AdminCallClass, AdminThrottle, AdminThrottleConfig};
use litellm_domain::identity::network::CidrLayers;
use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_domain::ratelimit::LimitCheck;
use litellm_ports::limits::{
    AdmitOutcome, AdmitRequest, AuthFailureScope, LimiterError, RateLimiter, ScopeGrant,
};

/// A limiter that counts `hit_counter` calls per scope and never forgets; `down` makes it fail.
struct Counting {
    counts: Mutex<HashMap<AuthFailureScope, u64>>,
    down: bool,
}

fn counting(down: bool) -> Arc<Counting> {
    Arc::new(Counting {
        counts: Mutex::new(HashMap::new()),
        down,
    })
}

impl RateLimiter for Counting {
    async fn admit(&self, _: &AdmitRequest) -> Result<AdmitOutcome, LimiterError> {
        Err(LimiterError::InvalidRequest("unused".to_owned()))
    }

    async fn settle(&self, _: &[ScopeGrant], _: u64) -> Result<(), LimiterError> {
        Err(LimiterError::InvalidRequest("unused".to_owned()))
    }

    async fn compensate(&self, _: &[ScopeGrant], _: &str) -> Result<(), LimiterError> {
        Err(LimiterError::InvalidRequest("unused".to_owned()))
    }

    async fn hit_counter(
        &self,
        scope: &AuthFailureScope,
        limit: u64,
    ) -> Result<LimitCheck, LimiterError> {
        if self.down {
            return Err(LimiterError::Unavailable);
        }
        let mut counts = self.counts.lock().unwrap();
        let count = counts.entry(*scope).or_insert(0);
        *count += 1;
        Ok(if *count <= limit {
            LimitCheck::Admit
        } else {
            LimitCheck::Rejected {
                retry_after_ms: Some(2_500),
            }
        })
    }

    async fn incr_iterations(&self, _: OrgId, _: &str, _: u64) -> Result<LimitCheck, LimiterError> {
        Err(LimiterError::InvalidRequest("unused".to_owned()))
    }

    async fn upstream_pressure(&self, _: DeploymentId) -> Result<bool, LimiterError> {
        Err(LimiterError::InvalidRequest("unused".to_owned()))
    }
}

fn config(read: u64, write: u64, expensive: u64) -> AdminThrottleConfig {
    AdminThrottleConfig {
        read_per_min: read,
        write_per_min: write,
        expensive_per_min: expensive,
        invitation_per_min: 100,
    }
}

#[tokio::test]
async fn writes_over_the_window_are_rate_limited_with_a_retry_hint() {
    let throttle = AdminThrottle::new(counting(false), config(100, 2, 100));
    for _ in 0..2 {
        throttle
            .check("user:a", AdminCallClass::Write)
            .await
            .unwrap();
    }
    assert_eq!(
        throttle.check("user:a", AdminCallClass::Write).await,
        Err(AdminFailure::RateLimited { retry_after: 2 }),
        "2.5 s of window left rounds down to whole seconds, at least one"
    );
}

#[tokio::test]
async fn reads_writes_and_expensive_calls_have_separate_counters() {
    let throttle = AdminThrottle::new(counting(false), config(3, 1, 1));
    throttle
        .check("user:a", AdminCallClass::Write)
        .await
        .unwrap();
    assert!(
        throttle
            .check("user:a", AdminCallClass::Write)
            .await
            .is_err()
    );
    for _ in 0..3 {
        throttle
            .check("user:a", AdminCallClass::Read)
            .await
            .unwrap();
    }
    assert!(
        throttle
            .check("user:a", AdminCallClass::Read)
            .await
            .is_err()
    );
    throttle
        .check("user:a", AdminCallClass::Expensive)
        .await
        .unwrap();
    assert!(
        throttle
            .check("user:a", AdminCallClass::Expensive)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn counters_are_per_principal() {
    let throttle = AdminThrottle::new(counting(false), config(100, 1, 100));
    throttle
        .check("user:a", AdminCallClass::Write)
        .await
        .unwrap();
    assert!(
        throttle
            .check("user:a", AdminCallClass::Write)
            .await
            .is_err()
    );
    throttle
        .check("user:b", AdminCallClass::Write)
        .await
        .unwrap();
}

#[tokio::test]
async fn limiter_outage_fails_closed() {
    let throttle = AdminThrottle::new(counting(true), config(100, 100, 100));
    for class in [
        AdminCallClass::Read,
        AdminCallClass::Write,
        AdminCallClass::Expensive,
    ] {
        assert_eq!(
            throttle.check("user:a", class).await,
            Err(AdminFailure::Persistence),
            "{class:?}"
        );
    }
}

#[tokio::test]
async fn a_zero_limit_refuses_everything() {
    let throttle = AdminThrottle::new(counting(false), config(0, 0, 0));
    assert!(matches!(
        throttle.check("user:a", AdminCallClass::Read).await,
        Err(AdminFailure::RateLimited { .. })
    ));
}

fn layers(platform: Option<&[&str]>) -> CidrLayers {
    CidrLayers {
        platform: platform.map(|nets| nets.iter().map(|n| n.parse().unwrap()).collect()),
        ..CidrLayers::default()
    }
}

#[test]
fn lockout_guard_fires_only_when_the_caller_is_held_before_and_excluded_after() {
    let caller: IpAddr = "203.0.113.9".parse().unwrap();
    let holds = layers(Some(&["203.0.113.0/24"]));
    let excludes = layers(Some(&["198.51.100.0/24"]));
    // Held before, excluded after, not confirmed: a risk that names the caller and the new list.
    assert_eq!(
        guard(caller, &holds, &excludes, false),
        Err(LockoutRisk {
            client_ip: "203.0.113.9".to_owned(),
            allowlist: vec!["198.51.100.0/24".to_owned()],
        })
    );
    // Confirmed: through.
    assert_eq!(guard(caller, &holds, &excludes, true), Ok(()));
    // Still held after: no confirmation needed.
    assert_eq!(guard(caller, &holds, &holds, false), Ok(()));
    // No list before (everything allowed) then one that excludes the caller: a risk too.
    assert!(guard(caller, &layers(None), &excludes, false).is_err());
    // Not held before: the change cannot lock the caller out.
    assert_eq!(guard(caller, &excludes, &excludes, false), Ok(()));
    // Removing the list never locks out.
    assert_eq!(guard(caller, &holds, &layers(None), false), Ok(()));
    // An empty list denies everyone: excluding.
    assert!(guard(caller, &holds, &layers(Some(&[])), false).is_err());
}
