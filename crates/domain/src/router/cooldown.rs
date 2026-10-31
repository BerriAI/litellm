//! Cooldown trigger rules (§8.3), verified against
//! `litellm/router_utils/cooldown_handlers.py` (`_is_cooldown_required`, `_should_cooldown_deployment`).

/// Classified upstream failure, derived by the caller from the provider error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureClass {
    RateLimited,
    Auth,
    PaymentRequired,
    NotFound,
    Timeout,
    BadRequest,
    ContextWindow,
    ContentPolicy,
    PayloadTooLarge,
    GatewayConnection,
    Server,
    Other,
}

/// Requests and failures of the current minute for one deployment.
/// `failures` only accumulates classes for which [`counts_toward_failure_rate`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinuteStats {
    pub requests: u64,
    pub failures: u64,
}

/// `allowed_fails` policy; `limit == None` means "configured without a numeric limit".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllowedFails {
    pub limit: Option<u32>,
    pub configured_for_class: bool,
}

/// Deployment-level policy wins over group-level policy.
pub fn effective_allowed_fails(
    deployment: Option<AllowedFails>,
    group: Option<AllowedFails>,
) -> Option<AllowedFails> {
    deployment.or(group)
}

/// Everything `should_cooldown` needs. `single`: group has one deployment and no routing
/// alternative; `lone`: `single` and no fallback group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CooldownInput {
    pub status: u16,
    pub class: FailureClass,
    pub single: bool,
    pub lone: bool,
    pub allowed_fails: Option<AllowedFails>,
    pub minute: MinuteStats,
}

const ALL_FAIL_MIN_REQUESTS: u64 = 1000;
const MAJORITY_FAIL_MIN_REQUESTS: u64 = 5;
const ORG_SHARE_PERCENT: u128 = 80;

/// 408, 409, 429 and every 5xx are retryable.
pub fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 409 | 429) || status >= 500
}

/// Errors attributable to the request itself never count toward the failure rate.
pub fn counts_toward_failure_rate(class: FailureClass) -> bool {
    !matches!(
        class,
        FailureClass::BadRequest
            | FailureClass::ContextWindow
            | FailureClass::ContentPolicy
            | FailureClass::PayloadTooLarge
    )
}

/// Rule 0: connection errors and 4xx other than 401/402/404/408/429 never cool down.
fn cooldown_required(status: u16, class: FailureClass) -> bool {
    if class == FailureClass::GatewayConnection {
        return false;
    }
    !(400..500).contains(&status) || matches!(status, 401 | 402 | 404 | 408 | 429)
}

/// Whether this failure trips the deployment into cooldown.
///
/// Rule 5 (`!is_retryable_status`) is also true for statuses below 400; in practice such
/// statuses are not upstream failures and never reach this function.
pub fn should_cooldown(input: &CooldownInput) -> bool {
    if !cooldown_required(input.status, input.class) {
        return false;
    }
    let MinuteStats { requests, failures } = input.minute;
    if let Some(policy) = input.allowed_fails {
        if input.lone && !policy.configured_for_class {
            return false;
        }
        return policy.limit.is_some_and(|n| failures > u64::from(n));
    }
    if input.single && input.status == 402 {
        return false;
    }
    if input.status == 429 && !input.single {
        return true;
    }
    if failures == requests && requests >= ALL_FAIL_MIN_REQUESTS {
        return true;
    }
    // u128 cannot overflow for any u64 operand.
    if u128::from(failures) * 2 > u128::from(requests)
        && requests >= MAJORITY_FAIL_MIN_REQUESTS
        && !input.single
    {
        return true;
    }
    !is_retryable_status(input.status)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CooldownScope {
    Global,
    OrgOnly,
}

/// One org producing strictly more than 80% of the failures is cooled down alone.
/// With zero total failures there is nothing to attribute: `Global`.
pub fn cooldown_scope(org_failures: u64, total_failures: u64) -> CooldownScope {
    if u128::from(org_failures) * 100 > u128::from(total_failures) * ORG_SHARE_PERCENT {
        CooldownScope::OrgOnly
    } else {
        CooldownScope::Global
    }
}
