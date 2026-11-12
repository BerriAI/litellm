//! Failure folding (§8.20.4): one framework-level policy decides whether a driver failure
//! blocks the request or lets it through.

use std::time::Duration;

use super::verdict::Verdict;

pub const MAX_NUM_RETRIES: u8 = 5;
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnFail {
    #[default]
    Closed,
    Open,
}

persisted_names!(OnFail, as_str, {
    Closed => "fail_closed",
    Open => "fail_open",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailStatus {
    Success,
    Flagged,
    Intervened,
    FailedOpen,
    FailedClosed,
    NotRun,
}

persisted_names!(GuardrailStatus, as_str, {
    Success => "success",
    Flagged => "flagged",
    Intervened => "intervened",
    FailedOpen => "failed_open",
    FailedClosed => "failed_closed",
    NotRun => "not_run",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FailurePolicyError {
    #[error("num_retries {0} exceeds the maximum of 5")]
    TooManyRetries(u8),
    #[error("timeout must be positive")]
    ZeroTimeout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FailurePolicy {
    on_unreachable: OnFail,
    on_error: OnFail,
    timeout: Duration,
    num_retries: u8,
}

impl Default for FailurePolicy {
    fn default() -> FailurePolicy {
        FailurePolicy {
            on_unreachable: OnFail::Closed,
            on_error: OnFail::Closed,
            timeout: DEFAULT_TIMEOUT,
            num_retries: 0,
        }
    }
}

impl FailurePolicy {
    pub fn new(
        on_unreachable: OnFail,
        on_error: OnFail,
        timeout: Duration,
        num_retries: u8,
    ) -> Result<FailurePolicy, FailurePolicyError> {
        if num_retries > MAX_NUM_RETRIES {
            return Err(FailurePolicyError::TooManyRetries(num_retries));
        }
        if timeout.is_zero() {
            return Err(FailurePolicyError::ZeroTimeout);
        }
        Ok(FailurePolicy {
            on_unreachable,
            on_error,
            timeout,
            num_retries,
        })
    }

    pub fn on_unreachable(&self) -> OnFail {
        self.on_unreachable
    }

    pub fn on_error(&self) -> OnFail {
        self.on_error
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    pub fn num_retries(&self) -> u8 {
        self.num_retries
    }
}

/// `Unreachable`: timeout, connection error, 502/503/504 or an open breaker. `Error`: any
/// other failure. `ForcedClosed`: the driver declared `forced_on_error`, which no policy
/// can relax.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverFailure {
    Unreachable,
    Error,
    ForcedClosed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("guardrail unavailable ({cause:?})")]
pub struct GuardrailUnavailable {
    pub cause: DriverFailure,
}

impl GuardrailUnavailable {
    pub const STATUS: u16 = 503;
    pub const CODE: &'static str = "guardrail_unavailable";
}

/// Fail-open becomes an `Allow` recorded as `failed_open`; fail-closed is a 503
/// `guardrail_unavailable` recorded as `failed_closed`.
pub fn fold_failure(
    failure: DriverFailure,
    policy: &FailurePolicy,
) -> (Result<Verdict, GuardrailUnavailable>, GuardrailStatus) {
    let on_fail = match failure {
        DriverFailure::Unreachable => policy.on_unreachable,
        DriverFailure::Error => policy.on_error,
        DriverFailure::ForcedClosed => OnFail::Closed,
    };
    match on_fail {
        OnFail::Open => (Ok(Verdict::Allow), GuardrailStatus::FailedOpen),
        OnFail::Closed => (
            Err(GuardrailUnavailable { cause: failure }),
            GuardrailStatus::FailedClosed,
        ),
    }
}
