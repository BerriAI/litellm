use std::time::Duration;

/// The seconds RFC 8628 section 3.5 adds to the interval on `slow_down`.
const SLOW_DOWN_STEP: Duration = Duration::from_secs(5);

/// What the polling loop does after an answer of the token endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollStep {
    /// Wait this long and ask again.
    Wait(Duration),
    Expired,
    Denied,
    /// An error the flow has no answer for.
    Fail,
}

/// The step after the token endpoint answered with the error `code` at the current `interval`.
pub fn next_step(code: &str, interval: Duration) -> PollStep {
    match code {
        "authorization_pending" => PollStep::Wait(interval),
        "slow_down" => PollStep::Wait(interval + SLOW_DOWN_STEP),
        "expired_token" => PollStep::Expired,
        "access_denied" => PollStep::Denied,
        _ => PollStep::Fail,
    }
}
