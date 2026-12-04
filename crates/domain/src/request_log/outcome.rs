//! The outcome of a request, from what the edge saw (design §8.26.2).

/// Where in the request's life it ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Auth,
    Admission,
    Dispatch,
    Settlement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Outcome {
    Success,
    ClientCancelled,
    RejectedAuth,
    RejectedForbidden,
    RejectedInvalid,
    RejectedRateLimit,
    RejectedBudget,
    UpstreamError,
    GatewayError,
    Unavailable,
}

persisted_names!(Outcome, name, {
    Success => "success",
    ClientCancelled => "client_cancelled",
    RejectedAuth => "rejected_auth",
    RejectedForbidden => "rejected_forbidden",
    RejectedInvalid => "rejected_invalid",
    RejectedRateLimit => "rejected_rate_limit",
    RejectedBudget => "rejected_budget",
    UpstreamError => "upstream_error",
    GatewayError => "gateway_error",
    Unavailable => "unavailable",
});

impl Outcome {
    pub fn is_success(self) -> bool {
        self == Outcome::Success
    }
}

/// What `classify_outcome` judges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutcomeInput<'a> {
    pub http_status: u16,
    pub error_code: Option<&'a str>,
    pub cancelled_by_client: bool,
    pub stage: Stage,
}

/// The outcome of a request. A client that went away comes first; a status below 400 with an
/// error code is a stream that failed after its commit point, an upstream failure.
pub fn classify_outcome(i: &OutcomeInput<'_>) -> Outcome {
    if i.cancelled_by_client {
        return Outcome::ClientCancelled;
    }
    match i.http_status {
        401 => Outcome::RejectedAuth,
        403 => Outcome::RejectedForbidden,
        402 => Outcome::RejectedBudget,
        429 => Outcome::RejectedRateLimit,
        503 => Outcome::Unavailable,
        502 | 504 => Outcome::UpstreamError,
        400..=499 => Outcome::RejectedInvalid,
        500..=599 => {
            let upstream = i.error_code.is_some_and(|c| c.starts_with("upstream"))
                || i.stage == Stage::Dispatch;
            if upstream {
                Outcome::UpstreamError
            } else {
                Outcome::GatewayError
            }
        }
        _ if i.error_code.is_some() => Outcome::UpstreamError,
        _ => Outcome::Success,
    }
}
