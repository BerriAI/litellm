//! The single classification of upstream failures (P-3, D44): retry budgets, fallback chains
//! and the provider ports all speak in these classes.

use serde::{Deserialize, Serialize};

use super::cooldown::FailureClass;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpstreamErrorClass {
    RateLimited,
    Auth,
    PaymentRequired,
    NotFound,
    Timeout,
    ContextWindow,
    ContentPolicy,
    BadRequest,
    Server,
    Overloaded,
    Connection,
}

persisted_names!(UpstreamErrorClass, name, {
    RateLimited => "rate_limited",
    Auth => "auth",
    PaymentRequired => "payment_required",
    NotFound => "not_found",
    Timeout => "timeout",
    ContextWindow => "context_window",
    ContentPolicy => "content_policy",
    BadRequest => "bad_request",
    Server => "server",
    Overloaded => "overloaded",
    Connection => "connection",
});

impl From<UpstreamErrorClass> for FailureClass {
    /// The one mapping from the provider-facing classification to the cooldown rules' classes.
    /// `Overloaded` is a server-side failure; `Connection` never cools a deployment down.
    fn from(class: UpstreamErrorClass) -> FailureClass {
        match class {
            UpstreamErrorClass::RateLimited => FailureClass::RateLimited,
            UpstreamErrorClass::Auth => FailureClass::Auth,
            UpstreamErrorClass::PaymentRequired => FailureClass::PaymentRequired,
            UpstreamErrorClass::NotFound => FailureClass::NotFound,
            UpstreamErrorClass::Timeout => FailureClass::Timeout,
            UpstreamErrorClass::ContextWindow => FailureClass::ContextWindow,
            UpstreamErrorClass::ContentPolicy => FailureClass::ContentPolicy,
            UpstreamErrorClass::BadRequest => FailureClass::BadRequest,
            UpstreamErrorClass::Server | UpstreamErrorClass::Overloaded => FailureClass::Server,
            UpstreamErrorClass::Connection => FailureClass::GatewayConnection,
        }
    }
}
