//! The single classification of upstream failures (P-3, D44): retry budgets, fallback chains
//! and the provider ports all speak in these classes.

use serde::{Deserialize, Serialize};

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
