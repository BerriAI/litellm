//! Upstream failure classification (§7.2, §8.3): a status and body become an
//! `UpstreamErrorClass`, an outbound-client failure becomes an `UpstreamError`.

use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_http::{HttpError, PolicyViolation};
use litellm_ports::provider::UpstreamError;

/// An adapter override: a status (any status when `None`) whose body contains `body_contains`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorRule {
    pub status: Option<u16>,
    pub body_contains: String,
    pub class: UpstreamErrorClass,
}

impl ErrorRule {
    fn matches(&self, status: u16, body: &[u8]) -> bool {
        let needle = self.body_contains.as_bytes();
        self.status.is_none_or(|s| s == status)
            && (needle.is_empty() || body.windows(needle.len()).any(|w| w == needle))
    }
}

/// The class of the first matching rule, else the default status table.
pub fn classify(status: u16, body: &[u8], rules: &[ErrorRule]) -> UpstreamErrorClass {
    rules
        .iter()
        .find(|rule| rule.matches(status, body))
        .map_or_else(|| default_class(status), |rule| rule.class)
}

fn default_class(status: u16) -> UpstreamErrorClass {
    match status {
        401 | 403 => UpstreamErrorClass::Auth,
        402 => UpstreamErrorClass::PaymentRequired,
        404 => UpstreamErrorClass::NotFound,
        408 | 504 => UpstreamErrorClass::Timeout,
        429 => UpstreamErrorClass::RateLimited,
        503 | 529 => UpstreamErrorClass::Overloaded,
        400..=499 => UpstreamErrorClass::BadRequest,
        _ => UpstreamErrorClass::Server,
    }
}

/// An outbound-client failure. Failures before a connection exists were not sent; any later
/// failure may have delivered the request. A request the gateway itself could not build is
/// `Server`, never the tenant's `BadRequest`.
pub fn transport_error(err: &HttpError) -> UpstreamError {
    let (class, sent) = match err {
        HttpError::Policy(PolicyViolation::K8sNotGlobal) => (UpstreamErrorClass::NotFound, false),
        HttpError::Policy(_)
        | HttpError::OriginMismatch { .. }
        | HttpError::Connect(_)
        | HttpError::Tls(_) => (UpstreamErrorClass::Connection, false),
        HttpError::Build(_) | HttpError::Request(_) => (UpstreamErrorClass::Server, false),
        HttpError::Timeout => (UpstreamErrorClass::Timeout, true),
        HttpError::Transport(_) => (UpstreamErrorClass::Connection, true),
        HttpError::BodyTooLarge { .. } => (UpstreamErrorClass::Server, true),
    };
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent,
    }
}

/// A failure after the request was sent.
pub(crate) fn sent_error(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}
