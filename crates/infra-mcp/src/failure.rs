use std::sync::Arc;

use arc_swap::ArcSwapOption;
use litellm_infra_http::{HttpError, PolicyViolation};
use litellm_ports::mcp::{ConnectError, UpstreamError};

/// Why an upstream exchange failed, recorded by the transport because rmcp wraps transport
/// errors in opaque boxes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FailureClass {
    AuthRequired,
    InsufficientScope(Option<String>),
    Timeout,
    Blocked,
    SessionExpired,
    TooLarge,
    Unavailable,
    Protocol,
}

impl FailureClass {
    pub(crate) fn of_http(err: &HttpError) -> FailureClass {
        match err {
            HttpError::Policy(PolicyViolation::NoAddresses) => FailureClass::Unavailable,
            HttpError::Policy(_) | HttpError::OriginMismatch { .. } => FailureClass::Blocked,
            HttpError::Timeout => FailureClass::Timeout,
            HttpError::BodyTooLarge { .. } => FailureClass::TooLarge,
            HttpError::Connect(_) | HttpError::Transport(_) | HttpError::Tls(_) => {
                FailureClass::Unavailable
            }
            HttpError::Build(_) | HttpError::Request(_) => FailureClass::Protocol,
        }
    }

    pub(crate) fn into_connect(self) -> ConnectError {
        match self {
            FailureClass::AuthRequired => ConnectError::AuthRejected,
            FailureClass::InsufficientScope(scope) => ConnectError::InsufficientScope { scope },
            FailureClass::Timeout => ConnectError::Timeout,
            FailureClass::Blocked => ConnectError::Blocked,
            FailureClass::SessionExpired | FailureClass::Unavailable => ConnectError::Unavailable,
            FailureClass::TooLarge => ConnectError::Protocol("response too large".to_owned()),
            FailureClass::Protocol => ConnectError::Protocol("upstream protocol error".to_owned()),
        }
    }

    pub(crate) fn into_upstream(self) -> UpstreamError {
        match self {
            FailureClass::AuthRequired => UpstreamError::AuthRejected,
            FailureClass::InsufficientScope(scope) => UpstreamError::InsufficientScope { scope },
            FailureClass::Timeout => UpstreamError::Timeout,
            FailureClass::SessionExpired => UpstreamError::SessionExpired,
            FailureClass::Blocked | FailureClass::Unavailable => UpstreamError::Unavailable,
            FailureClass::TooLarge => UpstreamError::Protocol("response too large".to_owned()),
            FailureClass::Protocol => UpstreamError::Protocol("upstream protocol error".to_owned()),
        }
    }
}

/// The most recent failure of one upstream connection, shared by the transport and the client.
#[derive(Debug, Clone, Default)]
pub(crate) struct FailureSlot(Arc<ArcSwapOption<FailureClass>>);

impl FailureSlot {
    pub(crate) fn record(&self, class: FailureClass) {
        self.0.store(Some(Arc::new(class)));
    }

    pub(crate) fn take(&self) -> Option<FailureClass> {
        self.0.swap(None).map(|class| (*class).clone())
    }
}
