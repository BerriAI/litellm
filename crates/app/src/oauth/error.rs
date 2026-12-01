//! The one error type of the authorization server endpoints (design §8.10.12, plan D14). Its wire
//! form is RFC 6749 §5.2: a code and a short description, never the admin envelope and never a
//! secret, a token or upstream text.

use http::StatusCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthErrorKind {
    InvalidRequest,
    InvalidClient,
    InvalidGrant,
    UnauthorizedClient,
    UnsupportedGrantType,
    InvalidScope,
    InvalidTarget,
    InvalidClientMetadata,
    InvalidRedirectUri,
    AccessDenied,
    AuthorizationPending,
    SlowDown,
    ExpiredToken,
    TemporarilyUnavailable,
    ServerError,
}

impl OAuthErrorKind {
    /// The `error` member of the response.
    pub fn code(self) -> &'static str {
        match self {
            OAuthErrorKind::InvalidRequest => "invalid_request",
            OAuthErrorKind::InvalidClient => "invalid_client",
            OAuthErrorKind::InvalidGrant => "invalid_grant",
            OAuthErrorKind::UnauthorizedClient => "unauthorized_client",
            OAuthErrorKind::UnsupportedGrantType => "unsupported_grant_type",
            OAuthErrorKind::InvalidScope => "invalid_scope",
            OAuthErrorKind::InvalidTarget => "invalid_target",
            OAuthErrorKind::InvalidClientMetadata => "invalid_client_metadata",
            OAuthErrorKind::InvalidRedirectUri => "invalid_redirect_uri",
            OAuthErrorKind::AccessDenied => "access_denied",
            OAuthErrorKind::AuthorizationPending => "authorization_pending",
            OAuthErrorKind::SlowDown => "slow_down",
            OAuthErrorKind::ExpiredToken => "expired_token",
            OAuthErrorKind::TemporarilyUnavailable => "temporarily_unavailable",
            OAuthErrorKind::ServerError => "server_error",
        }
    }

    pub fn status(self) -> StatusCode {
        match self {
            OAuthErrorKind::InvalidClient => StatusCode::UNAUTHORIZED,
            OAuthErrorKind::AccessDenied => StatusCode::FORBIDDEN,
            OAuthErrorKind::TemporarilyUnavailable => StatusCode::SERVICE_UNAVAILABLE,
            OAuthErrorKind::ServerError => StatusCode::INTERNAL_SERVER_ERROR,
            OAuthErrorKind::InvalidRequest
            | OAuthErrorKind::InvalidGrant
            | OAuthErrorKind::UnauthorizedClient
            | OAuthErrorKind::UnsupportedGrantType
            | OAuthErrorKind::InvalidScope
            | OAuthErrorKind::InvalidTarget
            | OAuthErrorKind::InvalidClientMetadata
            | OAuthErrorKind::InvalidRedirectUri
            | OAuthErrorKind::AuthorizationPending
            | OAuthErrorKind::SlowDown
            | OAuthErrorKind::ExpiredToken => StatusCode::BAD_REQUEST,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{}: {description}", .kind.code())]
pub struct OAuthError {
    pub kind: OAuthErrorKind,
    pub description: &'static str,
}

impl OAuthError {
    pub fn new(kind: OAuthErrorKind, description: &'static str) -> OAuthError {
        OAuthError { kind, description }
    }

    pub fn invalid_request(description: &'static str) -> OAuthError {
        OAuthError::new(OAuthErrorKind::InvalidRequest, description)
    }

    pub fn invalid_grant(description: &'static str) -> OAuthError {
        OAuthError::new(OAuthErrorKind::InvalidGrant, description)
    }

    pub fn invalid_client(description: &'static str) -> OAuthError {
        OAuthError::new(OAuthErrorKind::InvalidClient, description)
    }

    pub fn access_denied(description: &'static str) -> OAuthError {
        OAuthError::new(OAuthErrorKind::AccessDenied, description)
    }

    /// A store or collaborator could not answer. The caller never learns which.
    pub fn unavailable() -> OAuthError {
        OAuthError::new(
            OAuthErrorKind::TemporarilyUnavailable,
            "the service is temporarily unavailable",
        )
    }

    pub fn server_error() -> OAuthError {
        OAuthError::new(
            OAuthErrorKind::ServerError,
            "the request could not be served",
        )
    }
}
