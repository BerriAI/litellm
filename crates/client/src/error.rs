use std::time::Duration;

/// The error body of a refused call. The gateway writes fixed texts here, never a secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub code: String,
    pub message: String,
    pub request_id: Option<String>,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.status, self.code, self.message)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ClientError {
    #[error("refusing plain http to the non-loopback host `{host}`; use https")]
    InsecureTransport { host: String },
    #[error("the base url is not usable: {0}")]
    InvalidBaseUrl(String),
    #[error("the request path is not allowed: {0}")]
    InvalidPath(String),
    #[error("the CA bundle holds no usable PEM certificate")]
    InvalidCaBundle,
    /// The text never contains the URL, its query or a header.
    #[error("transport error: {0}")]
    Transport(String),
    #[error("not authenticated: {0}")]
    Unauthenticated(ApiError),
    #[error("forbidden: {0}")]
    Forbidden(ApiError),
    #[error("not found: {0}")]
    NotFound(ApiError),
    #[error("version conflict: {0}")]
    VersionConflict(ApiError),
    #[error("precondition failed: {0}")]
    PreconditionFailed(ApiError),
    #[error("rate limited")]
    RateLimited { retry_after: Option<Duration> },
    #[error("server error {status}")]
    Server { status: u16 },
    #[error("api error: {0}")]
    Api(ApiError),
    /// Only the field path, never the offending value.
    #[error("the response does not match the expected shape at `{path}`")]
    Decode { path: String },
}

impl ClientError {
    /// The error body when the gateway sent one.
    pub fn api_error(&self) -> Option<&ApiError> {
        match self {
            ClientError::Unauthenticated(e)
            | ClientError::Forbidden(e)
            | ClientError::NotFound(e)
            | ClientError::VersionConflict(e)
            | ClientError::PreconditionFailed(e)
            | ClientError::Api(e) => Some(e),
            _ => None,
        }
    }
}
