//! Domain-rule errors (spec §6.5); the api layer maps them to protocol-specific responses.

use crate::{ids::ApiKeyId, limits::LimitScope, ratelimit::RetryAfter};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DomainError {
    #[error("unauthenticated")]
    Unauthenticated,
    #[error("forbidden")]
    Forbidden,
    #[error("budget exceeded for {scope:?}")]
    BudgetExceeded { scope: LimitScope },
    #[error("rate limited for {scope:?}, retry after {} s", retry_after.secs)]
    RateLimited {
        scope: LimitScope,
        retry_after: RetryAfter,
    },
    #[error("model not found")]
    ModelNotFound,
    #[error("model not allowed")]
    ModelNotAllowed,
    #[error("context window exceeded")]
    ContextWindowExceeded,
    #[error("content policy violation")]
    ContentPolicy,
    #[error("invalid request: {reason}")]
    InvalidRequest { reason: String },
    #[error("end-user capacity exceeded")]
    EndUserCapacityExceeded,
    #[error("previous response is not completed")]
    PreviousResponseNotCompleted,
    #[error("pinned target unavailable")]
    PinnedTargetUnavailable,
    #[error("secret already issued for key {key}")]
    SecretAlreadyIssued { key: ApiKeyId },
    #[error("cascade conflict: {blocking} blocking dependents")]
    CascadeConflict { blocking: u64 },
    #[error("idempotency key reused with a different request")]
    IdempotencyMismatch,
    #[error("cost cannot be bounded")]
    Unboundable,
    #[error("resource not ready")]
    ResourceNotReady,
    #[error("job not cancellable")]
    JobNotCancellable,
    #[error("background mode requires response storage")]
    BackgroundRequiresStore,
    #[error("session limit reached")]
    SessionLimitReached,
    #[error("unsupported media type")]
    UnsupportedMediaType,
}
