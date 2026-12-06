//! The failures of the management API as the use cases state them (design §8.11; plan P10 D2,
//! D3): one enum, each variant with one status and code (mapped in `api-http`). Messages are fixed
//! text; nothing here carries a secret, a constraint name, SQL or an internal id.

/// One invalid field of a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldError {
    pub path: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AdminFailure {
    /// 404: the row does not exist, or the caller may not see it (D3).
    #[error("not found")]
    NotFound,
    /// 403: the caller may not do this; a write to a missing or invisible row looks the same (D3).
    #[error("not permitted")]
    Forbidden,
    /// 409 `version_conflict`: `If-Match` names a version that is no longer current.
    #[error("the resource changed since it was read")]
    VersionConflict,
    /// 409 `conflict`: the change clashes with a resource that exists (a name already taken).
    #[error("the change conflicts with an existing resource")]
    Conflict,
    /// 428 `precondition_required`: a write without `If-Match`.
    #[error("the request needs an If-Match header")]
    PreconditionRequired,
    /// 422 `idempotency_mismatch`: the key was used with a different request.
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    /// 400 `idempotency_key_required`: a route that must carry `Idempotency-Key` did not.
    #[error("the request needs an Idempotency-Key header")]
    IdempotencyKeyRequired,
    /// 409 `secret_already_issued`: the secret left with an earlier request; `key` is the id of
    /// what that request made.
    #[error("the secret was already issued")]
    SecretAlreadyIssued { key: String },
    /// 409 `cascade_conflict`: the delete would orphan `count` rows of `kind`.
    #[error("{count} dependent {kind} rows exist")]
    CascadeConflict { kind: String, count: u64 },
    /// 409 `cascade_conflict`: an organization delete refused while `count` provider copies of
    /// the resource `kinds` sit on the deployments it would remove (user ruling 79).
    #[error("{count} provider copies of managed resources remain")]
    ResourceBindings { count: u64, kinds: Vec<String> },
    /// 422 `validation_failed` with `details.fields`.
    #[error("the request is not valid")]
    Validation { fields: Vec<FieldError> },
    /// 400 `invalid_request`: malformed JSON, an unknown query parameter, a header in a form the
    /// API does not accept.
    #[error("{reason}")]
    InvalidRequest { reason: String },
    /// 403 `license_required`: the feature the license lacks.
    #[error("the feature {feature} needs a license")]
    LicenseRequired { feature: String },
    /// 403 `license_limit`: the write would pass a hard limit of the license.
    #[error("the license limit {counter} is reached")]
    LicenseLimit {
        counter: String,
        value: String,
        limit: String,
    },
    /// 409 `idempotency_in_progress`: a request with this key has not finished.
    #[error("a request with this idempotency key is still running")]
    IdempotencyInProgress,
    /// 413.
    #[error("the request body is too large")]
    PayloadTooLarge,
    /// 415 `unsupported_media_type`: a body of a kind the route does not take.
    #[error("the body is not a supported media type")]
    UnsupportedMediaType,
    /// 429 `rate_limited`, with the seconds to wait.
    #[error("too many requests")]
    RateLimited { retry_after: u64 },
    /// 409 `lockout_warning`: the write would lock the caller out; it needs confirmation.
    #[error("the change would lock the caller out")]
    Lockout {
        client_ip: String,
        allowlist: Vec<String>,
    },
    /// 503 `persistence_unavailable`; the text never names the cause (logged instead).
    #[error("persistence is unavailable")]
    Persistence,
    /// 409 `state_conflict`: the resource is not in a state the action needs (billing resolution, KEK rotation).
    #[error("{reason}")]
    StateConflict { reason: &'static str },
    /// 503 `query_timeout`: a read ran past its statement timeout (request log and analytics).
    #[error("the query ran past its time limit")]
    QueryTimeout,
    /// 503 `kek_rotating`: a key rotation is in progress; the write can be retried.
    #[error("a key rotation is in progress")]
    KekRotating,
    /// 502 `upstream_unavailable`: a remote source did not answer or sent a document that does not
    /// load; the active state is unchanged.
    #[error("the upstream source is unavailable")]
    UpstreamUnavailable,
}
