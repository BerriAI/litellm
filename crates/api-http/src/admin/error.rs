//! The error envelope of the management API (design §8.11): `{"error": {"code", "message",
//! "details"}}`. Messages are fixed texts or validation findings and never carry a secret or the
//! text of an infrastructure failure, which is logged instead.

use crate::error::auth_status_and_code;
use axum::response::{IntoResponse, Response};
use http::header::{CACHE_CONTROL, CONTENT_TYPE, RETRY_AFTER};
use http::{HeaderValue, StatusCode};
use litellm_app::auth::AuthError;
use litellm_app::error::AppError;
use litellm_app::identity::domains::DomainsError;
use litellm_app::identity::local::LoginError;
use litellm_app::identity::onboarding::OnboardingError;
use litellm_app::identity::providers::IdentityError;
use litellm_app::identity::scim::ScimAdminError;
use litellm_app::identity::sessions::SessionError;
use litellm_app::license::LicenseError;
use litellm_domain::license::feature::FeatureId;
use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq)]
pub struct AdminError {
    status: StatusCode,
    code: &'static str,
    message: String,
    details: Value,
    retry_after: Option<u64>,
}

impl AdminError {
    pub(crate) fn new(status: StatusCode, code: &'static str, message: &str) -> AdminError {
        AdminError {
            status,
            code,
            message: message.to_owned(),
            details: Value::Null,
            retry_after: None,
        }
    }

    pub(crate) fn with_details(mut self, details: Value) -> AdminError {
        self.details = details;
        self
    }

    pub(crate) fn with_retry_after(mut self, seconds: u64) -> AdminError {
        self.retry_after = Some(seconds);
        self
    }

    pub(crate) fn bad_request(message: &str) -> AdminError {
        AdminError::new(StatusCode::BAD_REQUEST, "invalid_request", message)
    }

    pub(crate) fn not_found() -> AdminError {
        AdminError::new(StatusCode::NOT_FOUND, "not_found", "not found")
    }

    pub(crate) fn forbidden() -> AdminError {
        AdminError::new(StatusCode::FORBIDDEN, "forbidden", "not permitted")
    }

    /// 503 `kek_rotating`: a write that seals under the KEK met a rotation; a retry succeeds.
    pub(crate) fn kek_rotating() -> AdminError {
        AdminError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "kek_rotating",
            "a key rotation is in progress, retry shortly",
        )
    }

    pub(crate) fn unavailable() -> AdminError {
        AdminError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable",
            "the service is unavailable",
        )
    }

    pub(crate) fn internal(error: &dyn std::fmt::Display) -> AdminError {
        tracing::error!(%error, "a management request failed");
        AdminError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "internal error",
        )
    }

    /// A refusal of a data-plane use case run by a management call: the status and code the
    /// protocol surface gives it, with the text a client may read.
    pub(crate) fn from_call(error: &AppError) -> AdminError {
        crate::error::log_internal(error);
        let (status, code) = crate::error::status_and_code(error);
        let refusal = AdminError::new(status, code, &error.client_message());
        match crate::error::retry_wait(error, status) {
            Some(wait) => refusal.with_retry_after(wait.as_secs().max(1)),
            None => refusal,
        }
    }

    pub(crate) fn license_required(feature: FeatureId) -> AdminError {
        AdminError::new(
            StatusCode::FORBIDDEN,
            "license_required",
            "the feature requires a license",
        )
        .with_details(json!({"feature_id": feature.id()}))
    }

    pub(crate) fn version_conflict() -> AdminError {
        AdminError::new(
            StatusCode::CONFLICT,
            "version_conflict",
            "the resource changed since it was read",
        )
    }

    pub(crate) fn idempotency_mismatch() -> AdminError {
        AdminError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "idempotency_mismatch",
            "the idempotency key was used with a different request",
        )
    }

    pub(crate) fn lockout(client_ip: &str, allowlist: &[String]) -> AdminError {
        AdminError::new(
            StatusCode::CONFLICT,
            "lockout_warning",
            "the change would lock the caller out",
        )
        .with_details(json!({"client_ip": client_ip, "allowlist": allowlist}))
    }

    pub(crate) fn secret_already_issued(details: Value) -> AdminError {
        AdminError::new(
            StatusCode::CONFLICT,
            "secret_already_issued",
            "the secret was issued by an earlier request and is not shown again",
        )
        .with_details(details)
    }

    pub fn status(&self) -> StatusCode {
        self.status
    }

    pub fn code(&self) -> &'static str {
        self.code
    }

    pub(crate) fn message(&self) -> &str {
        &self.message
    }

    pub(crate) fn details(&self) -> &Value {
        &self.details
    }
}

impl IntoResponse for AdminError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": {"code": self.code, "message": self.message, "details": self.details}
        });
        let mut resp = (
            self.status,
            [(CONTENT_TYPE, "application/json")],
            body.to_string(),
        )
            .into_response();
        resp.headers_mut()
            .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
        if let Some(seconds) = self.retry_after {
            resp.headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from(seconds));
        }
        resp
    }
}

impl From<AuthError> for AdminError {
    fn from(error: AuthError) -> AdminError {
        let (status, code) = auth_status_and_code(&error);
        match error {
            AuthError::Unauthenticated => {
                AdminError::new(status, code, "authentication is required")
            }
            AuthError::Throttled { retry_after } => {
                AdminError::new(status, code, "too many failed attempts")
                    .with_retry_after(retry_after.secs.max(1))
            }
            AuthError::Forbidden => AdminError::new(status, code, "not permitted"),
            AuthError::NotReady => AdminError::new(status, code, "the configuration is not ready"),
            AuthError::Conflict => {
                AdminError::new(status, code, "the gateway is already initialized")
            }
            AuthError::Validation(message) => AdminError::new(status, code, &message),
            AuthError::Persistence(error) => {
                tracing::error!(%error, "a management request failed");
                AdminError::new(status, code, "the service is unavailable")
            }
            AuthError::LicenseRequired { feature } => {
                AdminError::new(status, code, "the feature requires a license")
                    .with_details(json!({"feature_id": feature.id()}))
            }
            AuthError::Unavailable => AdminError::new(status, code, "the service is unavailable"),
            AuthError::CsrfFailed => {
                AdminError::new(status, code, "the CSRF token is missing or wrong")
            }
        }
    }
}

impl From<IdentityError> for AdminError {
    fn from(error: IdentityError) -> AdminError {
        match error {
            IdentityError::Forbidden => AdminError::forbidden(),
            IdentityError::NotFound => AdminError::not_found(),
            IdentityError::VersionConflict => AdminError::version_conflict(),
            IdentityError::Duplicate(_) => AdminError::new(
                StatusCode::CONFLICT,
                "duplicate",
                "a resource with the same identity exists",
            ),
            IdentityError::IdempotencyMismatch => AdminError::idempotency_mismatch(),
            IdentityError::Lockout {
                client_ip,
                allowlist,
            } => AdminError::lockout(&client_ip, &allowlist),
            IdentityError::LicenseRequired { feature } => AdminError::license_required(feature),
            IdentityError::Config(error) => AdminError::bad_request(&error.to_string()),
            IdentityError::Mapping(error) => AdminError::bad_request(&error.to_string()),
            IdentityError::Credential(error) => AdminError::bad_request(&error.to_string()),
            IdentityError::Validation(message) => AdminError::bad_request(&message),
            IdentityError::Persistence(error) => AdminError::internal(&error),
        }
    }
}

impl From<ScimAdminError> for AdminError {
    fn from(error: ScimAdminError) -> AdminError {
        match error {
            ScimAdminError::Forbidden => AdminError::forbidden(),
            ScimAdminError::NotFound => AdminError::not_found(),
            ScimAdminError::Duplicate => AdminError::new(
                StatusCode::CONFLICT,
                "duplicate",
                "a resource with the same identity exists",
            ),
            ScimAdminError::TooManyTokens => AdminError::new(
                StatusCode::CONFLICT,
                "too_many_tokens",
                "the provider already has the most valid tokens it may",
            ),
            ScimAdminError::Invalid(message) => AdminError::bad_request(message),
            ScimAdminError::IdempotencyMismatch => AdminError::idempotency_mismatch(),
            ScimAdminError::AlreadyIssued(token) => {
                AdminError::secret_already_issued(json!({"token_id": token.to_string()}))
            }
            ScimAdminError::Persistence(error) => AdminError::internal(&error),
        }
    }
}

impl From<DomainsError> for AdminError {
    fn from(error: DomainsError) -> AdminError {
        match error {
            DomainsError::Forbidden => AdminError::forbidden(),
            DomainsError::NotFound => AdminError::not_found(),
            DomainsError::AlreadyClaimed => AdminError::new(
                StatusCode::CONFLICT,
                "domain_already_claimed",
                "another organization holds the domain",
            ),
            DomainsError::TooManyPending => AdminError::new(
                StatusCode::CONFLICT,
                "too_many_pending_claims",
                "the organization has too many pending claims",
            ),
            DomainsError::TooSoon => AdminError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "too_soon",
                "the claim was checked a moment ago",
            ),
            DomainsError::InvalidDomain => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_domain",
                "the domain is not valid",
            ),
            DomainsError::Merge(error) => AdminError::new(
                StatusCode::CONFLICT,
                "merge_not_allowed",
                &error.to_string(),
            ),
            DomainsError::Persistence(error) => AdminError::internal(&error),
        }
    }
}

impl From<OnboardingError> for AdminError {
    fn from(error: OnboardingError) -> AdminError {
        match error {
            OnboardingError::Forbidden | OnboardingError::RoleAboveActor => AdminError::forbidden(),
            OnboardingError::NotFound => AdminError::not_found(),
            OnboardingError::InvalidRole => AdminError::bad_request("the role cannot be invited"),
            OnboardingError::InvalidEmail(rejection) => {
                AdminError::bad_request(&rejection.to_string())
            }
            OnboardingError::InvalidExpiry => {
                AdminError::bad_request("the expiry must be in the future")
            }
            OnboardingError::InvalidToken => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_token",
                "the token is not valid",
            ),
            OnboardingError::Expired => AdminError::new(
                StatusCode::GONE,
                "invitation_expired",
                "the invitation expired",
            ),
            OnboardingError::Revoked => AdminError::new(
                StatusCode::GONE,
                "invitation_revoked",
                "the invitation was revoked",
            ),
            OnboardingError::AlreadyAccepted => AdminError::new(
                StatusCode::CONFLICT,
                "already_accepted",
                "the invitation was accepted",
            ),
            OnboardingError::AccountExists => AdminError::new(
                StatusCode::CONFLICT,
                "account_exists",
                "the address already has an account",
            ),
            OnboardingError::SsoUnavailable => AdminError::new(
                StatusCode::CONFLICT,
                "sso_unavailable",
                "single sign-on is required but not available",
            ),
            OnboardingError::PolicyRequiresSso => AdminError::new(
                StatusCode::FORBIDDEN,
                "sso_required",
                "the organization requires single sign-on",
            ),
            OnboardingError::LicenseLimit => AdminError::new(
                StatusCode::FORBIDDEN,
                "license_limit_exceeded",
                "the license user limit is reached",
            ),
            OnboardingError::PasswordRejected(rejection) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "password_rejected",
                &rejection.to_string(),
            ),
            OnboardingError::Breached => AdminError::new(
                StatusCode::BAD_REQUEST,
                "password_breached",
                "the password appears in a known breach",
            ),
            OnboardingError::RateLimited { retry_after } => AdminError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limited",
                "too many invitations",
            )
            .with_retry_after(retry_after),
            OnboardingError::DeliveryFailed | OnboardingError::Unavailable => {
                AdminError::unavailable()
            }
        }
    }
}

impl From<SessionError> for AdminError {
    fn from(error: SessionError) -> AdminError {
        match error {
            SessionError::Forbidden => AdminError::forbidden(),
            SessionError::NotFound => AdminError::not_found(),
            SessionError::Unavailable => AdminError::unavailable(),
        }
    }
}

impl From<LicenseError> for AdminError {
    fn from(error: LicenseError) -> AdminError {
        match error {
            LicenseError::Forbidden => AdminError::forbidden(),
            LicenseError::LicenseRequired { feature } => AdminError::license_required(feature),
            LicenseError::Rejected(rejection) => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "license_rejected",
                &rejection.to_string(),
            ),
            LicenseError::Duplicate => AdminError::new(
                StatusCode::CONFLICT,
                "license_id_conflict",
                "the license id belongs to a different envelope",
            ),
            LicenseError::SrlRollback { stored, offered } => AdminError::new(
                StatusCode::CONFLICT,
                "srl_rollback",
                "the revocation list is not newer than the stored one",
            )
            .with_details(json!({"stored": stored, "offered": offered})),
            LicenseError::IdempotencyMismatch => AdminError::idempotency_mismatch(),
            LicenseError::NotFound => AdminError::not_found(),
            LicenseError::Validation(message) => AdminError::bad_request(&message),
            LicenseError::Persistence(error) => AdminError::internal(&error),
        }
    }
}

impl From<LoginError> for AdminError {
    fn from(error: LoginError) -> AdminError {
        match error {
            LoginError::InvalidCredentials => AdminError::new(
                StatusCode::FORBIDDEN,
                "invalid_credentials",
                "the current password is wrong or the caller has no password",
            ),
            LoginError::Throttled { retry_after } => AdminError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "throttled",
                "too many failed attempts",
            )
            .with_retry_after(retry_after.as_secs().max(1)),
            LoginError::Disabled => AdminError::new(
                StatusCode::FORBIDDEN,
                "account_disabled",
                "the account is disabled",
            ),
            LoginError::PolicyRequiresSso => AdminError::new(
                StatusCode::FORBIDDEN,
                "sso_required",
                "the organization requires single sign-on",
            ),
            LoginError::IpNotAllowed => AdminError::new(
                StatusCode::FORBIDDEN,
                "ip_not_allowed",
                "the address is not allowed",
            ),
            LoginError::PasswordRejected(rejection) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "password_rejected",
                &rejection.to_string(),
            ),
            LoginError::Breached => AdminError::new(
                StatusCode::BAD_REQUEST,
                "password_breached",
                "the password appears in a known breach",
            ),
            LoginError::Unavailable => AdminError::unavailable(),
        }
    }
}

impl From<litellm_app::resources::vector_store_admin::OwnerCallFailure> for AdminError {
    fn from(failure: litellm_app::resources::vector_store_admin::OwnerCallFailure) -> AdminError {
        use litellm_app::resources::vector_store_admin::OwnerCallFailure as F;
        match failure {
            F::Admin(failure) => failure.into(),
            F::Call(error) => AdminError::from_call(&error),
        }
    }
}

impl From<litellm_app::admin::failure::AdminFailure> for AdminError {
    fn from(failure: litellm_app::admin::failure::AdminFailure) -> AdminError {
        use litellm_app::admin::failure::AdminFailure as F;
        match failure {
            F::NotFound => AdminError::not_found(),
            F::Forbidden => AdminError::forbidden(),
            F::VersionConflict => AdminError::version_conflict(),
            F::LicenseLimit {
                counter,
                value,
                limit,
            } => AdminError::new(
                StatusCode::FORBIDDEN,
                "license_limit",
                "the license limit is reached",
            )
            .with_details(json!({"counter": counter, "value": value, "limit": limit})),
            F::Conflict => AdminError::new(
                StatusCode::CONFLICT,
                "conflict",
                "the change conflicts with an existing resource",
            ),
            F::PreconditionRequired => AdminError::new(
                StatusCode::PRECONDITION_REQUIRED,
                "precondition_required",
                "the request needs an If-Match header",
            ),
            F::IdempotencyMismatch => AdminError::idempotency_mismatch(),
            F::IdempotencyKeyRequired => AdminError::new(
                StatusCode::BAD_REQUEST,
                "idempotency_key_required",
                "the request needs an Idempotency-Key header",
            ),
            F::SecretAlreadyIssued { key } => {
                AdminError::secret_already_issued(json!({"key_id": key}))
            }
            F::CascadeConflict { kind, count } => AdminError::new(
                StatusCode::CONFLICT,
                "cascade_conflict",
                "dependent rows exist",
            )
            .with_details(json!({"kind": kind, "count": count})),
            F::ResourceBindings { count, kinds } => AdminError::new(
                StatusCode::CONFLICT,
                "cascade_conflict",
                "dependent rows exist",
            )
            .with_details(json!({
                "kind": "ResourceBindings",
                "count": count,
                "resource_kinds": kinds,
            })),
            F::Validation { fields } => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "validation_failed",
                "the request is not valid",
            )
            .with_details(json!({
                "fields": fields
                    .iter()
                    .map(|f| json!({"path": f.path, "reason": f.reason}))
                    .collect::<Vec<_>>()
            })),
            F::InvalidRequest { reason } => AdminError::bad_request(&reason),
            F::PayloadTooLarge => AdminError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload_too_large",
                "the request body is too large",
            ),
            F::LicenseRequired { feature } => AdminError::new(
                StatusCode::FORBIDDEN,
                "license_required",
                "the feature requires a license",
            )
            .with_details(json!({"feature_id": feature})),
            F::IdempotencyInProgress => AdminError::new(
                StatusCode::CONFLICT,
                "idempotency_in_progress",
                "a request with this idempotency key is still running",
            ),
            F::UnsupportedMediaType => AdminError::new(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
                "the body is not a supported media type",
            ),
            F::RateLimited { retry_after } => AdminError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limited",
                "too many requests",
            )
            .with_retry_after(retry_after),
            F::Lockout {
                client_ip,
                allowlist,
            } => AdminError::lockout(&client_ip, &allowlist),
            F::Persistence => AdminError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "persistence_unavailable",
                "persistence is unavailable",
            ),
            F::StateConflict { reason } => {
                AdminError::new(StatusCode::CONFLICT, "state_conflict", reason)
            }
            F::QueryTimeout => AdminError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "query_timeout",
                "the query took too long; narrow the window or add a filter",
            ),
            F::UpstreamUnavailable => AdminError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_unavailable",
                "the upstream source is unavailable",
            ),
            F::KekRotating => AdminError::kek_rotating(),
        }
    }
}
