use super::public::PublicError;
use super::rules::{Rule, body_error_code};

const PROMPT_TOO_LONG: i64 = 1261;
const UNSAFE_CONTENT: i64 = 1301;

/// BigModel's business codes, which it sends in `error.code` whatever the HTTP status.
pub(super) const RULES: &[Rule] = &[
    Rule::new(
        |mapping| body_error_code(&mapping.error_str) == Some(PROMPT_TOO_LONG),
        PublicError::ContextWindowExceeded,
    ),
    Rule::new(
        |mapping| body_error_code(&mapping.error_str) == Some(UNSAFE_CONTENT),
        PublicError::ContentPolicyViolation,
    ),
];
