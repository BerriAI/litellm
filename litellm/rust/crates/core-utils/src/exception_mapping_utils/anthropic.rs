use super::Mapping;
use super::public::PublicError;
use super::rules::{Rule, contains_any, is_client_error, is_context_window_exceeded};

/// The branches of `_map_anthropic_exception` that the shared status table does not already
/// give: its text rules, in its order, and an overloaded provider's 529, which it raises as an
/// `InternalServerError` where the status table has no class for it. Text narrows a 400 or a
/// 413 to a more specific bad request, and classes a failure with no 4xx status, but never
/// moves a 4xx to another class.
pub(super) const RULES: &[Rule] = &[
    Rule::new(
        |mapping| {
            may_narrow_to_a_bad_request(mapping)
                && (contains_any(
                    &mapping.error_str,
                    &["prompt is too long", "prompt: length"],
                ) || is_context_window_exceeded(&mapping.error_str))
        },
        PublicError::ContextWindowExceeded,
    ),
    Rule::new(
        |mapping| {
            !is_client_error(mapping.status)
                && contains_any(&mapping.error_str, &["overloaded_error", "Overloaded"])
        },
        PublicError::InternalServer,
    ),
    Rule::new(
        |mapping| !is_client_error(mapping.status) && mapping.error_str.contains("Invalid API Key"),
        PublicError::Authentication,
    ),
    Rule::new(
        |mapping| {
            may_narrow_to_a_bad_request(mapping)
                && mapping.error_str.contains("content filtering policy")
        },
        PublicError::ContentPolicyViolation,
    ),
    Rule::new(
        |mapping| {
            may_narrow_to_a_bad_request(mapping)
                && mapping.error_str.contains("Client error '400 Bad Request'")
        },
        PublicError::BadRequest,
    ),
    Rule::new(
        |mapping| mapping.status == Some(529),
        PublicError::InternalServer,
    ),
];

fn may_narrow_to_a_bad_request(mapping: &Mapping) -> bool {
    !is_client_error(mapping.status) || matches!(mapping.status, Some(400 | 413))
}

#[cfg(test)]
mod tests {
    use super::super::rules::first_match;
    use super::super::testing::{mapped_answer, mapping};
    use super::*;

    fn classified(status: Option<u16>, text: &str) -> Option<PublicError> {
        first_match(RULES, &mapping(status, text)).map(|rule| rule.error)
    }

    #[rstest::rstest]
    #[case::prompt_too_long(
        Some(400),
        "prompt is too long: 210000 tokens",
        Some(PublicError::ContextWindowExceeded)
    )]
    #[case::prompt_length(
        Some(400),
        "prompt: length must be",
        Some(PublicError::ContextWindowExceeded)
    )]
    #[case::shared_context_marker(
        Some(400),
        "exceeds the maximum number of tokens allowed",
        Some(PublicError::ContextWindowExceeded)
    )]
    #[case::overloaded_body(
        Some(529),
        r#"{"type":"error","error":{"type":"overloaded_error"}}"#,
        Some(PublicError::InternalServer)
    )]
    #[case::overloaded_frame(
        Some(503),
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        Some(PublicError::InternalServer)
    )]
    #[case::overloaded_without_a_status(None, "Overloaded", Some(PublicError::InternalServer))]
    #[case::invalid_key_without_a_status(
        None,
        "Invalid API Key",
        Some(PublicError::Authentication)
    )]
    #[case::content_filter(
        Some(400),
        "blocked by our content filtering policy",
        Some(PublicError::ContentPolicyViolation)
    )]
    #[case::prompt_too_long_413(
        Some(413),
        "prompt is too long: 210000 tokens",
        Some(PublicError::ContextWindowExceeded)
    )]
    #[case::httpx_400(
        None,
        "Client error '400 Bad Request' for url",
        Some(PublicError::BadRequest)
    )]
    #[case::bare_529(Some(529), "busy", Some(PublicError::InternalServer))]
    #[case::left_to_the_status_table(Some(429), "slow down", None)]
    fn each_branch_claims_its_failure(
        #[case] status: Option<u16>,
        #[case] text: &str,
        #[case] expected: Option<PublicError>,
    ) {
        assert_eq!(classified(status, text), expected);
    }

    #[rstest::rstest]
    #[case::beta_overloaded(
        400,
        "Unexpected value(s) `Overloaded` for the `anthropic-beta` header.",
        PublicError::BadRequest,
        400
    )]
    #[case::beta_overloaded_error(
        400,
        "Unexpected value(s) `overloaded_error` for the `anthropic-beta` header.",
        PublicError::BadRequest,
        400
    )]
    #[case::beta_invalid_key(
        400,
        "Unexpected value(s) `Invalid API Key` for the `anthropic-beta` header.",
        PublicError::BadRequest,
        400
    )]
    #[case::model_overloaded(404, "model: claude-Overloaded", PublicError::NotFound, 404)]
    #[case::model_invalid_key(404, "model: claude-Invalid API Key", PublicError::NotFound, 404)]
    #[case::model_httpx_400(
        404,
        "model: claude-Client error '400 Bad Request'",
        PublicError::NotFound,
        404
    )]
    #[case::rate_limit_prompt_too_long(429, "prompt is too long", PublicError::RateLimit, 429)]
    #[case::authentication_content_filter(
        401,
        "content filtering policy",
        PublicError::Authentication,
        401
    )]
    #[case::payment_required_overloaded(402, "Overloaded", PublicError::BadRequest, 400)]
    #[case::client_closed_overloaded(499, "model: claude-Overloaded", PublicError::BadRequest, 400)]
    fn a_client_error_keeps_its_status_whatever_text_it_repeats(
        #[case] status: u16,
        #[case] text: &str,
        #[case] expected: PublicError,
        #[case] expected_status: u16,
    ) {
        let error = mapped_answer("anthropic", status, text);
        assert_eq!((error, error.status_code()), (expected, expected_status));
    }

    #[rstest::rstest]
    fn the_context_window_beats_the_overload() {
        assert_eq!(
            classified(Some(529), "Overloaded: prompt is too long"),
            Some(PublicError::ContextWindowExceeded)
        );
    }
}
