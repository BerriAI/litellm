use super::public::PublicError;
use super::rules::{Rule, contains_any};

/// The context window branch of `_map_bedrock_exception`. Its other text rules are not ported.
pub(super) const RULES: &[Rule] = &[Rule::new(
    |mapping| {
        contains_any(
            &mapping.error_str,
            &[
                "too many tokens",
                "expected maxLength:",
                "Input is too long",
                "prompt is too long",
                "prompt: length: 1..",
                "Too many input tokens",
            ],
        )
    },
    PublicError::ContextWindowExceeded,
)];
