//! What of a request's body and headers may be kept, and in which form (design §8.26.4).

use litellm_util::redaction::{REDACTED, SecretRedactor};

use super::outcome::Outcome;
use super::record::{MAX_ERROR_MESSAGE_BYTES, truncate_text};
use super::retention::{BodyMode, RetentionPolicy, compile_pattern};
use crate::controls::is_never_forwarded;

/// What a guardrail did to the content of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailEffect {
    None,
    Masked,
    Blocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyDecision {
    None,
    Store {
        /// Keep only the version a guardrail masked.
        masked_only: bool,
        include_upstream: bool,
    },
}

/// Whether the body of a request is kept. A request without a principal (a failed
/// authentication included) never keeps one, `errors_only` keeps only failures, and a body a
/// guardrail blocked is not kept at all; one it masked is kept in its masked version only.
pub fn body_decision(
    policy: &RetentionPolicy,
    outcome: Outcome,
    has_principal: bool,
    guardrail: GuardrailEffect,
) -> BodyDecision {
    if !has_principal || outcome == Outcome::RejectedAuth || guardrail == GuardrailEffect::Blocked {
        return BodyDecision::None;
    }
    let wanted = match policy.body_mode {
        BodyMode::None => false,
        BodyMode::ErrorsOnly => !outcome.is_success(),
        BodyMode::All => true,
    };
    if !wanted {
        return BodyDecision::None;
    }
    BodyDecision::Store {
        masked_only: guardrail == GuardrailEffect::Masked || policy.redaction.use_guardrail_mask,
        include_upstream: policy.store_upstream_request,
    }
}

const STORED_HEADERS: [&str; 4] = [
    "content-type",
    "user-agent",
    "anthropic-beta",
    "openai-beta",
];
const STRIPPED_HEADERS: [&str; 3] = ["authorization", "x-api-key", "cookie"];

/// The request headers that may be kept: an allowlist, then everything that carries a
/// credential or that the gateway never forwards is removed again.
pub fn stored_headers(headers: &[(String, String)]) -> Vec<(String, String)> {
    headers
        .iter()
        .filter(|(name, _)| {
            let lower = name.to_ascii_lowercase();
            STORED_HEADERS.contains(&lower.as_str())
                && !STRIPPED_HEADERS.contains(&lower.as_str())
                && !is_never_forwarded(&lower)
        })
        .map(|(name, value)| (name.to_ascii_lowercase(), value.clone()))
        .collect()
}

/// `body` cut to `max` bytes without ending inside a UTF-8 character; the flag says it was cut.
pub fn truncate_body(body: &[u8], max: usize) -> (Vec<u8>, bool) {
    if body.len() <= max {
        return (body.to_vec(), false);
    }
    let mut end = max;
    // A continuation byte is 0b10xxxxxx; step back to the start of the character it belongs to.
    while end > 0 && (body[end] & 0xC0) == 0x80 {
        end -= 1;
    }
    (body[..end].to_vec(), true)
}

/// The error message of a record: secrets and internal paths and addresses redacted, at most
/// 2 KiB. A message the redactor cannot judge is replaced whole.
pub fn redact_error_message(redactor: &SecretRedactor, message: &str) -> String {
    let redacted = redactor
        .try_redact_internal(message)
        .unwrap_or_else(|_| REDACTED.to_owned());
    truncate_text(&redacted, MAX_ERROR_MESSAGE_BYTES)
}

/// Redacts the text of a body: the built-in secret rules always, then the policy's extra patterns.
pub struct BodyRedactor<'a> {
    secrets: &'a SecretRedactor,
    extra: Vec<regex::Regex>,
}

impl<'a> BodyRedactor<'a> {
    /// `Err` when an extra pattern of the policy does not compile within its limits.
    pub fn new(
        secrets: &'a SecretRedactor,
        policy: &RetentionPolicy,
    ) -> Result<BodyRedactor<'a>, super::retention::RetentionError> {
        let extra = policy
            .redaction
            .extra_patterns
            .iter()
            .map(|p| compile_pattern(p))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(BodyRedactor { secrets, extra })
    }

    /// The redacted text and the number of rule hits (the built-in rules count once).
    pub fn redact(&self, text: &str) -> (String, u32) {
        let mut hits = 0u32;
        let mut out = self.secrets.redact(text);
        if out != text {
            hits += 1;
        }
        for pattern in &self.extra {
            let count = pattern.find_iter(&out).count();
            if count > 0 {
                hits = hits.saturating_add(u32::try_from(count).unwrap_or(u32::MAX));
                out = pattern.replace_all(&out, REDACTED).into_owned();
            }
        }
        (out, hits)
    }
}
