//! The request log policy (design §8.26.4). The policy is the `request-logging` settings value:
//! the platform sets the default, an organization and a team may only make it stricter.

use std::collections::BTreeSet;

use regex::RegexBuilder;

pub use crate::admin::settings::BodyMode;
use crate::admin::settings::RequestLoggingSettings;

/// The policy of one request log; the single definition is the `request-logging` settings shape.
pub type RetentionPolicy = RequestLoggingSettings;

/// How many extra redaction patterns a policy may carry and how long each may be. The design
/// (§8.26.4) names the patterns but sets no limit; the defaults are the ones of the settings shape
/// (50 patterns of 500 characters) and `[request_log]` overrides them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatternLimits {
    pub max_patterns: usize,
    pub max_pattern_chars: usize,
}

impl Default for PatternLimits {
    fn default() -> PatternLimits {
        PatternLimits {
            max_patterns: 50,
            max_pattern_chars: 500,
        }
    }
}

/// Compiled size limit of one pattern.
const PATTERN_SIZE_LIMIT: usize = 64 * 1024;
const PATTERN_NEST_LIMIT: u32 = 20;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RetentionError {
    #[error("redaction.extra_patterns: {0}")]
    Pattern(&'static str),
    #[error("body_retention_days must be at least 1 and at most the platform ceiling")]
    Days,
}

fn strictness(mode: BodyMode) -> u8 {
    match mode {
        BodyMode::None => 0,
        BodyMode::ErrorsOnly => 1,
        BodyMode::All => 2,
    }
}

/// The stricter of two body modes (`None` is the strictest).
pub fn stricter_mode(a: BodyMode, b: BodyMode) -> BodyMode {
    if strictness(a) <= strictness(b) { a } else { b }
}

/// Compiles an extra pattern under the size and nesting limits; the `regex` engine runs in linear
/// time, so no accepted pattern can backtrack.
pub fn compile_pattern(pattern: &str) -> Result<regex::Regex, RetentionError> {
    RegexBuilder::new(pattern)
        .size_limit(PATTERN_SIZE_LIMIT)
        .nest_limit(PATTERN_NEST_LIMIT)
        .build()
        .map_err(|_| RetentionError::Pattern("a pattern does not compile within its limits"))
}

/// Checks the extra patterns of a policy: count, length and compilation.
pub fn check_patterns(patterns: &[String], limits: &PatternLimits) -> Result<(), RetentionError> {
    if patterns.len() > limits.max_patterns {
        return Err(RetentionError::Pattern("too many patterns"));
    }
    patterns.iter().try_for_each(|p| {
        if p.is_empty() || p.chars().count() > limits.max_pattern_chars {
            return Err(RetentionError::Pattern(
                "a pattern is too short or too long",
            ));
        }
        compile_pattern(p).map(|_| ())
    })
}

impl RequestLoggingSettings {
    /// The effective policy of a team: the platform's, made stricter by the organization's and
    /// the team's. Modes take the stricter, numbers the smaller, the upstream request is kept
    /// only if every layer keeps it, extra patterns add up and a layer that asks for the
    /// guardrail-masked body gets it. A layer can never loosen what is above it.
    pub fn tighten(platform: &Self, org: Option<&Self>, team: Option<&Self>) -> Self {
        let mut policy = platform.clone();
        for layer in [org, team].into_iter().flatten() {
            policy.body_mode = stricter_mode(policy.body_mode, layer.body_mode);
            policy.body_retention_days = policy.body_retention_days.min(layer.body_retention_days);
            policy.max_body_bytes = policy.max_body_bytes.min(layer.max_body_bytes);
            policy.store_upstream_request &= layer.store_upstream_request;
            policy.success_sample_rate = policy.success_sample_rate.min(layer.success_sample_rate);
            policy.redaction.use_guardrail_mask |= layer.redaction.use_guardrail_mask;
            let known: BTreeSet<String> = policy.redaction.extra_patterns.iter().cloned().collect();
            policy.redaction.extra_patterns.extend(
                layer
                    .redaction
                    .extra_patterns
                    .iter()
                    .filter(|p| !known.contains(*p))
                    .cloned(),
            );
        }
        policy
    }

    /// Why `self`, a layer below `above`, is less strict than it; `None` when it only tightens.
    /// An organization or team override that loosens anything is refused, not clamped.
    pub fn loosens(&self, above: &Self) -> Option<&'static str> {
        if strictness(self.body_mode) > strictness(above.body_mode) {
            return Some("body_mode");
        }
        if self.body_retention_days > above.body_retention_days {
            return Some("body_retention_days");
        }
        if self.max_body_bytes > above.max_body_bytes {
            return Some("max_body_bytes");
        }
        if self.store_upstream_request && !above.store_upstream_request {
            return Some("store_upstream_request");
        }
        if self.success_sample_rate > above.success_sample_rate {
            return Some("success_sample_rate");
        }
        if above.redaction.use_guardrail_mask && !self.redaction.use_guardrail_mask {
            return Some("redaction.use_guardrail_mask");
        }
        let mine: BTreeSet<&String> = self.redaction.extra_patterns.iter().collect();
        if above
            .redaction
            .extra_patterns
            .iter()
            .any(|p| !mine.contains(p))
        {
            return Some("redaction.extra_patterns");
        }
        None
    }
}
