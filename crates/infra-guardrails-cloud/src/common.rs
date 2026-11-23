//! What the cloud drivers share: how a long text is cut into the calls a vendor accepts and the
//! verdict that refuses a request.

use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, Verdict,
};
use litellm_infra_guardrails_core::config::invalid;
use litellm_ports::integration::ConfigError;

const BLOCK_REASON: &str = "the request was blocked by the cloud guardrail";

/// A stretch of one input text, at most `max` characters long.
pub(crate) struct Piece {
    pub(crate) text: usize,
    pub(crate) body: String,
}

pub(crate) fn pieces(texts: &[&TextRef], max: usize) -> Vec<Piece> {
    let mut out = Vec::new();
    for (index, text) in texts.iter().enumerate() {
        let mut rest = text.text.as_str();
        while !rest.is_empty() {
            let end = rest
                .char_indices()
                .nth(max)
                .map_or(rest.len(), |(at, _)| at);
            let (head, tail) = rest.split_at(end);
            out.push(Piece {
                text: index,
                body: head.to_owned(),
            });
            rest = tail;
        }
    }
    out
}

pub(crate) fn blocked(guardrail: &str, category: &str) -> Verdict {
    let report = Detection {
        categories: DetectionLabel::new(category).into_iter().collect(),
        score: None,
        entities: Vec::new(),
    };
    Verdict::Block(Blocked {
        guardrail: guardrail.to_owned(),
        reason: BLOCK_REASON.to_owned(),
        categories: report.categories.clone(),
        detection: Some(report),
        presentation: BlockPresentation::Error {
            status: BlockStatus::BadRequest,
        },
    })
}

/// Vendor calls one request may make when an instance does not say. Each call is billed or
/// rate limited by the vendor, so a request that would need more is refused whole instead of
/// being checked in part. The gateway's own bound, unverified as a vendor fact.
const DEFAULT_MAX_CALLS: usize = 32;
const MAX_CALLS_RANGE: std::ops::RangeInclusive<usize> = 1..=1000;

pub(crate) fn max_calls(configured: Option<usize>) -> Result<usize, ConfigError> {
    let max = configured.unwrap_or(DEFAULT_MAX_CALLS);
    if MAX_CALLS_RANGE.contains(&max) {
        Ok(max)
    } else {
        Err(invalid("max_calls_per_request"))
    }
}

/// The calls a request needs against what it may make: more is a failure before the first call.
pub(crate) fn within_bound(needed: usize, max: usize) -> Result<(), DriverFailure> {
    if needed > max {
        return Err(DriverFailure::Error);
    }
    Ok(())
}
