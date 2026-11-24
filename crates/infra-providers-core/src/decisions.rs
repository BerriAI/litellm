//! The wire of the decisions family (design §8.23.3) that every adapter shares: the request body a
//! provider is sent in the format it speaks, the answer read back into the format-neutral form,
//! and the usage it reports. What a deployment accepts is the adapter's own `DecisionsCaps`.

use litellm_domain::decisions::ir::{IrRequest, IrResponse, IrUsage};
use litellm_domain::decisions::{openai, systemone};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::provider::UpstreamError;
use serde_json::Value;

use crate::exchange::{malformed, refused};

/// The format a provider speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    OpenAi,
    SystemOne,
}

/// The body to send. A request the format cannot carry (audio, video, a single-option question for
/// OpenAI) is refused before anything is sent.
pub fn request_body(wire: Wire, model: &str, request: &IrRequest) -> Result<Value, UpstreamError> {
    match wire {
        Wire::OpenAi => {
            openai::from_ir(model, request).map_err(|_| refused(UpstreamErrorClass::BadRequest))
        }
        Wire::SystemOne => Ok(systemone::from_ir(model, request)),
    }
}

/// The answers a provider returned for `request`, with the usage it reported.
pub fn answer(
    wire: Wire,
    body: &[u8],
    request: &IrRequest,
) -> Result<(IrResponse, Usage), UpstreamError> {
    let value: Value = serde_json::from_slice(body).map_err(|_| malformed())?;
    let response = match wire {
        Wire::OpenAi => openai::parse_response(&value)
            .map(|response| openai::response_to_ir(&response, request)),
        Wire::SystemOne => systemone::parse_response(&value)
            .map(|response| systemone::response_to_ir(&response, request)),
    }
    .map_err(|_| malformed())?;
    let usage = usage_of(response.usage.as_ref());
    Ok((response, usage))
}

fn count(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

/// The usage a response reports. Tokens read from the cache are not part of the uncached input,
/// reasoning tokens are not part of the plain output; a response with no usage reports nothing
/// and is settled on the endpoint's own estimate.
pub fn usage_of(reported: Option<&IrUsage>) -> Usage {
    let Some(reported) = reported else {
        return Usage {
            requests: 1,
            usage_source: UsageSource::Estimated,
            ..Usage::default()
        };
    };
    let cached = count(reported.cached_tokens);
    let reasoning = count(reported.reasoning_tokens);
    Usage {
        requests: 1,
        input_uncached: count(reported.input_tokens).saturating_sub(cached),
        cache_read: cached,
        cache_write_5m: count(reported.cache_write_tokens),
        output_text: count(reported.output_tokens).saturating_sub(reasoning),
        output_reasoning: reasoning,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    }
}
