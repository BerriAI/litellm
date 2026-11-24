//! The wire of the decisions family (design §8.23.3) that every adapter shares: the request body a
//! provider is sent in the format it speaks, the answer read back into the format-neutral form,
//! and the usage it reports. What a deployment accepts is the adapter's own `DecisionsCaps`.

use litellm_domain::decisions::ir::{IrRequest, IrResponse, IrUsage, usage_of};
use litellm_domain::decisions::{openai, systemone};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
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

/// The most input tokens one image of a request is bounded at.
pub const IMAGE_TOKENS_BOUND: u64 = 4096;

fn tokens_of(usage: &Value, key: &str) -> Result<i64, UpstreamError> {
    usage.get(key).and_then(Value::as_i64).ok_or_else(malformed)
}

/// An extraction response and the usage it reports. A response that does not carry the model, the
/// answers, the truncation flag and the token counts is not an extraction response.
pub fn extraction_answer(body: &[u8]) -> Result<(Value, Usage), UpstreamError> {
    let value: Value = serde_json::from_slice(body).map_err(|_| malformed())?;
    let complete = value.get("model").is_some_and(Value::is_string)
        && value.get("answers").is_some_and(Value::is_object)
        && value.get("truncated").is_some_and(Value::is_boolean);
    let usage = value.get("usage").filter(|usage| usage.is_object());
    let (true, Some(usage)) = (complete, usage) else {
        return Err(malformed());
    };
    let reported = IrUsage {
        input_tokens: tokens_of(usage, "input_tokens")?,
        output_tokens: tokens_of(usage, "output_tokens")?,
        cached_tokens: 0,
        cache_write_tokens: 0,
        reasoning_tokens: 0,
        extra: serde_json::Map::new(),
    };
    let usage = usage_of(Some(&reported));
    Ok((value, usage))
}
