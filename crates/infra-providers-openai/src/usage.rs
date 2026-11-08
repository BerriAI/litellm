//! The usage a response reports, as the gateway's `Usage` (§6.4). A figure the upstream did not
//! report stays zero: the endpoint settles such a call on its own estimate.

use litellm_domain::money::Quantity;
use litellm_domain::usage::{ServiceTier, ServiceUnit, Usage};
use litellm_protocol::{assistants, audio, evals, images};
use rust_decimal::Decimal;
use serde_json::Value;

pub(crate) fn requested() -> Usage {
    Usage {
        requests: 1,
        ..Usage::default()
    }
}

pub(crate) fn images(usage: Option<&images::Usage>) -> Usage {
    let Some(usage) = usage else {
        return requested();
    };
    let mut out = requested();
    match &usage.input_tokens_details {
        Some(details) => {
            out.input_uncached = details.text_tokens.unwrap_or(0);
            out.image_in = details.image_tokens.unwrap_or(0);
        }
        None => out.input_uncached = usage.input_tokens.unwrap_or(0),
    }
    out.image_out = usage.output_tokens.unwrap_or(0);
    out
}

pub(crate) fn transcription(usage: Option<&audio::TranscriptionUsage>) -> Usage {
    let Some(usage) = usage else {
        return requested();
    };
    let mut out = requested();
    if usage.kind.as_deref() == Some("duration") {
        let seconds = usage
            .seconds
            .and_then(|seconds| Decimal::try_from(seconds).ok())
            .and_then(|seconds| Quantity::new(seconds).ok());
        if let Some(seconds) = seconds {
            out.service.insert(ServiceUnit::AudioInSeconds, seconds);
        }
        return out;
    }
    match &usage.input_token_details {
        Some(details) => {
            out.input_uncached = details.text_tokens.unwrap_or(0);
            out.audio_in = details.audio_tokens.unwrap_or(0);
        }
        None => out.audio_in = usage.input_tokens.unwrap_or(0),
    }
    out.output_text = usage.output_tokens.unwrap_or(0);
    out
}

fn count(object: &Value, name: &str) -> u64 {
    object.get(name).and_then(Value::as_u64).unwrap_or(0)
}

/// `usage` of the final event of a speech stream: text tokens in, audio tokens out.
pub(crate) fn speech(usage: Option<&Value>) -> Usage {
    let Some(usage) = usage else {
        return requested();
    };
    let mut out = requested();
    out.input_uncached = count(usage, "input_tokens");
    out.audio_out = count(usage, "output_tokens");
    out
}

pub(crate) fn run(usage: &assistants::RunUsage) -> Usage {
    let mut out = requested();
    out.input_uncached = usage.prompt_tokens;
    out.output_text = usage.completion_tokens;
    out
}

/// The tokens of every model an eval run used; `None` when the sums overflow.
pub(crate) fn eval_run(models: &[evals::ModelUsage]) -> Option<Usage> {
    models.iter().try_fold(requested(), |mut out, model| {
        let cached = model.cached_tokens.unwrap_or(0);
        let prompt = model.prompt_tokens.unwrap_or(0);
        out.input_uncached = out
            .input_uncached
            .checked_add(prompt.saturating_sub(cached))?;
        out.cache_read = out.cache_read.checked_add(cached)?;
        out.output_text = out
            .output_text
            .checked_add(model.completion_tokens.unwrap_or(0))?;
        Some(out)
    })
}

/// Adds the `usage` object of one batch row: `prompt_tokens` and `completion_tokens` (chat) or
/// `input_tokens` and `output_tokens` (responses, embeddings), with `cached_tokens` and
/// `reasoning_tokens` among their details. `None` when a sum overflows. A row without usage counts as one request with no tokens.
pub(crate) fn add_row(total: &mut Usage, row: &Value) -> Option<()> {
    let first = |names: &[&str]| names.iter().find_map(|name| row.get(*name)?.as_u64());
    let prompt = first(&["prompt_tokens", "input_tokens"]).unwrap_or(0);
    let completion = first(&["completion_tokens", "output_tokens"]).unwrap_or(0);
    let detail = |names: &[&str], field: &str| {
        names
            .iter()
            .find_map(|name| row.get(*name)?.get(field)?.as_u64())
            .unwrap_or(0)
    };
    let cached = detail(
        &["prompt_tokens_details", "input_tokens_details"],
        "cached_tokens",
    );
    let reasoning = detail(
        &["completion_tokens_details", "output_tokens_details"],
        "reasoning_tokens",
    );
    total.input_uncached = total
        .input_uncached
        .checked_add(prompt.saturating_sub(cached))?;
    total.cache_read = total.cache_read.checked_add(cached)?;
    total.output_text = total
        .output_text
        .checked_add(completion.saturating_sub(reasoning))?;
    total.output_reasoning = total.output_reasoning.checked_add(reasoning)?;
    total.requests = total.requests.checked_add(1)?;
    Some(())
}

pub(crate) fn batch_total() -> Usage {
    Usage {
        service_tier: ServiceTier::Batch,
        ..Usage::default()
    }
}
