//! The usage a response reports, as the gateway's `Usage` (§6.4). A figure the upstream did not
//! report stays zero: the endpoint settles such a call on its own estimate.

use litellm_domain::usage::Usage;
use litellm_protocol::{assistants, evals};

pub(crate) use litellm_infra_providers_core::services::wire::{
    add_row, batch_total, images, requested, transcription,
};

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
