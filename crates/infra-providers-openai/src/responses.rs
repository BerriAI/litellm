//! The Responses call of OpenAI and Azure: the gateway calls with `store = false` (the compat
//! adapter forces it), so every reasoning item must come back with its encrypted content or the
//! next turn cannot replay it (design 8.4).

use litellm_infra_providers_compat::quirks::{QuirkError, QuirkReport, UpstreamRequest};
use litellm_ports::provider::FrozenBody;

pub const ENCRYPTED_REASONING: &str = "reasoning.encrypted_content";

pub(crate) fn rewrite(
    quirk: &'static str,
    req: &mut UpstreamRequest,
) -> Result<QuirkReport, QuirkError> {
    let FrozenBody::Responses(body) = &mut req.body else {
        return Ok(QuirkReport::NONE);
    };
    let input = serde_json::to_value(&body.input).map_err(|e| QuirkError {
        quirk,
        reason: format!("unreadable input: {e}"),
    })?;
    crate::chat::check_media(quirk, &input)?;
    let include = body.include.get_or_insert_with(Vec::new);
    if include.iter().any(|item| item == ENCRYPTED_REASONING) {
        return Ok(QuirkReport::NONE);
    }
    include.push(ENCRYPTED_REASONING.to_owned());
    Ok(QuirkReport {
        rewritten: vec!["include"],
        lossy: Vec::new(),
    })
}
