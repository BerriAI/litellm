//! Conversion of settlement evidence into metering usage (§8.7.1, §6.4).

use crate::billing::settlement::{BillingRuleError, PartialEvidence, partial_billable_tokens};
use crate::usage::Usage;

/// Usage billed under `PartialEvidence`: the tokens of `partial_billable_tokens`
/// (the input never scaled, the output `ceil(forwarded x factor)`). The result
/// is an estimate, so `usage_source = Estimated`.
pub fn partial_usage(e: &PartialEvidence, admitted_prompt: u64) -> Result<Usage, BillingRuleError> {
    let tokens = partial_billable_tokens(e, admitted_prompt)?;
    Ok(Usage {
        input_uncached: tokens.input,
        output_text: tokens.output,
        ..Usage::estimated()
    })
}
