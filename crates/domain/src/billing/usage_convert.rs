//! Conversion of settlement evidence into metering usage (§8.7.1, §6.4).

use crate::billing::settlement::{BillingRuleError, PartialEvidence, partial_billable_tokens};
use crate::usage::Usage;

/// Usage billed under `PartialEvidence`. The input is the upstream-reported
/// count, or the prompt count measured at admission when the upstream had not
/// reported one yet (never scaled); the output is `ceil(forwarded x factor)`.
/// The result is an estimate, so `usage_source = Estimated`.
pub fn partial_usage(e: &PartialEvidence, admitted_prompt: u64) -> Result<Usage, BillingRuleError> {
    let tokens = partial_billable_tokens(e)?;
    Ok(Usage {
        input_uncached: e.observed_input.unwrap_or(admitted_prompt),
        output_text: tokens.output,
        ..Usage::estimated()
    })
}
