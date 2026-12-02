use std::collections::BTreeMap;

use crate::price::Meter;
use crate::priced::Quantity;

/// What one call used, each quantity under the meter it is priced at. A host's own report of a call (`TokenUsage` for a
/// token call) is read into it once, so a new kind of call adds meters, not fields. A meter the call did not use has no
/// entry, never a zero one
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// Prompt size as the provider reported it. Only picks `_above_Nk_tokens` bands, never billed.
    /// Filled even when the call bills characters, `0` when the provider reports none
    pub prompt_tokens: u64,
    pub(crate) quantities: BTreeMap<Meter, Quantity>,
}

impl Usage {
    /// `quantities` with every zero one left out
    pub fn new(
        prompt_tokens: u64,
        quantities: impl IntoIterator<Item = (Meter, Quantity)>,
    ) -> Self {
        Self {
            prompt_tokens,
            quantities: quantities
                .into_iter()
                .filter(|(_, quantity)| !quantity.is_zero())
                .collect(),
        }
    }
}
