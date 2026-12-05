//! Azure AI Foundry model listing (design §8.4.2.4): the reference has none.
//! `AzureFoundryModelInfo.get_models` (`a713ed6bab:litellm/llms/azure_ai/common_utils.py`) returns
//! an empty list because Azure AI has no standard model listing endpoint, so the adapter
//! registers no `ModelListingProvider`: the discovery job finds no provider source for an azure_ai
//! deployment, only the catalog lists its models (DESIGN-GAP recorded in the design §8.4.2.4 write-back).

use super::*;

#[test]
fn the_adapter_registers_no_model_listing_as_the_reference_lists_none() {
    let ports = adapter().ports();

    assert!(ports.models.is_none());
}
