//! Which provider a deployment's `base_model` is billed under.
//!
//! litellm-cost's walk prices a `base_model` only when the call's own provider has a priced row for
//! it, and leaves every other one to Python, which the gateway does not have. Python's
//! `_base_model_pricing_provider` bills such a call under the provider of the row the name finds.
//! [`billed_under`] ports that rule where the row is certain: the name is itself a cost map key,
//! alone or behind the provider that sells the row. Python finds more rows than these, through
//! `get_llm_provider` and the other spellings `get_model_info` tries, but does not price every one
//! of them from the row it found, so those are [`BilledUnder::Python`] and `admit` sends their
//! deployment there. Once the walk prices a `base_model` under another provider itself, delete
//! this module.

use litellm_core_utils::get_llm_provider_logic::get_custom_llm_provider;
use litellm_cost::candidates::{CostProvider, ModelInfoLookup, PricingTable};
use litellm_cost::query::Provider;
use litellm_model_catalog::Listing;

/// Who prices a call that names a `base_model`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BilledUnder {
    /// The call's own provider has a priced row for it, so the walk prices the call as it is.
    CallsProvider,
    /// Another provider sells the row it keys, and the walk prices the call under that one.
    RowsProvider(CostProvider),
    /// Python finds its row another way, or finds none, so the call stays unpriced here.
    Python,
}

pub(crate) fn billed_under(
    table: &impl PricingTable,
    provider: &str,
    base_model: &str,
) -> BilledUnder {
    if priced_key(table, base_model, provider).is_some() {
        return BilledUnder::CallsProvider;
    }
    rows_provider(table, base_model).map_or(BilledUnder::Python, BilledUnder::RowsProvider)
}

/// The key of the row that prices `model` under `provider`, as `_declares_rates` reads
/// `_cost_map_model_info(model, provider)`.
fn priced_key(table: &impl PricingTable, model: &str, provider: &str) -> Option<String> {
    match table.lookup(model, provider) {
        ModelInfoLookup::Row(key) => table.prices_anything(&key).then_some(key),
        ModelInfoLookup::Rule { .. } | ModelInfoLookup::Missing => None,
    }
}

/// The provider that sells the priced row `base_model` itself keys: the one written in front of it,
/// or else the one its row is listed under, when that provider's own lookup lands on that row.
fn rows_provider(table: &impl PricingTable, base_model: &str) -> Option<CostProvider> {
    let written = get_custom_llm_provider(base_model, None).and_then(|named| {
        let provider = named.custom_llm_provider.parse::<CostProvider>().ok()?;
        Some((provider, named.model))
    });
    let provider = match written {
        Some((provider, _)) => provider,
        None => seller(table, base_model)?,
    };
    let key = priced_key(table, base_model, provider.into())?;
    let its_own = key == base_model || written.is_some_and(|(_, model)| key == model);
    (its_own && seller(table, &key) == Some(provider)).then_some(provider)
}

/// The provider that sells the row under exactly `key`, when the route prices that provider.
fn seller(table: &impl PricingTable, key: &str) -> Option<CostProvider> {
    match Listing::from(table.row_at(key)?.provider.as_str()).provider {
        Provider::Anthropic => Some(CostProvider::Anthropic),
        Provider::Bedrock => Some(CostProvider::Bedrock),
        Provider::BedrockMantle => Some(CostProvider::BedrockMantle),
        Provider::VertexAi => Some(CostProvider::VertexAi),
        Provider::AzureAi => Some(CostProvider::AzureAi),
        Provider::Deepseek => Some(CostProvider::Deepseek),
        Provider::Minimax => Some(CostProvider::Minimax),
        Provider::Tencent => Some(CostProvider::Tencent),
        Provider::Other(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use litellm_model_catalog::{CostLookup, CostMap, IntegrityLimits, PricingContext};
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::a_row_of_the_calls_provider("claude-own-9", BilledUnder::CallsProvider)]
    #[case::a_row_of_another_provider(
        "anthropic.claude-own-9",
        BilledUnder::RowsProvider(CostProvider::Bedrock)
    )]
    #[case::a_row_on_one_of_a_providers_lists(
        "vertex_ai/claude-own-9",
        BilledUnder::RowsProvider(CostProvider::VertexAi)
    )]
    #[case::a_row_of_a_provider_priced_generically(
        "minimax/own-9",
        BilledUnder::RowsProvider(CostProvider::Minimax)
    )]
    #[case::a_name_no_row_keys("claude-unlisted-9", BilledUnder::Python)]
    #[case::a_row_of_a_provider_the_route_does_not_price("gpt-own-9", BilledUnder::Python)]
    fn a_base_model_is_billed_under_the_provider_that_sells_its_row(
        #[case] base_model: &str,
        #[case] billed: BilledUnder,
    ) {
        let row = |provider: &str| json!({"litellm_provider": provider, "mode": "chat", "input_cost_per_token": 0.001});
        let rows = json!({
            "claude-own-9": row("anthropic"),
            "anthropic.claude-own-9": row("bedrock_converse"),
            "vertex_ai/claude-own-9": row("vertex_ai-anthropic_models"),
            "minimax/own-9": row("minimax"),
            "gpt-own-9": row("openai"),
        });
        let cost_map = CostMap::read(
            rows.to_string().as_bytes(),
            None,
            IntegrityLimits::UNCHECKED,
        )
        .unwrap();
        let context = PricingContext::default();
        let table = CostLookup::new(cost_map.catalog(), &context);

        assert_eq!(billed_under(&table, "anthropic", base_model), billed);
    }
}
