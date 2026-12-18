//! Where the cost map lists a row. A row's `litellm_provider` names the provider that sells it, and for a provider
//! whose rows the cost map splits into lists it names the list too, as `vertex_ai-anthropic_models` does. A call
//! only ever names the provider, so `Listing` reads the provider out and a reader asks who sells a row without
//! knowing how any list is spelled

use std::str::FromStr;

use litellm_cost::query::Provider;

/// The providers whose rows the cost map splits into lists, each written `<provider>-<list>`
const SPLIT_INTO_LISTS: [&str; 2] = ["vertex_ai", "fireworks_ai"];

/// Bedrock's one list, which is not written the way the others are
const BEDROCK_CONVERSE: &str = "bedrock_converse";

/// Where the cost map lists a row, read off its `litellm_provider`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listing {
    pub provider: Provider,
}

impl From<&str> for Listing {
    fn from(litellm_provider: &str) -> Self {
        let provider = match litellm_provider.split_once('-') {
            Some((provider, _)) if SPLIT_INTO_LISTS.contains(&provider) => named(provider),
            _ if litellm_provider == BEDROCK_CONVERSE => Provider::Bedrock,
            _ => named(litellm_provider),
        };
        Self { provider }
    }
}

fn named(provider: &str) -> Provider {
    Provider::from_str(provider).unwrap_or_else(|_| Provider::Other(provider.to_owned()))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::a_provider("anthropic", Provider::Anthropic)]
    #[case::a_list_of_vertex_ai("vertex_ai-anthropic_models", Provider::VertexAi)]
    #[case::a_list_with_a_dash_in_its_name("vertex_ai-language-models", Provider::VertexAi)]
    #[case::bedrocks_converse_list("bedrock_converse", Provider::Bedrock)]
    #[case::bedrock_mantle_is_its_own_provider("bedrock_mantle", Provider::BedrockMantle)]
    #[case::a_list_of_a_provider_with_no_variant(
        "fireworks_ai-embedding-models",
        Provider::Other("fireworks_ai".to_owned())
    )]
    #[case::a_provider_with_a_dash_in_its_name(
        "text-completion-openai",
        Provider::Other("text-completion-openai".to_owned())
    )]
    fn a_listing_names_the_provider_that_sells_the_row(
        #[case] litellm_provider: &str,
        #[case] provider: Provider,
    ) {
        assert_eq!(Listing::from(litellm_provider).provider, provider);
    }
}
