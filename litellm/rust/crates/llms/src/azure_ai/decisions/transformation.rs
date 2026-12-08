//! Azure AI Foundry Decisions: the System One wire on `/providers/microsoft/v1/systemone`, under
//! the resource whatever Foundry route its base names

use std::sync::LazyLock;

use fancy_regex::Regex;
use url::Url;

use litellm_env::Lookup;

use crate::base_llm::decisions::transformation::BaseDecisionsConfig;

const MISSING_API_BASE: &str = "Missing AZURE_AI_API_BASE - set AZURE_AI_API_BASE or pass api_base, e.g. https://<resource>.services.ai.azure.com";

static FOUNDRY_ROUTE_SUFFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(/api/projects/[^/]+)?(/openai/v1|/openai|/models|/v1)?$")
        .expect("constant Foundry route pattern")
});

pub struct AzureAiDecisionsConfig;

pub const AZURE_AI_DECISIONS_CONFIG: AzureAiDecisionsConfig = AzureAiDecisionsConfig;

impl BaseDecisionsConfig for AzureAiDecisionsConfig {
    fn path(&self) -> &'static str {
        "/providers/microsoft/v1/systemone"
    }

    fn api_key_env(&self) -> &'static [&'static str] {
        &["AZURE_AI_API_KEY"]
    }

    fn api_base_env(&self) -> &'static [&'static str] {
        &["AZURE_AI_API_BASE"]
    }

    fn api_key_required(&self) -> bool {
        false
    }

    fn missing_api_base_message(&self, _custom_llm_provider: &str) -> String {
        MISSING_API_BASE.to_owned()
    }

    fn mints_credential(&self, _api_base: &str, _secrets: &dyn Lookup) -> bool {
        true
    }

    fn get_complete_url(&self, api_base: &str, _model: &str) -> String {
        let Ok(mut url) = Url::parse(api_base) else {
            return format!("{api_base}{}", self.path());
        };
        let path = url.path().trim_end_matches('/').to_owned();
        let resource_path = FOUNDRY_ROUTE_SUFFIX.replace_all(&path, "");
        url.set_path(&format!("{resource_path}{}", self.path()));
        url.set_query(None);
        url.set_fragment(None);
        url.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;

    #[rstest]
    #[case::resource(
        "https://r.services.ai.azure.com",
        "https://r.services.ai.azure.com/providers/microsoft/v1/systemone"
    )]
    #[case::project(
        "https://r.services.ai.azure.com/api/projects/p1/openai/v1/?api-version=v1",
        "https://r.services.ai.azure.com/providers/microsoft/v1/systemone"
    )]
    #[case::models(
        "https://r.services.ai.azure.com/models",
        "https://r.services.ai.azure.com/providers/microsoft/v1/systemone"
    )]
    #[case::other_path(
        "https://gateway.example.com/foundry/v1#top",
        "https://gateway.example.com/foundry/providers/microsoft/v1/systemone"
    )]
    fn the_url_is_the_resources_systemone_route(#[case] api_base: &str, #[case] url: &str) {
        assert_eq!(
            AZURE_AI_DECISIONS_CONFIG.get_complete_url(api_base, "Microsoft-Decision-1"),
            url
        );
    }
}
